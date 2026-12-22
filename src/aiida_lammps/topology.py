"""Pure topology functions over a StructureData's named arrays.

This module implements molecule inference and similarity grouping for the
system-preset feature (ticket 03). Everything here is a pure function of a
:class:`aiida.orm.StructureData`: no I/O, no database access, no new
dependencies beyond numpy.

Bonds are **user input only**. They are read from the ``bonds`` named array of
the structure (shape ``(M, 2)``); bonds are *never* inferred from coordinates.

Index convention
----------------
Bond indices are **0-based** (Python convention, matching array indices). A
1-based array is also accepted when it is unambiguous, i.e. when it contains
the index ``n_atoms`` (impossible for 0-based) and no ``0``; in that case all
indices are shifted down by one. Any other input is treated as 0-based, so a
bond list whose indices all lie below ``n_atoms`` is always interpreted
0-based even if the user meant 1-based.

Outputs
-------
:func:`infer_molecules` returns per-atom ``molecule_ids`` (1-based, contiguous
connected-component labels under the minimum-image convention; a structure
without a ``bonds`` array gets all zeros and no error) together with the
minimum-image-unwrapped positions of each molecule.
:func:`group_molecules_by_similarity` buckets the molecules into similarity
categories via a Weisfeiler-Lehman canonical signature over
(element symbol, bond order), guarded by an explicit backtracking
isomorphism check so that non-isomorphic members of a hash-colliding bucket
are split out. For every molecule it also returns the atom-index mapping from
its category representative, which ticket 04 uses to back-assign per-atom
typing results.

:func:`derive_angles` / :func:`derive_dihedrals` / :func:`derive_impropers`
(and the combined :func:`derive_topology`) derive the higher bonded topology
as graph paths of length 2/3/4 over the ``bonds`` array, with canonical
entry ordering matching the LAMMPS data-file conventions (angle vertex in the
middle, dihedral end atoms ascending, improper central atom first).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations

import numpy as np

BONDS_ARRAY = "bonds"
BOND_TYPES_ARRAY = "bond_types"
#: Chemical bond orders (1, 2, 3, 1.5, ...), kept SEPARATE from ``bond_types``:
#: the typing step writes LAMMPS bond-type ids into ``bond_types`` (the data-file
#: Bonds-section type column), while readers that need the chemical order (bond
#: perception, the trajectory sidecar, the proto stream) must read this array.
#: Legacy structures carry the order in ``bond_types`` — readers fall back to it.
BOND_ORDERS_ARRAY = "bond_orders"
ANGLES_ARRAY = "angles"
ANGLE_TYPES_ARRAY = "angle_types"
DIHEDRALS_ARRAY = "dihedrals"
DIHEDRAL_TYPES_ARRAY = "dihedral_types"
IMPROPERS_ARRAY = "impropers"
IMPROPER_TYPES_ARRAY = "improper_types"
MOLECULE_IDS_ARRAY = "molecule_ids"

#: Bond label used when the structure carries no ``bond_types`` array.
DEFAULT_BOND_ORDER = 1.0

#: The four topology entry kinds derived from the bonds graph.
TOPOLOGY_KINDS = ("bonds", "angles", "dihedrals", "impropers")

#: Topology kind -> connectivity named array on the StructureData.
TOPOLOGY_ARRAYS = {
    "bonds": BONDS_ARRAY,
    "angles": ANGLES_ARRAY,
    "dihedrals": DIHEDRALS_ARRAY,
    "impropers": IMPROPERS_ARRAY,
}

#: Topology kind -> per-entry type named array on the StructureData.
TOPOLOGY_TYPE_ARRAYS = {
    "bonds": BOND_TYPES_ARRAY,
    "angles": ANGLE_TYPES_ARRAY,
    "dihedrals": DIHEDRAL_TYPES_ARRAY,
    "impropers": IMPROPER_TYPES_ARRAY,
}


@dataclass(frozen=True)
class MoleculeInference:
    """Result of :func:`infer_molecules`.

    :param molecule_ids: ``(N,)`` int array, per-atom molecule id (1-based,
        contiguous, LAMMPS data-file convention; 0 = no molecule). All zeros
        when the structure has no ``bonds`` array.
    :param components: tuple of ``(size,)`` int arrays, the atom indices of
        each molecule, ordered by molecule id.
    :param unwrapped_positions: ``(N, 3)`` float array, positions unwrapped per
        molecule with the minimum-image convention along periodic directions.
    :param bonds: ``(M, 2)`` int array, the normalized (0-based) bond list.
    :param bond_orders: ``(M,)`` float array, the per-bond label (bond order).
    """

    molecule_ids: np.ndarray
    components: tuple[np.ndarray, ...]
    unwrapped_positions: np.ndarray
    bonds: np.ndarray
    bond_orders: np.ndarray


@dataclass(frozen=True)
class SimilarityGrouping:
    """Result of :func:`group_molecules_by_similarity`.

    :param category_ids: ``(n_molecules,)`` int array, category id per molecule id.
    :param signatures: tuple of WL canonical signatures, one per molecule id.
    :param representatives: ``(n_categories,)`` int array, the molecule id
        chosen as representative of each category.
    :param mappings: tuple of ``(rep_size,)`` int arrays, one per molecule id.
        ``mappings[m][r]`` is the atom index in molecule ``m`` that corresponds
        to position ``r`` in the representative of ``m``'s category (for the
        representative itself this is its own atom list). Back-assignment of
        per-atom results computed on the representative is therefore
        ``result[mappings[m]] = representative_result``.
    """

    category_ids: np.ndarray
    signatures: tuple[str, ...]
    representatives: np.ndarray
    mappings: tuple[np.ndarray, ...]


# ---------------------------------------------------------------------------
# input normalization
# ---------------------------------------------------------------------------


def normalize_bonds(bonds, n_atoms: int) -> np.ndarray:
    """Validate and normalize a raw ``bonds`` array to 0-based ``(M, 2)`` int64.

    1-based input is accepted only when unambiguous (contains ``n_atoms`` and
    no ``0``); see the module docstring. Raises :class:`ValueError` on bad
    shape, non-integer entries, out-of-range indices or self-bonds.
    """
    arr = np.asarray(bonds)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"bonds array must have shape (M, 2), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer) and (
        not np.all(np.isfinite(arr)) or not np.all(arr == np.floor(arr))
    ):
        raise ValueError("bonds array must contain integer atom indices")
    arr = arr.astype(np.int64)
    if arr.min() >= 1 and arr.max() == n_atoms:
        arr = arr - 1  # unambiguous 1-based input
    if arr.min() < 0 or arr.max() >= n_atoms:
        raise ValueError(
            f"bonds array contains atom index out of range for {n_atoms} atoms: "
            f"min={arr.min()}, max={arr.max()}"
        )
    if np.any(arr[:, 0] == arr[:, 1]):
        raise ValueError("bonds array contains a self-bond (both indices equal)")
    return arr


def _bond_orders(structure, n_bonds: int) -> np.ndarray:
    # prefer the dedicated ``bond_orders`` array (chemical order); fall back to
    # the legacy ``bond_types`` (builder-written order / pre-typing structures)
    for array_name in (BOND_ORDERS_ARRAY, BOND_TYPES_ARRAY):
        if array_name in structure.get_arraynames():
            types = np.asarray(structure.get_array(array_name))
            if types.ndim == 2 and types.shape[1] == 1:
                types = types[:, 0]
            if types.shape != (n_bonds,):
                raise ValueError(
                    f"{array_name} array must have shape ({n_bonds},) to match the {n_bonds} bonds, got {types.shape}"
                )
            return types.astype(np.float64)
    return np.full(n_bonds, DEFAULT_BOND_ORDER, dtype=np.float64)


def _positions(structure) -> np.ndarray:
    return np.asarray([site.position for site in structure.sites], dtype=np.float64)


def _kind_label(kind) -> str:
    """Element label of a kind (first symbol, or a parenthesized alloy list)."""
    symbols = tuple(kind.symbols)
    return symbols[0] if len(symbols) == 1 else "(" + ",".join(symbols) + ")"


def _element_label(structure, atom_index: int) -> str:
    kind = structure.get_kind(structure.sites[int(atom_index)].kind_name)
    return _kind_label(kind)


def _element_labels(structure) -> list[str]:
    """Element label per atom index, with kind lookups cached per kind name."""
    cache: dict[str, str] = {}
    labels: list[str] = []
    for site in structure.sites:
        kind_name = site.kind_name
        label = cache.get(kind_name)
        if label is None:
            label = _kind_label(structure.get_kind(kind_name))
            cache[kind_name] = label
        labels.append(label)
    return labels


# ---------------------------------------------------------------------------
# molecule inference (connected components + minimum-image unwrapping)
# ---------------------------------------------------------------------------


def _minimum_image(
    cell: np.ndarray,
    pbc,
    displacement: np.ndarray,
    inv_cell: np.ndarray | None = None,
) -> np.ndarray:
    """Apply the minimum-image convention to a Cartesian displacement.

    Only directions with ``pbc`` True are wrapped. ``cell`` rows are the
    lattice vectors (ASE/aiida convention: cartesian = frac @ cell).
    ``inv_cell`` may be passed precomputed (``np.linalg.inv(cell)``) when many
    displacements are wrapped against the same cell.
    """
    if not any(pbc):
        return displacement
    cell = np.asarray(cell, dtype=np.float64)
    if inv_cell is None:
        if abs(np.linalg.det(cell)) < 1e-12:
            raise ValueError(
                "cannot apply the minimum-image convention to a singular cell"
            )
        inv_cell = np.linalg.inv(cell)
    frac = displacement @ inv_cell
    for dim in range(3):
        if pbc[dim]:
            frac[dim] -= np.round(frac[dim])
    return frac @ cell


def _components(bonds: np.ndarray, n_atoms: int) -> tuple[np.ndarray, ...]:
    """Connected components of the bond graph via union-find.

    Returns atom-index arrays ordered by smallest member index; molecule ids
    are the positions in this tuple.
    """
    parent = list(range(n_atoms))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in bonds:
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    groups: dict[int, list[int]] = {}
    for atom in range(n_atoms):
        groups.setdefault(find(atom), []).append(atom)
    return tuple(
        np.asarray(sorted(members), dtype=np.int64)
        for _, members in sorted(groups.items())
    )


def _unwrap(positions: np.ndarray, cell, pbc, components, bonds) -> np.ndarray:
    """Unwrap each component with the minimum-image convention along bonds."""
    unwrapped = positions.copy()
    cell_arr = np.asarray(cell, dtype=np.float64)
    inv_cell = None
    if any(pbc):
        if abs(np.linalg.det(cell_arr)) < 1e-12:
            raise ValueError(
                "cannot apply the minimum-image convention to a singular cell"
            )
        inv_cell = np.linalg.inv(cell_arr)
    # one adjacency pass over all bonds (bonded atoms always share a
    # component, so the global adjacency never crosses components)
    adjacency: list[list[int]] = [[] for _ in range(len(positions))]
    for i, j in bonds:
        i, j = int(i), int(j)
        adjacency[i].append(j)
        adjacency[j].append(i)
    for members in components:
        root = int(members[0])
        visited = {root}
        stack = [root]
        while stack:
            parent = stack.pop()
            for child in adjacency[parent]:
                if child not in visited:
                    visited.add(child)
                    unwrapped[child] = unwrapped[parent] + _minimum_image(
                        cell_arr, pbc, positions[child] - positions[parent], inv_cell
                    )
                    stack.append(child)
    return unwrapped


def infer_molecules(structure) -> MoleculeInference:
    """Infer molecules from the ``bonds`` array of a StructureData.

    Connected components of the bond graph give the per-atom ``molecule_ids``
    (1-based and contiguous, assigned by smallest atom index, matching the LAMMPS
    data-file convention where 0 means "no molecule"). Each component is
    unwrapped with the minimum-image convention along its bonds using
    ``structure.cell``/``structure.pbc``. A structure without a ``bonds`` array
    yields all-zero molecule ids (no molecule) and no error.
    """
    n_atoms = len(structure.sites)
    positions = _positions(structure)
    if BONDS_ARRAY not in structure.get_arraynames():
        empty_bonds = np.empty((0, 2), dtype=np.int64)
        return MoleculeInference(
            molecule_ids=np.zeros(n_atoms, dtype=np.int64),
            components=(np.arange(n_atoms, dtype=np.int64),),
            unwrapped_positions=positions,
            bonds=empty_bonds,
            bond_orders=np.empty(0, dtype=np.float64),
        )
    bonds = normalize_bonds(structure.get_array(BONDS_ARRAY), n_atoms)
    bond_orders = _bond_orders(structure, len(bonds))
    components = _components(bonds, n_atoms)
    molecule_ids = np.empty(n_atoms, dtype=np.int64)
    for mol_id, members in enumerate(components):
        molecule_ids[members] = (
            mol_id + 1
        )  # LAMMPS data-file convention: 1-based, 0 = none
    unwrapped = _unwrap(positions, structure.cell, structure.pbc, components, bonds)
    return MoleculeInference(
        molecule_ids=molecule_ids,
        components=components,
        unwrapped_positions=unwrapped,
        bonds=bonds,
        bond_orders=bond_orders,
    )


def get_molecule_ids(structure) -> np.ndarray:
    """Return the per-atom ``molecule_ids`` int array for a structure.

    Store it on the structure with
    ``structure.set_array('molecule_ids', get_molecule_ids(structure))``
    (only possible before the node is stored).
    """
    return infer_molecules(structure).molecule_ids


# ---------------------------------------------------------------------------
# bonded-topology derivation (angles/dihedrals/impropers from the bonds graph)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DerivedTopology:
    """Angles/dihedrals/impropers derived from a bonds array.

    All arrays are 0-based global atom indices with canonical ordering:

    - ``angles``: ``(M, 3)`` entries ``(a, c, b)`` with ``c`` the central atom
      (LAMMPS angle convention: atom2 of the triplet is the vertex) and
      ``a < b``;
    - ``dihedrals``: ``(M, 4)`` entries ``(a, b, c, d)`` over the bonds
      ``a-b``, ``b-c``, ``c-d`` with the two end atoms ordered ``a < d``
      (reversing a dihedral gives the same entry);
    - ``impropers``: ``(M, 4)`` entries ``(i, a, b, c)`` with ``i`` the
      central atom listed first (LAMMPS improper convention: the first atom is
      the central/out-of-plane atom) and ``a < b < c`` its three neighbors.
    """

    angles: np.ndarray
    dihedrals: np.ndarray
    impropers: np.ndarray


def _adjacency(bonds: np.ndarray, n_atoms: int) -> list[set[int]]:
    adjacency: list[set[int]] = [set() for _ in range(n_atoms)]
    for i, j in bonds:
        adjacency[int(i)].add(int(j))
        adjacency[int(j)].add(int(i))
    return adjacency


def derive_angles(bonds, n_atoms: int) -> np.ndarray:
    """Derive all angles as graph paths of length 2 over the bonds array.

    For every atom ``c`` and every pair of its bonded neighbors ``a < b``
    one angle ``(a, c, b)`` is emitted (LAMMPS convention: the middle entry
    is the central atom). Returns an ``(M, 3)`` int64 array, sorted.
    """
    bonds = normalize_bonds(bonds, n_atoms)
    adjacency = _adjacency(bonds, n_atoms)
    angles: list[tuple[int, int, int]] = []
    for center in range(n_atoms):
        neighbors = sorted(adjacency[center])
        for x in range(len(neighbors)):
            for y in range(x + 1, len(neighbors)):
                angles.append((neighbors[x], center, neighbors[y]))
    return np.asarray(angles, dtype=np.int64).reshape(-1, 3)


def derive_dihedrals(bonds, n_atoms: int) -> np.ndarray:
    """Derive all dihedrals as graph paths of length 3 over the bonds array.

    For every bond ``b-c`` (taken once, ``b < c``) and every neighbor
    ``a`` of ``b`` (``a != c``) and ``d`` of ``c`` (``d != b, d != a``) one
    dihedral over the path ``a-b-c-d`` is emitted, canonically ordered so the
    two end atoms satisfy ``a < d``. Returns an ``(M, 4)`` int64 array,
    sorted.
    """
    bonds = normalize_bonds(bonds, n_atoms)
    adjacency = _adjacency(bonds, n_atoms)
    seen: set[tuple[int, int, int, int]] = set()
    dihedrals: list[tuple[int, int, int, int]] = []
    for b in range(n_atoms):
        for c in sorted(adjacency[b]):
            if c < b:
                continue  # each central bond only once
            for a in sorted(adjacency[b]):
                if a == c:
                    continue
                for d in sorted(adjacency[c]):
                    if d in (b, a):
                        continue
                    entry = (a, b, c, d) if a < d else (d, c, b, a)
                    if entry in seen:
                        continue
                    seen.add(entry)
                    dihedrals.append(entry)
    dihedrals.sort()
    return np.asarray(dihedrals, dtype=np.int64).reshape(-1, 4)


def derive_impropers(bonds, n_atoms: int) -> np.ndarray:
    """Derive all impropers from the bonds array.

    Every atom ``i`` with at least three bonded neighbors contributes one
    improper per combination of three neighbors: ``(i, a, b, c)`` with the
    central atom ``i`` listed first (LAMMPS improper convention) and
    ``a < b < c``. Returns an ``(M, 4)`` int64 array, sorted.
    """
    bonds = normalize_bonds(bonds, n_atoms)
    adjacency = _adjacency(bonds, n_atoms)
    impropers: list[tuple[int, int, int, int]] = []
    for center in range(n_atoms):
        neighbors = sorted(adjacency[center])
        if len(neighbors) < 3:
            continue
        for combo in combinations(neighbors, 3):
            impropers.append((center, *combo))
    impropers.sort()
    return np.asarray(impropers, dtype=np.int64).reshape(-1, 4)


def derive_topology(bonds, n_atoms: int) -> DerivedTopology:
    """Derive angles, dihedrals and impropers from a bonds array (see the
    individual :func:`derive_angles` / :func:`derive_dihedrals` /
    :func:`derive_impropers` docstrings for the canonical ordering)."""
    return DerivedTopology(
        angles=derive_angles(bonds, n_atoms),
        dihedrals=derive_dihedrals(bonds, n_atoms),
        impropers=derive_impropers(bonds, n_atoms),
    )


def canonical_key(kind: str, atoms) -> tuple:
    """Canonical hashable key of one topology entry of ``kind``.

    ``kind`` is one of ``'bonds'``/``'angles'``/``'dihedrals'``/``'impropers'``
    and ``atoms`` the entry's atom indices in any equivalent ordering; the
    returned tuple is identical for all orderings LAMMPS treats as the same
    entry (bond ends swapped, dihedral reversed, improper rotated). For
    impropers the first atom is taken as the central atom (our convention).
    """
    a = [int(x) for x in atoms]
    if kind == "bonds":
        return (min(a), max(a))
    if kind == "angles":
        return (min(a[0], a[2]), a[1], max(a[0], a[2]))
    if kind == "dihedrals":
        if a[0] > a[3]:
            a = [a[3], a[2], a[1], a[0]]
        return tuple(a)
    if kind == "impropers":
        return (a[0], *sorted(a[1:4]))
    raise ValueError(
        f"unknown topology kind {kind!r}; expected one of {TOPOLOGY_KINDS}"
    )


# ---------------------------------------------------------------------------
# component graphs, WL signatures, isomorphism
# ---------------------------------------------------------------------------


def _edge_label(order: float) -> str:
    return f"{order:g}"


def _global_adjacency(
    bonds: np.ndarray, bond_orders: np.ndarray, n_atoms: int
) -> list[list[tuple[int, str]]]:
    """Adjacency with edge labels for ALL atoms, built in one pass over the bonds."""
    adjacency: list[list[tuple[int, str]]] = [[] for _ in range(n_atoms)]
    for (i, j), order in zip(bonds, bond_orders):
        i, j = int(i), int(j)
        el = _edge_label(float(order))
        adjacency[i].append((j, el))
        adjacency[j].append((i, el))
    return adjacency


def _component_graphs(
    structure, inference: MoleculeInference
) -> list[tuple[list[str], list[list[tuple[int, str]]]]]:
    """(labels, local adjacency) of every component, in component order.

    Built in one pass over the bonds (O(N + M)) instead of one pass per
    component (O(n_components * M)); bonded atoms always share a component,
    so the global adjacency slices cleanly into per-component local graphs.
    """
    elabels = _element_labels(structure)
    gadj = _global_adjacency(inference.bonds, inference.bond_orders, len(elabels))
    graphs = []
    for members in inference.components:
        local = {int(a): k for k, a in enumerate(members)}
        labels = [elabels[int(a)] for a in members]
        adjacency = [[(local[b], el) for b, el in gadj[int(a)]] for a in members]
        graphs.append((labels, adjacency))
    return graphs


def _component_graph(
    structure,
    inference: MoleculeInference,
    atoms,
    _gadj: list | None = None,
    _elabels: list[str] | None = None,
) -> tuple[list[str], list[list[tuple[int, str]]]]:
    """(element labels, adjacency with edge labels) of a component, local indices.

    ``_gadj``/``_elabels`` may pass a precomputed global adjacency / element
    label list (see :func:`_global_adjacency` / :func:`_element_labels`) so
    repeated calls over the same structure stay O(component edges) instead of
    O(all bonds).
    """
    atoms = [int(a) for a in atoms]
    if _gadj is None or _elabels is None:
        _elabels = _element_labels(structure)
        _gadj = _global_adjacency(
            inference.bonds, inference.bond_orders, len(_elabels)
        )
    local = {a: k for k, a in enumerate(atoms)}
    labels = [_elabels[a] for a in atoms]
    adjacency = [[(local[b], el) for b, el in _gadj[a]] for a in atoms]
    return labels, adjacency


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _wl_signature_from_graph(labels, adjacency) -> str:
    """WL signature of a prebuilt component graph (see :func:`wl_signature`)."""
    current = list(labels)
    n = len(current)
    for _ in range(n):
        new = [
            _hash(
                current[i]
                + "|"
                + ",".join(sorted(f"{el}:{current[j]}" for j, el in adjacency[i]))
            )
            for i in range(n)
        ]
        if len(set(new)) == len(set(current)) and sorted(new) == sorted(current):
            break  # partition is stable
        current = new
    edge_multiset = sorted(
        f"{min(i, j)}-{max(i, j)}:{el}"
        for i in range(n)
        for j, el in adjacency[i]
        if i < j
    )
    return _hash(",".join(sorted(current)) + "#" + ",".join(edge_multiset))


def wl_signature(
    structure,
    atoms,
    inference: MoleculeInference | None = None,
    _graph: tuple | None = None,
) -> str:
    """Weisfeiler-Lehman canonical signature of a component.

    Node labels start at the element symbol; each round recolors every node
    with the hash of its own label plus the sorted multiset of
    (edge label, neighbor label). The final signature hashes the sorted
    multiset of final node labels together with the sorted bond multiset, so
    it is invariant under relabeling of the atoms. ``atoms`` are global atom
    indices of the component. ``_graph`` may pass a prebuilt
    ``(labels, adjacency)`` component graph (see :func:`_component_graph`).
    """
    inference = inference or infer_molecules(structure)
    if _graph is None:
        _graph = _component_graph(structure, inference, atoms)
    return _wl_signature_from_graph(*_graph)


def _isomorphism(
    labels_a: list[str],
    adj_a: list[list[tuple[int, str]]],
    labels_b: list[str],
    adj_b: list[list[tuple[int, str]]],
) -> np.ndarray | None:
    """Backtracking (VF2-style) graph isomorphism between two labeled multigraphs.

    Returns an array ``f`` with ``f[i]`` the local index in B matched to local
    index ``i`` in A, or None if no isomorphism exists. Node labels must match
    and the multiset of edge labels on every mapped pair must match.
    """
    n = len(labels_a)
    if n != len(labels_b) or n == 0:
        return None if n != len(labels_b) else np.arange(0, dtype=np.int64)

    def node_key(labels, adj, i):
        return (labels[i], len(adj[i]), tuple(sorted(el for _, el in adj[i])))

    keys_b = [node_key(labels_b, adj_b, j) for j in range(n)]
    if sorted(node_key(labels_a, adj_a, i) for i in range(n)) != sorted(keys_b):
        return None

    def edge_labels(adj, x, y):
        return sorted(el for j, el in adj[x] if j == y)

    mapping = [-1] * n
    used = [False] * n

    def candidates(i):
        return [
            j
            for j in range(n)
            if not used[j] and keys_b[j] == node_key(labels_a, adj_a, i)
        ]

    def consistent(i, j):
        for ni, _el in adj_a[i]:
            mi = mapping[ni]
            if mi >= 0 and edge_labels(adj_a, i, ni) != edge_labels(adj_b, j, mi):
                return False
        return True

    def backtrack():
        # pick the unmapped A-node with the most mapped neighbors (most constrained)
        best = None
        best_score = (-1, -1)
        for i in range(n):
            if mapping[i] == -1:
                score = (
                    sum(1 for ni, _ in adj_a[i] if mapping[ni] >= 0),
                    len(adj_a[i]),
                )
                if score > best_score:
                    best, best_score = i, score
        if best is None:
            return True
        for j in candidates(best):
            if consistent(best, j):
                mapping[best] = j
                used[j] = True
                if backtrack():
                    return True
                mapping[best] = -1
                used[j] = False
        return False

    return np.asarray(mapping, dtype=np.int64) if backtrack() else None


def isomorphism_mapping(
    structure,
    atoms_a,
    atoms_b,
    inference: MoleculeInference | None = None,
    _graph_a: tuple | None = None,
    _graph_b: tuple | None = None,
) -> np.ndarray | None:
    """Atom-index mapping from component ``atoms_a`` to component ``atoms_b``.

    Returns an array ``m`` of length ``len(atoms_a)`` such that atom
    ``m[r]`` (in ``atoms_b``) corresponds to atom ``atoms_a[r]`` under a
    label- and bond-order-preserving graph isomorphism, or None if the two
    components are not isomorphic. ``_graph_a``/``_graph_b`` may pass prebuilt
    ``(labels, adjacency)`` component graphs (see :func:`_component_graph`).
    """
    inference = inference or infer_molecules(structure)
    atoms_a = [int(a) for a in atoms_a]
    atoms_b = [int(a) for a in atoms_b]
    if _graph_a is None or _graph_b is None:
        elabels = _element_labels(structure)
        gadj = _global_adjacency(
            inference.bonds, inference.bond_orders, len(elabels)
        )
        if _graph_a is None:
            _graph_a = _component_graph(
                structure, inference, atoms_a, _gadj=gadj, _elabels=elabels
            )
        if _graph_b is None:
            _graph_b = _component_graph(
                structure, inference, atoms_b, _gadj=gadj, _elabels=elabels
            )
    labels_a, adj_a = _graph_a
    labels_b, adj_b = _graph_b
    local = _isomorphism(labels_a, adj_a, labels_b, adj_b)
    if local is None:
        return None
    return np.asarray([atoms_b[li] for li in local], dtype=np.int64)


# ---------------------------------------------------------------------------
# similarity grouping
# ---------------------------------------------------------------------------


def group_molecules_by_similarity(
    structure, inference: MoleculeInference | None = None, signature_fn=None
) -> SimilarityGrouping:
    """Bucket molecules into similarity categories.

    Each molecule gets a Weisfeiler-Lehman canonical signature over
    (element symbol, bond order) via :func:`wl_signature` (a custom
    ``signature_fn(structure, atoms, inference) -> str`` may be injected,
    e.g. to simulate hash collisions). Molecules with equal signatures are
    only grouped together if an explicit isomorphism check against the
    category representative succeeds; non-isomorphic members of a colliding
    bucket are split into their own category.

    Returns per-molecule category ids, signatures, the per-category
    representative molecule, and for each molecule the atom-index mapping from
    its representative (see :class:`SimilarityGrouping`).
    """
    inference = inference or infer_molecules(structure)
    signature_fn = signature_fn or wl_signature
    n_molecules = len(inference.components)

    # With the default signature function, build every component graph once
    # (O(N + M)) and reuse them for both the signatures and the isomorphism
    # checks against the category representatives; a custom ``signature_fn``
    # keeps the per-molecule path.
    fast = signature_fn is wl_signature
    graphs = _component_graphs(structure, inference) if fast else None

    category_ids = np.empty(n_molecules, dtype=np.int64)
    signatures: list[str] = []
    mappings: list[np.ndarray] = []
    # categories: list of (signature, representative molecule id)
    categories: list[tuple[str, int]] = []

    for mol in range(n_molecules):
        atoms = inference.components[mol]
        if fast:
            signature = _wl_signature_from_graph(*graphs[mol])
        else:
            signature = signature_fn(structure, atoms, inference)
        signatures.append(signature)
        assigned = -1
        for cat, (cat_sig, rep) in enumerate(categories):
            if cat_sig != signature:
                continue
            if fast:
                local = _isomorphism(
                    graphs[rep][0], graphs[rep][1], graphs[mol][0], graphs[mol][1]
                )
                mapping = (
                    None
                    if local is None
                    else np.asarray([int(atoms[li]) for li in local], dtype=np.int64)
                )
            else:
                mapping = isomorphism_mapping(
                    structure, inference.components[rep], atoms, inference
                )
            if mapping is not None:
                assigned = cat
                mappings.append(mapping)
                break
        if assigned < 0:
            assigned = len(categories)
            categories.append((signature, mol))
            mappings.append(
                np.asarray(atoms, dtype=np.int64)
            )  # representative maps to itself
        category_ids[mol] = assigned

    representatives = np.asarray([rep for _, rep in categories], dtype=np.int64)
    return SimilarityGrouping(
        category_ids=category_ids,
        signatures=tuple(signatures),
        representatives=representatives,
        mappings=tuple(mappings),
    )
