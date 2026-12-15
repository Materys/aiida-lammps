"""``lammps.typing`` calcfunction: similarity-grouped force-field typing.

The :func:`lammps_typing` calcfunction takes a :class:`orm.StructureData` carrying
a ``bonds`` named array (required; bonds are user input only and are never
inferred from coordinates) and a ``force_field`` name (an :class:`orm.Str`,
default ``'opls-aa'``), and returns a **new** ``StructureData`` (the input is
never mutated) carrying per-atom ``typing`` (N,) int force-field type ids,
``charges`` (N,) float, ``molecule_ids``, all topology arrays copied from the
input, and kinds rebuilt with ``properties['lammps_type']`` (the int type id)
and ``properties['potential_symbol']`` (the force-field type label). A
:class:`~aiida_lammps.data.potential.LammpsPotentialData` holding the
force-field file is emitted alongside as output ``potential``.

Typing is **grouped**: molecules are inferred from the ``bonds`` array and
bucketed into similarity categories via :mod:`aiida_lammps.topology`; the force
field is run **once per category** on the category representative and the
per-atom results are back-mapped to every member through the isomorphism
mapping. A box of N identical chains therefore costs one force-field call, and
all chains receive identical ``typing``/``charges``.

If the input structure already carries a ``typing`` array, typing is skipped
entirely (presence of ``typing`` prevents typing): the calcfunction returns a
copy of the structure with its arrays unchanged and no backend is invoked,
which makes repeated runs idempotent and respects user-supplied typing.

Type ids in the ``typing`` array are assigned by this calcfunction as 1..K in
order of first appearance over the atoms, so atom ``i``'s ``typing[i]`` equals
the atom-type number the ``structure.dat`` writer assigns to its kind (the
writer orders atom types by first appearance of the kind's
``potential_symbol``). The label behind each id is recorded on the potential
node under the ``type_labels`` attribute for ``pair_coeff`` generation.

Force-field backends live in the injectable :data:`FORCE_FIELD_BACKENDS`
registry (name -> callable). Bundled backends: ``'opls-aa'`` (Foyer, lazy import),
``'smirnoff'`` (OpenFF toolkit, lazy import), ``'trappe'`` (united-atom
parameters with q=0, no extra dependency). A backend is called as
``backend(structure, atoms, inference)`` with ``atoms`` the representative
molecule's atom indices and must return a mapping (or :class:`ForceFieldResult`)
with per-representative-atom ``atom_types`` labels (``None`` marks an atom the
force field cannot type), ``charges``, and optionally ``potential_file``
(bytes) and ``pair_style``. Atoms the chosen force field cannot type raise a
:class:`TypingError` naming the atoms and suggesting the alternative force
field.

.. note::
    A calcfunction runs in the Python environment of the profile that executes
    it -- for daemon-submitted processes that is the **daemon profile**, so the
    optional typing dependencies must be installed there
    (``pip install 'aiida-lammps[typing]'``). For profiles without the extra,
    the alternative is to run typing through a CalcJob on a dedicated typing
    code.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import io
from typing import Any

from aiida import orm
from aiida.engine import calcfunction
import numpy as np

from aiida_lammps import topology
from aiida_lammps.data.potential import (
    KEY_MODEL_FAMILY,
    KEY_PAIR_STYLE,
    KEY_SCAN_VERDICT,
    KEY_SPECIES,
    KIND_POTENTIAL_SYMBOL_KEY,
    LammpsPotentialData,
)

#: Named array on the typed structure holding the per-atom FF type id.
TYPING_ARRAY = "typing"
#: Named array on the typed structure holding the per-atom charge.
CHARGES_ARRAY = "charges"
#: Kind property holding the per-atom FF type id (int).
KIND_LAMMPS_TYPE_KEY = "lammps_type"
#: Attribute on the emitted potential node mapping type id -> FF type label.
KEY_TYPE_LABELS = "type_labels"

#: Default force field of the ``lammps.typing`` calcfunction.
DEFAULT_FORCE_FIELD = "opls-aa"

#: Fallback pair styles per bundled force field (used when the backend does not
#: report one).
DEFAULT_PAIR_STYLES = {
    "opls-aa": "lj/cut/coul/long",
    "smirnoff": "lj/cut/coul/long",
    "trappe": "lj/cut",
}


class TypingError(ValueError):
    """Raised when typing cannot proceed or the force field cannot type an atom."""


@dataclass(frozen=True)
class ForceFieldResult:
    """Per-atom typing result of one force-field backend call.

    All arrays are per atom of the *representative* molecule the backend was
    called with, in the order of ``atoms``.

    :param atom_types: ``(n,)`` array of force-field type labels (any hashable
        scalar); ``None`` marks an atom the force field cannot type.
    :param charges: ``(n,)`` float array of partial charges.
    :param potential_file: bytes of the force-field file to emit.
    :param pair_style: LAMMPS pair style matching the force field.
    """

    atom_types: np.ndarray
    charges: np.ndarray
    potential_file: bytes = b""
    pair_style: str = ""


#: A force-field backend: ``backend(structure, atoms, inference)`` called once
#: per similarity category with the representative molecule's atom indices.
ForceFieldBackend = Callable[
    [orm.StructureData, np.ndarray, topology.MoleculeInference], Any
]

#: Injectable registry of force-field backends, name -> callable.
FORCE_FIELD_BACKENDS: dict[str, ForceFieldBackend] = {}


def register_force_field(name: str, backend: ForceFieldBackend) -> None:
    """Register a force-field backend under ``name`` (replacing any existing one)."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"force-field name must be a non-empty string, got {name!r}")
    if not callable(backend):
        raise TypeError(
            f"force-field backend for {name!r} must be callable, got {backend!r}"
        )
    FORCE_FIELD_BACKENDS[name] = backend


def get_force_field_backend(name: str) -> ForceFieldBackend:
    """Return the registered backend for ``name``.

    :raises TypingError: if no backend is registered under ``name``.
    """
    try:
        return FORCE_FIELD_BACKENDS[name]
    except KeyError:
        raise TypingError(
            f"unknown force field {name!r}; available force fields: {sorted(FORCE_FIELD_BACKENDS)}"
        ) from None


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _element(structure, atom_index: int) -> str:
    """Element label of an atom (first symbol, or a parenthesized alloy list)."""
    kind = structure.get_kind(structure.sites[int(atom_index)].kind_name)
    symbols = tuple(kind.symbols)
    return symbols[0] if len(symbols) == 1 else "(" + ",".join(symbols) + ")"


def _norm_label(label: Any) -> Any:
    """Normalize a backend-returned label to a hashable Python scalar."""
    if label is None:
        return None
    if isinstance(label, np.generic):
        return label.item()
    return label


def _normalize_result(raw: Any, n_atoms: int, ff_name: str) -> ForceFieldResult:
    """Validate/normalize a backend return value (mapping or ForceFieldResult)."""
    if isinstance(raw, ForceFieldResult):
        result = raw
    elif isinstance(raw, Mapping):
        if "atom_types" not in raw:
            raise TypingError(
                f"force field {ff_name!r} backend returned a mapping without 'atom_types': {sorted(raw)}"
            )
        result = ForceFieldResult(
            atom_types=raw["atom_types"],
            charges=raw.get("charges"),
            potential_file=raw.get("potential_file") or b"",
            pair_style=raw.get("pair_style") or "",
        )
    else:
        raise TypingError(
            f"force field {ff_name!r} backend returned an unsupported result of type "
            f"{type(raw).__name__}; expected a mapping with 'atom_types'/'charges' or a ForceFieldResult"
        )
    labels = np.asarray(result.atom_types, dtype=object).reshape(-1)
    if labels.shape != (n_atoms,):
        raise TypingError(
            f"force field {ff_name!r} backend returned {labels.shape[0]} atom type(s) for a "
            f"representative molecule of {n_atoms} atom(s)"
        )
    charges = (
        np.zeros(n_atoms, dtype=np.float64)
        if result.charges is None
        else np.asarray(result.charges, dtype=np.float64).reshape(-1)
    )
    if charges.shape != (n_atoms,):
        raise TypingError(
            f"force field {ff_name!r} backend returned {charges.shape[0]} charge(s) for a "
            f"representative molecule of {n_atoms} atom(s)"
        )
    potential_file = result.potential_file or b""
    if isinstance(potential_file, str):
        potential_file = potential_file.encode()
    return ForceFieldResult(
        labels, charges, bytes(potential_file), result.pair_style or ""
    )


def _copy_structure(structure: orm.StructureData) -> orm.StructureData:
    """Content-identical copy of a structure (new node, same arrays and kinds)."""
    copy = orm.StructureData(cell=structure.cell, pbc=structure.pbc)
    for name in structure.get_arraynames():
        copy.set_array(name, np.array(structure.get_array(name), copy=True))
    for site in structure.sites:
        kind = structure.get_kind(site.kind_name)
        copy.append_atom(
            position=list(site.position),
            symbols=list(kind.symbols),
            weights=list(kind.weights),
            mass=kind.mass,
            name=kind.name,
            properties=dict(getattr(kind, "properties", {}) or {}),
        )
    return copy


def _build_typed_structure(
    structure: orm.StructureData, typing: np.ndarray, atom_labels: list
) -> orm.StructureData:
    """New StructureData with all input arrays plus rebuilt, typed kinds.

    Each kind is renamed to ``<old kind name>_<lammps_type>`` and gains the
    ``lammps_type`` (int id) and ``potential_symbol`` (FF label) properties,
    preserving any pre-existing kind properties.
    """
    typed = orm.StructureData(cell=structure.cell, pbc=structure.pbc)
    for name in structure.get_arraynames():
        typed.set_array(name, np.array(structure.get_array(name), copy=True))
    used_names: set[str] = set()
    for i, site in enumerate(structure.sites):
        kind = structure.get_kind(site.kind_name)
        type_id = int(typing[i])
        name = f"{kind.name}_{type_id}"
        suffix = 1
        while name in used_names:  # paranoia: keep kind names unique
            name = f"{kind.name}_{type_id}_{suffix}"
            suffix += 1
        used_names.add(name)
        properties = dict(getattr(kind, "properties", {}) or {})
        properties[KIND_LAMMPS_TYPE_KEY] = type_id
        properties[KIND_POTENTIAL_SYMBOL_KEY] = str(atom_labels[i])
        typed.append_atom(
            position=list(site.position),
            symbols=list(kind.symbols),
            weights=list(kind.weights),
            mass=kind.mass,
            name=name,
            properties=properties,
        )
    return typed


def _make_potential(
    ff_name: str,
    potential_file: bytes,
    pair_style: str,
    structure: orm.StructureData,
    label_to_id: dict,
) -> LammpsPotentialData:
    """Wrap the force-field file in a ``LammpsPotentialData`` carrier node."""
    if not potential_file:
        potential_file = (
            f"# force field {ff_name!r} (backend emitted no file)\n".encode()
        )
    node = LammpsPotentialData(io.BytesIO(potential_file), filename=f"{ff_name}.ff")
    node.base.attributes.set(
        KEY_PAIR_STYLE, pair_style or DEFAULT_PAIR_STYLES.get(ff_name, "")
    )
    node.base.attributes.set(
        KEY_SPECIES,
        sorted({_element(structure, i) for i in range(len(structure.sites))}),
    )
    node.base.attributes.set(KEY_MODEL_FAMILY, "forcefield")
    # carrier node for the FF file: the stored verdict is never trusted (the
    # calculation re-scans the stored file), so this is informational only
    node.base.attributes.set(KEY_SCAN_VERDICT, "allow")
    node.base.attributes.set(
        KEY_TYPE_LABELS,
        {str(type_id): str(label) for label, type_id in label_to_id.items()},
    )
    return node


# ---------------------------------------------------------------------------
# typing core
# ---------------------------------------------------------------------------


def _typing_impl(structure: orm.StructureData, ff_name: str) -> dict:
    """Implementation of :func:`lammps_typing` (plain function, no process machinery)."""
    backend = get_force_field_backend(ff_name)

    # presence of a 'typing' array prevents typing: pass through untouched
    if TYPING_ARRAY in structure.get_arraynames():
        return {"structure": _copy_structure(structure)}

    if topology.BONDS_ARRAY not in structure.get_arraynames():
        raise TypingError(
            "lammps.typing requires the structure to carry a 'bonds' named array "
            "(Mx2, 0-based atom index pairs); bonds are user input only and are "
            "never inferred from coordinates"
        )

    inference = topology.infer_molecules(structure)
    grouping = topology.group_molecules_by_similarity(structure, inference)
    n_atoms = len(structure.sites)
    n_molecules = len(inference.components)

    atom_labels: list = [None] * n_atoms
    charges = np.zeros(n_atoms, dtype=np.float64)
    potential_file = b""
    pair_style = ""

    # one force-field call per similarity category, on the representative
    for category in range(len(grouping.representatives)):
        rep = int(grouping.representatives[category])
        atoms = inference.components[rep]
        result = _normalize_result(
            backend(structure, atoms, inference), len(atoms), ff_name
        )
        if not potential_file and result.potential_file:
            potential_file = result.potential_file
        if not pair_style and result.pair_style:
            pair_style = result.pair_style
        # back-map the representative's per-atom results to every category member
        for molecule in range(n_molecules):
            if int(grouping.category_ids[molecule]) != category:
                continue
            mapping = grouping.mappings[molecule]
            for r in range(len(atoms)):
                atom = int(mapping[r])
                atom_labels[atom] = _norm_label(result.atom_types[r])
                charges[atom] = float(result.charges[r])

    untyped = [i for i, label in enumerate(atom_labels) if label is None]
    if untyped:
        alternative = "opls-aa" if ff_name == "smirnoff" else "smirnoff"
        named = ", ".join(f"{i} ({_element(structure, i)})" for i in untyped)
        raise TypingError(
            f"force field {ff_name!r} could not type {len(untyped)} atom(s): {named}; "
            f"try the {alternative!r} force field instead, or supply your own 'typing' "
            "array on the structure to skip typing"
        )

    # global 1-based type ids in order of first appearance over the atoms, so
    # typing[i] matches the atom-type number the structure.dat writer assigns
    label_to_id: dict = {}
    typing = np.empty(n_atoms, dtype=np.int64)
    for i, label in enumerate(atom_labels):
        if label not in label_to_id:
            label_to_id[label] = len(label_to_id) + 1
        typing[i] = label_to_id[label]

    typed = _build_typed_structure(structure, typing, atom_labels)
    typed.set_array(TYPING_ARRAY, typing)
    typed.set_array(CHARGES_ARRAY, charges)
    typed.set_array(
        topology.MOLECULE_IDS_ARRAY, np.asarray(inference.molecule_ids, dtype=np.int64)
    )
    potential = _make_potential(
        ff_name, potential_file, pair_style, structure, label_to_id
    )
    return {"structure": typed, "potential": potential}


@calcfunction
def lammps_typing(
    structure: orm.StructureData, force_field: orm.Str = DEFAULT_FORCE_FIELD
) -> dict:
    """Type a molecular structure with a force field, grouped by similarity.

    :param structure: a StructureData carrying a ``bonds`` named array (Mx2,
        0-based index pairs). Skipped entirely when it already carries a
        ``typing`` array.
    :param force_field: name of the force field to apply (default
        ``'opls-aa'``); one of the registered :data:`FORCE_FIELD_BACKENDS`
        (``'opls-aa'`` via Foyer, ``'smirnoff'`` via OpenFF, ``'trappe'``).
    :returns: ``{'structure': typed StructureData, 'potential':
        LammpsPotentialData with the force-field file}``; only ``'structure'``
        (a copy with the typing unchanged) when the input was already typed.
    :raises TypingError: on unknown force field, missing ``bonds`` array, or
        atoms the force field cannot type (the error names the atoms and
        suggests the alternative force field).
    """
    return _typing_impl(structure, force_field.value)


# ---------------------------------------------------------------------------
# bundled backends (optional dependencies are lazy-imported inside the functions)
# ---------------------------------------------------------------------------


def _representative_ase(structure, atoms, inference):
    """ASE ``Atoms`` of a representative molecule (minimum-image unwrapped)."""
    from ase import Atoms

    atoms = [int(a) for a in atoms]
    local = {a: k for k, a in enumerate(atoms)}
    symbols = [_element(structure, a) for a in atoms]
    positions = np.asarray(inference.unwrapped_positions)[atoms]
    molecule = Atoms(symbols=symbols, positions=positions)
    # non-periodic generous box: connectivity comes from the user-supplied bonds
    molecule.set_pbc(False)
    molecule.set_cell(np.eye(3) * 1000.0)
    bonds = [
        [local[int(i)], local[int(j)]]
        for i, j in inference.bonds
        if int(i) in local and int(j) in local
    ]
    if bonds:
        molecule.new_array("bonds", np.asarray(bonds, dtype=np.int64))
    return molecule


def _serialize_force_field(obj, hints=("to_xml", "to_string")) -> bytes:
    """Best-effort serialization of a force-field object to bytes."""
    for hint in hints:
        fn = getattr(obj, hint, None)
        if callable(fn):
            serialized = _try_serialize(fn)
            if serialized is not None:
                return serialized
    return b""


def _try_serialize(fn) -> bytes | None:
    """Call ``fn()`` and return its output as bytes, or None on any failure."""
    try:
        out = fn()
    except Exception:  # noqa: BLE001 - any failure just tries the next hint
        return None
    if isinstance(out, str):
        return out.encode()
    if isinstance(out, (bytes, bytearray)):
        return bytes(out)
    return None


def _backend_foyer_oplsaa(structure, atoms, inference) -> ForceFieldResult:
    """OPLS-AA via Foyer (lazy import; part of the ``[typing]`` extra)."""
    try:
        import foyer
    except ImportError as exc:
        raise TypingError(
            "force field 'opls-aa' requires the optional 'foyer' package; install the typing "
            "extra (`pip install 'aiida-lammps[typing]'`) into the Python environment of the "
            "profile running this calcfunction (the daemon profile for daemon workers)"
        ) from exc
    ase_molecule = _representative_ase(structure, atoms, inference)
    force_field = foyer.Forcefield(name="oplsaa")
    try:
        typed = force_field.apply(ase_molecule)
    except Exception as exc:
        raise TypingError(
            f"force field 'opls-aa' (foyer) could not type the representative molecule "
            f"(atoms {[int(a) for a in atoms]}): {exc}; try the 'smirnoff' force field instead"
        ) from exc
    labels = [
        None if getattr(atom, "type", None) is None else str(atom.type.name)
        for atom in typed.atoms
    ]
    charges = np.asarray(
        [float(getattr(atom, "charge", 0.0) or 0.0) for atom in typed.atoms],
        dtype=np.float64,
    )
    return ForceFieldResult(
        np.asarray(labels, dtype=object),
        charges,
        _serialize_force_field(force_field),
        "lj/cut/coul/long",
    )


_BOND_ORDER_TO_RDKIT = {1.0: "SINGLE", 2.0: "DOUBLE", 3.0: "TRIPLE"}


def _representative_rdkit(structure, atoms, inference):
    """RDKit molecule of a representative molecule built from the bonds array."""
    from rdkit import Chem

    atoms = [int(a) for a in atoms]
    local = {a: k for k, a in enumerate(atoms)}
    rw_mol = Chem.RWMol()
    for a in atoms:
        rw_mol.AddAtom(Chem.Atom(_element(structure, a)))
    for (i, j), order in zip(inference.bonds, inference.bond_orders):
        i, j = int(i), int(j)
        if i in local and j in local:
            bond_type = getattr(
                Chem.BondType, _BOND_ORDER_TO_RDKIT.get(float(order), "SINGLE")
            )
            rw_mol.AddBond(local[i], local[j], bond_type)
    mol = rw_mol.GetMol()
    Chem.SanitizeMol(mol, catchErrors=True)  # best effort; bonds are user input
    return mol


def _backend_openff_smirnoff(structure, atoms, inference) -> ForceFieldResult:
    """SMIRNOFF (OpenFF, Sage) via the OpenFF toolkit (lazy import; ``[typing]`` extra)."""
    try:
        from openff.toolkit import ForceField, Molecule
    except ImportError as exc:
        raise TypingError(
            "force field 'smirnoff' requires the optional 'openff-toolkit' package; install the "
            "typing extra (`pip install 'aiida-lammps[typing]'`) into the Python environment of "
            "the profile running this calcfunction (the daemon profile for daemon workers)"
        ) from exc
    rdkit_mol = _representative_rdkit(structure, atoms, inference)
    molecule = Molecule.from_rdkit(rdkit_mol, allow_undefined_stereo=True)
    force_field = ForceField("openff-2.1.0.offxml")  # Sage
    openff_topology = molecule.to_topology()

    # per-atom vdW SMIRKS label; atoms covered by no match stay None (untyped)
    label_by_atom: dict[int, str] = {}
    vdw_handler = force_field.get_parameter_handler("vdW")
    for indices, parameter in vdw_handler.find_matches(openff_topology).items():
        for i in indices:
            label_by_atom[int(i)] = parameter.smirks
    labels = [label_by_atom.get(i) for i in range(molecule.n_atoms)]

    system = force_field.create_openmm_system(openff_topology)
    charges = np.zeros(molecule.n_atoms, dtype=np.float64)
    for force in system.getForces():
        if force.__class__.__name__ == "NonbondedForce":
            for i in range(force.getNumParticles()):
                charge, _sigma, _epsilon = force.getParticleParameters(i)
                charges[i] = charge / charge.unit  # elementary charges
    return ForceFieldResult(
        np.asarray(labels, dtype=object),
        charges,
        _serialize_force_field(force_field),
        "lj/cut/coul/long",
    )


def _backend_trappe(structure, atoms, inference) -> ForceFieldResult:
    """TraPPE united-atom typing: label = element + bond count, q = 0 (no extra deps)."""
    atoms = [int(a) for a in atoms]
    member = set(atoms)
    degree = dict.fromkeys(atoms, 0)
    for i, j in inference.bonds:
        i, j = int(i), int(j)
        if i in member and j in member:
            degree[i] += 1
            degree[j] += 1
    labels = [f"{_element(structure, a)}{degree[a]}" for a in atoms]  # e.g. 'C3' = CH3
    charges = np.zeros(len(atoms), dtype=np.float64)  # united-atom TraPPE: q = 0
    lines = [
        "# TraPPE united-atom parameters generated by aiida_lammps.typing",
        "# type label = element + number of bonds (united atom); all charges are 0",
        *[f"# {label}" for label in sorted(set(labels))],
    ]
    return ForceFieldResult(
        np.asarray(labels, dtype=object),
        charges,
        ("\n".join(lines) + "\n").encode(),
        "lj/cut",
    )


register_force_field("opls-aa", _backend_foyer_oplsaa)
register_force_field("smirnoff", _backend_openff_smirnoff)
register_force_field("trappe", _backend_trappe)
