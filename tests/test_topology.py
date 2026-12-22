"""Tests for aiida_lammps.topology: molecule inference and similarity grouping.

All tests assert on returned arrays / ids / raised errors only, never on
implementation internals. Bonds are always supplied explicitly as a `bonds`
named array; the module must never infer bonds from coordinates.
"""

from aiida import orm
import numpy as np
import pytest

from aiida_lammps import topology

CELL10 = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]


def make_structure(
    atoms, bonds=None, bond_types=None, cell=CELL10, pbc=(True, True, True)
):
    """Build an unstored StructureData. `atoms` is a list of (position, symbol)."""
    structure = orm.StructureData(cell=cell, pbc=list(pbc))
    for position, symbol in atoms:
        structure.append_atom(position=position, symbols=symbol)
    if bonds is not None:
        structure.set_array("bonds", np.asarray(bonds, dtype=np.int64))
    if bond_types is not None:
        structure.set_array("bond_types", np.asarray(bond_types))
    return structure


def water_atoms(offset):
    """One water molecule: O + 2 H, translated by `offset` (list of 3 floats)."""
    ox, oy, oz = offset
    return [
        ([ox, oy, oz], "O"),
        ([ox + 0.96, oy, oz], "H"),
        ([ox - 0.24, oy + 0.93, oz], "H"),
    ]


def water_bonds(base):
    return [[base, base + 1], [base, base + 2]]


def ethanol_atoms(offset):
    """One ethanol molecule (9 atoms): C-C-O-H plus 5 H."""
    ox, oy, oz = offset
    return [
        ([ox, oy, oz], "C"),
        ([ox + 1.5, oy, oz], "C"),
        ([ox + 2.2, oy + 1.2, oz], "O"),
        ([ox + 3.2, oy + 1.2, oz], "H"),
        ([ox - 0.4, oy + 0.9, oz], "H"),
        ([ox - 0.4, oy - 0.5, oz + 0.8], "H"),
        ([ox - 0.4, oy - 0.5, oz - 0.8], "H"),
        ([ox + 1.9, oy + 0.9, oz + 0.8], "H"),
        ([ox + 1.9, oy - 0.5, oz], "H"),
    ]


def ethanol_bonds(base):
    return [
        [base, base + 1],
        [base + 1, base + 2],
        [base + 2, base + 3],
        [base, base + 4],
        [base, base + 5],
        [base, base + 6],
        [base + 1, base + 7],
        [base + 1, base + 8],
    ]


def chain_atoms(n, offset):
    """A linear chain of n carbon atoms translated by `offset`."""
    ox, oy, oz = offset
    return [([ox + 1.5 * k, oy, oz], "C") for k in range(n)]


def chain_bonds(n, base):
    return [[base + k, base + k + 1] for k in range(n - 1)]


def element(structure, i):
    return structure.get_kind(structure.sites[int(i)].kind_name).symbols[0]


def component_edges(inference, atoms):
    """Edge set of a component as {(local_a, local_b, order)} with local_a < local_b."""
    local = {int(a): k for k, a in enumerate(atoms)}
    edges = set()
    for (i, j), order in zip(inference.bonds, inference.bond_orders):
        i, j = int(i), int(j)
        if i in local and j in local:
            a, b = local[i], local[j]
            edges.add((min(a, b), max(a, b), float(order)))
    return edges


def assert_valid_isomorphism(structure, inference, rep_atoms, member_atoms, mapping):
    """mapping[r] must be the member atom index matched to rep_atoms[r], and the
    induced map must preserve elements and the bonded edge set (with bond orders)."""
    rep_atoms = [int(a) for a in rep_atoms]
    member_atoms = [int(a) for a in member_atoms]
    mapping = [int(m) for m in mapping]
    assert len(mapping) == len(rep_atoms)
    assert sorted(mapping) == sorted(member_atoms)  # bijection onto the member
    for r in range(len(rep_atoms)):
        assert element(structure, rep_atoms[r]) == element(structure, mapping[r])
    member_local = {a: k for k, a in enumerate(member_atoms)}
    mapped_edges = set()
    for a, b, order in component_edges(inference, rep_atoms):
        ma, mb = member_local[mapping[a]], member_local[mapping[b]]
        mapped_edges.add((min(ma, mb), max(ma, mb), order))
    assert mapped_edges == component_edges(inference, member_atoms)


# ---------------------------------------------------------------------------
# molecule inference
# ---------------------------------------------------------------------------


def test_no_bonds_array_all_molecule_ids_zero(aiida_profile):
    structure = make_structure(
        water_atoms([1.0, 1.0, 1.0]) + water_atoms([5.0, 5.0, 5.0])
    )
    inference = topology.infer_molecules(structure)
    assert inference.molecule_ids.tolist() == [0] * 6
    assert inference.molecule_ids.dtype.kind == "i"
    # grouping still works: a single category, identity mapping
    grouping = topology.group_molecules_by_similarity(structure, inference)
    assert grouping.category_ids.tolist() == [0]
    assert grouping.representatives.tolist() == [0]


def test_water_ethanol_box_molecule_ids(aiida_profile):
    atoms = (
        water_atoms([1.0, 1.0, 1.0])
        + water_atoms([5.0, 2.0, 2.0])
        + ethanol_atoms([2.0, 6.0, 3.0])
    )
    bonds = water_bonds(0) + water_bonds(3) + ethanol_bonds(6)
    structure = make_structure(atoms, bonds=bonds)
    inference = topology.infer_molecules(structure)
    assert inference.molecule_ids.tolist() == [1, 1, 1, 2, 2, 2] + [3] * 9
    assert (
        topology.get_molecule_ids(structure).tolist() == inference.molecule_ids.tolist()
    )
    # components are the atom-index lists per molecule id
    assert [c.tolist() for c in inference.components] == [
        [0, 1, 2],
        [3, 4, 5],
        list(range(6, 15)),
    ]


def test_isolated_atoms_get_own_molecule_id(aiida_profile):
    atoms = [*water_atoms([1.0, 1.0, 1.0]), ([8.0, 8.0, 8.0], "Na")]
    structure = make_structure(atoms, bonds=water_bonds(0))
    inference = topology.infer_molecules(structure)
    assert inference.molecule_ids.tolist() == [1, 1, 1, 2]


def test_molecule_crossing_periodic_boundary_is_one_component_and_unwrapped(
    aiida_profile,
):
    # O at x=0.2 bonded to H at x=9.9 across the x boundary (minimum image), plus a normal H
    atoms = [([0.2, 5.0, 5.0], "O"), ([9.9, 5.0, 5.0], "H"), ([0.5, 5.0, 5.0], "H")]
    structure = make_structure(atoms, bonds=[[0, 1], [0, 2]])
    inference = topology.infer_molecules(structure)
    assert inference.molecule_ids.tolist() == [1, 1, 1]
    unwrapped = inference.unwrapped_positions
    # the boundary-crossing H is unwrapped next to the O, not at x=9.9
    np.testing.assert_allclose(unwrapped[1], [-0.1, 5.0, 5.0], atol=1e-12)
    np.testing.assert_allclose(unwrapped[0], [0.2, 5.0, 5.0], atol=1e-12)
    np.testing.assert_allclose(unwrapped[2], [0.5, 5.0, 5.0], atol=1e-12)
    # bonded distances after unwrapping equal the minimum-image distances
    for i, j in inference.bonds:
        d = np.linalg.norm(unwrapped[int(i)] - unwrapped[int(j)])
        assert d <= 5.0 + 1e-12  # half the box length


def test_non_periodic_direction_is_not_wrapped(aiida_profile):
    # z is not periodic: an H at z=9.9 is NOT minimum-image wrapped onto z=0.2
    atoms = [([0.2, 5.0, 0.2], "O"), ([0.2, 5.0, 9.9], "H")]
    structure = make_structure(atoms, bonds=[[0, 1]], pbc=(True, True, False))
    inference = topology.infer_molecules(structure)
    assert inference.molecule_ids.tolist() == [1, 1]
    np.testing.assert_allclose(
        inference.unwrapped_positions[1], [0.2, 5.0, 9.9], atol=1e-12
    )


def test_bonds_one_based_accepted_when_unambiguous(aiida_profile):
    # 3 atoms; indices 1..3 can only be 1-based (0-based max index would be 2)
    atoms = water_atoms([1.0, 1.0, 1.0])
    one_based = make_structure(atoms, bonds=[[1, 2], [1, 3]])
    zero_based = make_structure(atoms, bonds=[[0, 1], [0, 2]])
    assert (
        topology.get_molecule_ids(one_based).tolist()
        == topology.get_molecule_ids(zero_based).tolist()
        == [1, 1, 1]
    )
    # ambiguous input (all indices < n_atoms) is 0-based: atoms 1 and 2 bond, atom 0 isolated
    ambiguous = make_structure(atoms, bonds=[[1, 2]])
    assert topology.get_molecule_ids(ambiguous).tolist() == [1, 2, 2]


def test_invalid_bonds_raise(aiida_profile):
    atoms = water_atoms([1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="out of range"):
        topology.infer_molecules(
            make_structure(atoms, bonds=[[0, 3]])
        )  # 3 atoms, index 3 invalid 0-based
    with pytest.raises(ValueError, match="self"):
        topology.infer_molecules(make_structure(atoms, bonds=[[1, 1], [1, 2]]))
    with pytest.raises(ValueError, match="shape"):
        topology.infer_molecules(make_structure(atoms, bonds=[[0, 1, 2]]))
    with pytest.raises(ValueError, match="integer"):
        structure = orm.StructureData(cell=CELL10)
        for position, symbol in atoms:
            structure.append_atom(position=position, symbols=symbol)
        structure.set_array("bonds", np.array([[0.5, 1.5], [0.0, 2.0]]))
        topology.infer_molecules(structure)
    with pytest.raises(ValueError, match="bond_types"):
        topology.infer_molecules(
            make_structure(atoms, bonds=[[0, 1], [0, 2]], bond_types=[1.0])
        )


# ---------------------------------------------------------------------------
# similarity grouping
# ---------------------------------------------------------------------------


def test_identical_chains_single_category_with_valid_mappings(aiida_profile):
    n_chains, n_carbons = 3, 6
    atoms, bonds = [], []
    for c in range(n_chains):
        atoms += chain_atoms(n_carbons, [1.0 + 0.0, 2.0 + 3.0 * c, 1.0])
        bonds += chain_bonds(n_carbons, c * n_carbons)
    structure = make_structure(atoms, bonds=bonds)
    inference = topology.infer_molecules(structure)
    assert inference.molecule_ids.tolist() == [
        m for m in range(1, n_chains + 1) for _ in range(n_carbons)
    ]
    grouping = topology.group_molecules_by_similarity(structure, inference)
    assert grouping.category_ids.tolist() == [0, 0, 0]
    assert len(set(grouping.signatures)) == 1  # one WL signature for all members
    rep = int(grouping.representatives[0])
    rep_atoms = inference.components[rep]
    for m in range(n_chains):
        mapping = grouping.mappings[m]
        assert_valid_isomorphism(
            structure, inference, rep_atoms, inference.components[m], mapping
        )


def test_different_molecules_get_different_categories(aiida_profile):
    atoms = (
        water_atoms([1.0, 1.0, 1.0])
        + ethanol_atoms([5.0, 5.0, 5.0])
        + chain_atoms(5, [1.0, 8.0, 1.0])
    )
    bonds = water_bonds(0) + ethanol_bonds(3) + chain_bonds(5, 12)
    structure = make_structure(atoms, bonds=bonds)
    inference = topology.infer_molecules(structure)
    grouping = topology.group_molecules_by_similarity(structure, inference)
    assert grouping.category_ids.tolist() == [0, 1, 2]
    assert len(set(grouping.signatures)) == 3
    # a 6-carbon chain differs from a 5-carbon chain
    atoms2 = atoms + chain_atoms(6, [1.0, 8.0, 6.0])
    bonds2 = bonds + chain_bonds(6, 17)
    structure2 = make_structure(atoms2, bonds=bonds2)
    grouping2 = topology.group_molecules_by_similarity(structure2)
    assert grouping2.category_ids.tolist() == [0, 1, 2, 3]


def test_hash_collision_guard_splits_non_isomorphic_molecules(aiida_profile):
    # Force every signature to collide; isomorphism verification must still split
    # non-isomorphic molecules into separate categories.
    atoms = (
        water_atoms([1.0, 1.0, 1.0])
        + ethanol_atoms([5.0, 5.0, 5.0])
        + water_atoms([2.0, 8.0, 8.0])
    )
    bonds = water_bonds(0) + ethanol_bonds(3) + water_bonds(12)
    structure = make_structure(atoms, bonds=bonds)

    def collide(structure, atoms, inference):
        return "COLLISION"

    grouping = topology.group_molecules_by_similarity(structure, signature_fn=collide)
    # two waters share a category, ethanol gets its own despite the colliding signature
    assert grouping.category_ids.tolist() == [0, 1, 0]
    assert len(grouping.representatives) == 2
    # mappings are still valid isomorphisms within each category
    inference = topology.infer_molecules(structure)
    for m in range(3):
        rep = int(grouping.representatives[grouping.category_ids[m]])
        assert_valid_isomorphism(
            structure,
            inference,
            inference.components[rep],
            inference.components[m],
            grouping.mappings[m],
        )


def test_bond_orders_participate_in_signature(aiida_profile):
    # two H2 molecules, same elements, different bond order -> different categories
    atoms = [
        ([1.0, 5.0, 5.0], "H"),
        ([1.7, 5.0, 5.0], "H"),
        ([5.0, 5.0, 5.0], "H"),
        ([6.5, 5.0, 5.0], "H"),
    ]
    structure = make_structure(atoms, bonds=[[0, 1], [2, 3]], bond_types=[1, 2])
    grouping = topology.group_molecules_by_similarity(structure)
    assert grouping.category_ids.tolist() == [0, 1]
    # same bond order on both -> one category
    structure_same = make_structure(atoms, bonds=[[0, 1], [2, 3]], bond_types=[1, 1])
    grouping_same = topology.group_molecules_by_similarity(structure_same)
    assert grouping_same.category_ids.tolist() == [0, 0]
    # no bond_types at all -> default order 1 for every bond
    structure_plain = make_structure(atoms, bonds=[[0, 1], [2, 3]])
    grouping_plain = topology.group_molecules_by_similarity(structure_plain)
    assert grouping_plain.category_ids.tolist() == [0, 0]


def test_isomorphism_mapping_public_function(aiida_profile):
    atoms = water_atoms([1.0, 1.0, 1.0]) + water_atoms([5.0, 5.0, 5.0])
    structure = make_structure(atoms, bonds=water_bonds(0) + water_bonds(3))
    mapping = topology.isomorphism_mapping(structure, [0, 1, 2], [3, 4, 5])
    assert mapping is not None
    assert_valid_isomorphism(
        structure, topology.infer_molecules(structure), [0, 1, 2], [3, 4, 5], mapping
    )
    # water vs ethanol are not isomorphic
    atoms2 = water_atoms([1.0, 1.0, 1.0]) + ethanol_atoms([5.0, 5.0, 5.0])
    structure2 = make_structure(atoms2, bonds=water_bonds(0) + ethanol_bonds(3))
    assert (
        topology.isomorphism_mapping(structure2, [0, 1, 2], list(range(3, 12))) is None
    )


def test_linear_vs_branched_same_formula_different_categories(aiida_profile):
    # n-butane (linear C4) vs isobutane (branched C4): same elements, same number
    # of bonds, different topology -> different WL signatures -> different categories
    linear = [([1.0 + 1.5 * k, 1.0, 1.0], "C") for k in range(4)]
    branched = [
        ([5.0, 5.0, 5.0], "C"),
        ([6.5, 5.0, 5.0], "C"),
        ([5.0, 6.5, 5.0], "C"),
        ([5.0, 5.0, 6.5], "C"),
    ]
    atoms = linear + branched
    bonds = [[k, k + 1] for k in range(3)] + [[4, 5], [4, 6], [4, 7]]
    structure = make_structure(atoms, bonds=bonds)
    grouping = topology.group_molecules_by_similarity(structure)
    assert grouping.category_ids.tolist() == [0, 1]
    assert grouping.signatures[0] != grouping.signatures[1]


def test_many_identical_long_chains_group_fast(aiida_profile):
    n_chains, n_carbons = 20, 30
    atoms, bonds = [], []
    for c in range(n_chains):
        atoms += chain_atoms(n_carbons, [0.0, 3.0 * c, 0.0])
        bonds += chain_bonds(n_carbons, c * n_carbons)
    structure = make_structure(atoms, bonds=bonds)
    grouping = topology.group_molecules_by_similarity(structure)
    assert grouping.category_ids.tolist() == [0] * n_chains
    inference = topology.infer_molecules(structure)
    rep_atoms = inference.components[0]
    for m in range(n_chains):
        assert_valid_isomorphism(
            structure,
            inference,
            rep_atoms,
            inference.components[m],
            grouping.mappings[m],
        )


# ---------------------------------------------------------------------------
# bonded-topology derivation: angles/dihedrals/impropers from the bonds graph
# ---------------------------------------------------------------------------


def test_derive_angles_water():
    structure = make_structure(water_atoms([1.0, 1.0, 1.0]), bonds=water_bonds(0))
    inference = topology.infer_molecules(structure)
    angles = topology.derive_angles(inference.bonds, 3)
    # one angle: H-O-H with the central O (atom 0) in the middle, ends ascending
    assert angles.tolist() == [[1, 0, 2]]


def test_derive_angles_chain_and_branched():
    # linear C4 chain: 3 atoms in the middle -> one angle each
    bonds = np.array(chain_bonds(4, 0))
    angles = topology.derive_angles(bonds, 4)
    assert angles.tolist() == [[0, 1, 2], [1, 2, 3]]
    # central atom of a star (atom 0 bonded to 1,2,3): C(3,2) = 3 angles
    star = np.array([[0, 1], [0, 2], [0, 3]])
    angles = topology.derive_angles(star, 4)
    assert angles.tolist() == [[1, 0, 2], [1, 0, 3], [2, 0, 3]]


def test_derive_dihedrals_linear_chain():
    bonds = np.array(chain_bonds(4, 0))  # 0-1-2-3
    dihedrals = topology.derive_dihedrals(bonds, 4)
    assert dihedrals.tolist() == [[0, 1, 2, 3]]
    # reversing the path gives the same canonical entry
    assert topology.canonical_key("dihedrals", (3, 2, 1, 0)) == (
        topology.canonical_key("dihedrals", (0, 1, 2, 3))
    )


def test_derive_dihedrals_branched_no_duplicates():
    # atom 0 bonded to 1,2,3 and 1-4: dihedrals around central bond 0-1 are
    # (2,0,1,4) and (3,0,1,4), canonically ordered
    bonds = np.array([[0, 1], [0, 2], [0, 3], [1, 4]])
    dihedrals = topology.derive_dihedrals(bonds, 5)
    assert dihedrals.tolist() == [[2, 0, 1, 4], [3, 0, 1, 4]]
    assert len({tuple(d) for d in dihedrals.tolist()}) == len(dihedrals)


def test_derive_impropers_center_first():
    # atom 0 with three neighbors -> one improper (0, 1, 2, 3), center first
    bonds = np.array([[0, 1], [0, 2], [0, 3]])
    impropers = topology.derive_impropers(bonds, 4)
    assert impropers.tolist() == [[0, 1, 2, 3]]
    # atom with only two neighbors -> no improper
    assert topology.derive_impropers(np.array([[0, 1], [0, 2]]), 3).shape == (0, 4)
    # degree-4 atom -> C(4,3) = 4 impropers
    star4 = np.array([[0, 1], [0, 2], [0, 3], [0, 4]])
    impropers = topology.derive_impropers(star4, 5)
    assert impropers.tolist() == [
        [0, 1, 2, 3],
        [0, 1, 2, 4],
        [0, 1, 3, 4],
        [0, 2, 3, 4],
    ]


def test_derive_topology_ethanol_counts_and_canonical_order():
    bonds = np.array(ethanol_bonds(0))
    derived = topology.derive_topology(bonds, 9)
    # ethanol: 13 angles (6+6+1), 12 dihedrals (9+3), 8 impropers (4+4)
    assert derived.angles.shape == (13, 3)
    assert derived.dihedrals.shape == (12, 4)
    assert derived.impropers.shape == (8, 4)
    # canonical ordering invariants
    for a, c, b in derived.angles.tolist():
        neighbors = set(bonds[bonds[:, 0] == c, 1]) | set(bonds[bonds[:, 1] == c, 0])
        assert a < b and {a, b} <= neighbors
    for a, _b, _c, d in derived.dihedrals.tolist():
        assert a < d
    for entry in derived.impropers.tolist():
        assert entry[1:] == sorted(entry[1:])


def test_derive_accepts_one_based_bonds():
    # unambiguous 1-based input (contains n_atoms, no 0) is shifted down
    bonds_1based = np.array([[1, 2], [2, 3], [3, 4]])  # 4 atoms
    angles = topology.derive_angles(bonds_1based, 4)
    assert angles.tolist() == [[0, 1, 2], [1, 2, 3]]


def test_derive_empty_bonds_give_empty_topology():
    derived = topology.derive_topology(np.empty((0, 2), dtype=np.int64), 5)
    assert derived.angles.shape == (0, 3)
    assert derived.dihedrals.shape == (0, 4)
    assert derived.impropers.shape == (0, 4)


def test_canonical_key_kinds():
    assert topology.canonical_key("bonds", (3, 1)) == (1, 3)
    assert topology.canonical_key("angles", (5, 2, 4)) == (4, 2, 5)
    assert topology.canonical_key("dihedrals", (4, 2, 1, 0)) == (0, 1, 2, 4)
    assert topology.canonical_key("impropers", (0, 3, 1, 2)) == (0, 1, 2, 3)
    with pytest.raises(ValueError, match="unknown topology kind"):
        topology.canonical_key("bogus", (0, 1))


def test_bond_orders_array_preferred_over_legacy_bond_types():
    """``bond_orders`` (chemical order, written by typing) wins over the legacy
    ``bond_types`` fallback; with neither, the default order 1 applies."""
    s = make_structure(water_atoms([0, 0, 0]), bonds=water_bonds(0), bond_types=[5, 6])
    assert topology._bond_orders(s, 2).tolist() == [5.0, 6.0]
    s.set_array("bond_orders", np.array([1, 2], dtype=np.float64))
    assert topology._bond_orders(s, 2).tolist() == [1.0, 2.0]
    s2 = make_structure(water_atoms([0, 0, 0]), bonds=water_bonds(0))
    assert topology._bond_orders(s2, 2).tolist() == [1.0, 1.0]
