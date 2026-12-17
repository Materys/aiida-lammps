"""Unit tests for :mod:`aiida_lammps.water` (bundled rigid water models and
water-molecule detection by similarity category)."""

from __future__ import annotations

from aiida import orm
import numpy as np

from aiida_lammps.water import (
    DEFAULT_WATER_MODEL,
    WATER_MODELS,
    find_water_categories,
    is_water_model,
    is_water_molecule,
    relabel_water_kinds,
    water_atom_mask,
    water_molecule_ids,
)

CELL10 = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]


def _water(offset):
    ox, oy, oz = offset
    return [
        ([ox, oy, oz], "O"),
        ([ox + 0.96, oy, oz], "H"),
        ([ox - 0.24, oy + 0.93, oz], "H"),
    ]


def _water_bonds(base):
    return [[base, base + 1], [base, base + 2]]


def _ethanol(offset):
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


def _ethanol_bonds(base):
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


def _structure(atoms, bonds):
    structure = orm.StructureData(cell=CELL10)
    for position, symbol in atoms:
        structure.append_atom(position=position, symbols=symbol)
    structure.set_array("bonds", np.asarray(bonds, dtype=np.int64))
    return structure


def test_water_models_table():
    assert set(WATER_MODELS) == {"tip3p", "opls-tip3p", "spce"}
    assert DEFAULT_WATER_MODEL == "opls-tip3p"
    assert is_water_model("spce") and not is_water_model("tip4p")
    tip3p = WATER_MODELS["tip3p"]
    assert (tip3p.q_oxygen, tip3p.q_hydrogen) == (-0.834, 0.417)
    assert tip3p.sigma_oxygen == 3.1506
    opls = WATER_MODELS["opls-tip3p"]
    assert opls.sigma_oxygen == 3.166  # OPLS-AA oxygen LJ sigma
    assert (opls.q_oxygen, opls.eps_oxygen) == (tip3p.q_oxygen, tip3p.eps_oxygen)
    spce = WATER_MODELS["spce"]
    assert (spce.q_oxygen, spce.q_hydrogen) == (-0.8476, 0.4238)
    assert (spce.bond_r0, spce.angle_theta) == (1.0, 109.47)
    # labels are distinct per model, so water gets its own atom types
    labels = {m.oxygen_label for m in WATER_MODELS.values()}
    assert len(labels) == len(WATER_MODELS)


def test_is_water_molecule(aiida_profile):
    structure = _structure(_water([1.0, 1.0, 1.0]) + _ethanol([5.0, 5.0, 5.0]),
                           _water_bonds(0) + _ethanol_bonds(3))
    assert is_water_molecule(structure, [0, 1, 2])
    assert not is_water_molecule(structure, [3, 4, 5])  # CCO...
    assert not is_water_molecule(structure, [0, 1])  # too few atoms


def test_find_water_categories_and_molecule_ids(aiida_profile):
    atoms = _water([1.0, 1.0, 1.0]) + _ethanol([5.0, 5.0, 5.0]) + _water([1.0, 5.0, 5.0])
    bonds = _water_bonds(0) + _ethanol_bonds(3) + _water_bonds(12)
    structure = _structure(atoms, bonds)
    from aiida_lammps.topology import infer_molecules

    inference = infer_molecules(structure)
    categories = find_water_categories(structure, inference)
    assert len(categories) == 1  # both water molecules share one category
    assert water_molecule_ids(structure, inference) == [1, 3]
    mask = water_atom_mask(structure, inference)
    assert mask.tolist() == [True] * 3 + [False] * 9 + [True] * 3


def test_no_water_returns_empty(aiida_profile):
    structure = _structure(_ethanol([1.0, 1.0, 1.0]), _ethanol_bonds(0))
    from aiida_lammps.topology import infer_molecules

    inference = infer_molecules(structure)
    assert find_water_categories(structure, inference) == []
    assert water_molecule_ids(structure, inference) == []


def test_relabel_water_kinds(aiida_profile):
    atoms = _water([1.0, 1.0, 1.0]) + _ethanol([5.0, 5.0, 5.0])
    bonds = _water_bonds(0) + _ethanol_bonds(3)
    structure = _structure(atoms, bonds)
    from aiida_lammps.topology import infer_molecules

    mask = water_atom_mask(structure, infer_molecules(structure))
    model = WATER_MODELS["tip3p"]
    typed = relabel_water_kinds(structure, model, mask)
    labels = [
        typed.get_kind(typed.sites[i].kind_name).properties.get("lammps_type")
        for i in range(len(typed.sites))
    ]
    assert labels[:3] == ["tip3p_O", "tip3p_H", "tip3p_H"]
    # solute kinds untouched (no lammps_type)
    assert labels[3] is None
    # potential_symbol stays the element (species cross-check)
    props = typed.get_kind(typed.sites[0].kind_name).properties
    assert props["potential_symbol"] == "O"
    # named arrays are copied
    assert typed.get_array("bonds").tolist() == np.asarray(bonds).tolist()
