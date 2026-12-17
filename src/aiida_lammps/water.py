"""Rigid 3-point water models for LAMMPS-native system presets (e.g. ``rigid/water``).

In LAMMPS there is no force-field file like GROMACS' ``ffnonbonded.itp``: water
parameters are set directly in the input script (``pair_coeff`` / ``bond_coeff`` /
``angle_coeff``) and in the data file (``Atoms # full`` with charges, ``Bonds``,
``Angles``), following the official LAMMPS TIP3P how-to
(https://docs.lammps.org/Howto_tip3p.html). This module carries the parameter
tables as data and detects water molecules by *molecule similarity category*
(a 3-atom molecule with elements {O, H, H}), never by element alone -- the solute
may contain oxygen too.

All parameters are in LAMMPS ``units real`` (kcal/mol, Angstrom, degrees, e);
bond/angle force constants are placeholders under ``fix rigid`` (LAMMPS still
requires a coeff entry per type present in the data file), but real harmonic
values so a ``fix shake`` solver remains possible.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from aiida_lammps import topology
from aiida_lammps.data.potential import (
    KIND_LAMMPS_TYPE_KEY,
    KIND_POTENTIAL_SYMBOL_KEY,
)


class WaterModel(NamedTuple):
    """LAMMPS-native parameters of a rigid 3-point water model (``units real``).

    ``oxygen_label``/``hydrogen_label`` are the force-field type labels assigned to
    the water kinds (``lammps_type`` kind property); they must differ from any
    solute label so water gets its own atom types in ``structure.dat``.
    """

    name: str
    oxygen_label: str
    hydrogen_label: str
    q_oxygen: float
    q_hydrogen: float
    eps_oxygen: float  # kcal/mol
    sigma_oxygen: float  # Angstrom
    bond_k: float  # kcal/mol/A^2 (harmonic placeholder under fix rigid)
    bond_r0: float  # Angstrom
    angle_k: float  # kcal/mol/rad^2 (harmonic placeholder under fix rigid)
    angle_theta: float  # degrees
    bond_label: str
    angle_label: str


#: Bundled rigid water models. TIP3P = Jorgensen; OPLS-AA uses TIP3P charges and
#: geometry with the OPLS oxygen LJ sigma; SPC/E has its own charges/geometry.
#: Hydrogen always carries eps = sigma = 0 (``pair_coeff H H 0.0 0.0``).
WATER_MODELS: dict[str, WaterModel] = {
    m.name: m
    for m in (
        WaterModel(
            name="tip3p",
            oxygen_label="tip3p_O",
            hydrogen_label="tip3p_H",
            q_oxygen=-0.834,
            q_hydrogen=0.417,
            eps_oxygen=0.1521,
            sigma_oxygen=3.1506,
            bond_k=450.0,
            bond_r0=0.9572,
            angle_k=55.0,
            angle_theta=104.52,
            bond_label="tip3p_OH",
            angle_label="tip3p_HOH",
        ),
        WaterModel(
            name="opls-tip3p",
            oxygen_label="opls-tip3p_O",
            hydrogen_label="opls-tip3p_H",
            q_oxygen=-0.834,
            q_hydrogen=0.417,
            eps_oxygen=0.1521,
            sigma_oxygen=3.166,
            bond_k=450.0,
            bond_r0=0.9572,
            angle_k=55.0,
            angle_theta=104.52,
            bond_label="opls-tip3p_OH",
            angle_label="opls-tip3p_HOH",
        ),
        WaterModel(
            name="spce",
            oxygen_label="spce_O",
            hydrogen_label="spce_H",
            q_oxygen=-0.8476,
            q_hydrogen=0.4238,
            eps_oxygen=0.1552,
            sigma_oxygen=3.166,
            bond_k=450.0,
            bond_r0=1.0,
            angle_k=55.0,
            angle_theta=109.47,
            bond_label="spce_OH",
            angle_label="spce_HOH",
        ),
    )
}

#: Default water model of the ``rigid/water`` preset (OPLS-AA water = TIP3P
#: charges/geometry with the OPLS oxygen LJ sigma).
DEFAULT_WATER_MODEL = "opls-tip3p"


def is_water_model(name: str) -> bool:
    return name in WATER_MODELS


def _elements(structure, atoms) -> list[str]:
    kind_by_name = {kind.name: kind for kind in structure.kinds}
    sites = structure.sites  # one access: the property rebuilds the list per call
    return [str(kind_by_name[sites[int(a)].kind_name].symbols[0]) for a in atoms]


def is_water_molecule(structure, atoms) -> bool:
    """Whether the atom set is one H2O molecule (3 atoms: one O, two H)."""
    elements = sorted(_elements(structure, atoms))
    return elements == ["H", "H", "O"]


def find_water_categories(
    structure, inference: topology.MoleculeInference | None = None, grouping=None
) -> list[int]:
    """Similarity-category ids whose representative molecule is H2O."""
    inference = inference or topology.infer_molecules(structure)
    grouping = grouping or topology.group_molecules_by_similarity(structure, inference)
    return [
        category
        for category, rep in enumerate(grouping.representatives)
        if is_water_molecule(structure, inference.components[int(rep)])
    ]


def water_molecule_ids(
    structure, inference: topology.MoleculeInference | None = None, grouping=None
) -> list[int]:
    """1-based molecule ids of all water molecules (empty when there are none)."""
    inference = inference or topology.infer_molecules(structure)
    grouping = grouping or topology.group_molecules_by_similarity(structure, inference)
    water_categories = set(find_water_categories(structure, inference, grouping))
    return [
        molecule + 1
        for molecule in range(len(inference.components))
        if int(grouping.category_ids[molecule]) in water_categories
    ]


def water_atom_mask(
    structure, inference: topology.MoleculeInference | None = None, grouping=None
) -> np.ndarray:
    """Boolean (N,) mask of atoms belonging to water molecules."""
    inference = inference or topology.infer_molecules(structure)
    grouping = grouping or topology.group_molecules_by_similarity(structure, inference)
    water_categories = set(find_water_categories(structure, inference, grouping))
    mask = np.zeros(len(structure.sites), dtype=bool)
    for molecule in range(len(inference.components)):
        if int(grouping.category_ids[molecule]) in water_categories:
            mask[np.asarray(inference.components[molecule], dtype=int)] = True
    return mask


def water_atom_labels(model: WaterModel, structure, atoms) -> list[str]:
    """The model's O/H force-field label per atom of a water molecule."""
    return [
        model.oxygen_label if el == "O" else model.hydrogen_label
        for el in _elements(structure, atoms)
    ]


def water_atom_charges(model: WaterModel, structure, atoms) -> list[float]:
    """The model's partial charges per atom of a water molecule."""
    return [
        model.q_oxygen if el == "O" else model.q_hydrogen
        for el in _elements(structure, atoms)
    ]


def relabel_water_kinds(structure, model: WaterModel, mask: np.ndarray):
    """Return a copy of ``structure`` whose water atoms sit in kinds carrying the
    model's ``lammps_type`` labels (and the element as ``potential_symbol``, so the
    species cross-check still passes). Non-water kinds are copied unchanged.

    The returned structure is unstored; named arrays are copied by reference to
    fresh numpy arrays.
    """
    from aiida import orm

    typed = orm.StructureData(cell=structure.cell, pbc=structure.pbc)
    for name in structure.get_arraynames():
        typed.set_array(name, np.array(structure.get_array(name), copy=True))
    used_names: set[str] = set()
    name_by_key: dict[tuple[str, str], str] = {}
    kind_by_name = {kind.name: kind for kind in structure.kinds}
    for i, site in enumerate(structure.sites):
        kind = kind_by_name[site.kind_name]
        properties = dict(getattr(kind, "properties", {}) or {})
        if mask[i]:
            element = str(kind.symbols[0])
            label = model.oxygen_label if element == "O" else model.hydrogen_label
            key = (kind.name, label)
            name = name_by_key.get(key)
            if name is None:
                name = f"{kind.name}_{label}"
                suffix = 1
                while name in used_names:  # paranoia: keep kind names unique
                    name = f"{kind.name}_{label}_{suffix}"
                    suffix += 1
                used_names.add(name)
                name_by_key[key] = name
            properties[KIND_LAMMPS_TYPE_KEY] = label
            properties.setdefault(KIND_POTENTIAL_SYMBOL_KEY, element)
        else:
            name = kind.name
            used_names.add(name)
        typed.append_atom(
            position=list(site.position),
            symbols=list(kind.symbols),
            weights=list(kind.weights),
            mass=kind.mass,
            name=name,
            properties=properties,
        )
    return typed
