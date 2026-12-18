"""Consolidated end-to-end smoke tests: one runnable ``instantiate_process`` +
``prepare_for_submission`` per bundled system preset (ticket 10).

Each test asserts that the golden ``input.in`` and ``structure.dat`` exist in
the submission folder and contain the preset's key lines. The builders and
golden constants are reused from the per-preset test modules
(``tests/test_presets.py``, ``tests/test_preset_mlip.py``,
``tests/test_preset_reactive.py``, ``tests/test_preset_forcefield.py``,
``tests/test_preset_rigid.py``) -- nothing is duplicated here.

The last test is the full-topology golden: a typed ethanol molecule with
``bond_types`` set renders a ``structure.dat`` containing the Bonds, Angles,
Dihedrals, Impropers and Atom Type Labels sections.
"""

from __future__ import annotations

import io

from aiida import orm
from aiida.common.folders import SandboxFolder
from aiida.engine.utils import instantiate_process
from aiida.manage.manager import get_manager
import numpy as np

from aiida_lammps import topology
from aiida_lammps.calculations.base import LammpsBaseCalculation
from aiida_lammps.data.potential import LammpsPotentialData
from tests.test_preset_forcefield import (
    EXPECTED_INPUT_IN as FF_INPUT_IN,
)
from tests.test_preset_forcefield import (
    EXPECTED_STRUCTURE_DAT as FF_STRUCTURE_DAT,
)
from tests.test_preset_forcefield import (
    FF_COMMANDS,
    FF_SYSTEM,
    _potential_ff,
)
from tests.test_preset_forcefield import (
    _typed_structure as _typed_ch4,
)
from tests.test_preset_mlip import BENIGN_MLIP, EXPECTED_MLIP_INPUT_IN, MLIP_COMMANDS
from tests.test_preset_reactive import (
    CONTROL_BYTES,
    EXPECTED_REACTIVE_INPUT_IN,
    FFIELD_BYTES,
    REACTIVE_COMMANDS,
    _h2o,
)
from tests.test_preset_rigid import (
    EXPECTED_INPUT_IN as RIGID_INPUT_IN,
)
from tests.test_preset_rigid import (
    EXPECTED_STRUCTURE_DAT as RIGID_STRUCTURE_DAT,
)
from tests.test_preset_rigid import (
    RIGID_COMMANDS,
    RIGID_SYSTEM,
    _potential_h,
    _structure_two_molecules,
)

# golden constants and structure builders reused from the per-preset test files
from tests.test_presets import EXPECTED_GOLDEN_INPUT_IN as ATOMIC_INPUT_IN
from tests.test_typing import ethanol_atoms, ethanol_bonds

# ---------------------------------------------------------------------------
# shared process helpers (same shape as in the per-preset test modules)
# ---------------------------------------------------------------------------


def _make_process(inputs):
    runner = get_manager().get_runner()
    inputs.setdefault("metadata", {"options": {"resources": {"num_machines": 1}}})
    return instantiate_process(runner, LammpsBaseCalculation, **inputs)


def _prepare(process):
    folder = SandboxFolder()
    calcinfo = process.prepare_for_submission(folder)
    return folder, calcinfo


def _read(folder, name):
    with folder.open(name) as handle:
        return handle.read()


def _read_bytes(folder, name):
    with folder.open(name, "rb") as handle:
        return handle.read()


def _assert_files_exist(folder, *names):
    content_list = folder.get_content_list()
    for name in names:
        assert name in content_list, f"{name} missing from {sorted(content_list)}"


# ---------------------------------------------------------------------------
# one end-to-end smoke test per bundled preset
# ---------------------------------------------------------------------------


def test_e2e_atomic_preset(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    """atomic preset: golden input.in/structure.dat byte-identical to the
    no-system run; structure.dat is the plain atomic layout."""
    process = _make_process(
        {
            "code": lammps_code,
            "structure": structure_al,
            "potential": potential_lj,
            "parameters": orm.Dict({"commands": base_commands}),
            "system": orm.Dict({"preset": "atomic"}),
        }
    )
    folder, _ = _prepare(process)
    _assert_files_exist(folder, "input.in", "structure.dat", "potential.dat")
    assert _read(folder, "input.in") == ATOMIC_INPUT_IN
    structure_dat = _read(folder, "structure.dat")
    assert "4 atoms\n" in structure_dat
    assert "Atoms\n" in structure_dat  # legacy atomic layout, no style comment
    assert "Bonds" not in structure_dat  # no topology sections for atom_style atomic


def test_e2e_mlip_preset(aiida_profile, lammps_code, structure_al):
    """mlip preset: MLIP model node + allow_unsafe_potentials -> golden input.in
    with the mliap pair style; bonds are ignored under atom_style atomic."""
    potential = LammpsPotentialData.from_file(BENIGN_MLIP, filename="model.pth")
    structure = structure_al.clone()
    structure.set_array("bonds", np.asarray([[0, 1], [1, 2], [2, 3]], dtype=np.int64))
    process = _make_process(
        {
            "code": lammps_code,
            "structure": structure,
            "potential": potential,
            "parameters": orm.Dict({"commands": MLIP_COMMANDS}),
            "allow_unsafe_potentials": orm.Bool(True),
            "system": orm.Dict({"preset": "mlip"}),
        }
    )
    folder, _ = _prepare(process)
    _assert_files_exist(folder, "input.in", "structure.dat", "potential.dat")
    assert _read(folder, "input.in") == EXPECTED_MLIP_INPUT_IN
    structure_dat = _read(folder, "structure.dat")
    assert "4 atoms\n" in structure_dat
    assert "Bonds" not in structure_dat  # connectivity ignored for atomic style


def test_e2e_reactive_preset(aiida_profile, lammps_code):
    """reactive preset: ReaxFF ffield + control file -> golden input.in with
    pair_style reaxff, auto pair_coeff in ffield order and fix qeq/reaxff;
    structure.dat carries the q column but no topology sections."""
    potential = LammpsPotentialData.from_file(
        io.BytesIO(FFIELD_BYTES),
        pair_style="reaxff",
        species=["O", "H"],
        filename="ffield.reax.test",
    )
    control = LammpsPotentialData.from_file(
        io.BytesIO(CONTROL_BYTES),
        pair_style="reaxff",
        species=["O", "H"],
        filename="lmp_control",
    )
    process = _make_process(
        {
            "code": lammps_code,
            "structure": _h2o(with_bonds=True),
            "potential": potential,
            "potential_control": control,
            "parameters": orm.Dict({"commands": REACTIVE_COMMANDS}),
            "system": orm.Dict({"preset": "reactive"}),
        }
    )
    folder, _ = _prepare(process)
    _assert_files_exist(
        folder, "input.in", "structure.dat", "potential.dat", "potential_control.dat"
    )
    assert _read(folder, "input.in") == EXPECTED_REACTIVE_INPUT_IN
    assert _read_bytes(folder, "potential.dat") == FFIELD_BYTES
    assert _read_bytes(folder, "potential_control.dat") == CONTROL_BYTES
    structure_dat = _read(folder, "structure.dat")
    atoms = structure_dat.split("Atoms\n\n")[1].split("\n\n")[0].splitlines()
    # atom_style charge: id type q x y z (q column present, no molecule column)
    assert all(len(line.split()) == 6 for line in atoms)
    assert "Bonds" not in structure_dat  # no topology sections for charge style


def test_e2e_forcefield_preset(aiida_profile, lammps_code):
    """forcefield preset: typed structure + bonds + FF potential -> golden
    input.in with the injected setup commands and golden structure.dat with
    the Bonds section and Atom Type Labels."""
    process = _make_process(
        {
            "code": lammps_code,
            "structure": _typed_ch4(),
            "potential": _potential_ff(),
            "parameters": orm.Dict({"commands": FF_COMMANDS}),
            "system": orm.Dict(FF_SYSTEM),
        }
    )
    folder, _ = _prepare(process)
    _assert_files_exist(folder, "input.in", "structure.dat", "potential.dat")
    assert _read(folder, "input.in") == FF_INPUT_IN
    assert _read(folder, "structure.dat") == FF_STRUCTURE_DAT


def test_e2e_rigid_cg_preset(aiida_profile, lammps_code):
    """rigid/CG preset: two H2 molecules + LJ potential -> golden input.in
    with 'fix aiida_rigid all rigid molecule' and golden structure.dat with
    inferred molecule IDs and the Bonds section."""
    process = _make_process(
        {
            "code": lammps_code,
            "structure": _structure_two_molecules(),
            "potential": _potential_h(),
            "parameters": orm.Dict({"commands": RIGID_COMMANDS}),
            "system": orm.Dict(RIGID_SYSTEM),
        }
    )
    folder, _ = _prepare(process)
    _assert_files_exist(folder, "input.in", "structure.dat", "potential.dat")
    assert _read(folder, "input.in") == RIGID_INPUT_IN
    assert _read(folder, "structure.dat") == RIGID_STRUCTURE_DAT


# ---------------------------------------------------------------------------
# full-topology golden: ethanol with bond_types set renders all sections
# ---------------------------------------------------------------------------

ETHANOL_COMMANDS = [
    {"command": "units", "args": ["real"]},
    {"command": "boundary", "args": ["p", "p", "p"]},
    {"command": "pair_style", "args": ["lj/charmm/coul/long", "10.0"]},
    {"command": "pair_coeff", "args": ["*", "*", "potential.dat", "C", "O", "H"]},
    {"command": "run", "args": ["100"]},
]

EXPECTED_ETHANOL_INPUT_IN = (
    "units real\n"
    "boundary p p p\n"
    "atom_style full\n"
    "read_data structure.dat\n"
    "group aiida_mol_1 molecule 1\n"
    "labelmap atom 1 CT 2 OH 3 HC\n"
    "special_bonds charmm\n"
    "kspace_style pppm 1.0e-4\n"
    "pair_style lj/charmm/coul/long 10.0\n"
    "pair_modify mix geometric\n"  # LAMMPS requires pair_modify after pair_style
    "pair_coeff * * potential.dat C O H\n"
    "dump aiida_traj all custom 100 aiida_trajectory.bin id type x y z\n"
    "compute aiida_bonds all property/local batom1 batom2 btype\n"
    "dump aiida_bonds all local 100 aiida_bonds.txt c_aiida_bonds[*]\n"
    "run 100\n"
)

# Golden structure.dat for the typed ethanol molecule (atom_style full, 12 A
# box): molecule IDs inferred from the bonds array, q column from charges,
# Bonds/Angles/Dihedrals/Impropers sections from the connectivity arrays
# (angles/dihedrals/impropers derived from the bonds graph, type columns
# defaulting to 1) and the Atom Type Labels section from the kinds'
# 'lammps_type' properties.
EXPECTED_ETHANOL_STRUCTURE_DAT = (
    "# generated by aiida_lammps\n"
    "\n"
    "9 atoms\n"
    "3 atom types\n"
    "8 bonds\n"
    "1 bond types\n"
    "13 angles\n"
    "1 angle types\n"
    "12 dihedrals\n"
    "1 dihedral types\n"
    "8 impropers\n"
    "1 improper types\n"
    "\n"
    "0.0        12.0000000000 xlo xhi\n"
    "0.0        12.0000000000 ylo yhi\n"
    "0.0        12.0000000000 zlo zhi\n"
    "        0.0000000000         0.0000000000         0.0000000000 xy xz yz\n"
    "\n"
    "Atom Type Labels\n"
    "\n"
    "1 CT\n"
    "2 OH\n"
    "3 HC\n"
    "\n"
    "Masses\n"
    "\n"
    "1        12.0107000000 \n"
    "3         1.0079400000 \n"
    "2        15.9994000000 \n"
    "\n"
    "Atoms # full\n"
    "\n"
    "1 1 1 -0.2         2.0000000000         2.0000000000         2.0000000000\n"
    "2 1 1 -0.2         3.5000000000         2.0000000000         2.0000000000\n"
    "3 1 2 -0.6         4.2000000000         3.2000000000         2.0000000000\n"
    "4 1 3 0.4         5.2000000000         3.2000000000         2.0000000000\n"
    "5 1 3 0.15         1.6000000000         2.9000000000         2.0000000000\n"
    "6 1 3 0.15         1.6000000000         1.5000000000         2.8000000000\n"
    "7 1 3 0.15         1.6000000000         1.5000000000         1.2000000000\n"
    "8 1 3 0.15         3.9000000000         2.9000000000         2.8000000000\n"
    "9 1 3 0.15         3.9000000000         1.5000000000         2.0000000000\n"
    "\n"
    "Bonds\n"
    "\n"
    "1 1 1 2\n"
    "2 1 2 3\n"
    "3 1 3 4\n"
    "4 1 1 5\n"
    "5 1 1 6\n"
    "6 1 1 7\n"
    "7 1 2 8\n"
    "8 1 2 9\n"
    "\n"
    "Angles\n"
    "\n"
    "1 1 2 1 5\n"
    "2 1 2 1 6\n"
    "3 1 2 1 7\n"
    "4 1 5 1 6\n"
    "5 1 5 1 7\n"
    "6 1 6 1 7\n"
    "7 1 1 2 3\n"
    "8 1 1 2 8\n"
    "9 1 1 2 9\n"
    "10 1 3 2 8\n"
    "11 1 3 2 9\n"
    "12 1 8 2 9\n"
    "13 1 2 3 4\n"
    "\n"
    "Dihedrals\n"
    "\n"
    "1 1 1 2 3 4\n"
    "2 1 3 2 1 5\n"
    "3 1 3 2 1 6\n"
    "4 1 3 2 1 7\n"
    "5 1 4 3 2 8\n"
    "6 1 4 3 2 9\n"
    "7 1 5 1 2 8\n"
    "8 1 5 1 2 9\n"
    "9 1 6 1 2 8\n"
    "10 1 6 1 2 9\n"
    "11 1 7 1 2 8\n"
    "12 1 7 1 2 9\n"
    "\n"
    "Impropers\n"
    "\n"
    "1 1 1 2 5 6\n"
    "2 1 1 2 5 7\n"
    "3 1 1 2 6 7\n"
    "4 1 1 5 6 7\n"
    "5 1 2 1 3 8\n"
    "6 1 2 1 3 9\n"
    "7 1 2 1 8 9\n"
    "8 1 2 3 8 9\n"
)


def _typed_ethanol() -> orm.StructureData:
    """One typed ethanol molecule (9 atoms) in a 12 A box.

    Kinds carry ``lammps_type`` (FF label, rendered into 'Atom Type Labels') and
    ``potential_symbol`` (element, atom-type numbering), like the output of the
    ``lammps.typing`` calcfunction. The structure carries ``bonds`` with
    ``bond_types`` set plus the derived ``angles``/``dihedrals``/``impropers``
    arrays, ``typing`` and ``charges``.
    """
    structure = orm.StructureData(
        cell=[[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]
    )
    kind_props = {
        "C": {"lammps_type": "CT", "potential_symbol": "C"},
        "O": {"lammps_type": "OH", "potential_symbol": "O"},
        "H": {"lammps_type": "HC", "potential_symbol": "H"},
    }
    for position, symbol in ethanol_atoms([2.0, 2.0, 2.0]):
        structure.append_atom(
            position=list(position),
            symbols=symbol,
            name=f"{symbol}_1",
            properties=dict(kind_props[symbol]),
        )
    bonds = np.asarray(ethanol_bonds(0), dtype=np.int64)
    structure.set_array("bonds", bonds)
    structure.set_array("bond_types", np.ones(len(bonds), dtype=np.int64))
    derived = topology.derive_topology(bonds, len(structure.sites))
    structure.set_array("angles", derived.angles)
    structure.set_array("dihedrals", derived.dihedrals)
    structure.set_array("impropers", derived.impropers)
    structure.set_array("typing", np.array([1, 1, 2, 3, 3, 3, 3, 3, 3], dtype=np.int64))
    structure.set_array(
        "charges",
        np.array(
            [-0.2, -0.2, -0.6, 0.4, 0.15, 0.15, 0.15, 0.15, 0.15], dtype=np.float64
        ),
    )
    return structure


def _potential_ff_coh() -> LammpsPotentialData:
    return LammpsPotentialData.from_file(
        io.BytesIO(b"# test CHARMM-style force field for C O H\n"),
        pair_style="lj/charmm/coul/long",
        species=["C", "O", "H"],
        filename="charmm_ff.txt",
    )


def test_e2e_forcefield_full_topology_golden_ethanol(aiida_profile, lammps_code):
    """forcefield preset on typed ethanol with ``bond_types`` set: the golden
    structure.dat contains the Bonds, Angles, Dihedrals, Impropers and
    Atom Type Labels sections; input.in carries the preset injections."""
    process = _make_process(
        {
            "code": lammps_code,
            "structure": _typed_ethanol(),
            "potential": _potential_ff_coh(),
            "parameters": orm.Dict({"commands": ETHANOL_COMMANDS}),
            "system": orm.Dict(FF_SYSTEM),
        }
    )
    folder, _ = _prepare(process)
    _assert_files_exist(folder, "input.in", "structure.dat", "potential.dat")
    assert _read(folder, "input.in") == EXPECTED_ETHANOL_INPUT_IN
    structure_dat = _read(folder, "structure.dat")
    assert structure_dat == EXPECTED_ETHANOL_STRUCTURE_DAT
    for section in ("Bonds", "Angles", "Dihedrals", "Impropers", "Atom Type Labels"):
        assert f"\n{section}\n" in structure_dat
