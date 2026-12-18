"""Tests for the bundled ``reactive`` (ReaxFF) system preset (ticket 07).

Seams:

- golden end-to-end through ``prepare_for_submission``: rendered ``input.in``
  bytes with the preset injections (``atom_style charge``, ``pair_style reaxff
  potential_control.dat``, auto ``pair_coeff * * potential.dat <species>``,
  ``fix qeq/reaxff ...``) and the ``potential_control.dat`` file written;
- ``structure.dat`` pollution: q column present, NO Bonds/Angles/... sections
  even when the structure carries a ``bonds`` array (atom_style charge has no
  topology); a structure without a ``bonds`` array is accepted too;
- the validator: reactive + non-ReaxFF potential -> error listing the allowed
  pair styles, MLIP potential rejected by the ``validate`` hook, missing
  ``potential`` (ffield) -> clear error, ``potential_control`` without
  ``potential`` -> clear error from the calculation.

LAMMPS facts baked into the preset (verified against the LAMMPS tree):

- ``pair_style reaxff cfile ...`` -- the first arg is the ReaxFF control file
  (``doc/src/pair_reaxff.rst``; examples/reaxff/RDX/in.RDX uses ``lmp_control``);
- ``pair_coeff * * ffield.reax H C O N`` -- element list in ffield order, matching
  the atom-type numbering (in.RDX);
- the modern fix style is ``qeq/reaxff`` (registered in
  ``src/REAXFF/fix_qeq_reaxff.h``; ``qeq/reax`` is the legacy alias used by
  in.RDX). Its ``params`` arg is *required* (``nfixed = 8`` in
  ``fix_qeq_reaxff.cpp``); the value ``reaxff`` pulls the QEq parameters from
  the pair_style reaxff ffield (doc example: ``fix 1 all qeq/reaxff 1 0.0 10.0
  1.0e-6 reaxff``). The bundled schema (lammps-13Nov2026, fix style family,
  REAXFF package) knows ``qeq/reaxff``.
"""

from __future__ import annotations

import io

from aiida import orm
from aiida.common.exceptions import InputValidationError
from aiida.common.folders import SandboxFolder
from aiida.engine.utils import instantiate_process
from aiida.manage.manager import get_manager
import numpy as np
import pytest

from aiida_lammps.calculations.base import LammpsBaseCalculation
from aiida_lammps.data.potential import LammpsPotentialData
from aiida_lammps.validation.presets import (
    available_presets,
    get_preset,
    validate_preset_inputs,
)
from aiida_lammps.validation.presets._hooks import validate_reactive

# User command list for the reactive golden run (the preset injects the rest).
REACTIVE_COMMANDS = [
    {"command": "units", "args": ["real"]},
    {"command": "boundary", "args": ["p", "p", "p"]},
    {"command": "run", "args": ["0"]},
]

# Golden input.in: the injected atom_style lands in the setup prefix (before the
# auto-inserted read_data); pair_style/pair_coeff/fix render after read_data,
# which is the standard LAMMPS order (read_data must define the box and atom
# types before pair_coeff; cf. examples/reaxff/RDX/in.RDX).
EXPECTED_REACTIVE_INPUT_IN = (
    "units real\n"
    "boundary p p p\n"
    "atom_style charge\n"
    "read_data structure.dat\n"
    "pair_style reaxff potential_control.dat\n"
    "pair_coeff * * potential.dat O H\n"
    "fix qeq all qeq/reaxff 1 0.0 10.0 1e-6 reaxff\n"
    "dump aiida_traj all custom 100 aiida_trajectory.bin id type x y z\n"
    "compute aiida_bonds all property/local batom1 batom2 btype\n"
    "dump aiida_bonds all local 100 aiida_bonds.txt c_aiida_bonds[*]\n"
    "run 0\n"
)

FFIELD_BYTES = b"# test ReaxFF ffield for O H\n1 O\n2 H\n"
CONTROL_BYTES = b"# test ReaxFF control file\nsimulation_name test\n"


@pytest.fixture
def potential_reaxff() -> LammpsPotentialData:
    """A benign ReaxFF ffield node (pair_style reaxff, species in ffield order)."""
    return LammpsPotentialData.from_file(
        io.BytesIO(FFIELD_BYTES),
        pair_style="reaxff",
        species=["O", "H"],
        filename="ffield.reax.test",
    )


@pytest.fixture
def control_file() -> LammpsPotentialData:
    """The ReaxFF control file (potential_control input).

    A ``LammpsPotentialData`` (a ``SinglefileData`` subclass carrying
    ``read_bytes()``, which ``prepare_for_submission`` uses to write
    ``potential_control.dat``).
    """
    return LammpsPotentialData.from_file(
        io.BytesIO(CONTROL_BYTES),
        pair_style="reaxff",
        species=["O", "H"],
        filename="lmp_control",
    )


@pytest.fixture
def potential_lj_oh() -> LammpsPotentialData:
    """A non-ReaxFF potential whose species cover the H2O structure (so the
    species cross-check passes and the preset hook is what rejects it)."""
    return LammpsPotentialData.from_file(
        io.BytesIO(b"# test Lennard-Jones potential for O H\n"),
        pair_style="lj/cut",
        species=["O", "H"],
        filename="lj_oh.txt",
    )


def _h2o(with_bonds: bool) -> orm.StructureData:
    """A small water molecule; atom-type order O then H matches the ffield
    species order, so the auto pair_coeff positional mapping is correct."""
    structure = orm.StructureData(
        cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    )
    structure.append_atom(position=[0.0, 0.0, 0.0], symbols="O")
    structure.append_atom(position=[0.757, 0.586, 0.0], symbols="H")
    structure.append_atom(position=[0.143, 1.517, 0.4], symbols="H")
    if with_bonds:
        structure.set_array("bonds", np.array([[0, 1], [0, 2]]))
    return structure


@pytest.fixture
def structure_h2o() -> orm.StructureData:
    """Water with a bonds array (connectivity is optional and ignored)."""
    return _h2o(with_bonds=True)


@pytest.fixture
def structure_h2o_nobonds() -> orm.StructureData:
    """Water without a bonds array."""
    return _h2o(with_bonds=False)


def _make_process(lammps_code, structure, commands, system=None, **extra):
    runner = get_manager().get_runner()
    inputs = {
        "code": lammps_code,
        "structure": structure,
        "parameters": orm.Dict({"commands": commands}),
        "metadata": {"options": {"resources": {"num_machines": 1}}},
    }
    if system is not None:
        inputs["system"] = orm.Dict(system)
    inputs.update(extra)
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


def _atoms_section(structure_dat: str) -> list[list[str]]:
    """The whitespace-split lines of the Atoms section."""
    lines = structure_dat.splitlines()
    start = lines.index("Atoms") + 1
    atoms = []
    for line in lines[start:]:
        if not line.strip():
            if atoms:
                break
            continue
        atoms.append(line.split())
    return atoms


class _FakePotential:
    def __init__(self, is_mlip=False, pair_style="reaxff", species=None):
        self._is_mlip = is_mlip
        self.pair_style = pair_style
        self.species = species or ["O", "H"]

    @property
    def is_mlip(self):
        return self._is_mlip


# ---------------------------------------------------------------- registry (seam 2)


def test_reactive_preset_registered():
    preset = get_preset("reactive")
    assert preset.atom_style == "charge"
    assert preset.requires_ports == ("potential", "potential_control")
    assert preset.pair_style_allow == ("reaxff",)
    assert preset.pair_style_deny == ()
    assert preset.is_mlip is False
    assert preset.requires_bonds is False
    assert preset.requires_typed is False
    assert preset.allowed_fields == ("preset",)
    # the dotted-path validate hook resolved to the bundled hook module
    assert preset.validate_hook is validate_reactive
    rendered = [inj.render() for inj in preset.command_injections]
    assert rendered == [
        "atom_style charge",
        "pair_style reaxff {control_filename}",
        "pair_coeff * * {potential_filename} {species}",
        "fix qeq all qeq/reaxff 1 0.0 10.0 1e-6 reaxff",
    ]


# ---------------------------------------------------------------- golden (seam 1)


def test_reactive_golden_input_in_and_files(
    aiida_profile, lammps_code, structure_h2o, potential_reaxff, control_file
):
    """reactive + potential (ffield) + potential_control + structure renders the
    golden input.in and writes both potential files."""
    process = _make_process(
        lammps_code,
        structure_h2o,
        REACTIVE_COMMANDS,
        system={"preset": "reactive"},
        potential=potential_reaxff,
        potential_control=control_file,
    )
    folder, calcinfo = _prepare(process)
    assert _read(folder, "input.in") == EXPECTED_REACTIVE_INPUT_IN
    # the injected setup command lands before the auto-inserted read_data
    lines = EXPECTED_REACTIVE_INPUT_IN.splitlines()
    assert lines.index("atom_style charge") < lines.index("read_data structure.dat")
    # both potential files are written with the exact input bytes
    assert _read_bytes(folder, "potential.dat") == FFIELD_BYTES
    assert _read_bytes(folder, "potential_control.dat") == CONTROL_BYTES
    assert "potential_control.dat" in folder.get_content_list()
    assert calcinfo.codes_info[0].cmdline_params == ["-in", "input.in"]


def test_reactive_type_ids_follow_potential_species_order(
    aiida_profile, lammps_code, potential_reaxff, control_file
):
    """Site order differs from the potential's species order: atom-type ids in
    structure.dat still follow the species order (O=1, H=2), so the injected
    'pair_coeff * * potential.dat O H' positional mapping is correct."""
    # H-first water molecule (site order H, H, O) vs ffield species order [O, H]
    structure = orm.StructureData(
        cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    )
    structure.append_atom(position=[0.757, 0.586, 0.0], symbols="H")
    structure.append_atom(position=[0.143, 1.517, 0.4], symbols="H")
    structure.append_atom(position=[0.0, 0.0, 0.0], symbols="O")
    structure.set_array("bonds", np.array([[2, 0], [2, 1]]))
    process = _make_process(
        lammps_code,
        structure,
        REACTIVE_COMMANDS,
        system={"preset": "reactive"},
        potential=potential_reaxff,
        potential_control=control_file,
    )
    folder, _ = _prepare(process)
    structure_dat = _read(folder, "structure.dat")
    atoms = _atoms_section(structure_dat)
    # atom_style charge: id type q x y z -- H sites get type 2, O site type 1
    assert [line[1] for line in atoms] == ["2", "2", "1"]
    masses = {
        line.split()[0]: float(line.split()[1])
        for line in structure_dat.split("\nMasses\n\n")[1].split("\n\n")[0].splitlines()
    }
    assert masses == {"1": 15.9994, "2": 1.00794}  # id 1 = O, id 2 = H
    input_in = _read(folder, "input.in")
    assert "pair_coeff * * potential.dat O H" in input_in.splitlines()


def test_reactive_structure_dat_q_column_no_topology_sections(
    aiida_profile, lammps_code, structure_h2o, potential_reaxff, control_file
):
    """Pollution test: atom_style charge -> q column present, but NO
    Bonds/Angles/Dihedrals/Impropers sections even though the structure carries
    a bonds array (atom_style charge has no topology)."""
    process = _make_process(
        lammps_code,
        structure_h2o,
        REACTIVE_COMMANDS,
        system={"preset": "reactive"},
        potential=potential_reaxff,
        potential_control=control_file,
    )
    folder, _ = _prepare(process)
    structure_dat = _read(folder, "structure.dat")
    assert "3 atoms" in structure_dat
    assert "2 atom types" in structure_dat
    # no topology header counts and no topology sections
    for absent in ("bonds", "bond types", "Bonds", "Angles", "Dihedrals", "Impropers"):
        assert absent not in structure_dat
    # Atoms lines are "id type q x y z" with q = 0.0 (QEq overwrites at runtime)
    atoms = _atoms_section(structure_dat)
    assert len(atoms) == 3
    for fields in atoms:
        assert len(fields) == 6  # id type q x y z (no image flags needed here)
        assert fields[2] == "0.0"
    # atom types follow first appearance: O = 1, H = 2
    assert [f[1] for f in atoms] == ["1", "2", "2"]


def test_reactive_structure_without_bonds_accepted(
    aiida_profile, lammps_code, structure_h2o_nobonds, potential_reaxff, control_file
):
    """Connectivity is optional for the reactive preset: a structure without
    a bonds array passes validation and renders the same golden input.in."""
    process = _make_process(
        lammps_code,
        structure_h2o_nobonds,
        REACTIVE_COMMANDS,
        system={"preset": "reactive"},
        potential=potential_reaxff,
        potential_control=control_file,
    )
    folder, _ = _prepare(process)
    assert _read(folder, "input.in") == EXPECTED_REACTIVE_INPUT_IN
    structure_dat = _read(folder, "structure.dat")
    assert "Bonds" not in structure_dat
    assert len(_atoms_section(structure_dat)) == 3


# ---------------------------------------------------------------- validator (seam 2)


def test_reactive_non_reaxff_potential_rejected_at_instantiation(
    aiida_profile, lammps_code, structure_h2o, potential_lj_oh, control_file
):
    """reactive + a non-ReaxFF potential -> error listing the allowed pair styles."""
    with pytest.raises(ValueError, match="reaxff") as excinfo:
        _make_process(
            lammps_code,
            structure_h2o,
            REACTIVE_COMMANDS,
            system={"preset": "reactive"},
            potential=potential_lj_oh,  # pair_style lj/cut, species O H
            potential_control=control_file,
        )
    message = str(excinfo.value)
    assert "['reaxff']" in message  # allowed pair styles are listed
    assert "lj/cut" in message


def test_reactive_non_reaxff_potential_rejected_at_prepare(
    aiida_profile,
    lammps_code,
    structure_h2o,
    potential_reaxff,
    control_file,
    monkeypatch,
):
    """Never trust validated-once state: if the potential's pair_style is
    (user-writable and therefore) changed after instantiation, the re-run of the
    preset checks in prepare_for_submission rejects it again."""
    process = _make_process(
        lammps_code,
        structure_h2o,
        REACTIVE_COMMANDS,
        system={"preset": "reactive"},
        potential=potential_reaxff,
        potential_control=control_file,
    )
    # simulate a tampered stored attribute: the node now declares lj/cut
    monkeypatch.setattr(
        LammpsPotentialData, "pair_style", property(lambda self: "lj/cut")
    )
    with pytest.raises(InputValidationError, match="reaxff") as excinfo:
        _prepare(process)
    assert "lj/cut" in str(excinfo.value)


def test_reactive_no_potential_input_rejected(
    aiida_profile, lammps_code, structure_h2o
):
    """The preset declares requires_ports ['potential', 'potential_control']; a
    missing 'potential' input is a validation error naming the port, already
    at instantiation (not a LAMMPS runtime failure)."""
    with pytest.raises(ValueError, match="requires the 'potential' input") as excinfo:
        _make_process(
            lammps_code,
            structure_h2o,
            REACTIVE_COMMANDS,
            system={"preset": "reactive"},
        )
    assert "'reactive'" in str(excinfo.value)


def test_potential_control_without_potential_rejected(
    aiida_profile, lammps_code, structure_h2o, control_file
):
    """base.py enforcement (documented in the hook): potential_control given
    without potential -> clear InputValidationError at prepare time."""
    commands = [
        {"command": "units", "args": ["real"]},
        {"command": "pair_style", "args": ["lj/cut", "2.5"]},
        {"command": "pair_coeff", "args": ["*", "*", "0.1", "1.0"]},
        {"command": "run", "args": ["0"]},
    ]
    process = _make_process(
        lammps_code, structure_h2o, commands, potential_control=control_file
    )
    with pytest.raises(InputValidationError, match="potential_control"):
        _prepare(process)


def test_reactive_missing_control_file_rejected_at_instantiation(
    aiida_profile, lammps_code, structure_h2o, potential_reaxff
):
    """potential given but no potential_control: the preset's requires_ports
    makes this a validation error naming the port at process instantiation --
    not a LAMMPS runtime failure ('Cannot open ReaxFF control file')."""
    with pytest.raises(ValueError, match="requires the 'potential_control' input"):
        _make_process(
            lammps_code,
            structure_h2o,
            REACTIVE_COMMANDS,
            system={"preset": "reactive"},
            potential=potential_reaxff,
        )


def test_reactive_missing_control_file_rejected_at_prepare(
    aiida_profile, lammps_code, structure_h2o, potential_reaxff, monkeypatch
):
    """prepare_for_submission re-checks requires_ports against the full
    inputs namespace (never trusts validated-once state): instantiate with a
    registry whose reactive preset has no requires_ports, then restore the
    real registry and prepare -> InputValidationError naming the port."""
    from dataclasses import replace

    from aiida_lammps.validation import presets

    real = presets.load_presets()
    relaxed = {**real, "reactive": replace(real["reactive"], requires_ports=())}
    monkeypatch.setattr(presets, "load_presets", lambda: relaxed)
    process = _make_process(
        lammps_code,
        structure_h2o,
        REACTIVE_COMMANDS,
        system={"preset": "reactive"},
        potential=potential_reaxff,
    )
    monkeypatch.undo()  # restore the real registry: requires_ports is back on
    with pytest.raises(
        InputValidationError, match="requires the 'potential_control' input"
    ):
        _prepare(process)


def test_reactive_golden_run_renders_control_file_reference(
    aiida_profile, lammps_code, structure_h2o, potential_reaxff, control_file
):
    """With both required ports given, validation passes and the injected
    'pair_style reaxff potential_control.dat' reference is rendered."""
    process = _make_process(
        lammps_code,
        structure_h2o,
        REACTIVE_COMMANDS,
        system={"preset": "reactive"},
        potential=potential_reaxff,
        potential_control=control_file,
    )
    folder, _ = _prepare(process)
    input_in = _read(folder, "input.in")
    assert "pair_style reaxff potential_control.dat" in input_in.splitlines()
    assert _read_bytes(folder, "potential_control.dat") == CONTROL_BYTES
    assert _read_bytes(folder, "potential.dat") == FFIELD_BYTES


def test_reactive_user_pair_style_conflict_rejected(
    aiida_profile, lammps_code, structure_h2o, potential_reaxff, control_file
):
    """A user pair_style differing from the injected one is a conflict error."""
    commands = [
        {"command": "units", "args": ["real"]},
        {"command": "pair_style", "args": ["lj/cut", "2.5"]},
        {"command": "run", "args": ["0"]},
    ]
    with pytest.raises(ValueError, match="conflict"):
        _make_process(
            lammps_code,
            structure_h2o,
            commands,
            system={"preset": "reactive"},
            potential=potential_reaxff,
            potential_control=control_file,
        )


# ---------------------------------------------------------------- hook unit tests


def test_reactive_hook_accepts_reaxff_potential():
    preset = get_preset("reactive")
    commands = [
        {"command": "pair_style", "args": ["reaxff", "potential_control.dat"]},
        {"command": "pair_coeff", "args": ["*", "*", "potential.dat", "O", "H"]},
    ]
    result = validate_reactive(
        preset,
        {"preset": "reactive"},
        None,
        _FakePotential(pair_style="reaxff"),
        commands,
    )
    assert result is None
    # through the registry entry point as well
    validate_preset_inputs(
        preset,
        {"preset": "reactive"},
        potential=_FakePotential(pair_style="reaxff"),
        commands=commands,
    )


def test_reactive_hook_rejects_mlip_potential():
    preset = get_preset("reactive")
    # with the injected pair_style present, the declarative allow check passes
    # and the hook's is_mlip check is what fires
    commands = [{"command": "pair_style", "args": ["reaxff", "potential_control.dat"]}]
    with pytest.raises(InputValidationError, match="MLIP"):
        validate_preset_inputs(
            preset,
            {"preset": "reactive"},
            potential=_FakePotential(is_mlip=True, pair_style="mliap unified"),
            commands=commands,
        )
    result = validate_reactive(
        preset,
        None,
        None,
        _FakePotential(is_mlip=True, pair_style="mliap unified"),
        commands,
    )
    assert isinstance(result, str)
    assert "reaxff" in result and "mliap unified" in result


def test_reactive_hook_rejects_non_reaxff_pair_style_listing_allowed():
    preset = get_preset("reactive")
    commands = [{"command": "pair_coeff", "args": ["*", "*", "potential.dat", "Al"]}]
    result = validate_reactive(
        preset, None, None, _FakePotential(pair_style="lj/cut"), commands
    )
    assert isinstance(result, str)
    assert "['reaxff']" in result  # allowed pair styles listed
    assert "lj/cut" in result
    with pytest.raises(InputValidationError, match="reaxff"):
        validate_preset_inputs(
            preset,
            None,
            potential=_FakePotential(pair_style="lj/cut"),
            commands=commands,
        )


def test_reactive_hook_rejects_missing_ffield():
    preset = get_preset("reactive")
    commands = [
        {"command": "pair_coeff", "args": ["*", "*", "potential.dat", "O", "H"]}
    ]
    result = validate_reactive(preset, {"preset": "reactive"}, None, None, commands)
    assert isinstance(result, str)
    assert "no 'potential' input" in result
    assert "potential.dat" in result
    # no pair_coeff reference -> no error even without a potential
    assert validate_reactive(preset, None, None, None, []) is None


def test_all_bundled_presets_load_with_resolvable_hooks():
    for name, preset in available_presets().items():
        if preset.validate_hook is not None:
            assert callable(preset.validate_hook), name
