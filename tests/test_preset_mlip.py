"""Tests for the bundled ``mlip`` system preset (ticket 05).

The ``mlip`` preset formalizes the existing MLIP gate as a registry entry:
``system={'preset': 'mlip'}`` requires a ``potential`` node with ``is_mlip``
true, a passing potcheck scan, and the per-run ``allow_unsafe_potentials``
opt-in -- all validated up front (namespace validator at instantiation and
again in ``prepare_for_submission``). Structure connectivity is irrelevant:
a ``bonds`` array may be present or not, and is never rendered under
``atom_style atomic``.

Seams:

- golden end-to-end through ``prepare_for_submission`` (rendered ``input.in``
  / ``structure.dat`` bytes), byte-identical to today's gated MLIP path
  (same run without the ``system`` input)
- the namespace validator at process instantiation (``ValueError`` wrapping
  the message) and the preset validator unit level (``InputValidationError``)
- the public registry API (``available_presets`` / ``get_preset`` /
  ``validate_preset_inputs``)
"""

from __future__ import annotations

from pathlib import Path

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

# Benign MLIP model fixture (torchscript pickle, scan verdict "allow",
# auto-detected pair_style "mliap unified", model_family "torchscript")
# shared with tests/test_potential_data.py.
FIXTURES = Path(__file__).parent.parent / "tools" / "potcheck" / "tests" / "fixtures"
BENIGN_MLIP = FIXTURES / "benign.pkl"

# A minimal valid v2 command list for an MLIP (mliap unified) run on Al: the
# model file is the written 'potential.dat', pair_coeff takes the element list.
MLIP_COMMANDS = [
    {"command": "units", "args": ["metal"]},
    {"command": "atom_style", "args": ["atomic"]},
    {"command": "boundary", "args": ["p", "p", "p"]},
    {"command": "pair_style", "args": ["mliap", "unified", "potential.dat"]},
    {"command": "pair_coeff", "args": ["*", "*", "Al"]},
    {"command": "run", "args": ["20"]},
]

EXPECTED_MLIP_INPUT_IN = (
    "units metal\n"
    "atom_style atomic\n"
    "boundary p p p\n"
    "read_data structure.dat\n"
    "pair_style mliap unified potential.dat\n"
    "pair_coeff * * Al\n"
    "dump aiida_traj all custom 100 aiida_trajectory.bin id type x y z\n"
    "run 20\n"
)


@pytest.fixture
def potential_mlip() -> LammpsPotentialData:
    """A benign MLIP model node (pair_style 'mliap unified', is_mlip true,
    scan_verdict 'allow')."""
    return LammpsPotentialData.from_file(BENIGN_MLIP, filename="model.pth")


def _make_process(
    lammps_code,
    structure_al,
    potential,
    commands,
    system=None,
    allow_unsafe_potentials=False,
):
    runner = get_manager().get_runner()
    inputs = {
        "code": lammps_code,
        "structure": structure_al,
        "potential": potential,
        "parameters": orm.Dict({"commands": commands}),
        "allow_unsafe_potentials": orm.Bool(allow_unsafe_potentials),
        "metadata": {"options": {"resources": {"num_machines": 1}}},
    }
    if system is not None:
        inputs["system"] = orm.Dict(system)
    return instantiate_process(runner, LammpsBaseCalculation, **inputs)


def _prepare(process):
    folder = SandboxFolder()
    calcinfo = process.prepare_for_submission(folder)
    return folder, calcinfo


def _read(folder, name):
    with folder.open(name) as handle:
        return handle.read()


def _structure_with_bonds(structure_al) -> orm.StructureData:
    """A copy of the Al structure carrying a 'bonds' named array."""
    structure = structure_al.clone()
    structure.set_array("bonds", np.asarray([[0, 1], [1, 2], [2, 3]], dtype=np.int64))
    return structure


# ---------------------------------------------------------------- registry (seam 2)


def test_bundled_mlip_preset_registered():
    preset = available_presets()["mlip"]
    assert preset.name == "mlip"
    assert preset.atom_style == "atomic"
    assert preset.is_mlip is True
    assert preset.pair_style_allow == ("mliap",)
    assert preset.pair_style_deny == ()
    assert preset.requires_bonds is False
    assert preset.requires_typed is False
    assert preset.command_injections == ()
    assert preset.allowed_fields == ("preset",)
    assert get_preset("mlip") == preset


def test_mlip_preset_unknown_system_field_rejected(
    aiida_profile, lammps_code, structure_al, potential_mlip
):
    with pytest.raises((ValueError, InputValidationError), match="allowed fields"):
        _make_process(
            lammps_code,
            structure_al,
            potential_mlip,
            MLIP_COMMANDS,
            system={"preset": "mlip", "bogus": 1},
            allow_unsafe_potentials=True,
        )


# ------------------------------------------------- golden end-to-end (seam 1)


def test_mlip_preset_golden_input_in_identical_to_gated_mlip_path(
    aiida_profile, lammps_code, structure_al, potential_mlip
):
    """mlip preset + MLIP potential + allow_unsafe_potentials=True renders the
    golden input.in, byte-identical to today's gated MLIP path (the same run
    without the 'system' input)."""
    with_system = _make_process(
        lammps_code,
        structure_al,
        potential_mlip,
        MLIP_COMMANDS,
        system={"preset": "mlip"},
        allow_unsafe_potentials=True,
    )
    plain = _make_process(
        lammps_code,
        structure_al,
        potential_mlip,
        MLIP_COMMANDS,
        allow_unsafe_potentials=True,
    )
    folder_sys, _ = _prepare(with_system)
    folder_plain, _ = _prepare(plain)

    input_in = _read(folder_sys, "input.in")
    assert input_in == EXPECTED_MLIP_INPUT_IN
    # byte-identical to the no-system gated MLIP run
    assert input_in == _read(folder_plain, "input.in")
    assert _read(folder_sys, "structure.dat") == _read(folder_plain, "structure.dat")
    with folder_sys.open("potential.dat", "rb") as handle:
        pot_sys = handle.read()
    with folder_plain.open("potential.dat", "rb") as handle:
        pot_plain = handle.read()
    assert pot_sys == pot_plain
    # the MLIP model file itself landed in the sandbox
    assert pot_sys == potential_mlip.read_bytes()


def test_mlip_preset_structure_with_and_without_bonds_both_accepted(
    aiida_profile, lammps_code, structure_al, potential_mlip
):
    """Connectivity is optional and ignored: a structure carrying a 'bonds'
    array is accepted, and the rendered structure.dat is byte-identical to
    the no-bonds run (no topology sections under atom_style atomic)."""
    structure_bonds = _structure_with_bonds(structure_al)
    assert "bonds" in structure_bonds.get_arraynames()

    proc_plain = _make_process(
        lammps_code,
        structure_al,
        potential_mlip,
        MLIP_COMMANDS,
        system={"preset": "mlip"},
        allow_unsafe_potentials=True,
    )
    proc_bonds = _make_process(
        lammps_code,
        structure_bonds,
        potential_mlip,
        MLIP_COMMANDS,
        system={"preset": "mlip"},
        allow_unsafe_potentials=True,
    )
    folder_plain, _ = _prepare(proc_plain)
    folder_bonds, _ = _prepare(proc_bonds)

    assert _read(folder_bonds, "input.in") == EXPECTED_MLIP_INPUT_IN
    structure_dat_bonds = _read(folder_bonds, "structure.dat")
    assert structure_dat_bonds == _read(folder_plain, "structure.dat")
    assert "Bonds" not in structure_dat_bonds  # bonds never rendered
    assert "bonds" not in structure_dat_bonds.lower()


# ------------------------------------------------- rejection paths (seam 2)


def test_mlip_preset_non_mlip_potential_rejected_at_instantiation(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    """mlip preset + non-MLIP (lj/cut) potential -> InputValidationError at
    instantiation (surfaced as ValueError by the namespace validator)."""
    with pytest.raises((ValueError, InputValidationError), match="MLIP") as excinfo:
        _make_process(
            lammps_code,
            structure_al,
            potential_lj,
            base_commands,
            system={"preset": "mlip"},
            allow_unsafe_potentials=True,
        )
    assert "is_mlip" in str(excinfo.value)


def test_mlip_preset_mlip_potential_without_opt_in_rejected(
    aiida_profile, lammps_code, structure_al, potential_mlip
):
    """mlip preset + MLIP potential but no allow_unsafe_potentials -> the mliap
    gate in validate_command_list fires (requires the potentials opt-in)."""
    with pytest.raises(
        (ValueError, InputValidationError), match="allow_unsafe_potentials"
    ):
        _make_process(
            lammps_code,
            structure_al,
            potential_mlip,
            MLIP_COMMANDS,
            system={"preset": "mlip"},
            allow_unsafe_potentials=False,
        )


def test_mlip_preset_rejects_wrong_pair_style_at_instantiation(
    aiida_profile, lammps_code, structure_al, potential_mlip, base_commands
):
    """mlip preset + MLIP potential but a lj/cut pair_style command -> the
    preset's pair_style_allow=["mliap"] check fires."""
    with pytest.raises((ValueError, InputValidationError), match="mliap"):
        _make_process(
            lammps_code,
            structure_al,
            potential_mlip,
            base_commands,  # pair_style lj/cut 2.5
            system={"preset": "mlip"},
            allow_unsafe_potentials=True,
        )


# ------------------------------------------------- validator unit tests (seam 2)


def test_validate_preset_inputs_mlip_requires_potential():
    preset = get_preset("mlip")
    with pytest.raises(InputValidationError, match="potential"):
        validate_preset_inputs(preset, {"preset": "mlip"})


def test_validate_preset_inputs_mlip_requires_mlip_potential(potential_lj):
    preset = get_preset("mlip")
    assert not potential_lj.is_mlip
    with pytest.raises(InputValidationError, match="MLIP") as excinfo:
        validate_preset_inputs(preset, {"preset": "mlip"}, potential=potential_lj)
    assert "mliap" in str(excinfo.value) or "is_mlip" in str(excinfo.value)


def test_validate_preset_inputs_mlip_pair_style_allow(potential_mlip):
    preset = get_preset("mlip")
    assert potential_mlip.is_mlip
    # lj/cut command with an MLIP potential -> allow list mismatch
    with pytest.raises(InputValidationError, match="mliap"):
        validate_preset_inputs(
            preset,
            {"preset": "mlip"},
            potential=potential_mlip,
            commands=[{"command": "pair_style", "args": ["lj/cut", "2.5"]}],
        )
    # mliap command -> ok; also when only the potential carries the style
    validate_preset_inputs(
        preset,
        {"preset": "mlip"},
        potential=potential_mlip,
        commands=[
            {"command": "pair_style", "args": ["mliap", "unified", "potential.dat"]}
        ],
    )
    validate_preset_inputs(preset, {"preset": "mlip"}, potential=potential_mlip)


def test_validate_preset_inputs_mlip_does_not_require_bonds(
    aiida_profile, structure_al, potential_mlip
):
    """requires_bonds is false: a structure without a 'bonds' array (and
    one with it) both pass the mlip preset checks."""
    preset = get_preset("mlip")
    assert "bonds" not in structure_al.get_arraynames()
    validate_preset_inputs(
        preset,
        {"preset": "mlip"},
        structure=structure_al,
        potential=potential_mlip,
        commands=MLIP_COMMANDS,
    )
    validate_preset_inputs(
        preset,
        {"preset": "mlip"},
        structure=_structure_with_bonds(structure_al),
        potential=potential_mlip,
        commands=MLIP_COMMANDS,
    )
