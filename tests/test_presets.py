"""Tests for the system-preset registry and the optional ``system`` input of
``lammps.base`` (ticket 01: preset registry core + ``atomic`` tracer bullet).

Seams:

- golden end-to-end through ``prepare_for_submission`` (rendered ``input.in`` /
  ``structure.dat`` bytes)
- the namespace validator at process instantiation (``ValueError`` wrapping the
  message) and ``prepare_for_submission`` (``InputValidationError``)
- the public registry API (``available_presets`` / ``get_preset`` /
  ``resolve_system`` / ``augment_commands``)
"""

from __future__ import annotations

from dataclasses import replace
import importlib.metadata
from pathlib import Path

from aiida import orm
from aiida.common.exceptions import InputValidationError
from aiida.common.folders import SandboxFolder
from aiida.engine.utils import instantiate_process
from aiida.manage.manager import get_manager
import pytest

from aiida_lammps.calculations.base import LammpsBaseCalculation
from aiida_lammps.validation import presets
from aiida_lammps.validation.presets import (
    ENTRY_POINT_GROUP,
    CommandInjection,
    SystemPreset,
    augment_commands,
    available_presets,
    get_preset,
    resolve_system,
    validate_preset_inputs,
)
from aiida_lammps.validation.validator import (
    default_schema_version,
    load_schema,
    validate_command_list,
)

SCHEMA = load_schema(default_schema_version())

# A fake third-party preset served through a real ``importlib.metadata.EntryPoint``
# in the ``aiida_lammps.system_presets`` group.
THIRD_PARTY_PRESET = {
    "name": "tp_charge",
    "description": "Third-party test preset: atom_style charge + dielectric injection.",
    "required_fields": ["note"],
    "optional_fields": ["factor"],
    "atom_style": "charge",
    "command_injections": [
        {"command": "atom_style", "args": ["charge"]},
        {"command": "dielectric", "args": ["1.0"]},
    ],
}

# A preset whose injected command is denylisted: injection must never bypass validation.
DENY_INJECTION_PRESET = {
    "name": "tp_deny",
    "command_injections": [{"command": "shell", "args": ["echo", "hi"]}],
}

# User command list WITHOUT atom_style (the tp_charge preset injects it).
TP_COMMANDS = [
    {"command": "units", "args": ["metal"]},
    {"command": "boundary", "args": ["p", "p", "p"]},
    {"command": "pair_style", "args": ["lj/cut", "2.5"]},
    {"command": "pair_coeff", "args": ["*", "*", "0.1", "1.0"]},
    {"command": "run", "args": ["20"]},
]

EXPECTED_TP_INPUT_IN = (
    "units metal\n"
    "boundary p p p\n"
    "atom_style charge\n"
    "dielectric 1.0\n"
    "read_data structure.dat\n"
    "pair_style lj/cut 2.5\n"
    "pair_coeff * * 0.1 1.0\n"
    "dump aiida_traj all custom 100 aiida_trajectory.bin id type x y z\n"
    "run 20\n"
)

EXPECTED_GOLDEN_INPUT_IN = (
    "units metal\n"
    "atom_style atomic\n"
    "boundary p p p\n"
    "read_data structure.dat\n"
    "pair_style lj/cut 2.5\n"
    "pair_coeff * * 0.1 1.0\n"
    "dump aiida_traj all custom 100 aiida_trajectory.bin id type x y z\n"
    "run 20\n"
)


def _cmd(command, *args):
    return {"command": command, "args": [str(a) for a in args]}


def _make_process(
    lammps_code, structure_al, potential_lj, base_commands, system=None, **extra
):
    runner = get_manager().get_runner()
    inputs = {
        "code": lammps_code,
        "structure": structure_al,
        "potential": potential_lj,
        "parameters": orm.Dict({"commands": base_commands}),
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


def _register_entry_point(monkeypatch, name, attr):
    """Register a fake third-party preset in the entry-point group, loaded through
    a real ``importlib.metadata.EntryPoint`` pointing at this test module."""
    ep = importlib.metadata.EntryPoint(
        name, f"tests.test_presets:{attr}", ENTRY_POINT_GROUP
    )
    real_entry_points = importlib.metadata.entry_points

    def fake_entry_points(**kwargs):
        if kwargs.get("group") == ENTRY_POINT_GROUP:
            return [ep]
        return real_entry_points(**kwargs)

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)


# ---------------------------------------------------------------- registry API (seam 2)


def test_bundled_atomic_preset_registered():
    all_presets = available_presets()
    assert "atomic" in all_presets
    preset = all_presets["atomic"]
    # atom_style is null: the atomic preset never constrains a user atom_style
    # command, so it is byte-identical to a no-system run in ALL cases
    assert preset.atom_style is None
    assert preset.command_injections == ()
    assert preset.allowed_fields == ("preset",)


def test_entry_point_group_declared_in_pyproject():
    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    text = pyproject.read_text(encoding="utf8")
    assert '[project.entry-points."aiida_lammps.system_presets"]' in text


def test_typing_optional_extra_declared_in_pyproject():
    """The docs tell users to ``pip install 'aiida-lammps[typing]'`` -- the extra
    must exist (imports stay lazy in aiida_lammps.typing)."""
    import tomllib

    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    extras = tomllib.loads(pyproject.read_text(encoding="utf8"))["project"][
        "optional-dependencies"
    ]
    assert set(extras["typing"]) == {
        "foyer",
        "openmm",
        "openmmforcefields",
        "openff-toolkit",
        "openff-interchange",
        "openff-forcefields",
        "rdkit",
        "parmed",
    }


def test_get_preset_unknown_lists_available():
    with pytest.raises(InputValidationError, match="Unknown system preset 'nope'"):
        get_preset("nope")
    try:
        get_preset("nope")
    except InputValidationError as exc:
        assert "atomic" in str(exc)  # available presets are listed


def test_resolve_system_validates_fields():
    preset = resolve_system({"preset": "atomic"})
    assert preset.name == "atomic"
    with pytest.raises(InputValidationError, match="'preset'"):
        resolve_system({"bogus": 1})
    with pytest.raises(InputValidationError, match="allowed fields"):
        resolve_system({"preset": "atomic", "bogus": 1})
    try:
        resolve_system({"preset": "atomic", "bogus": 1})
    except InputValidationError as exc:
        message = str(exc)
        assert "bogus" in message
        assert "'preset'" in message  # the allowed fields are listed


def test_augment_commands_injects_into_setup_prefix():
    preset = SystemPreset(
        name="t",
        command_injections=(CommandInjection("atom_style", ("charge",)),),
    )
    commands = [
        _cmd("units", "metal"),
        _cmd("pair_style", "lj/cut", "2.5"),
        _cmd("run", "10"),
    ]
    augmented = augment_commands(commands, preset)
    assert [e["command"] for e in augmented] == [
        "units",
        "atom_style",
        "pair_style",
        "run",
    ]
    assert augmented[1] == {"command": "atom_style", "args": ["charge"]}


def test_augment_commands_same_value_skipped_conflict_rejected():
    preset = SystemPreset(
        name="t",
        command_injections=(CommandInjection("dielectric", ("1.0",)),),
    )
    # same value -> injection skipped (no duplicate)
    commands = [_cmd("units", "metal"), _cmd("dielectric", "1.0"), _cmd("run", "10")]
    augmented = augment_commands(commands, preset)
    assert [e["command"] for e in augmented].count("dielectric") == 1
    # different value -> conflict
    commands_conflict = [_cmd("units", "metal"), _cmd("dielectric", "5.0")]
    with pytest.raises(InputValidationError, match="conflict"):
        augment_commands(commands_conflict, preset)
    with pytest.raises(InputValidationError, match="dielectric"):
        augment_commands(commands_conflict, preset)


def test_augment_commands_atom_style_conflict():
    preset = SystemPreset(name="atomic", atom_style="atomic")
    with pytest.raises(InputValidationError, match="atom_style"):
        augment_commands([_cmd("atom_style", "full")], preset)
    with pytest.raises(InputValidationError, match="conflict"):
        augment_commands([_cmd("atom_style", "full")], preset)
    # same value is fine
    assert augment_commands([_cmd("atom_style", "atomic")], preset) == [
        _cmd("atom_style", "atomic")
    ]


def test_augmented_commands_still_schema_and_denylist_validated():
    """Injection happens BEFORE validation: a denylisted injected command is rejected."""
    preset = SystemPreset(
        name="t",
        command_injections=(CommandInjection("shell", ("echo", "hi")),),
    )
    augmented = augment_commands([_cmd("units", "metal")], preset)
    assert augmented[1]["command"] == "shell"
    with pytest.raises(InputValidationError, match="denylisted"):
        validate_command_list(augmented, SCHEMA)


def test_entry_point_preset_registers_and_validates(monkeypatch):
    _register_entry_point(monkeypatch, "tp_charge", "THIRD_PARTY_PRESET")
    assert "tp_charge" in available_presets()
    preset = resolve_system({"preset": "tp_charge", "note": "hello"})
    assert preset.name == "tp_charge"
    assert preset.atom_style == "charge"
    # required field missing
    with pytest.raises(InputValidationError, match="note"):
        resolve_system({"preset": "tp_charge"})
    # unknown field
    with pytest.raises(InputValidationError, match="allowed fields"):
        resolve_system({"preset": "tp_charge", "note": "x", "nope": 1})


# ---------------------------------------------------------------- process-level (seams 1 + 2)


def test_system_input_is_optional_port():
    spec = LammpsBaseCalculation.spec()
    assert "system" in spec.inputs
    assert not spec.inputs["system"].required


def test_atomic_preset_golden_byte_identical(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    """system={'preset': 'atomic'} renders byte-identical files to a no-system run."""
    plain = _make_process(lammps_code, structure_al, potential_lj, base_commands)
    with_system = _make_process(
        lammps_code,
        structure_al,
        potential_lj,
        base_commands,
        system={"preset": "atomic"},
    )
    folder_plain, _ = _prepare(plain)
    folder_system, _ = _prepare(with_system)
    # both match the known golden input.in
    assert _read(folder_plain, "input.in") == EXPECTED_GOLDEN_INPUT_IN
    assert _read(folder_system, "input.in") == EXPECTED_GOLDEN_INPUT_IN
    # byte-identical to the no-system run
    assert _read(folder_system, "input.in") == _read(folder_plain, "input.in")
    assert _read(folder_system, "structure.dat") == _read(folder_plain, "structure.dat")
    with folder_plain.open("potential.dat", "rb") as handle:
        pot_plain = handle.read()
    with folder_system.open("potential.dat", "rb") as handle:
        pot_system = handle.read()
    assert pot_system == pot_plain


def test_unknown_preset_rejected_at_instantiation(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    with pytest.raises(ValueError, match="Unknown system preset") as excinfo:
        _make_process(
            lammps_code,
            structure_al,
            potential_lj,
            base_commands,
            system={"preset": "does_not_exist"},
        )
    assert "atomic" in str(excinfo.value)  # available presets listed


def test_unknown_system_field_rejected_at_instantiation(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    with pytest.raises(ValueError, match="allowed fields") as excinfo:
        _make_process(
            lammps_code,
            structure_al,
            potential_lj,
            base_commands,
            system={"preset": "atomic", "bogus_field": 1},
        )
    message = str(excinfo.value)
    assert "bogus_field" in message
    assert "'preset'" in message


def test_system_without_preset_key_rejected(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    with pytest.raises(ValueError, match="preset"):
        _make_process(
            lammps_code,
            structure_al,
            potential_lj,
            base_commands,
            system={"note": "no preset here"},
        )


def test_atomic_preset_user_atom_style_allowed_byte_identical(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    """The atomic preset declares no atom_style (null), so a user atom_style
    command never conflicts: the run is byte-identical to the no-system run
    with the same commands (in ALL cases)."""
    commands = [
        _cmd("atom_style", "charge") if c["command"] == "atom_style" else c
        for c in base_commands
    ]
    plain = _make_process(lammps_code, structure_al, potential_lj, commands)
    with_system = _make_process(
        lammps_code,
        structure_al,
        potential_lj,
        commands,
        system={"preset": "atomic"},
    )
    folder_plain, _ = _prepare(plain)
    folder_system, _ = _prepare(with_system)
    assert _read(folder_system, "input.in") == _read(folder_plain, "input.in")
    assert _read(folder_system, "structure.dat") == _read(folder_plain, "structure.dat")
    assert "atom_style charge" in _read(folder_system, "input.in").splitlines()


def test_third_party_preset_renders_golden(
    aiida_profile, lammps_code, structure_al, potential_lj, monkeypatch
):
    """An entry-point preset loads, validates and renders; injected setup commands
    land before the auto-inserted read_data."""
    _register_entry_point(monkeypatch, "tp_charge", "THIRD_PARTY_PRESET")
    process = _make_process(
        lammps_code,
        structure_al,
        potential_lj,
        TP_COMMANDS,
        system={"preset": "tp_charge", "note": "hi"},
    )
    folder, _calcinfo = _prepare(process)
    input_in = _read(folder, "input.in")
    assert input_in == EXPECTED_TP_INPUT_IN
    lines = input_in.splitlines()
    # injected setup commands precede the auto-inserted read_data
    assert lines.index("atom_style charge") < lines.index("read_data structure.dat")
    assert lines.index("dielectric 1.0") < lines.index("read_data structure.dat")
    # structure.dat is rendered for atom_style charge (q column present)
    structure_dat = _read(folder, "structure.dat")
    assert "1 1 0.0" in structure_dat


def test_third_party_preset_same_value_injection_skipped(
    aiida_profile, lammps_code, structure_al, potential_lj, monkeypatch
):
    """User atom_style charge == preset atom_style charge -> injection skipped, no duplicate."""
    _register_entry_point(monkeypatch, "tp_charge", "THIRD_PARTY_PRESET")
    commands = [
        _cmd("units", "metal"),
        _cmd("atom_style", "charge"),
        _cmd("boundary", "p", "p", "p"),
        _cmd("pair_style", "lj/cut", "2.5"),
        _cmd("pair_coeff", "*", "*", "0.1", "1.0"),
        _cmd("run", "20"),
    ]
    process = _make_process(
        lammps_code,
        structure_al,
        potential_lj,
        commands,
        system={"preset": "tp_charge", "note": "hi"},
    )
    folder, _ = _prepare(process)
    lines = _read(folder, "input.in").splitlines()
    assert lines.count("atom_style charge") == 1
    assert "dielectric 1.0" in lines  # the other injection is still applied
    assert lines.index("dielectric 1.0") < lines.index("read_data structure.dat")


def test_third_party_preset_atom_style_conflict_rejected(
    aiida_profile, lammps_code, structure_al, potential_lj, monkeypatch
):
    _register_entry_point(monkeypatch, "tp_charge", "THIRD_PARTY_PRESET")
    commands = [
        _cmd("units", "metal"),
        _cmd("atom_style", "atomic"),  # conflicts with preset atom_style charge
        _cmd("pair_style", "lj/cut", "2.5"),
        _cmd("pair_coeff", "*", "*", "0.1", "1.0"),
        _cmd("run", "20"),
    ]
    with pytest.raises(ValueError, match="atom_style"):
        _make_process(
            lammps_code,
            structure_al,
            potential_lj,
            commands,
            system={"preset": "tp_charge", "note": "hi"},
        )


def test_injected_command_conflict_rejected(
    aiida_profile, lammps_code, structure_al, potential_lj, monkeypatch
):
    """User dielectric 5.0 vs preset-injected dielectric 1.0 -> conflict error."""
    _register_entry_point(monkeypatch, "tp_charge", "THIRD_PARTY_PRESET")
    commands = [
        _cmd("units", "metal"),
        _cmd("dielectric", "5.0"),
        _cmd("pair_style", "lj/cut", "2.5"),
        _cmd("pair_coeff", "*", "*", "0.1", "1.0"),
        _cmd("run", "20"),
    ]
    with pytest.raises(ValueError, match="conflict") as excinfo:
        _make_process(
            lammps_code,
            structure_al,
            potential_lj,
            commands,
            system={"preset": "tp_charge", "note": "hi"},
        )
    assert "dielectric" in str(excinfo.value)


def test_injected_denylisted_command_rejected_at_instantiation(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands, monkeypatch
):
    """The preset's augment_commands runs BEFORE validate_command_list, so an
    injected denylisted command is still rejected."""
    _register_entry_point(monkeypatch, "tp_deny", "DENY_INJECTION_PRESET")
    with pytest.raises(ValueError, match="denylisted"):
        _make_process(
            lammps_code,
            structure_al,
            potential_lj,
            base_commands,
            system={"preset": "tp_deny"},
        )


def test_prepare_for_submission_revalidates_injected_commands(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands, monkeypatch
):
    """prepare_for_submission re-resolves the preset and re-validates the augmented
    command list (never trusts validated-once state): an injected denylisted
    command is rejected there too."""
    process = _make_process(
        lammps_code,
        structure_al,
        potential_lj,
        base_commands,
        system={"preset": "atomic"},
    )
    atomic = available_presets()["atomic"]
    evil = replace(
        atomic, command_injections=(CommandInjection("shell", ("echo", "hi")),)
    )
    monkeypatch.setattr(presets, "load_presets", lambda: {"atomic": evil})
    with pytest.raises(InputValidationError, match="denylisted"):
        _prepare(process)


def test_prepare_for_submission_rejects_unknown_preset(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands, monkeypatch
):
    """prepare_for_submission re-resolves the preset against the registry."""
    process = _make_process(
        lammps_code,
        structure_al,
        potential_lj,
        base_commands,
        system={"preset": "atomic"},
    )
    monkeypatch.setattr(presets, "load_presets", dict)
    with pytest.raises(InputValidationError, match="Unknown system preset"):
        _prepare(process)


# ------------------------------------------------- semantic preset checks (integrator wiring)


def _structure_with_arrays(**arrays):
    import numpy as np

    structure = orm.StructureData(cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
    structure.append_atom(position=[0.0, 0.0, 0.0], symbols="H")
    structure.append_atom(position=[1.0, 0.0, 0.0], symbols="H")
    for name, value in arrays.items():
        structure.set_array(name, np.asarray(value))
    return structure


def _preset(**overrides):
    spec = {"name": "testpreset", "description": "test preset"}
    spec.update(overrides)
    return SystemPreset.from_spec("testpreset", spec)


class _FakePotential:
    def __init__(self, is_mlip=False, pair_style="lj/cut"):
        self._is_mlip = is_mlip
        self.pair_style = pair_style
        self.species = ["H"]

    @property
    def is_mlip(self):
        return self._is_mlip


def test_validate_preset_inputs_requires_bonds():
    preset = _preset(requires_bonds=True)
    with pytest.raises(InputValidationError, match="bonds"):
        validate_preset_inputs(
            preset, {"preset": "testpreset"}, structure=_structure_with_arrays()
        )
    ok = _structure_with_arrays(bonds=[[0, 1]])
    validate_preset_inputs(preset, {"preset": "testpreset"}, structure=ok)


def test_validate_preset_inputs_requires_typed_points_at_typing_calcfunction():
    preset = _preset(requires_typed=True)
    with pytest.raises(InputValidationError, match=r"lammps.typing"):
        validate_preset_inputs(
            preset, {"preset": "testpreset"}, structure=_structure_with_arrays()
        )
    ok = _structure_with_arrays(typing=[1, 1])
    validate_preset_inputs(preset, {"preset": "testpreset"}, structure=ok)


def test_validate_preset_inputs_is_mlip():
    preset = _preset(is_mlip=True)
    with pytest.raises(InputValidationError, match="potential"):
        validate_preset_inputs(
            preset, {"preset": "testpreset"}, structure=_structure_with_arrays()
        )
    with pytest.raises(InputValidationError, match="MLIP"):
        validate_preset_inputs(
            preset, {"preset": "testpreset"}, potential=_FakePotential(is_mlip=False)
        )
    validate_preset_inputs(
        preset,
        {"preset": "testpreset"},
        potential=_FakePotential(is_mlip=True, pair_style="mliap unified"),
    )


def test_validate_preset_inputs_pair_style_allow_deny():
    allow = _preset(pair_style_allow=["reaxff"])
    commands = [{"command": "pair_style", "args": ["lj/cut"]}]
    with pytest.raises(InputValidationError, match="reaxff"):
        validate_preset_inputs(allow, None, commands=commands)
    validate_preset_inputs(
        allow, None, commands=[{"command": "pair_style", "args": ["reaxff"]}]
    )
    # fallback to the potential's pair_style when no pair_style command exists
    validate_preset_inputs(allow, None, potential=_FakePotential(pair_style="reaxff"))
    deny = _preset(pair_style_deny=["mliap"])
    with pytest.raises(InputValidationError, match="forbids"):
        validate_preset_inputs(
            deny, None, potential=_FakePotential(pair_style="mliap unified")
        )


def test_validate_preset_inputs_hook_string_becomes_error():
    def hook(preset, system, structure, potential, commands):
        return "hook says no"

    preset = _preset(validate=hook)
    with pytest.raises(InputValidationError, match="hook says no"):
        validate_preset_inputs(preset, None)


def test_augment_commands_context_placeholders():
    preset = _preset(
        command_injections=[
            {
                "command": "pair_coeff",
                "args": ["*", "*", "{potential_filename}", "{species}"],
            },
            {"command": "log", "args": ["run_{potential_filename}.log"]},
        ]
    )
    context = {"potential_filename": "potential.dat", "species": ["H", "C"]}
    out = augment_commands([], preset, context)
    assert out[0] == {
        "command": "pair_coeff",
        "args": ["*", "*", "potential.dat", "H", "C"],
    }
    assert out[1] == {"command": "log", "args": ["run_potential.dat.log"]}
    with pytest.raises(InputValidationError, match="not provided"):
        augment_commands([], preset, {"potential_filename": "potential.dat"})


def test_validate_hook_dotted_path_resolved():
    preset = SystemPreset.from_spec(
        "dotted", {"name": "dotted", "validate": "tests.test_presets._hook_ok"}
    )
    assert callable(preset.validate_hook)
    validate_preset_inputs(preset, None)


def _hook_ok(preset, system, structure, potential, commands):
    return None


def test_system_fields_become_context_keys():
    from aiida_lammps.calculations.base import _system_context_fields

    ctx = _system_context_fields(
        {"preset": "rigid", "constraints": ["all"], "n": 2, "skip": {"x": 1}}
    )
    assert ctx == {"system_constraints": ["all"], "system_n": 2}


def test_field_defaults_fill_omitted_system_fields():
    from aiida_lammps.validation.presets import field_default_context

    preset = _preset(
        optional_fields=["constraints"],
        field_defaults={"constraints": ["all"]},
        command_injections=[
            {
                "command": "fix",
                "args": ["r", "{system_constraints}", "rigid", "molecule"],
            }
        ],
    )
    # omitted field -> default used
    out = augment_commands(
        [], preset, {**field_default_context(preset, {"preset": "testpreset"})}
    )
    assert out[0]["args"] == ["r", "all", "rigid", "molecule"]
    # explicit field wins over the default
    ctx = {"system_constraints": ["solvent"]}
    ctx.update(
        field_default_context(
            preset, {"preset": "testpreset", "constraints": ["solvent"]}
        )
    )
    out = augment_commands([], preset, ctx)
    assert out[0]["args"] == ["r", "solvent", "rigid", "molecule"]


def test_bundled_rigid_preset_defaults_constraints():
    preset = get_preset("rigid/CG")
    assert preset.field_defaults == {"constraints": ["all"]}
    from aiida_lammps.validation.presets import field_default_context

    ctx = field_default_context(preset, {"preset": "rigid/CG"})
    assert ctx == {"system_constraints": ["all"]}
