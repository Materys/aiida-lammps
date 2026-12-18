"""Tests for the bundled ``rigid/water`` system preset (ticket 11).

The preset (``src/aiida_lammps/validation/presets/rigid_water.json``) implements
OPLS-AA solute + rigid TIP3P/SPC-E water the LAMMPS-native way (official TIP3P
how-to): no force-field file -- water parameters are injected as
``pair_coeff``/``bond_coeff``/``angle_coeff`` lines (context keys from the preset's
``context_hook`` in ``_water_hooks.py``), with charges in the q column and
geometry in the Bonds/Angles sections of ``structure.dat``. ``atom_style full``,
``requires_bonds`` + ``requires_typed`` (water typed from the bundled
``aiida_lammps.water.WATER_MODELS`` via ``lammps.typing(water_model=...)``),
``fix aiida_rigid {system_constraints} rigid molecule`` defaulting to the water
molecule groups only.

Seams: golden end-to-end through ``prepare_for_submission`` (seam 1), the
namespace validator and unit tests of registry/context/validate (seam 2).
"""

from __future__ import annotations

from aiida import orm
from aiida.common.exceptions import InputValidationError
from aiida.common.folders import SandboxFolder
from aiida.engine.utils import instantiate_process
from aiida.manage.manager import get_manager
import numpy as np
import pytest

from aiida_lammps.calculations.base import LammpsBaseCalculation
from aiida_lammps.validation.presets import (
    augment_commands,
    available_presets,
    field_default_context,
    get_preset,
    resolve_system,
    validate_preset_inputs,
)
from aiida_lammps.validation.presets._water_hooks import (
    validate_rigid_water,
    water_context,
)
from aiida_lammps.validation.validator import (
    default_schema_version,
    load_schema,
    validate_command_list,
)

SCHEMA = load_schema(default_schema_version())

WATER_COMMANDS = [
    {"command": "units", "args": ["real"]},
    {"command": "boundary", "args": ["p", "p", "p"]},
    {"command": "pair_style", "args": ["lj/cut/coul/long", "10.0"]},
    {"command": "run", "args": ["100"]},
]

WATER_SYSTEM = {"preset": "rigid/water"}


def _water_structure(n_mol: int = 2, model: str = "opls-tip3p") -> orm.StructureData:
    """`n_mol` water molecules in a 12 A box, already typed with the model's labels
    (as the ``lammps.typing(water_model=...)`` output would produce)."""
    from aiida_lammps.water import WATER_MODELS

    m = WATER_MODELS[model]
    structure = orm.StructureData(cell=[[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]])
    bonds, charges, typing, mol_ids, angles = [], [], [], [], []
    for k in range(n_mol):
        base = 3 * k
        ox, oy, oz = 1.0 + 4.0 * k, 1.0, 1.0
        for pos, el in (
            ([ox, oy, oz], "O"),
            ([ox + 0.96, oy, oz], "H"),
            ([ox - 0.24, oy + 0.93, oz], "H"),
        ):
            label = m.oxygen_label if el == "O" else m.hydrogen_label
            structure.append_atom(
                position=pos,
                symbols=el,
                name=f"{el}_{label}",
                properties={"lammps_type": label, "potential_symbol": el},
            )
            charges.append(m.q_oxygen if el == "O" else m.q_hydrogen)
            typing.append(1 if el == "O" else 2)
            mol_ids.append(k + 1)
        bonds += [[base, base + 1], [base, base + 2]]
        angles.append([base + 1, base, base + 2])  # (a, c, b): O is the vertex
    structure.set_array("bonds", np.asarray(bonds, dtype=np.int64))
    structure.set_array("bond_types", np.ones(len(bonds), dtype=np.int64))
    structure.set_array("angles", np.asarray(angles, dtype=np.int64))
    structure.set_array("angle_types", np.ones(len(angles), dtype=np.int64))
    structure.set_array("charges", np.asarray(charges, dtype=np.float64))
    structure.set_array("typing", np.asarray(typing, dtype=np.int64))
    structure.set_array("molecule_ids", np.asarray(mol_ids, dtype=np.int64))
    return structure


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


# ---------------------------------------------------------------- registry (seam 2)


def test_rigid_water_preset_registered():
    preset = available_presets()["rigid/water"]
    assert preset.name == "rigid/water"
    assert preset.atom_style == "full"
    assert preset.requires_bonds is True
    assert preset.requires_typed is True
    assert preset.pair_style_allow == (
        "lj/cut/coul/long",
        "lj/coul/long",
        "lj/charmm/coul/long",
    )
    assert preset.pair_style_deny == ("mliap",)
    assert preset.allowed_fields == ("preset", "water_model", "special_bonds", "constraints")
    assert preset.default_force_field == "opls-aa"
    assert preset.field_defaults == {"water_model": "opls-tip3p", "special_bonds": "amber"}
    assert callable(preset.validate_hook) and callable(preset.context_hook)
    injected = [(i.command, i.args) for i in preset.command_injections]
    assert ("atom_style", ("full",)) in injected
    assert ("bond_style", ("harmonic",)) in injected
    assert ("angle_style", ("harmonic",)) in injected
    assert ("fix", ("aiida_rigid", "{system_constraints}", "rigid", "molecule")) in injected
    assert get_preset("rigid/water") == preset


def test_resolve_system_rigid_water_fields():
    assert resolve_system(WATER_SYSTEM).name == "rigid/water"
    assert (
        resolve_system({"preset": "rigid/water", "water_model": "spce", "constraints": ["all"]}).name
        == "rigid/water"
    )
    with pytest.raises(InputValidationError, match="allowed fields"):
        resolve_system({"preset": "rigid/water", "bogus": 1})


# ---------------------------------------------------------------- context hook


def test_water_context_type_ids_params_and_default_constraints(aiida_profile):
    preset = get_preset("rigid/water")
    structure = _water_structure(n_mol=2)
    ctx = water_context(preset, WATER_SYSTEM, structure, None)
    # O kind appears first -> type 1, H -> type 2
    assert ctx["water_type_O"] == 1
    assert ctx["water_type_H"] == 2
    assert ctx["water_bond_type"] == 1
    assert ctx["water_angle_type"] == 1
    # opls-tip3p parameters (units real)
    assert ctx["water_eps_O"] == "0.1521"
    assert ctx["water_sigma_O"] == "3.166"
    assert ctx["water_bond_r0"] == "0.9572"
    assert ctx["water_angle_theta"] == "104.52"
    # default constraints: exactly the water molecule groups
    assert ctx["system_constraints"] == ["aiida_mol_1", "aiida_mol_2"]


def test_water_context_respects_water_model_and_explicit_constraints(aiida_profile):
    preset = get_preset("rigid/water")
    structure = _water_structure(n_mol=1, model="tip3p")
    system = {"preset": "rigid/water", "water_model": "tip3p", "constraints": ["all"]}
    ctx = water_context(preset, system, structure, None)
    assert ctx["water_sigma_O"] == "3.1506"
    assert "system_constraints" not in ctx  # explicit field wins (flattened by lammps.base)


def test_water_context_missing_water_label_raises(aiida_profile):
    preset = get_preset("rigid/water")
    structure = _water_structure(n_mol=1, model="tip3p")
    # pretend the water was never assigned: rename kinds without lammps_type
    plain = orm.StructureData(cell=structure.cell)
    for site in structure.sites:
        plain.append_atom(position=site.position, symbols=structure.get_kind(site.kind_name).symbols)
    for name in structure.get_arraynames():
        plain.set_array(name, structure.get_array(name))
    with pytest.raises(InputValidationError, match="lammps_type 'opls-tip3p_O'"):
        water_context(preset, WATER_SYSTEM, plain, None)


def test_water_context_unknown_water_model_raises(aiida_profile):
    preset = get_preset("rigid/water")
    structure = _water_structure(n_mol=1)
    with pytest.raises(InputValidationError, match="unknown water_model 'tip4p'"):
        water_context(preset, {"preset": "rigid/water", "water_model": "tip4p"}, structure, None)


# ---------------------------------------------------------------- validate hook


def test_validate_rigid_water_ok(aiida_profile):
    preset = get_preset("rigid/water")
    structure = _water_structure(n_mol=1)
    assert validate_rigid_water(preset, WATER_SYSTEM, structure, None, WATER_COMMANDS) is None


def test_validate_rigid_water_no_water_category(aiida_profile):
    from tests.test_typing import ethanol_atoms, ethanol_bonds, make_structure

    preset = get_preset("rigid/water")
    structure = make_structure(ethanol_atoms([1.0, 1.0, 1.0]), bonds=ethanol_bonds(0))
    # ethanol carries no lammps_type labels; give it a typing array so only the
    # water check can fail
    structure.set_array("typing", np.ones(9, dtype=np.int64))
    msg = validate_rigid_water(preset, WATER_SYSTEM, structure, None, WATER_COMMANDS)
    assert msg is not None and "water (H2O) molecule" in msg


def test_validate_rigid_water_units_must_be_real(aiida_profile):
    preset = get_preset("rigid/water")
    structure = _water_structure(n_mol=1)
    commands = [{"command": "units", "args": ["lj"]}]
    msg = validate_rigid_water(preset, WATER_SYSTEM, structure, None, commands)
    assert msg is not None and "units real" in msg


def test_validate_rigid_water_untyped_water_atoms(aiida_profile):
    preset = get_preset("rigid/water")
    structure = _water_structure(n_mol=1)
    # strip the lammps_type labels (typing array present, so requires_typed passes)
    plain = orm.StructureData(cell=structure.cell)
    for site in structure.sites:
        plain.append_atom(position=site.position, symbols=structure.get_kind(site.kind_name).symbols)
    for name in structure.get_arraynames():
        plain.set_array(name, structure.get_array(name))
    msg = validate_rigid_water(preset, WATER_SYSTEM, plain, None, WATER_COMMANDS)
    assert msg is not None and "water_model='opls-tip3p'" in msg


# ---------------------------------------------------------------- augmentation


def _full_context(preset, system, structure, potential=None):
    """The injection context as lammps.base builds it (base keys + fields + hook)."""
    from aiida_lammps.parsers.utils import atom_type_label_pairs

    ctx = {"atom_type_labels": atom_type_label_pairs(structure)}
    ctx.update(water_context(preset, system, structure, potential))
    ctx.update(field_default_context(preset, system))
    return ctx


def test_augment_commands_rigid_water(aiida_profile):
    preset = get_preset("rigid/water")
    structure = _water_structure(n_mol=2)
    ctx = _full_context(preset, WATER_SYSTEM, structure)
    augmented = augment_commands(WATER_COMMANDS, preset, ctx)
    validated = validate_command_list(augmented, SCHEMA)
    lines = [" ".join([e["command"], *e["args"]]) for e in validated]
    assert "atom_style full" in lines
    assert "bond_style harmonic" in lines
    assert "angle_style harmonic" in lines
    assert "special_bonds amber" in lines
    assert "pair_modify mix geometric" in lines
    assert "kspace_style pppm 1.0e-4" in lines
    assert "pair_coeff 1 1 0.1521 3.166" in lines
    assert "pair_coeff 2 2 0.0 0.0" in lines
    assert "bond_coeff 1 450 0.9572" in lines
    assert "angle_coeff 1 55 104.52" in lines
    assert "fix aiida_rigid aiida_mol_1 aiida_mol_2 rigid molecule" in lines


def test_augment_commands_coeff_lines_are_multi_instance(aiida_profile):
    """User/solute coeff lines coexist with the injected water coeff lines."""
    preset = get_preset("rigid/water")
    structure = _water_structure(n_mol=1)
    ctx = _full_context(preset, WATER_SYSTEM, structure)
    commands = [*WATER_COMMANDS, {"command": "pair_coeff", "args": ["*", "*", "0.5", "2.5"]}]
    augmented = augment_commands(commands, preset, ctx)
    pair_coeffs = [e for e in augmented if e["command"] == "pair_coeff"]
    assert {"command": "pair_coeff", "args": ["1", "1", "0.1521", "3.166"]} in pair_coeffs
    assert {"command": "pair_coeff", "args": ["*", "*", "0.5", "2.5"]} in pair_coeffs


def test_augment_commands_special_bonds_conflict(aiida_profile):
    preset = get_preset("rigid/water")
    structure = _water_structure(n_mol=1)
    ctx = _full_context(preset, WATER_SYSTEM, structure)
    commands = [*WATER_COMMANDS, {"command": "special_bonds", "args": ["charmm"]}]
    with pytest.raises(InputValidationError, match="conflict"):
        augment_commands(commands, preset, ctx)
    # same value: injection skipped, no error
    commands = [*WATER_COMMANDS, {"command": "special_bonds", "args": ["amber"]}]
    augmented = augment_commands(commands, preset, ctx)
    assert [e for e in augmented if e["command"] == "special_bonds"] == [
        {"command": "special_bonds", "args": ["amber"]}
    ]


def test_validate_preset_inputs_pair_style_allow(aiida_profile):
    preset = get_preset("rigid/water")
    structure = _water_structure(n_mol=1)
    # lj/cut has no long-range Coulomb solver -> rejected by pair_style_allow
    with pytest.raises(InputValidationError, match="requires pair_style"):
        validate_preset_inputs(
            preset,
            WATER_SYSTEM,
            structure=structure,
            potential=None,
            commands=[
                {"command": "units", "args": ["real"]},
                {"command": "pair_style", "args": ["lj/cut", "2.5"]},
            ],
        )
    # the allowed style passes
    validate_preset_inputs(
        preset, WATER_SYSTEM, structure=structure, potential=None, commands=WATER_COMMANDS
    )


# ---------------------------------------------------------------- golden (seam 1)

# Golden input.in: preset injections land at the end of the setup prefix;
# read_data follows atom_style, then one 'group aiida_mol_<id> molecule <id>'
# per molecule, then labelmap (moved after read_data), the coeff lines and the
# rigid fix; user commands and the default dump follow.
EXPECTED_INPUT_IN = (
    "units real\n"
    "boundary p p p\n"
    "atom_style full\n"
    "read_data structure.dat\n"
    "group aiida_mol_1 molecule 1\n"
    "group aiida_mol_2 molecule 2\n"
    "labelmap atom 1 opls-tip3p_O 2 opls-tip3p_H\n"
    "group aiida_water type 1 2\n"  # type-based water group (scales past 32 groups)
    "bond_style harmonic\n"
    "angle_style harmonic\n"
    "special_bonds amber\n"
    "kspace_style pppm 1.0e-4\n"
    "bond_coeff 1 450 0.9572\n"
    "angle_coeff 1 55 104.52\n"
    "fix aiida_rigid aiida_mol_1 aiida_mol_2 rigid molecule\n"
    "pair_style lj/cut/coul/long 10.0\n"
    # pair_coeff must follow pair_style (LAMMPS requirement)
    "pair_coeff 1 1 0.1521 3.166\n"
    "pair_coeff 2 2 0.0 0.0\n"
    "pair_modify mix geometric\n"
    "dump aiida_traj all custom 100 aiida_trajectory.bin id type x y z\n"
    "compute aiida_bonds all property/local batom1 batom2 btype\n"
    "dump aiida_bonds all local 100 aiida_bonds.txt c_aiida_bonds[*]\n"
    "run 100\n"
)

# Golden structure.dat (atom_style full): Atom Type Labels, Masses, Atoms # full
# with molecule/type/q columns, Bonds and Angles sections.
EXPECTED_STRUCTURE_DAT = (
    "# generated by aiida_lammps\n"
    "\n"
    "6 atoms\n"
    "2 atom types\n"
    "4 bonds\n"
    "1 bond types\n"
    "2 angles\n"
    "1 angle types\n"
    "\n"
    "0.0        12.0000000000 xlo xhi\n"
    "0.0        12.0000000000 ylo yhi\n"
    "0.0        12.0000000000 zlo zhi\n"
    "        0.0000000000         0.0000000000         0.0000000000 xy xz yz\n"
    "\n"
    "Atom Type Labels\n"
    "\n"
    "1 opls-tip3p_O\n"
    "2 opls-tip3p_H\n"
    "\n"
    "Masses\n"
    "\n"
    "2         1.0079400000 \n"
    "1        15.9994000000 \n"
    "\n"
    "Atoms # full\n"
    "\n"
    "1 1 1 -0.834         1.0000000000         1.0000000000         1.0000000000\n"
    "2 1 2 0.417         1.9600000000         1.0000000000         1.0000000000\n"
    "3 1 2 0.417         0.7600000000         1.9300000000         1.0000000000\n"
    "4 2 1 -0.834         5.0000000000         1.0000000000         1.0000000000\n"
    "5 2 2 0.417         5.9600000000         1.0000000000         1.0000000000\n"
    "6 2 2 0.417         4.7600000000         1.9300000000         1.0000000000\n"
    "\n"
    "Bonds\n"
    "\n"
    "1 1 1 2\n"
    "2 1 1 3\n"
    "3 1 4 5\n"
    "4 1 4 6\n"
    "\n"
    "Angles\n"
    "\n"
    "1 1 2 1 3\n"
    "2 1 5 4 6\n"
)


def test_rigid_water_golden(aiida_profile, lammps_code):
    """Golden input.in + structure.dat for two rigid TIP3P(OPLS) water molecules."""
    process = _make_process(
        lammps_code, _water_structure(n_mol=2), WATER_COMMANDS, system=WATER_SYSTEM
    )
    folder, _calcinfo = _prepare(process)
    assert _read(folder, "input.in") == EXPECTED_INPUT_IN
    assert _read(folder, "structure.dat") == EXPECTED_STRUCTURE_DAT


def test_rigid_water_golden_spce_and_explicit_constraints(aiida_profile, lammps_code):
    """water_model='spce' + explicit constraints=['all'] -> SPC/E parameters and
    the rigid fix on group 'all'."""
    system = {"preset": "rigid/water", "water_model": "spce", "constraints": ["all"]}
    process = _make_process(
        lammps_code, _water_structure(n_mol=1, model="spce"), WATER_COMMANDS, system=system
    )
    folder, _calcinfo = _prepare(process)
    input_in = _read(folder, "input.in")
    assert "pair_coeff 1 1 0.1552 3.166\n" in input_in
    assert "bond_coeff 1 450 1\n" in input_in
    assert "angle_coeff 1 55 109.47\n" in input_in
    assert "fix aiida_rigid all rigid molecule\n" in input_in
    assert "labelmap atom 1 spce_O 2 spce_H\n" in input_in


def test_rigid_water_namespace_validator_errors(aiida_profile, lammps_code):
    """Preset errors surface at process instantiation (ValueError wrapping the
    message) and at prepare_for_submission (InputValidationError)."""
    # unknown water_model
    with pytest.raises(ValueError, match="unknown water_model"):
        _make_process(
            lammps_code,
            _water_structure(n_mol=1),
            WATER_COMMANDS,
            system={"preset": "rigid/water", "water_model": "tip4p"},
        )
    # wrong units
    with pytest.raises(ValueError, match="units real"):
        _make_process(
            lammps_code,
            _water_structure(n_mol=1),
            [*[{"command": "units", "args": ["lj"]}], *WATER_COMMANDS[1:]],
            system=WATER_SYSTEM,
        )
    # missing bonds array (kinds labeled, so the context hook passes and the
    # requires_bonds check is what fires)
    src = _water_structure(n_mol=1)
    nobonds = orm.StructureData(cell=src.cell)
    for site in src.sites:
        kind = src.get_kind(site.kind_name)
        nobonds.append_atom(
            position=site.position, symbols=kind.symbols, name=kind.name, properties=dict(kind.properties)
        )
    nobonds.set_array("typing", np.ones(3, dtype=np.int64))
    nobonds.set_array("charges", np.zeros(3))
    with pytest.raises(ValueError, match="'bonds'"):
        _make_process(lammps_code, nobonds, WATER_COMMANDS, system=WATER_SYSTEM)
