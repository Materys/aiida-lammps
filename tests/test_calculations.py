"""Tests for the v2 LammpsBaseCalculation: golden input.in, validation errors, restarts."""

import os

from aiida import orm
from aiida.common.exceptions import InputValidationError
from aiida.common.folders import SandboxFolder
from aiida.engine.utils import instantiate_process
from aiida.manage.manager import get_manager
import pytest

from aiida_lammps.calculations.base import LammpsBaseCalculation


def _make_process(
    lammps_code, structure_al, potential_lj, base_commands, settings=None, **extra
):
    runner = get_manager().get_runner()
    inputs = {
        "code": lammps_code,
        "structure": structure_al,
        "potential": potential_lj,
        "parameters": orm.Dict({"commands": base_commands}),
        "metadata": {"options": {"resources": {"num_machines": 1}}},
    }
    if settings is not None:
        inputs["settings"] = orm.Dict(settings)
    inputs.update(extra)
    return instantiate_process(runner, LammpsBaseCalculation, **inputs)


def _prepare(process):
    folder = SandboxFolder()
    calcinfo = process.prepare_for_submission(folder)
    return folder, calcinfo


def _read(folder, name):
    with folder.open(name) as handle:
        return handle.read()


def test_prepare_for_submission_golden(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    process = _make_process(lammps_code, structure_al, potential_lj, base_commands)
    folder, calcinfo = _prepare(process)
    input_in = _read(folder, "input.in")
    expected = (
        "units metal\n"
        "atom_style atomic\n"
        "boundary p p p\n"
        "read_data structure.dat\n"
        "pair_style lj/cut 2.5\n"
        "pair_coeff * * 0.1 1.0\n"
        "dump aiida_traj all custom 100 aiida_trajectory.bin id type x y z\n"
        "run 20\n"
    )
    assert input_in == expected
    # structure and potential files written
    assert "structure.dat" in folder.get_content_list()
    assert "potential.dat" in folder.get_content_list()
    structure_dat = _read(folder, "structure.dat")
    assert "4 atoms" in structure_dat
    assert "potential.dat" in folder.get_content_list()
    # cmdline: -in first, no -mdi/-in/-pk from settings
    assert calcinfo.codes_info[0].cmdline_params == ["-in", "input.in"]
    assert calcinfo.codes_info[0].stdout_name == "lammps.out"
    # retrieve list contains log + the default dump
    assert "log.lammps" in calcinfo.retrieve_list
    assert "aiida_trajectory.bin" in calcinfo.retrieve_list


def test_schema_version_precedence_in_calc(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    process = _make_process(
        lammps_code,
        structure_al,
        potential_lj,
        base_commands,
        settings={
            "schema_version": "lammps-13Nov2026",
            "additional_cmdline_params": ["-mdi", "evil", "-log", "none"],
        },
    )
    _folder, calcinfo = _prepare(process)
    assert calcinfo.codes_info[0].cmdline_params == ["-in", "input.in", "-log", "none"]


def test_denylist_rejected_at_instantiation(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    commands = [*base_commands, {"command": "shell", "args": ["rm -rf /"]}]
    with pytest.raises(ValueError, match="denylisted"):
        _make_process(lammps_code, structure_al, potential_lj, commands)


def test_denylist_allowed_with_flag(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    commands = [*base_commands, {"command": "shell", "args": ["echo", "hi"]}]
    process = _make_process(
        lammps_code,
        structure_al,
        potential_lj,
        commands,
        allow_unsafe_commands=orm.Bool(True),
    )
    folder, _calcinfo = _prepare(process)
    assert "shell echo hi" in _read(folder, "input.in")


def test_cwe78_injection_rejected_at_instantiation(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    commands = [
        *base_commands,
        {
            "command": "dump",
            "args": [
                "d1",
                "all",
                "custom",
                "10",
                'x";id > pwned.txt;".gz',
                "id",
                "x",
                "y",
                "z",
            ],
        },
    ]
    with pytest.raises(ValueError):
        _make_process(lammps_code, structure_al, potential_lj, commands)


def test_mliap_requires_potentials_flag(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    commands = [
        {"command": "units", "args": ["metal"]},
        {"command": "atom_style", "args": ["atomic"]},
        {"command": "pair_style", "args": ["mliap", "unified", "potential.dat"]},
    ]
    with pytest.raises(ValueError, match="allow_unsafe_potentials"):
        _make_process(lammps_code, structure_al, potential_lj, commands)


def test_restart_rewrites_command_list(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    restart = orm.SinglefileData(
        os.path.join(os.path.dirname(__file__), "fixtures", "ok", "traj.bin")
    )
    restart.store()
    process = _make_process(
        lammps_code,
        structure_al,
        potential_lj,
        base_commands,
        input_restartfile=restart,
    )
    folder, calcinfo = _prepare(process)
    input_in = _read(folder, "input.in")
    assert "read_restart lammps.restart" in input_in
    assert "read_data structure.dat" not in input_in
    assert "reset_timestep 0" in input_in
    # restart file copied locally
    assert any(entry[2] == "lammps.restart" for entry in calcinfo.local_copy_list)


def test_species_mismatch_rejected(
    aiida_profile, lammps_code, structure_al, base_commands
):
    import io

    from aiida_lammps.data.potential import LammpsPotentialData

    bad_potential = LammpsPotentialData.from_file(
        io.BytesIO(b"species: Fe\n"),
        pair_style="lj/cut",
        species=["Fe"],
        filename="fe.txt",
    )
    with pytest.raises(ValueError, match="not in the potential"):
        _make_process(lammps_code, structure_al, bad_potential, base_commands)


def test_entry_points_base_and_raw():
    from aiida.plugins import CalculationFactory

    assert CalculationFactory("lammps.base")
    # lammps.raw is back as a gated escape hatch (LLV2-13), not evicted
    assert CalculationFactory("lammps.raw")


@pytest.mark.lammps_call
def test_end_to_end_run_with_real_lammps(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    """Full engine run against the real LAMMPS executable; produces a binary trajectory."""
    import os

    if not os.path.exists(lammps_code.filepath_executable):
        pytest.skip("no LAMMPS executable available")
    from aiida.engine import run_get_node

    commands = [
        *[c for c in base_commands if c["command"] != "run"],
        {
            "command": "dump",
            "args": [
                "d1",
                "all",
                "custom",
                "5",
                "traj.bin",
                "id",
                "type",
                "x",
                "y",
                "z",
            ],
        },
        {"command": "run", "args": ["20"]},
    ]
    _result, node = run_get_node(
        LammpsBaseCalculation,
        code=lammps_code,
        structure=structure_al,
        potential=potential_lj,
        parameters=orm.Dict({"commands": commands}),
        metadata={
            "options": {"resources": {"num_machines": 1}, "max_wallclock_seconds": 300}
        },
    )
    assert node.exit_status == 0, node.exit_message
    assert "results" in node.outputs
    assert "d1" in node.outputs.trajectories
    from aiida_lammps.data.binary_trajectory import LammpsBinaryTrajectory

    traj = node.outputs.trajectories["d1"]
    assert isinstance(traj, LammpsBinaryTrajectory)
    assert traj.number_steps == 5
    assert traj.time_steps == [0, 5, 10, 15, 20]
    step = traj.get_step(-1)
    assert step["timestep"] == 20
    assert step["natoms"] == 4
    assert set(step["fields"]) == {"id", "type", "x", "y", "z"}


def test_bonds_dump_follows_user_dump_rate(aiida_profile, lammps_code, structure_al, potential_lj):
    """When the command list already carries a trajectory dump every N steps and
    settings has no 'dump_every', the bonds sidecar dump uses the same N (instead
    of silently falling back to the default 100)."""
    commands = [
        {"command": "units", "args": ["metal"]},
        {"command": "atom_style", "args": ["full"]},
        {"command": "boundary", "args": ["p", "p", "p"]},
        {"command": "pair_style", "args": ["lj/cut", "2.5"]},
        {"command": "pair_coeff", "args": ["*", "*", "0.1", "1.0"]},
        {"command": "dump", "args": ["aiida_traj", "all", "custom", "250", "my_traj.bin", "id", "type", "x", "y", "z"]},
        {"command": "run", "args": ["20"]},
    ]
    process = _make_process(lammps_code, structure_al, potential_lj, commands)
    folder, calcinfo = _prepare(process)
    input_in = _read(folder, "input.in")
    # the user's dump is kept as-is (no default dump added) ...
    assert "dump aiida_traj all custom 250 my_traj.bin" in input_in
    assert input_in.count("dump aiida_traj") == 1
    # ... and the bonds sidecar uses the same rate
    assert "dump aiida_bonds all local 250 aiida_bonds.txt" in input_in
    assert "aiida_bonds.txt" in calcinfo.retrieve_list

    # an explicit settings['dump_every'] still wins over the dump command
    process = _make_process(
        lammps_code, structure_al, potential_lj, commands, settings={"dump_every": 5}
    )
    folder, _ = _prepare(process)
    assert "dump aiida_bonds all local 5 aiida_bonds.txt" in _read(folder, "input.in")


def _make_process_no_potential(lammps_code, structure_al, base_commands, **extra):
    runner = get_manager().get_runner()
    inputs = {
        "code": lammps_code,
        "structure": structure_al,
        "parameters": orm.Dict({"commands": base_commands}),
        "metadata": {"options": {"resources": {"num_machines": 1}}},
    }
    inputs.update(extra)
    return instantiate_process(runner, LammpsBaseCalculation, **inputs)


def test_prepare_without_potential_inline_pair_coeff(
    aiida_profile, lammps_code, structure_al, base_commands
):
    """Built-in pair style with inline pair_coeff: no potential input needed."""
    process = _make_process_no_potential(lammps_code, structure_al, base_commands)
    folder, calcinfo = _prepare(process)
    assert "potential.dat" not in folder.get_content_list()
    assert "structure.dat" in folder.get_content_list()
    input_in = _read(folder, "input.in")
    assert "pair_coeff * * 0.1 1.0" in input_in
    assert calcinfo.retrieve_list  # output/log/dump files still retrieved


def test_potential_dat_reference_without_potential_rejected(
    aiida_profile, lammps_code, structure_al, base_commands
):
    """pair_coeff pointing at potential.dat without a potential input is an error."""
    commands = [
        *base_commands,
        {"command": "pair_coeff", "args": ["*", "*", "potential.dat"]},
    ]
    process = _make_process_no_potential(lammps_code, structure_al, commands)
    with pytest.raises(InputValidationError, match="potential"):
        _prepare(process)


@pytest.mark.lammps_call
def test_end_to_end_run_without_potential_file(
    aiida_profile, lammps_code, structure_al, base_commands
):
    """Full engine run using only a built-in pair style with inline pair_coeff."""
    import os

    from aiida.engine import run_get_node

    if not os.path.exists(lammps_code.filepath_executable):
        pytest.skip("no LAMMPS executable available")
    commands = [
        *[c for c in base_commands if c["command"] != "run"],
        {
            "command": "dump",
            "args": [
                "d1",
                "all",
                "custom",
                "5",
                "traj.bin",
                "id",
                "type",
                "x",
                "y",
                "z",
            ],
        },
        {"command": "run", "args": ["20"]},
    ]
    _result, node = run_get_node(
        LammpsBaseCalculation,
        code=lammps_code,
        structure=structure_al,
        parameters=orm.Dict({"commands": commands}),
        metadata={
            "options": {"resources": {"num_machines": 1}, "max_wallclock_seconds": 300}
        },
    )
    assert node.exit_status == 0, node.exit_message
    assert "results" in node.outputs
    assert node.outputs.trajectories["d1"].number_steps == 5


def test_no_potential_and_no_pair_style_rejected(
    aiida_profile, lammps_code, structure_al, base_commands
):
    """Neither a potential input nor a pair_style command: rejected early."""
    commands = [
        c for c in base_commands if c["command"] not in ("pair_style", "pair_coeff")
    ]
    with pytest.raises(Exception, match="No potential specified"):
        _make_process_no_potential(lammps_code, structure_al, commands)


def test_potential_given_but_unreferenced_still_works(
    aiida_profile, lammps_code, structure_al, potential_lj, base_commands
):
    """Both potential input and inline pair_coeff: allowed (file unused by LAMMPS)."""
    process = _make_process(lammps_code, structure_al, potential_lj, base_commands)
    folder, _calcinfo = _prepare(process)
    # potential.dat is still written (and was scanned) even if unreferenced
    assert "potential.dat" in folder.get_content_list()
    assert "pair_coeff * * 0.1 1.0" in _read(folder, "input.in")
