"""Parser tests: exit codes 309/400/401-402, trajectory output, write_data structure."""

import os

import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState

from aiida_lammps.data.binary_trajectory import LammpsBinaryTrajectory
from aiida_lammps.parsers.base import LammpsBaseParser

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")

DUMP_CMD = {"command": "dump", "args": ["d1", "all", "custom", "5", "traj.bin", "id", "type", "x", "y", "z", "vx", "vy", "vz"]}


def _make_calc_node(aiida_profile, aiida_localhost, fixture_dir, commands):
    node = orm.CalcJobNode(computer=aiida_localhost, process_type="aiida.calculations:lammps.base")
    node.set_option("scheduler_stdout", "_scheduler-stdout.txt")
    node.set_option("scheduler_stderr", "_scheduler-stderr.txt")
    parameters = orm.Dict({"commands": commands})
    parameters.store()
    node.add_incoming(parameters, link_type=LinkType.INPUT_CALC, link_label="parameters")
    node.store()
    retrieved = orm.FolderData()
    for fname in os.listdir(fixture_dir):
        retrieved.base.repository.put_object_from_file(os.path.join(fixture_dir, fname), fname)
    retrieved.store()
    retrieved.add_incoming(node, link_type=LinkType.CREATE, link_label="retrieved")
    node.store()
    return node


def _run_parser(node):
    """Run the parser; returns (exit_code_or_None, outputs_dict)."""
    parser = LammpsBaseParser(node)
    result = parser.parse()
    return result, parser._outputs


def test_parse_ok_binary_trajectory(aiida_profile, aiida_localhost):
    commands = [
        {"command": "units", "args": ["metal"]},
        {"command": "atom_style", "args": ["atomic"]},
        {"command": "boundary", "args": ["p", "p", "p"]},
        {"command": "read_data", "args": ["structure.dat"]},
        {"command": "pair_style", "args": ["lj/cut", "2.5"]},
        {"command": "pair_coeff", "args": ["*", "*", "0.1", "1.0"]},
        DUMP_CMD,
        {"command": "run", "args": ["20"]},
    ]
    node = _make_calc_node(aiida_profile, aiida_localhost, os.path.join(FIXTURES, "ok"), commands)
    result, outputs = _run_parser(node)
    assert result is None
    assert "results" in outputs
    assert "trajectory" in outputs
    traj = outputs["trajectory"]
    assert isinstance(traj, LammpsBinaryTrajectory)
    assert traj.number_steps == 5
    assert traj.time_steps == [0, 5, 10, 15, 20]
    assert traj.field_names == ["id", "type", "x", "y", "z", "vx", "vy", "vz"]
    step = traj.get_step(-1)
    assert step["timestep"] == 20
    assert step["natoms"] == 4
    assert "time_dependent_computes" in outputs


def test_parse_run_error_309_with_partial_results(aiida_profile, aiida_localhost):
    commands = [
        {"command": "units", "args": ["metal"]},
        {"command": "run", "args": ["10"]},
        DUMP_CMD,
    ]
    node = _make_calc_node(aiida_profile, aiida_localhost, os.path.join(FIXTURES, "error"), commands)
    result, outputs = _run_parser(node)
    assert result.status == 309
    # partial results attached
    assert "results" in outputs
    errors = outputs["results"].get_dict()["compute_variables"]["errors"]
    assert errors and "Unknown command" in errors[0]["message"]


def test_parse_walltime_400(aiida_profile, aiida_localhost):
    commands = [
        {"command": "units", "args": ["metal"]},
        {"command": "run", "args": ["10"]},
        DUMP_CMD,
    ]
    node = _make_calc_node(aiida_profile, aiida_localhost, os.path.join(FIXTURES, "walltime"), commands)
    result, outputs = _run_parser(node)
    assert result.status == 400
    assert "trajectory" in outputs  # partial trajectory still attached


def test_parse_minimize_not_converged_402(aiida_profile, aiida_localhost):
    commands = [
        {"command": "units", "args": ["metal"]},
        {"command": "minimize", "args": ["1.0e-6", "1.0e-6", "100", "200"]},
    ]
    node = _make_calc_node(aiida_profile, aiida_localhost, os.path.join(FIXTURES, "minimize_nc"), commands)
    result, outputs = _run_parser(node)
    assert result.status == 402


def test_parse_missing_output_304(aiida_profile, aiida_localhost):
    node = orm.CalcJobNode(computer=aiida_localhost, process_type="aiida.calculations:lammps.base")
    node.set_option("scheduler_stdout", "_scheduler-stdout.txt")
    node.set_option("scheduler_stderr", "_scheduler-stderr.txt")
    parameters = orm.Dict({"commands": [{"command": "run", "args": ["10"]}]})
    parameters.store()
    node.add_incoming(parameters, link_type=LinkType.INPUT_CALC, link_label="parameters")
    node.store()
    retrieved = orm.FolderData()
    retrieved.store()
    retrieved.add_incoming(node, link_type=LinkType.CREATE, link_label="retrieved")
    node.store()
    result, outputs = _run_parser(node)
    assert result.status == 304
