"""Parser tests: exit codes 309/400/401-402, trajectory output, write_data structure."""

import os

from aiida import orm
from aiida.common.links import LinkType
import pytest

from aiida_lammps.data.binary_trajectory import LammpsBinaryTrajectory
from aiida_lammps.parsers.base import LammpsBaseParser

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")

DUMP_CMD = {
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
        "vx",
        "vy",
        "vz",
    ],
}


def _make_calc_node(aiida_profile, aiida_localhost, fixture_dir, commands):
    node = orm.CalcJobNode(
        computer=aiida_localhost, process_type="aiida.calculations:lammps.base"
    )
    node.set_option("scheduler_stdout", "_scheduler-stdout.txt")
    node.set_option("scheduler_stderr", "_scheduler-stderr.txt")
    parameters = orm.Dict({"commands": commands})
    parameters.store()
    node.add_incoming(
        parameters, link_type=LinkType.INPUT_CALC, link_label="parameters"
    )
    node.store()
    retrieved = orm.FolderData()
    for fname in os.listdir(fixture_dir):
        retrieved.base.repository.put_object_from_file(
            os.path.join(fixture_dir, fname), fname
        )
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
    node = _make_calc_node(
        aiida_profile, aiida_localhost, os.path.join(FIXTURES, "ok"), commands
    )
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
    node = _make_calc_node(
        aiida_profile, aiida_localhost, os.path.join(FIXTURES, "error"), commands
    )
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
    node = _make_calc_node(
        aiida_profile, aiida_localhost, os.path.join(FIXTURES, "walltime"), commands
    )
    result, outputs = _run_parser(node)
    assert result.status == 400
    assert "trajectory" in outputs  # partial trajectory still attached


def test_parse_minimize_not_converged_402(aiida_profile, aiida_localhost):
    commands = [
        {"command": "units", "args": ["metal"]},
        {"command": "minimize", "args": ["1.0e-6", "1.0e-6", "100", "200"]},
    ]
    node = _make_calc_node(
        aiida_profile, aiida_localhost, os.path.join(FIXTURES, "minimize_nc"), commands
    )
    result, _outputs = _run_parser(node)
    assert result.status == 402


def test_write_data_structure_reuses_kinds_with_properties(
    aiida_profile, aiida_localhost
):
    """write_data output must reuse the input Kind objects (incl. properties on the fork)."""
    from aiida_lammps.parsers.utils import parse_lammps_data_file

    # build an input structure whose kind carries properties (fork) or not (upstream)
    structure = orm.StructureData(cell=[[4.05, 0, 0], [0, 4.05, 0], [0, 0, 4.05]])
    try:
        kind = orm.Kind(symbols="Al", name="Al", properties={"potential_symbol": "Al"})
    except (TypeError, ValueError):
        # upstream aiida-core 2.7.x has no Kind.properties
        kind = orm.Kind(symbols="Al", name="Al")
    structure.append_kind(kind)
    structure.append_atom(position=[0, 0, 0], kind=kind)
    structure.store()

    data_file = """# final structure

1 atoms
1 atom types

0.0 4.05 xlo xhi
0.0 4.05 ylo yhi
0.0 4.05 zlo zhi

Masses

1 26.9815385

Atoms

1 1 0.1 0.2 0.3
"""
    out = parse_lammps_data_file(data_file, structure)
    assert len(out.sites) == 1
    out_kind = out.kinds[0]
    assert out_kind.name == "Al"
    # properties survive on the fork; on upstream they are simply absent
    assert getattr(out_kind, "properties", {}) == getattr(kind, "properties", {})
    assert list(out.sites[0].position) == [0.1, 0.2, 0.3]


def test_write_data_parse_image_flags_and_box_origin(aiida_profile, aiida_localhost):
    """Modern write_data appends image flags and may not be origin-aligned.

    Regression test for the meta-convergence loop: after `fix box/relax` the
    box bounds are shifted (e.g. xlo=0.025...) and atom lines carry trailing
    integer image flags -- these must not be mistaken for coordinates.
    """
    from aiida_lammps.parsers.utils import parse_lammps_data_file

    structure = orm.StructureData(cell=[[1.6, 0, 0], [0, 1.6, 0], [0, 0, 1.6]])
    structure.append_atom(position=[0, 0, 0], symbols="Al")
    structure.store()

    data_file = """LAMMPS data file via write_data, version 13 Nov 2026, timestep = 9, units = lj

4 atoms
1 atom types

0.02519308952366599 1.5748069104763343 xlo xhi
0.02519308952366599 1.5748069104763343 ylo yhi
0.02519308952366599 1.5748069104763343 zlo zhi
0 0 0 xy xz yz

Masses

1 1

Atoms # atomic

1 1 0.02519308952366599 0.02519308952366599 0.02519308952366599 0 0 0
2 1 0.02519308952366599 0.7999999999999998 0.7999999999999998 0 0 0
3 1 0.7999999999999998 0.02519308952366599 0.7999999999999998 1 0 0
4 1 0.7999999999999998 0.7999999999999998 0.02519308952366599 0 0 0
"""
    out = parse_lammps_data_file(data_file, structure)
    cell = out.cell
    assert round(float(cell[0][0]), 6) == 1.549614
    positions = [list(site.position) for site in out.sites]
    # image flags are not coordinates; positions are shifted by the box origin
    assert positions[0] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    assert positions[1] == pytest.approx([0.0, 0.77481, 0.77481], abs=1e-4)
    assert positions[2] == pytest.approx([0.77481, 0.0, 0.77481], abs=1e-4)
    assert positions[3] == pytest.approx([0.77481, 0.77481, 0.0], abs=1e-4)


def test_parse_missing_output_304(aiida_profile, aiida_localhost):
    node = orm.CalcJobNode(
        computer=aiida_localhost, process_type="aiida.calculations:lammps.base"
    )
    node.set_option("scheduler_stdout", "_scheduler-stdout.txt")
    node.set_option("scheduler_stderr", "_scheduler-stderr.txt")
    parameters = orm.Dict({"commands": [{"command": "run", "args": ["10"]}]})
    parameters.store()
    node.add_incoming(
        parameters, link_type=LinkType.INPUT_CALC, link_label="parameters"
    )
    node.store()
    retrieved = orm.FolderData()
    retrieved.store()
    retrieved.add_incoming(node, link_type=LinkType.CREATE, link_label="retrieved")
    node.store()
    result, _outputs = _run_parser(node)
    assert result.status == 304


DATA_FILE = """LAMMPS data file via write_data

4 atoms
1 atom types

0.0 4.05 xlo xhi
0.0 4.05 ylo yhi
0.0 4.05 zlo zhi
0 0 0 xy xz yz

Masses

1 26.9815385

Atoms # atomic

1 1 0.0 0.0 0.0 0 0 0
2 1 0.0 2.025 2.025 0 0 0
3 1 2.025 0.0 2.025 0 0 0
4 1 2.025 2.025 0.0 0 0 0
"""

TEXT_DUMP = """ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
4
ITEM: BOX BOUNDS xy xz yz
0 4.05
0 4.05
0 4.05
ITEM: ATOMS id type x y z
1 1 0.0 0.0 0.0
2 1 0.0 2.025 2.025
3 1 2.025 0.0 2.025
4 1 2.025 2.025 0.0
"""


def test_parser_collects_all_generated_files_as_dynamic_outputs(
    aiida_profile, aiida_localhost, tmp_path
):
    """All dumps / write_data / write_restart files become dynamic outputs."""
    import shutil

    fixture_dir = tmp_path / "retrieved"
    fixture_dir.mkdir()
    for fname in os.listdir(os.path.join(FIXTURES, "ok")):
        shutil.copy(os.path.join(FIXTURES, "ok", fname), fixture_dir / fname)
    # a second binary dump + a text dump
    shutil.copy(fixture_dir / "traj.bin", fixture_dir / "traj2.bin")
    (fixture_dir / "traj.txt").write_text(TEXT_DUMP)
    # two write_data files + two restart files
    (fixture_dir / "final1.dat").write_text(DATA_FILE)
    (fixture_dir / "final2.dat").write_text(DATA_FILE)
    (fixture_dir / "r1.restart").write_bytes(b"restart-bytes-1")
    (fixture_dir / "r2.restart").write_bytes(b"restart-bytes-2")

    commands = [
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
        {
            "command": "dump",
            "args": [
                "d2",
                "all",
                "custom",
                "10",
                "traj2.bin",
                "id",
                "type",
                "x",
                "y",
                "z",
            ],
        },
        {
            "command": "dump",
            "args": [
                "d3",
                "all",
                "custom",
                "5",
                "traj.txt",
                "id",
                "type",
                "x",
                "y",
                "z",
            ],
        },
        {"command": "write_data", "args": ["final1.dat"]},
        {"command": "write_data", "args": ["final2.dat"]},
        {"command": "write_restart", "args": ["r1.restart"]},
        {"command": "write_restart", "args": ["r2.restart"]},
        {"command": "run", "args": ["20"]},
    ]
    node = _make_calc_node(aiida_profile, aiida_localhost, str(fixture_dir), commands)
    result, outputs = _run_parser(node)
    assert result is None or getattr(result, "status", 0) == 0

    # dynamic namespaces: every generated file is an output (flat dotted labels)
    from aiida_lammps.data.trajectory import LammpsTrajectory

    assert isinstance(outputs["trajectories.d1"], LammpsBinaryTrajectory)
    assert isinstance(outputs["trajectories.d2"], LammpsBinaryTrajectory)
    assert isinstance(outputs["trajectories.d3"], LammpsTrajectory)
    assert isinstance(outputs["structures.final1_dat"], orm.StructureData)
    assert isinstance(outputs["structures.final2_dat"], orm.StructureData)
    assert len(outputs["structures.final1_dat"].sites) == 4
    assert len(outputs["structures.final2_dat"].sites) == 4
    assert isinstance(outputs["restartfiles.r1_restart"], orm.SinglefileData)
    assert isinstance(outputs["restartfiles.r2_restart"], orm.SinglefileData)

    # singular outputs kept for backward compatibility (primary/last/first)
    assert "trajectory" in outputs
    assert isinstance(
        outputs["trajectory"], LammpsBinaryTrajectory
    )  # last .bin preferred
    assert "structure" in outputs  # last write_data
    assert "restartfile" in outputs  # first restart
