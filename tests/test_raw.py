"""Tests for the v2 ``lammps.raw`` calculation (gated verbatim-script escape hatch)."""

import io
import os

from aiida import orm
from aiida.common.exceptions import InputValidationError
from aiida.common.folders import SandboxFolder
from aiida.engine.utils import instantiate_process
from aiida.manage.manager import get_manager
from aiida.plugins import CalculationFactory
import pytest

from aiida_lammps.calculations.raw import LammpsRawCalculation
from aiida_lammps.parsers.utils import generate_lammps_structure, script_to_commands

MALICIOUS_PKL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tools",
    "potcheck",
    "tests",
    "fixtures",
    "malicious_posix_system.pkl",
)

BENIGN_SCRIPT = """# a benign lj run
units lj
atom_style atomic
boundary p p p
read_data structure.dat
mass 1 1.0
pair_style lj/cut 2.5
pair_coeff * * 1.0 1.0
dump d1 all custom 5 traj.bin id type x y z
dump d2 all custom 10 traj2.bin id type x y z
run 20
write_data final.dat
"""


def _script(content: str = BENIGN_SCRIPT) -> orm.SinglefileData:
    node = orm.SinglefileData(io.BytesIO(content.encode()), filename="input.in")
    node.store()
    return node


def _make_process(
    lammps_code, script, files=None, filenames=None, settings=None, **extra
):
    runner = get_manager().get_runner()
    inputs = {
        "code": lammps_code,
        "script": script,
        "metadata": {"options": {"resources": {"num_machines": 1}}},
    }
    if files is not None:
        inputs["files"] = files
    if filenames is not None:
        inputs["filenames"] = orm.Dict(filenames)
    if settings is not None:
        inputs["settings"] = orm.Dict(settings)
    inputs.update(extra)
    return instantiate_process(runner, LammpsRawCalculation, **inputs)


def _prepare(process):
    folder = SandboxFolder()
    calcinfo = process.prepare_for_submission(folder)
    return folder, calcinfo


def test_entry_point_registered():
    assert CalculationFactory("lammps.raw")


def test_script_to_commands_strips_comments_and_continuations():
    text = "# comment\nunits lj  # trailing\nfix f all nve &\n  limit 0.1\n"
    commands = script_to_commands(text)
    assert commands == [
        {"command": "units", "args": ["lj"]},
        {"command": "fix", "args": ["f", "all", "nve", "limit", "0.1"]},
    ]


def test_raw_prepare_writes_script_verbatim_and_files(
    aiida_profile, lammps_code, structure_al
):
    structure_txt, _ = generate_lammps_structure(structure_al, "atomic")
    structure_file = orm.SinglefileData(
        io.BytesIO(structure_txt.encode()), filename="structure.dat"
    )
    structure_file.store()
    process = _make_process(
        lammps_code,
        _script(),
        files={"structure": structure_file},
        filenames={"structure": "my_structure.dat"},
        settings={"additional_retrieve_list": ["extra.txt"]},
    )
    folder, calcinfo = _prepare(process)
    with folder.open("input.in") as handle:
        assert handle.read() == BENIGN_SCRIPT
    assert "my_structure.dat" not in folder.get_content_list()  # comes via local_copy
    assert ("structure.dat" in folder.get_content_list()) is False
    local_targets = [entry[2] for entry in calcinfo.local_copy_list]
    assert local_targets == ["my_structure.dat"]
    retrieve = calcinfo.retrieve_list
    for name in (
        "lammps.out",
        "log.lammps",
        "input.in",
        "traj.bin",
        "final.dat",
        "extra.txt",
    ):
        assert name in retrieve


def test_raw_denylisted_script_rejected_at_prepare(aiida_profile, lammps_code):
    process = _make_process(lammps_code, _script("shell echo hi\nrun 0\n"))
    with pytest.raises(InputValidationError, match="Denylisted"):
        _prepare(process)


def test_raw_denylisted_script_allowed_with_flag(aiida_profile, lammps_code):
    process = _make_process(
        lammps_code,
        _script("shell echo hi\nrun 0\n"),
        allow_unsafe_commands=orm.Bool(True),
    )
    _folder, calcinfo = _prepare(process)
    assert calcinfo.retrieve_list


def test_raw_script_filename_arg_sanitized(aiida_profile, lammps_code):
    process = _make_process(
        lammps_code, _script('dump d1 all custom 1 "traj.bin;id" id type x y z\n')
    )
    with pytest.raises(InputValidationError, match="forbidden"):
        _prepare(process)


def test_raw_filenames_metachar_rejected(aiida_profile, lammps_code):
    f = orm.SinglefileData(io.BytesIO(b"data"), filename="a.dat")
    f.store()
    # aiida wraps input-validator messages in a ValueError at instantiation
    with pytest.raises(ValueError, match="filenames"):
        _make_process(lammps_code, _script(), files={"a": f}, filenames={"a": "x;id"})


def test_raw_filenames_key_must_exist_in_files(aiida_profile, lammps_code):
    f = orm.SinglefileData(io.BytesIO(b"data"), filename="a.dat")
    f.store()
    with pytest.raises(Exception, match="no matching entry"):
        _make_process(lammps_code, _script(), files={"a": f}, filenames={"b": "b.dat"})


@pytest.mark.skipif(
    not os.path.exists(MALICIOUS_PKL), reason="potcheck fixture missing"
)
def test_raw_denied_file_in_files_rejected(aiida_profile, lammps_code):
    with open(MALICIOUS_PKL, "rb") as handle:
        bad = orm.SinglefileData(handle, filename="evil.pkl")
    bad.store()
    process = _make_process(
        lammps_code,
        _script(),
        files={"model": bad},
        allow_unsafe_potentials=orm.Bool(True),  # even the flag cannot override deny
    )
    with pytest.raises(Exception, match="deny"):
        _prepare(process)


def test_raw_base_only_setting_rejected(aiida_profile, lammps_code):
    with pytest.raises(Exception, match=r"lammps\.base"):
        _make_process(lammps_code, _script(), settings={"dump_every": 5})


@pytest.mark.lammps_call
def test_raw_end_to_end_with_real_lammps(aiida_profile, lammps_code, structure_al):
    """A raw script runs verbatim and produces results + trajectory + structure."""
    from aiida.engine import run_get_node
    import numpy as np

    if not os.path.exists(lammps_code.filepath_executable):
        pytest.skip("no LAMMPS executable available")

    structure_txt, _ = generate_lammps_structure(structure_al, "atomic")
    structure_file = orm.SinglefileData(
        io.BytesIO(structure_txt.encode()), filename="structure.dat"
    )
    structure_file.store()
    # the base fixture uses metal units with an inline lj/cut pair_coeff; keep the
    # script consistent with that (pair_coeff 0.1 1.0)
    script = (
        BENIGN_SCRIPT.replace("mass 1 1.0\n", "")
        .replace("pair_coeff * * 1.0 1.0", "pair_coeff * * 0.1 1.0")
        .replace("units lj", "units metal")
    )
    _result, node = run_get_node(
        LammpsRawCalculation,
        code=lammps_code,
        script=_script(script),
        files={"structure": structure_file},
        metadata={
            "options": {"resources": {"num_machines": 1}, "max_wallclock_seconds": 300}
        },
    )
    assert node.exit_status == 0, node.exit_message
    assert "results" in node.outputs
    # singular `trajectory` = primary dump (last .bin = d2 here)
    assert "trajectory" in node.outputs
    assert node.outputs.trajectory.number_steps == 3
    # dynamic namespaces collect ALL generated files, not just the primary dump
    assert set(node.outputs.trajectories) == {"d1", "d2"}
    assert node.outputs.trajectories["d1"].number_steps == 5
    assert node.outputs.trajectories["d2"].number_steps == 3
    assert set(node.outputs.structures) == {"final_dat"}
    # singular structure output kept (last write_data; placeholder kinds, raw has
    # no structure input)
    assert "structure" in node.outputs
    assert len(node.outputs.structure.sites) == 4
    assert np.allclose(np.diag(node.outputs.structure.cell), 4.05)
