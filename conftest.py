"""Shared fixtures for the aiida-lammps v2 test suite."""

from __future__ import annotations

import io
import os
import pathlib
import shutil

from aiida import orm
import pytest

from aiida_lammps.data.potential import LammpsPotentialData

pytest_plugins = ["aiida.tools.pytest_fixtures"]

TEST_DIR = pathlib.Path(__file__).parent / "tests"
FIXTURES_DIR = TEST_DIR / "fixtures"

_DEFAULT_LMP = "/home/seba/Projects/lammps/build-min/lmp"


def pytest_addoption(parser):
    group = parser.getgroup("aiida_lammps")
    group.addoption(
        "--lammps-exec",
        dest="lammps_exec",
        default=_DEFAULT_LMP if os.path.exists(_DEFAULT_LMP) else "lmp_serial",
        help="Path to the LAMMPS executable used by tests that call LAMMPS.",
    )


def pytest_report_header(config):
    return [f"LAMMPS executable: {config.getoption('lammps_exec')}"]


@pytest.fixture
def lammps_exec(request) -> str:
    return request.config.getoption("lammps_exec")


@pytest.fixture
def lammps_code(aiida_localhost, lammps_exec):
    """An InstalledCode for the local LAMMPS executable on the localhost computer."""
    executable = shutil.which(lammps_exec) or lammps_exec
    code = orm.InstalledCode(
        computer=aiida_localhost,
        filepath_executable=executable,
        label="lmp",
        description="LAMMPS test executable",
    )
    code.store()
    return code


@pytest.fixture
def structure_al() -> orm.StructureData:
    """FCC aluminium (4 atoms) as a StructureData."""
    cell = [[4.05, 0.0, 0.0], [0.0, 4.05, 0.0], [0.0, 0.0, 4.05]]
    structure = orm.StructureData(cell=cell)
    for position in (
        [0.0, 0.0, 0.0],
        [0.0, 2.025, 2.025],
        [2.025, 0.0, 2.025],
        [2.025, 2.025, 0.0],
    ):
        structure.append_atom(position=position, symbols="Al")
    return structure


@pytest.fixture
def potential_lj() -> LammpsPotentialData:
    """A benign text potential node (pair_style lj/cut, species [Al])."""
    content = b"# test Lennard-Jones potential for Al\nspecies: Al\n"
    return LammpsPotentialData.from_file(
        io.BytesIO(content), pair_style="lj/cut", species=["Al"], filename="lj_al.txt"
    )


@pytest.fixture
def base_commands() -> list[dict]:
    """A minimal valid v2 command list for an Al LJ run."""
    return [
        {"command": "units", "args": ["metal"]},
        {"command": "atom_style", "args": ["atomic"]},
        {"command": "boundary", "args": ["p", "p", "p"]},
        {"command": "pair_style", "args": ["lj/cut", "2.5"]},
        {"command": "pair_coeff", "args": ["*", "*", "0.1", "1.0"]},
        {"command": "run", "args": ["20"]},
    ]
