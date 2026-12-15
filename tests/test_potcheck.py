"""Tests for the potcheck scanner binding (host native binary)."""

import json
import os
import subprocess

from aiida.common.exceptions import ValidationError
import pytest

from aiida_lammps import potcheck

FIXTURES = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tools",
    "potcheck",
    "tests",
    "fixtures",
)
BENIGN = os.path.join(FIXTURES, "benign.pkl")
MALICIOUS = os.path.join(FIXTURES, "malicious_posix_system.pkl")
MALICIOUS_OS = os.path.join(FIXTURES, "malicious_os_system.pkl")

pytestmark = pytest.mark.skipif(
    not os.path.exists(BENIGN),
    reason="potcheck fixtures not generated (run tools/potcheck/tests/make_fixtures.py)",
)


def test_find_binary():
    import shutil

    if not any(
        [
            os.environ.get("AIIDA_LAMMPS_POTCHECK_BIN"),
            os.path.exists(potcheck._PACKAGE_BIN),
            os.path.exists(potcheck._REPO_BIN),
            shutil.which("cargo"),
        ]
    ):
        pytest.skip("no potcheck binary and no cargo to build it")
    binary = potcheck.find_binary()
    assert os.path.exists(binary)


def test_benign_pickle_allowed():
    report = potcheck.scan_file(BENIGN)
    assert report["verdict"] == "allow"
    assert report["dangerous_globals"] == []
    assert report["sha256"]
    assert report["pair_style"] == "mliap unified"
    assert report["model_family"] == "torchscript"


def test_posix_system_denied_and_not_executed():
    report = potcheck.scan_file(MALICIOUS)
    assert report["verdict"] == "deny"
    assert ["posix", "system"] in [list(g) for g in report["dangerous_globals"]]
    # the payload must not have been executed: no pwned file anywhere
    assert not os.path.exists("pwned.txt")


def test_os_system_denied():
    report = potcheck.scan_file(MALICIOUS_OS)
    assert report["verdict"] == "deny"
    assert ["os", "system"] in [list(g) for g in report["dangerous_globals"]]


def test_scan_bytes():
    with open(BENIGN, "rb") as handle:
        report = potcheck.scan_bytes(handle.read())
    assert report["verdict"] == "allow"


def test_is_mlip():
    assert potcheck.is_mlip({"model_family": "mace", "pair_style": "mliap unified"})
    assert potcheck.is_mlip({"model_family": "", "pair_style": "mliap unified"})
    assert not potcheck.is_mlip({"model_family": "ace", "pair_style": "pace"})
    assert not potcheck.is_mlip({"model_family": "", "pair_style": "lj/cut"})


def test_scan_and_gate_policies():
    # benign MLIP model: allowed only with the flag
    with pytest.raises(ValidationError, match="allow_unsafe_potentials"):
        potcheck.scan_and_gate(BENIGN, allow_unsafe_potentials=False)
    report = potcheck.scan_and_gate(BENIGN, allow_unsafe_potentials=True)
    assert report["verdict"] == "allow"
    # denied file: deny is absolute, even with the flag
    with pytest.raises(ValidationError, match="deny"):
        potcheck.scan_and_gate(MALICIOUS, allow_unsafe_potentials=True)


def test_native_cli_runs():
    binary = potcheck.find_binary()
    proc = subprocess.run([binary, BENIGN], capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout)["verdict"] == "allow"
