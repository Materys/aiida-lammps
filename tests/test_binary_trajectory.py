"""Tests for LammpsBinaryTrajectory: round-trip against a real LAMMPS binary dump."""

import os

import numpy as np
import pytest

from aiida_lammps.data.binary_trajectory import LammpsBinaryTrajectory, _parse_header

FIXTURE_BIN = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fixtures", "ok", "traj.bin"
)
FIELDS = ["id", "type", "x", "y", "z", "vx", "vy", "vz"]

pytestmark = pytest.mark.skipif(
    not os.path.exists(FIXTURE_BIN), reason="fixture traj.bin missing"
)


@pytest.fixture
def trajectory(aiida_profile):
    return LammpsBinaryTrajectory(FIXTURE_BIN, field_names=FIELDS)


def test_index_attributes(trajectory):
    assert trajectory.number_steps == 5
    assert trajectory.time_steps == [0, 5, 10, 15, 20]
    assert trajectory.base.attributes.get("magic") == "DUMPCUSTOM"
    assert trajectory.base.attributes.get("revision") == 2
    assert trajectory.base.attributes.get("endian") == 1
    assert len(trajectory.base.attributes.get("step_offsets")) == 5
    assert trajectory.field_names == FIELDS


def test_get_step_shape_and_values(trajectory):
    step = trajectory.get_step(0)
    assert step["timestep"] == 0
    assert step["natoms"] == 4
    assert step["pbc"] == ["p", "p", "p"]
    np.testing.assert_allclose(step["cell"], np.diag([4.05, 4.05, 4.05]))
    fields = step["fields"]
    assert set(fields) == set(FIELDS)
    assert fields["id"].shape == (4,)
    assert fields["x"].shape == (4,)
    # FCC Al first atom at origin
    np.testing.assert_allclose(fields["x"][0], 0.0, atol=1e-6)


def test_chunked_read_equals_full_read(trajectory):
    for i in range(trajectory.number_steps):
        step = trajectory.get_step(i)
        # read via iterator too and compare
    steps_iter = list(trajectory.iter_steps())
    for i, step in enumerate(steps_iter):
        full = trajectory.get_step(i)
        assert step["timestep"] == full["timestep"]
        for col in FIELDS:
            np.testing.assert_array_equal(step["fields"][col], full["fields"][col])
    # iter_step_data
    for (ts, fields), i in zip(
        trajectory.iter_step_data(), range(trajectory.number_steps)
    ):
        assert ts == trajectory.time_steps[i]
        assert set(fields) == set(FIELDS)


def test_get_step_header_and_headers(trajectory):
    header = trajectory.get_step_header(0)
    assert header.shape == (1,)
    assert header["timestep"][0] == 0
    assert header["natoms"][0] == 4
    # npy-savable
    import io

    buf = io.BytesIO()
    np.save(buf, header)
    buf.seek(0)
    loaded = np.load(buf)
    assert loaded["timestep"][0] == 0
    headers = trajectory.get_headers()
    assert headers.shape == (5,)
    assert list(headers["timestep"]) == [0, 5, 10, 15, 20]


def test_negative_index(trajectory):
    step = trajectory.get_step(-1)
    assert step["timestep"] == 20


def test_out_of_range(trajectory):
    with pytest.raises(IndexError):
        trajectory.get_step(99)


def test_corrupt_file_raises_cleanly(aiida_profile, tmp_path):
    with open(FIXTURE_BIN, "rb") as fh:
        data = fh.read()
    # truncate mid-step
    corrupt = tmp_path / "corrupt.bin"
    corrupt.write_bytes(data[: len(data) // 2])
    from aiida.common.exceptions import ValidationError

    with pytest.raises(ValidationError):
        LammpsBinaryTrajectory(str(corrupt), field_names=FIELDS)


def test_garbage_file_raises(aiida_profile, tmp_path):
    from aiida.common.exceptions import ValidationError

    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"\x00" * 100)
    with pytest.raises(ValidationError):
        LammpsBinaryTrajectory(str(bad), field_names=FIELDS)


def test_parse_header_bounds():
    with open(FIXTURE_BIN, "rb") as fh:
        buf = fh.read()
    header, nxt = _parse_header(buf, 0)
    assert header["columns"] == "id type x y z vx vy vz"
    assert nxt < len(buf)


# ---------------------------------------------------------------- frame bonds


def test_frame_bonds_serialize_parse_roundtrip():
    from aiida_lammps.data.binary_trajectory import (
        parse_frame_bonds,
        serialize_frame_bonds,
    )

    fb = {"600": [[0, 1, 1], [1, 2, 2]], "700": [[0, 2, 3]], "0": []}
    buf = serialize_frame_bonds(fb)
    # first 8 bytes are the frames count
    import struct

    assert struct.unpack_from("<q", buf, 0)[0] == 3
    out = parse_frame_bonds(buf)
    assert out == {"0": [], "600": [[0, 1, 1], [1, 2, 2]], "700": [[0, 2, 3]]}


def test_frame_bonds_serialize_sorts_by_timestep_and_accepts_int_keys():
    from aiida_lammps.data.binary_trajectory import (
        parse_frame_bonds,
        serialize_frame_bonds,
    )

    buf = serialize_frame_bonds({700: [[0, 2, 1]], 600: [[0, 1, 2]]})
    out = parse_frame_bonds(buf)
    assert list(out) == ["600", "700"]


def test_frame_bonds_serialize_rejects_bad_shape():
    from aiida.common.exceptions import ValidationError

    from aiida_lammps.data.binary_trajectory import serialize_frame_bonds

    with pytest.raises(ValidationError):
        serialize_frame_bonds({"0": [[0, 1]]})  # not (M, 3)


def test_frame_bonds_parse_bounds_checked():
    from aiida.common.exceptions import ValidationError

    from aiida_lammps.data.binary_trajectory import (
        parse_frame_bonds,
        serialize_frame_bonds,
    )

    buf = serialize_frame_bonds({"0": [[0, 1, 1]]})
    with pytest.raises(ValidationError):
        parse_frame_bonds(buf[:-4])  # truncated record
    with pytest.raises(ValidationError):
        parse_frame_bonds(buf + b"\x00" * 8)  # trailing bytes
    with pytest.raises(ValidationError):
        parse_frame_bonds(b"")  # no header at all


def test_set_get_frame_bonds_on_node(aiida_profile):
    from aiida import orm

    from aiida_lammps.data.binary_trajectory import (
        FRAME_BONDS_FILENAME,
        LammpsBinaryTrajectory,
    )

    traj = LammpsBinaryTrajectory(FIXTURE_BIN, field_names=FIELDS)
    assert not traj.has_frame_bonds
    assert traj.get_frame_bonds() == {}
    fb = {str(ts): [[0, 1, 1], [1, 2, 2]] for ts in [0, 5, 10, 15, 20]}
    traj.set_frame_bonds(fb)
    assert traj.has_frame_bonds
    assert FRAME_BONDS_FILENAME in traj.base.repository.list_object_names()
    # not stored as an attribute anymore
    assert "frame_bonds" not in dict(traj.base.attributes.all)
    assert traj.get_frame_bonds() == fb
    arr = traj.get_frame_bonds_array(5)
    assert arr.shape == (2, 3) and arr.dtype == np.int32
    assert traj.get_frame_bonds_array(999) is None
    assert [ts for ts, _ in traj.iter_frame_bonds()] == [0, 5, 10, 15, 20]
    # stores fine with the sidecar attached (validate allows 2 files)
    traj.store()
    loaded = orm.load_node(traj.pk)
    assert loaded.get_frame_bonds() == fb
    # and is read-only after storing
    from aiida.common.exceptions import ModificationNotAllowed

    with pytest.raises(ModificationNotAllowed):
        loaded.set_frame_bonds({"0": [[0, 1, 1]]})


def test_frame_bonds_legacy_attribute_fallback(aiida_profile):
    from aiida_lammps.data.binary_trajectory import LammpsBinaryTrajectory

    traj = LammpsBinaryTrajectory(FIXTURE_BIN, field_names=FIELDS)
    # nodes stored before the sidecar existed carry the attribute
    traj.base.attributes.set("frame_bonds", {"0": [[0, 1, 1]]})
    assert traj.has_frame_bonds
    assert traj.get_frame_bonds() == {"0": [[0, 1, 1]]}
