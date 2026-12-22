"""``LammpsBinaryTrajectory``: raw LAMMPS binary dump with chunked random access.

The raw ``.bin`` file is stored unparsed in the repository (entry point
``lammps.binary_trajectory``). The node attributes carry the dump parameters
and the step index built by one linear scan at creation:

- ``field_names``: dump column names (from the calc's ``dump`` args)
- ``aliases``: name -> columns mapping (e.g. ``{"position": ["x","y","z"]}``)
- ``magic``, ``revision``, ``endian``: binary format markers
- ``number_steps``, ``time_steps``, ``step_offsets``: the step index

API: ``get_step(i)``, ``get_step_header(i)``, ``get_headers()``,
``iter_steps()``, ``iter_step_data()``. Step shape:
``{timestep, natoms, cell, pbc, fields: {col: ndarray}}``.

Binary format per ``tools/binary2txt.cpp`` and ``src/dump_*.cpp`` (LAMMPS
13 Nov 2026): per snapshot a negative-length magic marker (``DUMPATOM`` /
``DUMPCUSTOM`` / ``DUMPGRID``), endian flag ``0x0001``, revision ``0x0002``,
then timestep/natoms/triclinic/boundary/box/size_one, optional units + time +
columns (revision > 1), then ``nchunk`` chunks of ``int n`` + ``n`` doubles.
All offsets are bounds-checked against the file size (untrusted output).

Per-frame bond topology is NOT stored in the node attributes (it grows with
frames x bonds and would bloat the DB): it is attached as a binary sidecar
file in the same node repository, ``frame_bonds.bin`` (StructureData-style
attached file, see :meth:`LammpsBinaryTrajectory.set_frame_bonds`). Sidecar
format, fixed little-endian:

- ``<q`` n_frames                      -- first bytes: the frames count
- per frame:
    - ``<q`` timestep                   -- LAMMPS timestep (== proto Frame.index)
    - ``<q`` n_bonds                    -- the frame's bond count
    - n_bonds x ``<i i i``              -- (atom_i, atom_j, order), 0-based
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import io
import os
import struct
from typing import Any, BinaryIO

from aiida import orm
from aiida.common.exceptions import ModificationNotAllowed, ValidationError
import numpy as np

MAGIC_STRINGS = ("DUMPATOM", "DUMPCUSTOM", "DUMPGRID")
ENDIAN_LITTLE = 0x0001
ENDIAN_BIG = 0x0002

#: Name of the per-frame bonds sidecar file in the node repository.
FRAME_BONDS_FILENAME = "frame_bonds.bin"

_BOUNDARY_CODE_TO_PBC = {0: "p", 1: "f", 2: "s", 3: "m"}

# dtype for the one-row structured header array (npy-savable)
HEADER_DTYPE = np.dtype(
    [
        ("timestep", "<i8"),
        ("natoms", "<i8"),
        ("triclinic", "<i4"),
        ("boundary", "<i4", (6,)),
        ("box", "<f8", (12,)),
        ("time", "<f8"),
        ("units", "U32"),
        ("columns", "U256"),
        ("size_one", "<i4"),
        ("nchunk", "<i4"),
        ("data_offset", "<i8"),
        ("data_bytes", "<i8"),
    ]
)


class _Reader:
    """Bounds-checked little/big-endian reader over a bytes buffer."""

    def __init__(self, buf: bytes, offset: int = 0, little: bool = True):
        self.buf = buf
        self.pos = offset
        self.fmt = "<" if little else ">"

    def _need(self, n: int) -> None:
        if self.pos + n > len(self.buf):
            raise ValidationError(
                f"Corrupt/truncated binary trajectory: need {n} bytes at offset {self.pos}, "
                f"file size is {len(self.buf)}"
            )

    def i32(self) -> int:
        self._need(4)
        (v,) = struct.unpack_from(self.fmt + "i", self.buf, self.pos)
        self.pos += 4
        return v

    def i64(self) -> int:
        self._need(8)
        (v,) = struct.unpack_from(self.fmt + "q", self.buf, self.pos)
        self.pos += 8
        return v

    def u8(self) -> int:
        self._need(1)
        v = self.buf[self.pos]
        self.pos += 1
        return v

    def f64(self) -> float:
        self._need(8)
        (v,) = struct.unpack_from(self.fmt + "d", self.buf, self.pos)
        self.pos += 8
        return v

    def raw(self, n: int) -> bytes:
        self._need(n)
        v = self.buf[self.pos : self.pos + n]
        self.pos += n
        return v

    def f64_array(self, n: int) -> np.ndarray:
        self._need(8 * n)
        arr = np.frombuffer(
            self.buf, dtype=np.dtype(self.fmt + "f8"), count=n, offset=self.pos
        )
        self.pos += 8 * n
        return arr.copy()


def _parse_header(buf: bytes, offset: int) -> tuple[dict[str, Any], int]:
    """Parse one snapshot header at ``offset``; returns (header, data_offset)."""
    r = _Reader(buf, offset)
    marker = r.i64()
    magic = None
    endian = ENDIAN_LITTLE
    revision = 0x0001
    if marker < 0:
        magic_len = -marker
        if magic_len <= 0 or magic_len > 64:
            raise ValidationError(
                f"Invalid binary dump magic length {magic_len} at offset {offset}"
            )
        magic = r.raw(magic_len).decode("ascii", errors="replace")
        if magic not in MAGIC_STRINGS:
            raise ValidationError(
                f"Unknown binary dump magic {magic!r} at offset {offset}"
            )
        endian = r.i32()
        if endian not in (ENDIAN_LITTLE, ENDIAN_BIG):
            raise ValidationError(f"Invalid endian flag {endian:#x} at offset {offset}")
        r.fmt = "<" if endian == ENDIAN_LITTLE else ">"
        revision = r.i32()
        ntimestep = r.i64()
    else:
        ntimestep = marker
    natoms = r.i64()
    if natoms < 0:
        raise ValidationError(f"Negative natoms {natoms} at offset {offset}")
    triclinic = r.i32()
    if triclinic not in (0, 1, 2):
        raise ValidationError(f"Invalid triclinic flag {triclinic} at offset {offset}")
    boundary = [r.i32() for _ in range(6)]
    box = [r.f64() for _ in range(6)]
    if triclinic >= 1:
        box += [r.f64() for _ in range(3)]  # xy xz yz
    if triclinic == 2:
        box += [r.f64() for _ in range(3)]  # abc origin
    size_one = r.i32()
    if size_one <= 0:
        raise ValidationError(f"Invalid size_one {size_one} at offset {offset}")
    units = ""
    time = 0.0
    columns = ""
    if magic is not None and revision > 0x0001:
        len_units = r.i32()
        if len_units > 0:
            units = r.raw(len_units).decode("utf8", errors="replace")
        if r.u8():
            time = r.f64()
        len_cols = r.i32()
        if len_cols < 0 or len_cols > 1_000_000:
            raise ValidationError(
                f"Invalid columns length {len_cols} at offset {offset}"
            )
        columns = r.raw(len_cols).decode("utf8", errors="replace")
    nchunk = r.i32()
    if nchunk < 0 or nchunk > 1_000_000_000:
        raise ValidationError(f"Invalid nchunk {nchunk} at offset {offset}")
    data_offset = r.pos
    # skip chunks (bounds-checked)
    total = 0
    for _ in range(nchunk):
        n = r.i32()
        if n < 0:
            raise ValidationError(f"Negative chunk size {n} at offset {r.pos - 4}")
        r._need(8 * n)
        r.pos += 8 * n
        total += n
    if total != natoms * size_one:
        raise ValidationError(
            f"Chunk data size {total} != natoms*size_one ({natoms}*{size_one}) at offset {offset}"
        )
    header = {
        "magic": magic,
        "endian": endian,
        "revision": revision,
        "timestep": ntimestep,
        "natoms": natoms,
        "triclinic": triclinic,
        "boundary": boundary,
        "box": box,
        "units": units,
        "time": time,
        "columns": columns,
        "size_one": size_one,
        "nchunk": nchunk,
        "data_offset": data_offset,
        "data_bytes": 8 * total,
        "next_offset": r.pos,
    }
    return header, r.pos


def _cell_pbc(header: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Build the cell matrix and pbc flags from a snapshot header.

    ``box`` layout: triclinic 0 -> [xlo,xhi,ylo,yhi,zlo,zhi];
    triclinic 1 -> + [xy,xz,yz]; triclinic 2 -> [ax,ay,az, bx,by,bz, cx,cy,cz, abcx,abcy,abcz].
    """
    box = header["box"]
    tri = header["triclinic"]
    if tri == 0:
        cell = np.array(
            [
                [box[1] - box[0], 0.0, 0.0],
                [0.0, box[3] - box[2], 0.0],
                [0.0, 0.0, box[5] - box[4]],
            ]
        )
    elif tri == 1:
        cell = np.array(
            [
                [box[1] - box[0], 0.0, 0.0],
                [box[6], box[3] - box[2], 0.0],
                [box[7], box[8], box[5] - box[4]],
            ]
        )
    else:
        cell = np.array(
            [
                [box[0], box[1], box[2]],
                [box[3], box[4], box[5]],
                [box[6], box[7], box[8]],
            ]
        )
    boundary = header["boundary"]  # [xlo,xhi, ylo,yhi, zlo,zhi]
    pbc = [
        _BOUNDARY_CODE_TO_PBC.get(boundary[0], "p"),
        _BOUNDARY_CODE_TO_PBC.get(boundary[2], "p"),
        _BOUNDARY_CODE_TO_PBC.get(boundary[4], "p"),
    ]
    return cell, pbc


def serialize_frame_bonds(
    frame_bonds: Mapping[str | int, Sequence[Sequence[int]]],
) -> bytes:
    """Serialize ``{timestep: [[i, j, order], ...]}`` into the sidecar format.

    Frames are written sorted by timestep. Each bond record is three int32
    (0-based atom indices + chemical bond order); the whole file is
    little-endian regardless of the dump's endianness.
    """
    frames = sorted((int(ts), bonds) for ts, bonds in frame_bonds.items())
    out = bytearray(struct.pack("<q", len(frames)))
    for ts, bonds in frames:
        arr = np.asarray(bonds, dtype=np.int64)
        if arr.size == 0:
            arr = arr.reshape(0, 3)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValidationError(
                f"frame bonds for timestep {ts} must have shape (M, 3), got {arr.shape}"
            )
        out += struct.pack("<q", ts)
        out += struct.pack("<q", len(arr))
        if len(arr):
            out += arr.astype("<i4").tobytes()
    return bytes(out)


def parse_frame_bonds(buf: bytes) -> dict[str, list[list[int]]]:
    """Parse a ``frame_bonds.bin`` buffer into ``{timestep: [[i, j, order], ...]}``.

    All reads are bounds-checked against the buffer size (untrusted content).
    """
    r = _Reader(buf, 0, little=True)
    n_frames = r.i64()
    if n_frames < 0 or n_frames > 100_000_000:
        raise ValidationError(f"Invalid frame-bonds frame count {n_frames}")
    out: dict[str, list[list[int]]] = {}
    for _ in range(n_frames):
        ts = r.i64()
        n_bonds = r.i64()
        if n_bonds < 0 or n_bonds > 1_000_000_000:
            raise ValidationError(
                f"Invalid bond count {n_bonds} for timestep {ts} in frame-bonds sidecar"
            )
        raw = r.raw(12 * n_bonds)
        arr = np.frombuffer(raw, dtype="<i4").reshape(n_bonds, 3)
        out[str(ts)] = arr.tolist()
    if r.pos != len(buf):
        raise ValidationError(
            f"Trailing bytes in frame-bonds sidecar: {len(buf) - r.pos} after {n_frames} frames"
        )
    return out


class LammpsBinaryTrajectory(orm.SinglefileData):
    """Raw LAMMPS binary dump with a step index for chunked random access.

    May additionally carry a per-frame bonds sidecar (``frame_bonds.bin``)
    in the same repository — see :meth:`set_frame_bonds`.
    """

    def __init__(
        self,
        fileobj: str | os.PathLike | BinaryIO | None = None,
        field_names: list[str] | None = None,
        aliases: dict[str, list[str]] | None = None,
        **kwargs,
    ):
        super().__init__(fileobj, **kwargs)
        self._indexed = False
        if fileobj is not None:
            self._build_index()
            self.base.attributes.set(
                "field_names", list(field_names or self._columns_from_header())
            )
            self.base.attributes.set("aliases", dict(aliases or {}))

    # ------------------------------------------------------------------ index

    def _content(self) -> bytes:
        cached = getattr(self, "_buf", None)
        if cached is None:
            with self.base.repository.open(self.filename, mode="rb") as handle:
                self._buf = handle.read()
            cached = self._buf
        return cached

    def _columns_from_header(self) -> list[str]:
        buf = self._content()
        if not buf:
            return []
        header, _ = _parse_header(buf, 0)
        cols = header["columns"]
        return cols.split() if cols else []

    def _build_index(self) -> None:
        buf = self._content()
        offsets: list[int] = []
        time_steps: list[int] = []
        pos = 0
        magic = revision = endian = None
        while pos < len(buf):
            header, next_pos = _parse_header(buf, pos)
            offsets.append(pos)
            time_steps.append(header["timestep"])
            magic = header["magic"] or magic
            revision = header["revision"]
            endian = header["endian"]
            pos = next_pos
        self.base.attributes.set("magic", magic or "")
        self.base.attributes.set("revision", revision or 0)
        self.base.attributes.set("endian", endian or 0)
        self.base.attributes.set("number_steps", len(offsets))
        self.base.attributes.set("time_steps", time_steps)
        self.base.attributes.set("step_offsets", offsets)
        self._indexed = True

    def _validate(self):
        # SinglefileData._validate demands exactly one repository file; this
        # node may additionally carry the frame-bonds sidecar (a
        # StructureData-style attached file), so the repository is validated
        # manually here instead.
        orm.Data._validate(self)
        objects = self.base.repository.list_object_names()
        primary = [name for name in objects if name != FRAME_BONDS_FILENAME]
        if len(primary) != 1 or len(objects) > 2:
            raise ValidationError(
                f"expected the dump file plus at most the {FRAME_BONDS_FILENAME!r} "
                f"sidecar, found {len(objects)} repository files: {objects}"
            )
        fileobj = self.base.repository.get_object(primary[0])
        if fileobj.is_dir():
            raise ValidationError("expected a file, found a directory")
        self.filename = primary[0]
        if self.base.attributes.get("number_steps", None) is None:
            raise ValidationError("binary trajectory has not been indexed")

    # ------------------------------------------------------------------ accessors

    @property
    def field_names(self) -> list[str]:
        return list(self.base.attributes.get("field_names", []))

    @property
    def aliases(self) -> dict[str, list[str]]:
        return dict(self.base.attributes.get("aliases", {}))

    @property
    def number_steps(self) -> int:
        return int(self.base.attributes.get("number_steps", 0))

    @property
    def time_steps(self) -> list[int]:
        return list(self.base.attributes.get("time_steps", []))

    def _check_indexed(self):
        # `_indexed` is an instance attribute; it does not survive a reload
        # from the database, but the attributes do.
        if not getattr(self, "_indexed", False):
            if self.base.attributes.get("number_steps") is not None:
                self._indexed = True
            else:
                self._build_index()

    def _header(self, i: int) -> dict[str, Any]:
        self._check_indexed()
        offsets = self.base.attributes.get("step_offsets")
        if i < 0:
            i += len(offsets)
        if i < 0 or i >= len(offsets):
            raise IndexError(f"step index {i} out of range ({len(offsets)} steps)")
        buf = self._content()
        header, _ = _parse_header(buf, offsets[i])
        return header

    def get_step_header(self, i: int) -> np.ndarray:
        """Header-only view of step ``i`` as a one-row structured ndarray."""
        h = self._header(i)
        row = np.zeros(1, dtype=HEADER_DTYPE)
        row["timestep"] = h["timestep"]
        row["natoms"] = h["natoms"]
        row["triclinic"] = h["triclinic"]
        row["boundary"] = h["boundary"]
        row["box"] = h["box"] + [0.0] * (12 - len(h["box"]))
        row["time"] = h["time"]
        row["units"] = h["units"]
        row["columns"] = h["columns"]
        row["size_one"] = h["size_one"]
        row["nchunk"] = h["nchunk"]
        row["data_offset"] = h["data_offset"]
        row["data_bytes"] = h["data_bytes"]
        return row

    def get_headers(self) -> np.ndarray:
        """All step headers as a structured ndarray."""
        self._check_indexed()
        return np.concatenate(
            [self.get_step_header(i) for i in range(self.number_steps)]
        )

    def get_step(self, i: int) -> dict[str, Any]:
        """Full step ``i``: ``{timestep, natoms, cell, pbc, fields}``."""
        h = self._header(i)
        buf = self._content()
        r = _Reader(buf, h["data_offset"], little=(h["endian"] == ENDIAN_LITTLE))
        data = np.concatenate([r.f64_array(r.i32()) for _ in range(h["nchunk"])])
        fields_arr = data.reshape(h["natoms"], h["size_one"])
        names = self.field_names or h["columns"].split()
        fields = {name: fields_arr[:, k].copy() for k, name in enumerate(names)}
        cell, pbc = _cell_pbc(h)
        return {
            "timestep": h["timestep"],
            "natoms": h["natoms"],
            "cell": cell,
            "pbc": pbc,
            "time": h["time"],
            "fields": fields,
        }

    def iter_steps(self) -> Iterator[dict[str, Any]]:
        for i in range(self.number_steps):
            yield self.get_step(i)

    def iter_step_data(self) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        """Yield ``(timestep, fields)`` per step without the box header."""
        for i in range(self.number_steps):
            step = self.get_step(i)
            yield step["timestep"], step["fields"]

    # ------------------------------------------------------------ frame bonds

    def set_frame_bonds(
        self, frame_bonds: Mapping[str | int, Sequence[Sequence[int]]]
    ) -> None:
        """Attach per-frame bonds as the binary sidecar ``frame_bonds.bin`` in
        the same node repository (StructureData-style attached file), instead
        of a node attribute.

        ``frame_bonds`` is ``{timestep: [[i, j, order], ...]}`` with 0-based
        atom indices. Can only be called before the node is stored.
        """
        if self.is_stored:
            raise ModificationNotAllowed(
                "The frame bonds of a LammpsBinaryTrajectory cannot be modified after storing"
            )
        buf = serialize_frame_bonds(frame_bonds)
        with io.BytesIO(buf) as handle:
            self.base.repository.put_object_from_filelike(handle, FRAME_BONDS_FILENAME)
        self.base.attributes.set("frame_bonds_file", FRAME_BONDS_FILENAME)
        self.base.attributes.set("frame_bonds_frames", len(frame_bonds))
        self._frame_bonds = None

    @property
    def has_frame_bonds(self) -> bool:
        """Whether per-frame bonds are attached (sidecar file or legacy attribute)."""
        if FRAME_BONDS_FILENAME in self.base.repository.list_object_names():
            return True
        return self.base.attributes.get("frame_bonds", None) is not None

    def get_frame_bonds(self) -> dict[str, list[list[int]]]:
        """Return ``{timestep: [[i, j, order], ...]}``.

        Read from the binary sidecar when present; falls back to the legacy
        ``frame_bonds`` node attribute (nodes stored before the sidecar existed).
        """
        cached = getattr(self, "_frame_bonds", None)
        if cached is not None:
            return cached
        if FRAME_BONDS_FILENAME in self.base.repository.list_object_names():
            with self.base.repository.open(FRAME_BONDS_FILENAME, mode="rb") as handle:
                result = parse_frame_bonds(handle.read())
        else:
            legacy = self.base.attributes.get("frame_bonds", None)
            result = dict(legacy) if isinstance(legacy, dict) else {}
        self._frame_bonds = result
        return result

    def get_frame_bonds_array(self, timestep: int) -> np.ndarray | None:
        """The ``(M, 3)`` int32 bond array of one frame, or None when absent."""
        bonds = self.get_frame_bonds().get(str(int(timestep)))
        if not bonds:
            return None
        return np.asarray(bonds, dtype=np.int32).reshape(-1, 3)

    def iter_frame_bonds(self) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(timestep, (M, 3) int32 array)`` per frame with bonds."""
        for ts, bonds in self.get_frame_bonds().items():
            yield int(ts), np.asarray(bonds, dtype=np.int32).reshape(-1, 3)
