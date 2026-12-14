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
"""

from __future__ import annotations

from collections.abc import Iterator
import os
import struct
from typing import Any, BinaryIO

from aiida import orm
from aiida.common.exceptions import ValidationError
import numpy as np

MAGIC_STRINGS = ("DUMPATOM", "DUMPCUSTOM", "DUMPGRID")
ENDIAN_LITTLE = 0x0001
ENDIAN_BIG = 0x0002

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


class LammpsBinaryTrajectory(orm.SinglefileData):
    """Raw LAMMPS binary dump with a step index for chunked random access."""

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
        super()._validate()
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
