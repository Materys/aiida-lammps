"""v2 ``LammpsPotentialData``: a potential file plus scan metadata.

The node is a ``SinglefileData`` (the file lives in AiiDA's content-addressed
repository, which provides integrity) carrying only four attributes:

- ``pair_style``: the LAMMPS pair style to use (e.g. ``lj/cut``, ``mliap unified``)
- ``species``: list of element symbols the potential supports
- ``model_family``: auto-detected family (``mace``, ``ace``, ``snap``, ...)
- ``scan_verdict``: ``allow`` / ``deny`` from the potcheck scan at creation

The scan is re-run at calculation time by the calculation itself (node attributes
are user-writable, so the stored verdict is never trusted for gating); a
``deny`` verdict is absolute. MLIP files / ``pair_style mliap unified``
additionally require the per-run ``allow_unsafe_potentials`` input.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, BinaryIO

from aiida import orm
from aiida.common.exceptions import ValidationError

from aiida_lammps import potcheck

# Attribute keys carried by the node (only these four).
KEY_PAIR_STYLE = "pair_style"
KEY_SPECIES = "species"
KEY_MODEL_FAMILY = "model_family"
KEY_SCAN_VERDICT = "scan_verdict"

# Key in a Kind's ``properties`` (aiida-core fork) that overrides the element
# symbol used for the species check, e.g. ``Kind('X', properties={'potential_symbol': 'Al'})``.
KIND_POTENTIAL_SYMBOL_KEY = "potential_symbol"

# Key in a Kind's ``properties`` (aiida-core fork) holding the force-field atom-type
# label (e.g. ``opls_135``, a SMIRKS). Used as the atom-type key/label by the structure
# writer; ``potential_symbol`` stays the element symbol for the species check.
KIND_LAMMPS_TYPE_KEY = "lammps_type"

# Key in a Kind's ``properties`` (aiida-core fork) carrying the per-site partial
# charge; the structure writer falls back to it when the structure has no
# 'charges' named array (before ``charge_dict``, then 0.0).
KIND_CHARGE_KEY = "charge"


class LammpsPotentialData(orm.SinglefileData):
    """A LAMMPS potential file with scan metadata (v2)."""

    @classmethod
    def from_file(
        cls,
        source: str | Path | BinaryIO,
        pair_style: str | None = None,
        species: list[str] | None = None,
        filename: str | None = None,
        scan: bool = True,
    ) -> LammpsPotentialData:
        """Create a potential node from a file, running the potcheck scan.

        :param source: path or binary stream of the potential file
        :param pair_style: LAMMPS pair style (overrides the auto-detected one)
        :param species: element symbols (overrides the auto-detected ones)
        :param filename: explicit repository filename
        :param scan: run the potcheck scan at creation (default True); a
            ``deny`` verdict raises immediately
        :raises ValidationError: if the scan denies the file
        """
        if isinstance(source, (str, Path)):
            source = os.fspath(source)
            if not os.path.exists(source):
                raise FileNotFoundError(source)
            report = potcheck.scan_file(source)
            with open(source, "rb") as handle:
                node = cls(handle, filename=filename or os.path.basename(source))
        else:
            data = source.read()
            report = potcheck.scan_bytes(data)
            node = cls(
                io.BytesIO(data),
                filename=filename or getattr(source, "name", "potential.dat"),
            )

        if scan and report.get("verdict") != "allow":
            raise ValidationError(
                f"potcheck denied the potential file: {report.get('reason', 'no reason')} "
                f"(dangerous_globals={report.get('dangerous_globals', [])})"
            )

        node.base.attributes.set(KEY_SCAN_VERDICT, report.get("verdict", "deny"))
        node.base.attributes.set(
            KEY_PAIR_STYLE,
            pair_style or report.get("pair_style") or "",
        )
        node.base.attributes.set(
            KEY_SPECIES,
            list(species) if species is not None else list(report.get("species") or []),
        )
        node.base.attributes.set(
            KEY_MODEL_FAMILY,
            report.get("model_family") or "",
        )
        return node

    # -- attribute accessors -------------------------------------------------

    @property
    def pair_style(self) -> str:
        return self.base.attributes.get(KEY_PAIR_STYLE, "")

    @property
    def species(self) -> list[str]:
        return list(self.base.attributes.get(KEY_SPECIES, []))

    @property
    def model_family(self) -> str:
        return self.base.attributes.get(KEY_MODEL_FAMILY, "")

    @property
    def scan_verdict(self) -> str:
        return self.base.attributes.get(KEY_SCAN_VERDICT, "deny")

    @property
    def is_mlip(self) -> bool:
        """True if this is an MLIP model file / mliap pair style."""
        return potcheck.is_mlip(
            {
                "model_family": self.model_family,
                "pair_style": self.pair_style,
            }
        )

    def read_bytes(self) -> bytes:
        """Read the stored potential file content."""
        with self.base.repository.open(self.filename, mode="rb") as handle:
            return handle.read()


def kind_potential_symbol(kind) -> str:
    """Effective potential symbol of a structure kind.

    Uses ``kind.properties['potential_symbol']`` on the aiida-core fork and
    degrades to the kind's first element symbol on upstream aiida-core
    (where ``Kind`` has no ``properties``).
    """
    properties = getattr(kind, "properties", {}) or {}
    symbol = properties.get(KIND_POTENTIAL_SYMBOL_KEY)
    if symbol:
        return str(symbol)
    symbols = kind.symbols
    return symbols[0] if symbols else ""


def check_species(potential: LammpsPotentialData, structure: orm.StructureData) -> None:
    """Validate the potential's species against the structure's kinds.

    :raises ValidationError: on species mismatch
    """
    allowed = set(potential.species)
    if not allowed:
        return  # no species info: nothing to check
    for kind in structure.kinds:
        symbol = kind_potential_symbol(kind)
        if symbol not in allowed:
            raise ValidationError(
                f"Structure kind {kind.name!r} (potential symbol {symbol!r}) is not in the "
                f"potential's species {sorted(allowed)}"
            )


def rescan_and_gate(
    potential: LammpsPotentialData,
    allow_unsafe_potentials: bool = False,
) -> dict[str, Any]:
    """Calc-time re-scan of the stored potential file + gating.

    Always re-runs the native potcheck scan on the stored file (the stored
    ``scan_verdict`` attribute is user-writable and therefore never trusted).
    ``deny`` is absolute; MLIP files additionally require
    ``allow_unsafe_potentials``.

    :raises ValidationError: on deny verdict or missing MLIP opt-in
    """
    data = potential.read_bytes()
    with TempBytesWriter(data) as path:
        return potcheck.scan_and_gate(
            path,
            allow_unsafe_potentials=allow_unsafe_potentials,
            require_scan=True,
        )


class TempBytesWriter:
    """Write bytes to a temp file and yield its path."""

    def __init__(self, data: bytes):
        self._data = data
        self._path = None

    def __enter__(self) -> str:
        import tempfile

        fd, self._path = tempfile.mkstemp(suffix=".pot")
        with os.fdopen(fd, "wb") as handle:
            handle.write(self._data)
        return self._path

    def __exit__(self, *exc) -> None:
        if self._path and os.path.exists(self._path):
            os.unlink(self._path)
