"""Python binding for the potcheck scanner (scan-only, never executes payloads).

The scanner is the Rust crate in ``tools/potcheck``. No prebuilt binary is
shipped in git: the native binary is built with cargo (``cargo build --release
--manifest-path tools/potcheck/Cargo.toml``) -- by tox/CI after ``pip install``,
or lazily by :func:`find_binary` when the crate source is available. The wasm
build is used only by the platform upload worker (out of scope for the plugin).

ABI: bytes in -> JSON report out (``verdict`` is ``allow`` or ``deny``; ``deny``
is absolute and must never be overridden). The report carries the auto-detected
``pair_style`` / ``species`` / ``model_family`` fields plus ``sha256``,
``globals``, ``dangerous_globals`` and ``tensors``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from aiida.common.exceptions import ValidationError

_PACKAGE_BIN = Path(__file__).parent / "bin" / "potcheck"
_REPO_BIN = (
    Path(__file__).parent.parent.parent.parent
    / "tools"
    / "potcheck"
    / "target"
    / "release"
    / "potcheck"
)

# MLIP model families: these require allow_unsafe_potentials + scan allow.
MLIP_FAMILIES = frozenset({"mace", "nequip", "sevennet", "torchscript"})
MLIP_PAIR_STYLE_PREFIX = "mliap"


def _try_build_native() -> str | None:
    """Build the native (never wasm) potcheck binary from the bundled crate.

    Only used as a fallback when no binary exists; disabled by setting
    ``AIIDA_LAMMPS_POTCHECK_AUTOBUILD=0``. Returns the binary path or None.
    """
    crate = (
        Path(__file__).parent.parent.parent.parent / "tools" / "potcheck" / "Cargo.toml"
    )
    if not crate.exists():
        return None
    try:
        subprocess.run(
            ["cargo", "build", "--release", "--manifest-path", str(crate)],
            capture_output=True,
            timeout=900,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if _REPO_BIN.exists():
        return str(_REPO_BIN)
    return None


def find_binary() -> str:
    """Locate the native potcheck binary.

    Resolution order: ``AIIDA_LAMMPS_POTCHECK_BIN`` env var, a binary previously
    built into the package dir, a cargo build in the repo (``tools/potcheck/target``),
    and finally a lazy cargo build of the bundled crate (native only).
    """
    env = os.environ.get("AIIDA_LAMMPS_POTCHECK_BIN")
    if env:
        return env
    if _PACKAGE_BIN.exists():
        return str(_PACKAGE_BIN)
    if _REPO_BIN.exists():
        return str(_REPO_BIN)
    if os.environ.get("AIIDA_LAMMPS_POTCHECK_AUTOBUILD", "1") != "0":
        built = _try_build_native()
        if built:
            return built
    raise ValidationError(
        "potcheck native binary not found; build it with "
        "`cargo build --release --manifest-path tools/potcheck/Cargo.toml` "
        "(the tox/CI pipeline does this after pip install) or set "
        "AIIDA_LAMMPS_POTCHECK_BIN"
    )


def scan_bytes(data: bytes) -> dict[str, Any]:
    """Scan in-memory model-file bytes; returns the JSON report as a dict."""
    with tempfile.NamedTemporaryFile(suffix=".pot", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        return scan_file(tmp_path)
    finally:
        os.unlink(tmp_path)


def scan_file(path: str | os.PathLike) -> dict[str, Any]:
    """Scan a model file with the native potcheck binary; returns the report dict."""
    binary = find_binary()
    try:
        proc = subprocess.run(
            [binary, str(path)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValidationError(f"potcheck scan failed to run: {exc}") from exc
    if proc.returncode != 0:
        raise ValidationError(
            f"potcheck scanner failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"potcheck returned invalid JSON: {exc}") from exc


def is_mlip(report: dict[str, Any]) -> bool:
    """True if the report indicates a machine-learning potential (MLIP) file."""
    family = (report.get("model_family") or "").lower()
    pair_style = (report.get("pair_style") or "").lower()
    return family in MLIP_FAMILIES or pair_style.startswith(MLIP_PAIR_STYLE_PREFIX)


def scan_and_gate(
    path: str | os.PathLike,
    allow_unsafe_potentials: bool = False,
    require_scan: bool = True,
) -> dict[str, Any]:
    """Run the scan and enforce the verdict policy.

    - verdict ``deny`` is absolute: always raises, no override.
    - MLIP files (auto-detected) additionally require ``allow_unsafe_potentials``.
    - data-only potentials (ACE/SNAP/EAM/text/safetensors) need no flag.

    :raises ValidationError: on deny verdict, missing scanner, or missing opt-in
    """
    report = scan_file(path)
    if require_scan and report.get("verdict") != "allow":
        raise ValidationError(
            f"potcheck scan denied the potential file {os.fspath(path)!r}: "
            f"{report.get('reason', 'no reason')} "
            f"(dangerous_globals={report.get('dangerous_globals', [])}). "
            "A 'deny' verdict is absolute and cannot be overridden."
        )
    if is_mlip(report) and not allow_unsafe_potentials:
        raise ValidationError(
            f"The potential file {os.fspath(path)!r} is an MLIP model "
            f"(model_family={report.get('model_family')!r}, pair_style={report.get('pair_style')!r}) "
            "which requires the 'allow_unsafe_potentials' input to be True "
            "in addition to a passing scan verdict."
        )
    return report
