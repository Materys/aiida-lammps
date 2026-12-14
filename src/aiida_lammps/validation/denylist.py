"""Hard denylist of dangerous LAMMPS commands, styles and variable functions.

Every entry is verified against the LAMMPS source (``file:line`` evidence in
``evidence``). The denylist is enforced at input-validation time; the only
opt-out is the per-run ``allow_unsafe_commands`` input (default ``False``).

Covered vectors (LAMMPS 13 Nov 2026, commit e6dfbdf57f):

- ``shell`` command: arbitrary command via ``system()`` -- ``src/input.cpp:1348``
- ``python`` command / ``fix python`` / ``pair_style python``: arbitrary Python
  via ``src/PYTHON/lmppython.cpp``
- ``plugin load``: ``dlopen`` of an arbitrary shared object --
  ``src/PLUGIN/plugin.cpp:123``
- ``mdi`` command: MDI TCP listener/engine -- ``src/MDI/library_mdi.cpp``
- ``fix imd`` / ``fix ipi``: socket connections to external drivers --
  ``src/MISC/fix_imd.cpp``, ``src/MISC/fix_ipi.cpp``
- ``geturl`` command: arbitrary URL fetch -- ``src/EXTRA-COMMAND/geturl.cpp``
- ``kim`` commands: KIM model driver interaction -- ``src/KIM/``
- ``dump <id> <group> movie ...``: builds an ffmpeg command string passed to
  ``popen`` -- ``src/GRAPHICS/dump_movie.cpp:68``
- ``dump <id> <group> molfile ...``: ``dlopen`` of the molfile plugin --
  ``src/MOLFILE/molfile_interface.cpp:256``
- ``pair_style runner``: delegates to an external model server --
  ``src/ML-RUNNER/pair_runner.cpp``
- ``variable ... getenv|file|atomfile ...``: reads environment / arbitrary files
  into script variables -- ``src/variable.cpp:91,475,529``
- ``pair_style mliap`` (any mode, incl. ``unified``): loads MLIP model files
  (pickle/torch containers). Not denylisted outright, but gated by the separate
  per-run ``allow_unsafe_potentials`` input AND a passing scan verdict.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DenylistEntry:
    """One denylisted command/style/function with source evidence."""

    kind: (
        str  # 'command' | 'fix_style' | 'pair_style' | 'dump_format' | 'variable_style'
    )
    value: str
    reason: str
    evidence: str = ""


DENYLIST: tuple[DenylistEntry, ...] = (
    DenylistEntry(
        "command",
        "shell",
        "arbitrary OS command execution via system()",
        "src/input.cpp:1348",
    ),
    DenylistEntry(
        "command", "python", "arbitrary Python execution", "src/PYTHON/lmppython.cpp"
    ),
    DenylistEntry(
        "command",
        "plugin",
        "dlopen of arbitrary shared objects (plugin load)",
        "src/PLUGIN/plugin.cpp:123",
    ),
    DenylistEntry(
        "command", "mdi", "MDI TCP listener / engine control", "src/MDI/library_mdi.cpp"
    ),
    DenylistEntry(
        "command",
        "geturl",
        "arbitrary URL fetch from the input script",
        "src/EXTRA-COMMAND/geturl.cpp",
    ),
    DenylistEntry(
        "command", "kim", "KIM model driver interaction / execution", "src/KIM/"
    ),
    DenylistEntry(
        "fix_style",
        "imd",
        "socket connection to external IMD driver",
        "src/MISC/fix_imd.cpp",
    ),
    DenylistEntry(
        "fix_style",
        "ipi",
        "socket connection to external i-PI driver",
        "src/MISC/fix_ipi.cpp",
    ),
    DenylistEntry(
        "fix_style",
        "shell",
        "shell command execution from a fix",
        "src/EXTRA-FIX/fix_shell.cpp",
    ),
    DenylistEntry(
        "fix_style",
        "python",
        "arbitrary Python execution from a fix",
        "src/PYTHON/fix_python.cpp",
    ),
    DenylistEntry(
        "fix_style",
        "mdi_engine",
        "MDI engine control from a fix",
        "src/MDI/fix_mdi_engine.cpp",
    ),
    DenylistEntry(
        "fix_style", "mdi_qm", "MDI QM coupling from a fix", "src/MDI/fix_mdi_qm.cpp"
    ),
    DenylistEntry(
        "fix_style",
        "mdi_qmmm",
        "MDI QM/MM coupling from a fix",
        "src/MDI/fix_mdi_qmmm.cpp",
    ),
    DenylistEntry(
        "pair_style",
        "runner",
        "delegates to an external model server (ML-RUNNER)",
        "src/ML-RUNNER/pair_runner.cpp",
    ),
    DenylistEntry(
        "pair_style", "kim", "KIM model driver execution", "src/KIM/pair_kim.cpp"
    ),
    DenylistEntry(
        "pair_style",
        "python",
        "arbitrary Python pair style",
        "src/PYTHON/pair_python.cpp",
    ),
    DenylistEntry(
        "dump_format",
        "movie",
        "ffmpeg command string passed to popen()",
        "src/GRAPHICS/dump_movie.cpp:68",
    ),
    DenylistEntry(
        "dump_format",
        "molfile",
        "dlopen of the molfile plugin library",
        "src/MOLFILE/molfile_interface.cpp:256",
    ),
    DenylistEntry(
        "variable_style",
        "getenv",
        "reads environment variables into the script",
        "src/variable.cpp:529",
    ),
    DenylistEntry(
        "variable_style",
        "file",
        "reads an arbitrary file into a variable",
        "src/variable.cpp:475",
    ),
    DenylistEntry(
        "variable_style",
        "atomfile",
        "reads an arbitrary per-atom file into a variable",
        "src/variable.cpp:475",
    ),
)

# ``pair_style mliap`` (all modes, incl. ``unified``) loads machine-learning
# potential model files. It is not in the hard denylist: it is gated by the
# separate per-run ``allow_unsafe_potentials`` input together with a scan
# verdict of ``allow`` (a ``deny`` verdict is absolute).
MLIP_PAIR_STYLES: tuple[str, ...] = ("mliap",)

DENIED_COMMANDS: dict[str, DenylistEntry] = {
    e.value: e for e in DENYLIST if e.kind == "command"
}
DENIED_FIX_STYLES: dict[str, DenylistEntry] = {
    e.value: e for e in DENYLIST if e.kind == "fix_style"
}
DENIED_PAIR_STYLES: dict[str, DenylistEntry] = {
    e.value: e for e in DENYLIST if e.kind == "pair_style"
}
DENIED_DUMP_FORMATS: dict[str, DenylistEntry] = {
    e.value: e for e in DENYLIST if e.kind == "dump_format"
}
DENIED_VARIABLE_STYLES: dict[str, DenylistEntry] = {
    e.value: e for e in DENYLIST if e.kind == "variable_style"
}


def find_denylist_hit(command: str, args: list[str]) -> DenylistEntry | None:
    """Return the denylist entry violated by ``command args``, or None.

    ``command`` is the LAMMPS command name, ``args`` its arguments (without the
    command name). Style commands (``fix``, ``pair_style``, ``dump``,
    ``variable``) are checked against their style/format lists.
    """
    if command in DENIED_COMMANDS:
        return DENIED_COMMANDS[command]
    if not args:
        return None
    if command == "fix" and len(args) >= 3 and args[2] in DENIED_FIX_STYLES:
        return DENIED_FIX_STYLES[args[2]]
    if command == "pair_style" and args[0] in DENIED_PAIR_STYLES:
        return DENIED_PAIR_STYLES[args[0]]
    if command == "dump" and len(args) >= 3 and args[2] in DENIED_DUMP_FORMATS:
        return DENIED_DUMP_FORMATS[args[2]]
    if command == "variable" and len(args) >= 2 and args[1] in DENIED_VARIABLE_STYLES:
        return DENIED_VARIABLE_STYLES[args[1]]
    return None
