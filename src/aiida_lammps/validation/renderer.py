"""Render the validated v2 command list into a LAMMPS input script.

Also implements the restart auto-rewrite of the command list
(``read_data`` -> ``read_restart <file>`` plus an injected ``reset_timestep 0``),
the auto-insertion of ``read_data`` / a default binary dump when the user
command list does not provide them, and the auto-insertion of per-molecule
``group aiida_mol_<id> molecule <id>`` commands after the read (for
molecular-capable atom styles).
"""

from __future__ import annotations

from typing import Any

from aiida.common.exceptions import ValidationError

DEFAULT_STRUCTURE_FILENAME = "structure.dat"
DEFAULT_TRAJECTORY_FILENAME = "aiida_trajectory.bin"
DEFAULT_DUMP_EVERY = 100


def _quote_arg(arg: str) -> str:
    if any(ch in arg for ch in ('"', "\n", "\r")):
        raise ValidationError(
            f"Argument {arg!r} contains a double quote or newline and cannot be rendered safely"
        )
    if any(ch.isspace() for ch in arg):
        return f'"{arg}"'
    return arg


def render_command(entry: dict[str, Any]) -> str:
    """Render one ``{'command', 'args'}`` entry as a single input-script line."""
    return " ".join([entry["command"], *[_quote_arg(a) for a in entry["args"]]])


def render_input_in(commands: list[dict[str, Any]]) -> str:
    """Render the full ``input.in`` content from a normalized command list."""
    lines = [render_command(entry) for entry in commands]
    return "\n".join(lines) + "\n"


# Commands that must precede read_data/read_restart (LAMMPS requires
# atom_style etc. to be set before reading the data file).
SETUP_COMMANDS = frozenset(
    {
        "units",
        "atom_style",
        "boundary",
        "dimension",
        "atom_modify",
        "labelmap",
        "neighbor",
        "neigh_modify",
        "dielectric",
        "newton",
        "processors",
        "suffix",
        "comm_style",
        "comm_modify",
        "min_style",
    }
)


def _setup_prefix_len(commands: list[dict[str, Any]]) -> int:
    """Length of the leading run of setup commands (read_data goes after these)."""
    n = 0
    for entry in commands:
        if entry["command"] in SETUP_COMMANDS:
            n += 1
        else:
            break
    return n


def ensure_read_data(
    commands: list[dict[str, Any]],
    structure_filename: str = DEFAULT_STRUCTURE_FILENAME,
) -> list[dict[str, Any]]:
    """Insert ``read_data <structure_filename>`` after the setup prefix if no
    read_data/read_restart is present."""
    if any(e["command"] in ("read_data", "read_restart") for e in commands):
        return commands
    pos = _setup_prefix_len(commands)
    return [
        *commands[:pos],
        {"command": "read_data", "args": [structure_filename]},
        *commands[pos:],
    ]


#: Prefix of the per-molecule groups auto-emitted by ``lammps.base`` for
#: molecular-capable atom styles: one ``group aiida_mol_<id> molecule <id>``
#: per distinct molecule ID, so preset fields (e.g. the rigid/CG
#: ``constraints``) and user commands can reference whole molecules by name.
MOLECULE_GROUP_PREFIX = "aiida_mol_"


def molecule_group_name(molecule_id: int) -> str:
    """The auto-emitted group name for a molecule ID: ``aiida_mol_<id>``."""
    return f"{MOLECULE_GROUP_PREFIX}{int(molecule_id)}"


def molecule_group_commands(molecule_ids) -> list[dict[str, Any]]:
    """One ``group aiida_mol_<id> molecule <id>`` command per distinct molecule ID.

    Molecule ID 0 ("no molecule" in the LAMMPS data-file convention) is skipped.
    """
    ids = sorted({int(m) for m in molecule_ids if int(m) > 0})
    return [
        {"command": "group", "args": [molecule_group_name(mid), "molecule", str(mid)]}
        for mid in ids
    ]


def ensure_molecule_groups(
    commands: list[dict[str, Any]], molecule_ids
) -> list[dict[str, Any]]:
    """Insert the per-molecule ``group aiida_mol_<id> molecule <id>`` commands
    right after the ``read_data``/``read_restart`` entry.

    LAMMPS resolves ``group ... molecule <id>`` against the molecule IDs stored
    in the data/restart file, so these commands must come *after* the read (not
    in the setup prefix). If no read command is present, they land after the
    setup prefix. Identical user-provided ``group`` commands are not duplicated
    (redefining a group name in LAMMPS overwrites the group, so a duplicate
    would be harmless but noisy).
    """
    groups = molecule_group_commands(molecule_ids)
    if not groups:
        return commands
    existing = {render_command(e) for e in commands if e["command"] == "group"}
    groups = [g for g in groups if render_command(g) not in existing]
    if not groups:
        return commands
    for i, entry in enumerate(commands):
        if entry["command"] in ("read_data", "read_restart"):
            return [*commands[: i + 1], *groups, *commands[i + 1 :]]
    pos = _setup_prefix_len(commands)
    return [*commands[:pos], *groups, *commands[pos:]]


# Action commands: the default dump must be registered before the first one so
# it captures frames.
ACTION_COMMANDS = frozenset({"run", "minimize"})


def ensure_default_dump(
    commands: list[dict[str, Any]],
    dump_every: int = DEFAULT_DUMP_EVERY,
    trajectory_filename: str = DEFAULT_TRAJECTORY_FILENAME,
) -> list[dict[str, Any]]:
    """Insert a default binary dump if the command list has no ``dump`` command.

    Placed before the first action command (``run``/``minimize``) so it
    captures frames; binary output is selected purely by the ``.bin``
    filename (``src/dump.cpp:105``), so the default trajectory is always
    binary.
    """
    if any(e["command"] == "dump" for e in commands):
        return commands
    dump_cmd = {
        "command": "dump",
        "args": [
            "aiida_traj",
            "all",
            "custom",
            str(dump_every),
            trajectory_filename,
            "id",
            "type",
            "x",
            "y",
            "z",
        ],
    }
    for i, entry in enumerate(commands):
        if entry["command"] in ACTION_COMMANDS:
            return [*commands[:i], dump_cmd, *commands[i:]]
    return [*commands, dump_cmd]


def rewrite_for_restart(
    commands: list[dict[str, Any]],
    restart_filename: str,
) -> list[dict[str, Any]]:
    """Auto-rewrite the command list for a restart run.

    ``read_data ...`` becomes ``read_restart <restart_filename>``; if neither
    is present, ``read_restart`` is inserted after the setup prefix. A
    ``reset_timestep 0`` is injected right after the read_restart (unless the
    list already has one).
    """
    has_reset = any(e["command"] == "reset_timestep" for e in commands)
    rewritten: list[dict[str, Any]] = []
    replaced = False
    for entry in commands:
        if entry["command"] == "read_data":
            entry = {"command": "read_restart", "args": [restart_filename]}
            rewritten.append(entry)
            if not has_reset:
                rewritten.append({"command": "reset_timestep", "args": ["0"]})
                has_reset = True
            replaced = True
            continue
        rewritten.append(entry)
    if not replaced:
        # no read_data present: insert read_restart after the setup prefix
        pos = _setup_prefix_len(rewritten)
        entry = {"command": "read_restart", "args": [restart_filename]}
        rewritten = [*rewritten[:pos], entry, *rewritten[pos:]]
        if not has_reset:
            rewritten.insert(pos + 1, {"command": "reset_timestep", "args": ["0"]})
    return rewritten


def output_filenames(commands: list[dict[str, Any]]) -> list[str]:
    """Collect filenames produced by the command list (for the retrieve list).

    Covers ``dump`` (arg 4), ``write_data`` / ``write_restart`` / ``restart``
    (arg 0), ``log`` (arg 0) and ``undump`` (arg 2, may be produced again).
    """
    files: list[str] = []
    for entry in commands:
        command, args = entry["command"], entry["args"]
        if command == "dump" and len(args) >= 5:
            files.append(args[4])
        elif command in ("write_data", "write_restart", "restart", "log") and args:
            files.append(args[0])
        elif command == "undump" and len(args) >= 3:
            files.append(args[2])
    # de-duplicate, keep order
    seen: set[str] = set()
    unique = []
    for f in files:
        if f not in seen:
            seen.add(f)
            unique.append(f)
    return unique


def find_dump_commands(commands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """All ``dump`` commands in the list, in order."""
    return [e for e in commands if e["command"] == "dump"]


def primary_dump(commands: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The primary dump command: the LAST dump in the list (holds the final
    state), preferring the last ``.bin`` dump if any."""
    dumps = find_dump_commands(commands)
    if not dumps:
        return None
    bin_dumps = [
        d for d in dumps if len(d["args"]) >= 5 and d["args"][4].endswith(".bin")
    ]
    return (bin_dumps or dumps)[-1]
