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
DEFAULT_BONDS_FILENAME = "aiida_bonds.txt"
DEFAULT_REAXFF_BONDS_FILENAME = "aiida_reaxff_bonds.txt"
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
# NOTE: min_style is deliberately NOT here — LAMMPS rejects it before the box
# exists ("Min_style command before simulation box is defined"), and the box is
# only created by read_data/create_box, so a leading min_style would make
# ensure_read_data insert read_data too late.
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


#: LAMMPS hard limit on the number of groups (src/group.cpp)
LAMMPS_MAX_GROUPS = 32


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

    LAMMPS allows at most :data:`LAMMPS_MAX_GROUPS` groups, so when there are more
    molecules than that, only the groups actually referenced by name in the
    command list (e.g. ``aiida_mol_<id>`` entries in a preset's ``constraints``)
    are emitted; if even those exceed the limit, an ``InputValidationError`` is
    raised.
    """
    groups = molecule_group_commands(molecule_ids)
    if not groups:
        return commands
    existing = {render_command(e) for e in commands if e["command"] == "group"}
    groups = [g for g in groups if render_command(g) not in existing]
    if not groups:
        return commands
    if len(groups) > LAMMPS_MAX_GROUPS:
        referenced = {
            arg
            for entry in commands
            for arg in entry.get("args", [])
            if isinstance(arg, str) and arg.startswith(MOLECULE_GROUP_PREFIX)
        }
        groups = [g for g in groups if g["args"][0] in referenced]
        if not groups:
            return commands
        if len(groups) > LAMMPS_MAX_GROUPS:
            from aiida.common.exceptions import InputValidationError

            raise InputValidationError(
                f"{len(groups)} molecule groups are referenced by name in the command "
                f"list but LAMMPS allows at most {LAMMPS_MAX_GROUPS} groups; reference "
                "fewer molecules (e.g. select a subset via the preset 'constraints')"
            )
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


def ensure_bonds_dump(
    commands: list[dict[str, Any]],
    dump_every: int = DEFAULT_DUMP_EVERY,
    bonds_filename: str = DEFAULT_BONDS_FILENAME,
    reaxff_bonds_filename: str = DEFAULT_REAXFF_BONDS_FILENAME,
) -> list[dict[str, Any]]:
    """Insert a per-frame bond-topology sidecar dump when the run keeps a live
    bond list.

    For bond-capable atom styles (``molecular``/``full``) the sidecar is
    ``compute property/local batom1 batom2 btype`` + ``dump local``: the compute
    reads LAMMPS's *current* bond list every step (so it tracks ``fix
    bond/create``/``bond/break`` edits alike) and ``dump local`` writes one
    ``ITEM: TIMESTEP`` block per ``dump_every`` steps (text-only — ``dump local``
    rejects binary, ``src/dump_local.cpp``). The parser pairs these blocks with
    the trajectory frames by timestep.

    ReaxFF runs (``pair_style reaxff``, ``atom_style charge``) have NO classic
    bond list — ``atom->bond_atom`` is null under charge, so ``compute
    property/local batom1`` cannot read it (``src/atom_vec_charge.cpp`` never
    sets ``bonds_allow``). ReaxFF keeps its live bond list (with bond orders) in
    its own storage, dumped by ``fix reaxff/bonds N file`` — that fix is injected
    instead, writing one ``# Timestep`` block per ``dump_every`` steps. Skipped
    when the user already dumped such a file, or when neither applies
    (mlip/atomic runs have no bond list at all).
    """
    atom_style = next(
        (e["args"][0] for e in commands if e["command"] == "atom_style" and e.get("args")),
        "atomic",
    )
    pair_style = next(
        (e["args"][0] for e in commands if e["command"] == "pair_style" and e.get("args")),
        "",
    )
    is_reaxff = pair_style.split("/")[0] == "reaxff"
    has_bond_list = atom_style in ("molecular", "full") or is_reaxff
    if not has_bond_list:
        return commands

    def _inject(cmds):
        for i, entry in enumerate(cmds):
            if entry["command"] in ACTION_COMMANDS:
                return [*cmds[:i], *injected, *cmds[i:]]
        return [*cmds, *injected]

    if is_reaxff:
        if any(
            e["command"] == "fix"
            and len(e["args"]) >= 3
            and e["args"][2] == "reaxff/bonds"
            for e in commands
        ):
            return commands
        injected = [
            {
                "command": "fix",
                "args": [
                    "aiida_reaxff_bonds",
                    "all",
                    "reaxff/bonds",
                    str(dump_every),
                    reaxff_bonds_filename,
                ],
            }
        ]
        return _inject(commands)

    if any(
        e["command"] == "dump" and len(e["args"]) >= 5 and e["args"][4] == bonds_filename
        for e in commands
    ):
        return commands
    compute_cmd = {
        "command": "compute",
        "args": ["aiida_bonds", "all", "property/local", "batom1", "batom2", "btype"],
    }
    dump_cmd = {
        "command": "dump",
        "args": [
            "aiida_bonds",
            "all",
            "local",
            str(dump_every),
            bonds_filename,
            "c_aiida_bonds[*]",
        ],
    }
    injected = [compute_cmd, dump_cmd]
    return _inject(commands)


def move_labelmap_after_read(commands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Move any ``labelmap`` commands to just after the ``read_data``/``read_restart``
    entry.

    LAMMPS requires the simulation box to exist before ``labelmap`` ("Labelmap command
    before simulation box is defined"), so a labelmap in the setup prefix (where preset
    injections land, before the auto-inserted ``read_data``) would abort the run.
    """
    labelmaps = [e for e in commands if e["command"] == "labelmap"]
    if not labelmaps:
        return commands
    rest = [e for e in commands if e["command"] != "labelmap"]
    for i, entry in enumerate(rest):
        if entry["command"] in ("read_data", "read_restart"):
            return [*rest[: i + 1], *labelmaps, *rest[i + 1 :]]
    pos = _setup_prefix_len(rest)
    return [*rest[:pos], *labelmaps, *rest[pos:]]


def move_pair_modify_after_pair_style(
    commands: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Move any ``pair_modify`` commands to just after the first ``pair_style``.

    LAMMPS requires ``pair_modify`` to come after ``pair_style`` ("Pair_modify
    command before pair_style is defined"), but preset injections land in the
    setup prefix while a user's ``pair_style`` may sit later in the list.
    Without a ``pair_style`` command, the pair_modify entries stay where they
    are (after the read if present, else at the setup prefix).
    """
    modifies = [e for e in commands if e["command"] == "pair_modify"]
    if not modifies:
        return commands
    rest = [e for e in commands if e["command"] != "pair_modify"]
    for i, entry in enumerate(rest):
        if entry["command"] == "pair_style":
            return [*rest[: i + 1], *modifies, *rest[i + 1 :]]
    for i, entry in enumerate(rest):
        if entry["command"] in ("read_data", "read_restart"):
            return [*rest[: i + 1], *modifies, *rest[i + 1 :]]
    pos = _setup_prefix_len(rest)
    return [*rest[:pos], *modifies, *rest[pos:]]


#: coeff commands that may reference the potential file by name
COEFF_FILE_COMMANDS = frozenset(
    {"pair_coeff", "bond_coeff", "angle_coeff", "dihedral_coeff", "improper_coeff"}
)
#: style command -> coeff command that must follow it (LAMMPS requirement)
STYLE_TO_COEFF_COMMAND = {
    "pair_style": "pair_coeff",
    "bond_style": "bond_coeff",
    "angle_style": "angle_coeff",
    "dihedral_style": "dihedral_coeff",
    "improper_style": "improper_coeff",
}


def move_coeffs_after_styles(commands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Move any ``*_coeff`` commands that precede their ``*_style`` command to
    just after the first style command.

    LAMMPS requires e.g. ``pair_coeff`` only after ``pair_style`` ("Pair_coeff
    command without a pair style"); preset-injected coeff lines can otherwise land
    before a user-supplied style command.
    """
    out = list(commands)
    for style_cmd, coeff_cmd in STYLE_TO_COEFF_COMMAND.items():
        coeffs = [e for e in out if e["command"] == coeff_cmd]
        if not coeffs:
            continue
        style_idx = next(
            (i for i, e in enumerate(out) if e["command"] == style_cmd), None
        )
        coeff_idx = next(
            (i for i, e in enumerate(out) if e["command"] == coeff_cmd), None
        )
        if style_idx is None or coeff_idx is None or coeff_idx > style_idx:
            continue  # already ordered (or no style command to anchor to)
        rest = [e for e in out if e["command"] != coeff_cmd]
        style_idx = next(i for i, e in enumerate(rest) if e["command"] == style_cmd)
        out = [*rest[: style_idx + 1], *coeffs, *rest[style_idx + 1 :]]
    return out
#: coeff section name -> (command, bonded kind or None, default style command)
SECTION_TO_COMMAND = {
    "Pair Coeffs": ("pair_coeff", None, None),
    "PairIJ Coeffs": ("pair_coeff", None, None),
    "Bond Coeffs": ("bond_coeff", "bonds", ("bond_style", ["harmonic"])),
    "Angle Coeffs": ("angle_coeff", "angles", ("angle_style", ["harmonic"])),
    "Dihedral Coeffs": ("dihedral_coeff", "dihedrals", ("dihedral_style", ["charmm"])),
    "Improper Coeffs": ("improper_coeff", "impropers", ("improper_style", ["cvff"])),
}


def expand_potential_coeff_commands(
    commands: list[dict[str, Any]],
    potential,
    structure,
    potential_filename: str,
) -> list[dict[str, Any]]:
    """Expand coeff commands that reference the potential file into inline commands.

    LAMMPS pair/bond/... styles (lj/*, harmonic, charmm, cvff) do not read coeff
    files via ``*_coeff * * <file>`` — coeffs are consumed either as data-file
    sections or as inline numeric args. The typing-emitted coeff file on the
    potential node carries label-keyed ``* Coeffs`` sections; this rewrites every
    ``*_coeff ... <potential_filename> ...`` command into one inline command per
    coeff entry, remapping force-field labels to the data file's type ids
    (atom types via the structure's ``lammps_type`` labels, bonded types via the
    potential node's ``bonded_type_labels`` attribute, whose ids are exactly the
    ``bond_types``/... arrays on the typed structure).

    Also inserts default style commands (``bond_style harmonic`` etc.) before the
    first expanded command when the corresponding section is present but no style
    command exists yet; ``pair_style`` defaults to the potential's ``pair_style``
    (with a 12.0 cutoff for lj/* styles).

    :returns: the rewritten command list.
    :raises InputValidationError: if the potential carries coeff sections without
        ``Pair Coeffs`` and no ``pair_coeff`` references the potential file (the run
        would have unset pair coeffs), or a label cannot be remapped. When the coeff
        file *does* carry pair coeffs but no ``pair_coeff`` references the file, a
        ``pair_coeff * * <potential_filename> <species...>`` placeholder is inserted
        automatically (before the first action command, i.e. after ``read_data``) and
        expanded like a user-written one.
    """
    from aiida.common.exceptions import InputValidationError

    from aiida_lammps.parsers.utils import lammps_type_label_to_id_map
    from aiida_lammps.typing import (
        KEY_BONDED_TYPE_LABELS,
        extract_coeff_sections,
    )

    sections = extract_coeff_sections(
        potential.read_bytes().decode("utf-8", errors="replace")
    )
    if not sections:
        return commands  # not a coeff file (e.g. reaxff ffield / MLIP): leave as-is

    type_order = (
        list(potential.species) if getattr(potential, "species", None) else None
    )
    atom_label_to_id = lammps_type_label_to_id_map(structure, type_order)
    bonded_label_to_id: dict[str, dict[str, int]] = {}
    attrs = potential.base.attributes
    btl = attrs.get(KEY_BONDED_TYPE_LABELS) if KEY_BONDED_TYPE_LABELS in attrs else {}
    for kind, id_to_label in (btl or {}).items():
        bonded_label_to_id[kind] = {
            str(label): int(tid) for tid, label in id_to_label.items()
        }

    def remap_atom(label: str) -> str:
        if label not in atom_label_to_id:
            raise InputValidationError(
                f"coeff entry label {label!r} has no matching 'lammps_type' kind property "
                "on the structure; the coeff file and the typed structure are inconsistent"
            )
        return str(atom_label_to_id[label])

    def remap_bonded(kind: str, label: str) -> str:
        mapping = bonded_label_to_id.get(kind, {})
        if label not in mapping:
            raise InputValidationError(
                f"coeff entry label {label!r} has no matching '{kind}' type label on the "
                "potential node; the coeff file and the typed structure are inconsistent"
            )
        return str(mapping[label])

    pair_style_args = None
    if getattr(potential, "pair_style", ""):
        pair_style_args = str(potential.pair_style).split()

    # 5-arg angle coeffs carry a Urey-Bradley term -> angle_style charmm, and all
    # angle lines must then be 5-arg (LAMMPS rejects shorter ones under charmm)
    angle_is_charmm = "Angle Coeffs" in sections and any(
        len(line.split()) == 5 for line in sections["Angle Coeffs"]
    )
    # 3-token improper coeffs are harmonic (CHARMM): K chi0 -> improper_style harmonic
    improper_is_harmonic = "Improper Coeffs" in sections and sections["Improper Coeffs"] and all(
        len(line.split()) == 3 for line in sections["Improper Coeffs"]
    )

    def expand_section(section: str) -> list[dict[str, Any]]:
        command, kind, _style = SECTION_TO_COMMAND[section]
        entries = []
        for line in sections.get(section, []):
            tokens = line.split()
            if command == "pair_coeff":
                if len(tokens) == 4:  # PairIJ-style "li lj eps sig"
                    args = [
                        remap_atom(tokens[0]),
                        remap_atom(tokens[1]),
                        tokens[2],
                        tokens[3],
                    ]
                else:  # per-type "li eps sig" -> diagonal; i != j via pair_modify mix
                    args = [
                        remap_atom(tokens[0]),
                        remap_atom(tokens[0]),
                        tokens[1],
                        tokens[2],
                    ]
            else:
                args = [remap_bonded(kind, tokens[0]), *tokens[1:]]
                if command == "angle_coeff" and angle_is_charmm and len(args) < 5:
                    args += ["0", "0"]  # pad UB-less angle to the charmm 5-arg form
            entries.append({"command": command, "args": args})
        return entries

    # Auto-placeholder: the potential file is always written under
    # ``potential_filename``, so when the coeff file carries Pair Coeffs but no
    # pair_coeff references it, insert the placeholder where a user-written one
    # would go (before the first action command, i.e. after read_data) and let
    # the main loop below expand it inline like any referencing command.
    has_pair_section = "Pair Coeffs" in sections or "PairIJ Coeffs" in sections
    pair_references_file = any(
        entry.get("command") == "pair_coeff"
        and potential_filename in (entry.get("args") or [])
        for entry in commands
    )
    if has_pair_section and not pair_references_file:
        species = [str(s) for s in (getattr(potential, "species", None) or [])]
        placeholder = {
            "command": "pair_coeff",
            "args": ["*", "*", potential_filename, *species],
        }
        pos = next(
            (i for i, e in enumerate(commands) if e["command"] in ACTION_COMMANDS),
            len(commands),
        )
        commands = [*commands[:pos], placeholder, *commands[pos:]]

    command_to_section = {
        v[0]: k for k, v in SECTION_TO_COMMAND.items() if k != "PairIJ Coeffs"
    }
    out: list[dict[str, Any]] = []
    referenced: set[str] = set()
    for entry in commands:
        command = entry["command"]
        if command in COEFF_FILE_COMMANDS and potential_filename in entry.get(
            "args", []
        ):
            if command == "pair_coeff":
                section = (
                    "Pair Coeffs" if "Pair Coeffs" in sections else "PairIJ Coeffs"
                )
            else:
                section = command_to_section[command]
            out.extend(expand_section(section))
            referenced.add(command)
        else:
            out.append(entry)

    if "pair_coeff" not in referenced:
        raise InputValidationError(
            f"the potential input carries force-field coeff sections but no "
            f"'Pair Coeffs'/'PairIJ Coeffs' section and no pair_coeff command references "
            f"{potential_filename!r}; the run would have unset pair coeffs — add e.g. "
            f"pair_coeff * * {potential_filename} (with the potential's species)"
        )
    # sections present but never referenced by a user/platform command (e.g. the
    # platform only auto-adds pair_coeff): emit their inline coeff commands before
    # the first action command, so e.g. bond coeffs are set when Bonds exist
    missing = [
        (SECTION_TO_COMMAND[s][0], expand_section(s))
        for s in sections
        if SECTION_TO_COMMAND[s][0] not in referenced
    ]
    if missing:
        insert_at = next(
            (i for i, e in enumerate(out) if e["command"] in ACTION_COMMANDS),
            len(out),
        )
        extra = [e for _cmd, entries in missing for e in entries]
        out = [*out[:insert_at], *extra, *out[insert_at:]]

    # charmm angle style takes 5 args (K theta K_ub r_ub): pad every angle_coeff
    # line to 5 args, including preset-injected literal ones (not only the
    # expanded file lines handled in expand_section)
    if angle_is_charmm:
        for entry in out:
            if entry["command"] == "angle_coeff" and len(entry.get("args") or []) < 5:
                entry["args"] = [*entry["args"], "0", "0"]

    # 5-token dihedral coeff lines carry an explicit 1-4 weight (charmm form).
    # Only a NON-ZERO weight makes LAMMPS require a lj/charmm pair style and
    # special_bonds charmm (the 1-4 nonbonded is then evaluated by the dihedral
    # itself, using the pair style's lj14/coul14 tables). All-zero weights — the
    # OPLS/AMBER convention, where 1-4 nonbonded is handled via special_bonds
    # instead (e.g. 'lj 0 0 0.5 coul 0 0 0.5') — work with ANY pair style, so the
    # preset's special_bonds must be kept in that case.
    dihedral_weighted = any(
        len(line.split()) == 5 and float(line.split()[-1]) != 0.0
        for line in sections.get("Dihedral Coeffs", [])
    )
    if dihedral_weighted:
        sb = next((e for e in out if e["command"] == "special_bonds"), None)
        if sb is None:
            first_coeff = next(
                i for i, e in enumerate(out) if e["command"] in COEFF_FILE_COMMANDS
            )
            out.insert(first_coeff, {"command": "special_bonds", "args": ["charmm"]})
        elif list(sb.get("args") or []) != ["charmm"]:
            sb["args"] = ["charmm"]
        # dihedral_style charmm needs the lj14 tables, i.e. a lj/charmm pair style
        ps = next((e for e in out if e["command"] == "pair_style"), None)
        if ps is not None and not str((ps.get("args") or [""])[0]).startswith("lj/charmm"):
            raise InputValidationError(
                "the potential's Dihedral Coeffs use the charmm weight form, which "
                "requires dihedral_style charmm and therefore a lj/charmm/* pair "
                f"style (got pair_style {ps.get('args')}); use the potential's "
                "pair_style, e.g. 'lj/charmm/coul/long <inner> <outer>'"
            )

    # ensure the style commands exist before the first expanded coeff command
    needed_styles: list[tuple[str, list[str]]] = []
    for section, (_cmd, _kind, style) in SECTION_TO_COMMAND.items():
        if section in sections and style is not None:
            style_cmd, style_args = style
            # 5-arg angle coeffs carry a Urey-Bradley term -> charmm style
            if section == "Angle Coeffs" and angle_is_charmm:
                style_cmd, style_args = "angle_style", ["charmm"]
            # 3-token improper coeffs are harmonic (CHARMM) -> harmonic style
            if section == "Improper Coeffs" and improper_is_harmonic:
                style_cmd, style_args = "improper_style", ["harmonic"]
            existing = next((e for e in out if e["command"] == style_cmd), None)
            if existing is not None:
                # the coeff arity dictates the style: a preset-injected
                # angle_style/improper_style with the wrong arity would make
                # LAMMPS reject the expanded coeff lines -> rewrite it
                if list(existing.get("args") or []) != style_args:
                    existing["args"] = list(style_args)
            else:
                needed_styles.append((style_cmd, style_args))
    if "Pair Coeffs" in sections and pair_style_args is not None:
        if not any(e["command"] == "pair_style" for e in out):
            args = list(pair_style_args)
            if args[0].startswith("lj/charmm") and len(args) == 1:
                args += ["10.0", "12.0"]  # lj/charmm needs inner+outer LJ cutoffs
            elif args[0].startswith("lj/") and len(args) == 1:
                args.append("12.0")  # other lj/* styles need one cutoff
            needed_styles.insert(0, ("pair_style", args))
    if needed_styles:
        first_coeff = next(
            i for i, e in enumerate(out) if e["command"] in COEFF_FILE_COMMANDS
        )
        style_entries = [{"command": cmd, "args": args} for cmd, args in needed_styles]
        out = [*out[:first_coeff], *style_entries, *out[first_coeff:]]
    return out


def avoid_double_integration(commands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the MD integrator fix off the rigid-body groups — and thermostat the
    rigid bodies themselves.

    When a ``fix ... rigid ...`` is present (e.g. the ``rigid/CG`` preset's
    ``fix aiida_rigid all rigid molecule``), an integrator fix on group ``all``
    would time-integrate those atoms twice ("One or more atoms are time
    integrated more than once"). Two things are done instead:

    - an ``nvt``/``npt`` fix on ``all`` is merged into the rigid fix as
      ``rigid/nvt`` / ``rigid/npt`` (LAMMPS's rigid-body thermostat/barostat),
      so rigid bodies are thermostatted too — otherwise, when the rigid groups
      cover every atom (the rigid/CG default ``constraints=['all']``), the
      separate integrator fix lands on an empty ``aiida_mobile`` group and the
      whole system is frozen (constant TotEng/Temp);
    - every other non-rigid fix on ``all`` is rewritten to a generated
      ``aiida_mobile`` group (``all`` minus the rigid groups), as before. When
      the rigid groups are ``all`` itself, ``aiida_mobile`` would be empty, so
      the group and those fixes are dropped entirely.
    """
    rigid_groups: list[str] = []
    for e in commands:
        args = e.get("args") or []
        if (
            e["command"] == "fix"
            and len(args) >= 3
            and str(args[2]).startswith("rigid")
        ):
            rigid_groups.extend(g for g in str(args[1]).split(",") if g)
    if not rigid_groups:
        return commands
    all_rigid = "all" in rigid_groups

    # thermostat/barostat fix on `all` to merge into the rigid fix (first one wins)
    merged_style: str | None = None
    merged_kwargs: list[str] = []
    for e in commands:
        args = e.get("args") or []
        if (
            e["command"] == "fix"
            and len(args) >= 3
            and args[1] == "all"
            and str(args[2]) in ("nvt", "npt")
        ):
            merged_style = str(args[2])
            merged_kwargs = _thermostat_kwargs(args)
            break

    out: list[dict[str, Any]] = []
    group_emitted = False
    for e in commands:
        args = e.get("args") or []
        if e["command"] == "fix" and len(args) >= 3 and str(args[2]).startswith("rigid"):
            if merged_style is not None:
                style = f"rigid/{merged_style}"
                e = {
                    "command": "fix",
                    "args": [args[0], args[1], style, *args[3:], *merged_kwargs],
                }
            out.append(e)
            continue
        if (
            e["command"] == "fix"
            and len(args) >= 3
            and args[1] == "all"
            and not str(args[2]).startswith("rigid")
        ):
            if all_rigid:
                # aiida_mobile would be empty: drop the fix (the rigid/nvt|npt
                # fix above already integrates + thermostats every atom)
                continue
            if not group_emitted:
                out.append(
                    {
                        "command": "group",
                        "args": ["aiida_mobile", "subtract", "all", *rigid_groups],
                    }
                )
                group_emitted = True
            e = {"command": "fix", "args": [args[0], "aiida_mobile", *args[2:]]}
        out.append(e)
    return out


# fix nvt/npt keyword arities: 3-value keywords and 1-value keywords, in the
# order they may appear after the style token
_THERMO_KW_ARITY = {
    "temp": 3,
    "iso": 3,
    "aniso": 3,
    "x": 3,
    "y": 3,
    "z": 3,
    "couple": 1,
    "dilate": 1,
    "mol": 1,
}


def _thermostat_kwargs(args: list) -> list[str]:
    """Extract the thermostat/barostat keyword args (``temp ...``, ``iso ...``,
    ...) from an ``nvt``/``npt`` fix arg list (after id/group/style), preserving
    order, for re-emission on a ``rigid/nvt``/``rigid/npt`` fix."""
    out: list[str] = []
    i = 3
    while i < len(args):
        kw = str(args[i])
        arity = _THERMO_KW_ARITY.get(kw)
        if arity is None:
            i += 1
            continue
        vals = [str(v) for v in args[i + 1 : i + 1 + arity]]
        if len(vals) == arity:
            out.extend([kw, *vals])
        i += 1 + arity
    return out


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
        elif command == "fix" and len(args) >= 5 and args[2] == "reaxff/bonds":
            files.append(args[4])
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


def dump_every_from_commands(commands: list[dict[str, Any]]) -> int | None:
    """The dump rate (every-arg) of the primary dump command, if any.

    ``dump ID group style N file ...`` — N is ``args[3]``. Returns ``None`` when
    there is no dump command or the arg is not a positive integer, so callers
    can fall back to their default rate.
    """
    dump = primary_dump(commands)
    if dump is None or len(dump["args"]) < 4:
        return None
    try:
        every = int(dump["args"][3])
    except (TypeError, ValueError):
        return None
    return every if every > 0 else None
