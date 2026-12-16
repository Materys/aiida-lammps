"""Validation pipeline for the v2 ordered command-list input.

Pipeline (§7 of the spec):

1. resolve ``schema_version`` (``settings.schema_version`` takes precedence
   over the top-level ``parameters.schema_version``; default = latest bundled)
2. structural check of the ``commands`` list + per-command schema checks
   (known command, arity, enums, style names against the style families)
3. hard denylist (gated by ``allow_unsafe_commands``)
4. filename sanitization (CWE-78) on all filename args
5. MLIP pair-style gating (``pair_style mliap`` needs ``allow_unsafe_potentials``)

Raises ``aiida.common.exceptions.ValidationError`` / ``InputValidationError``
with a message naming the offending command on any failure.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from aiida.common.exceptions import InputValidationError, ValidationError

from aiida_lammps.validation.denylist import MLIP_PAIR_STYLES, find_denylist_hit
from aiida_lammps.validation.sanitize import sanitize_command_args

SCHEMAS_DIR = Path(__file__).parent / "schemas"

# Position of the style argument for style-selecting commands.
STYLE_ARG_POSITION = {
    "pair_style": 0,
    "bond_style": 0,
    "angle_style": 0,
    "dihedral_style": 0,
    "improper_style": 0,
    "kspace_style": 0,
    "atom_style": 0,
    "region": 1,
    "fix": 2,
    "compute": 2,
    "dump": 2,
}

#: Style-family commands whose group-ID slot (after the ID) may hold a *list*
#: of group names (LAMMPS >= 2021 union semantics, e.g.
#: ``fix f g1 g2 rigid molecule``): the style is the first argument that
#: names a known style of the family, not a fixed position.
MULTI_GROUP_STYLE_COMMANDS = frozenset({"fix", "compute", "dump"})

_VERSION_RE = re.compile(r"^lammps-(?P<version>.+)$")


def available_schema_versions() -> list[str]:
    """Bundled schema versions, e.g. ``['lammps-13Nov2026']``."""
    versions = []
    for path in sorted(SCHEMAS_DIR.glob("lammps-*.json")):
        versions.append(path.stem)
    return versions


def normalize_schema_version(schema_version: str) -> str:
    """Accept ``13Nov2026`` or ``lammps-13Nov2026``; return ``lammps-13Nov2026``."""
    if not isinstance(schema_version, str) or not schema_version:
        raise InputValidationError(f"Invalid schema_version: {schema_version!r}")
    if schema_version.startswith("lammps-"):
        return schema_version
    return f"lammps-{schema_version}"


def default_schema_version() -> str:
    versions = available_schema_versions()
    if not versions:
        raise ValidationError("No bundled LAMMPS schemas found")
    return versions[-1]


def load_schema(schema_version: str) -> dict[str, Any]:
    """Load a bundled schema by version."""
    normalized = normalize_schema_version(schema_version)
    path = SCHEMAS_DIR / f"{normalized}.json"
    if not path.exists():
        raise InputValidationError(
            f"Unknown schema_version {schema_version!r}; available: {available_schema_versions()}"
        )
    with open(path, encoding="utf8") as handle:
        return json.load(handle)


def resolve_schema_version(parameters: dict, settings: dict) -> str:
    """settings.schema_version takes precedence over parameters.schema_version."""
    version = settings.get("schema_version") or parameters.get("schema_version")
    if version is None:
        return default_schema_version()
    return normalize_schema_version(version)


def _normalize_commands(commands: Any) -> list[dict[str, Any]]:
    """Normalize the commands list to ``[{'command': str, 'args': [str, ...]}, ...]``."""
    if not isinstance(commands, list):
        raise InputValidationError(
            f"'commands' must be a list of {{'command', 'args'}} objects, got {type(commands).__name__}"
        )
    normalized = []
    for i, entry in enumerate(commands):
        if isinstance(entry, str):
            parts = entry.split()
            if not parts:
                raise InputValidationError(f"commands[{i}] is an empty string")
            entry = {"command": parts[0], "args": parts[1:]}
        if not isinstance(entry, dict) or "command" not in entry:
            raise InputValidationError(
                f"commands[{i}] must be a dict with a 'command' key, got {entry!r}"
            )
        command = entry["command"]
        if not isinstance(command, str) or not re.fullmatch(
            r"[a-z][a-z_0-9]*", command
        ):
            raise InputValidationError(
                f"commands[{i}]: invalid command name {command!r}"
            )
        args = entry.get("args", [])
        if isinstance(args, str):
            args = args.split()
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise InputValidationError(
                f"commands[{i}] ('{command}'): 'args' must be a list of strings, got {args!r}"
            )
        normalized.append({"command": command, "args": list(args)})
    return normalized


def validate_command_list(
    commands: Any,
    schema: dict[str, Any],
    allow_unsafe_commands: bool = False,
    allow_unsafe_potentials: bool = False,
) -> list[dict[str, Any]]:
    """Validate an ordered command list against a bundled schema.

    :returns: the normalized command list (safe to render)
    :raises InputValidationError: on any validation failure
    """
    normalized = _normalize_commands(commands)
    command_table = schema["commands"]
    style_families = schema["style_families"]

    for i, entry in enumerate(normalized):
        command, args = entry["command"], entry["args"]
        where = f"commands[{i}] ('{command}')"

        schema_entry = command_table.get(command)
        if schema_entry is None:
            raise InputValidationError(
                f"{where}: unknown LAMMPS command {command!r} for schema_version {schema['schema_version']!r}"
            )

        # hard denylist FIRST: security check wins over arity/enum diagnostics
        hit = find_denylist_hit(command, args)
        denylist_overridden = False
        if hit is not None:
            if not allow_unsafe_commands:
                raise InputValidationError(
                    f"{where}: denylisted {hit.kind} {hit.value!r} is not allowed "
                    f"({hit.reason}; evidence: {hit.evidence}). "
                    "Set the 'allow_unsafe_commands' input to True to permit it for this run."
                )
            denylist_overridden = (
                True  # opted in: skip enum/style checks for this command
            )

        # arity
        min_args, max_args = schema_entry["min_args"], schema_entry["max_args"]
        if len(args) < min_args:
            raise InputValidationError(
                f"{where}: too few arguments ({len(args)} < {min_args}); syntax: {schema_entry['syntax']}"
            )
        if max_args is not None and len(args) > max_args:
            raise InputValidationError(
                f"{where}: too many arguments ({len(args)} > {max_args}); syntax: {schema_entry['syntax']}"
            )

        if not denylist_overridden:
            # enums at fixed positions only: positions before the keyword tail
            # (min_args). Enums at/after the tail are keyword placeholders
            # (e.g. `velocity ... create temp seed keyword ...`) and are left
            # to keyword-level validation (LLV2-12).
            for pos_str, allowed in schema_entry.get("enums", {}).items():
                pos = int(pos_str)
                if (
                    pos < len(args)
                    and pos < schema_entry["min_args"]
                    and args[pos] not in allowed
                ):
                    raise InputValidationError(
                        f"{where}: argument {pos} must be one of {allowed}, got {args[pos]!r}"
                    )

            # style names for style-selecting commands
            family = schema_entry.get("style_family")
            if family:
                styles = style_families.get(family, {}).get("styles", {})
                style_pos = STYLE_ARG_POSITION.get(command, 0)
                if command in MULTI_GROUP_STYLE_COMMANDS:
                    # the group-ID slot may hold several group names, so the
                    # style is the first arg naming a known style; fall back
                    # to the fixed position for the error message
                    style_pos = next(
                        (j for j in range(1, len(args)) if args[j] in styles),
                        style_pos,
                    )
                if style_pos < len(args) and args[style_pos] not in styles:
                    raise InputValidationError(
                        f"{where}: unknown {family} style {args[style_pos]!r} "
                        f"({len(styles)} styles known for {schema['schema_version']})"
                    )

        # MLIP pair styles need the separate potentials opt-in
        if (
            command == "pair_style"
            and args
            and args[0] in MLIP_PAIR_STYLES
            and not allow_unsafe_potentials
        ):
            raise InputValidationError(
                f"{where}: pair_style {args[0]!r} loads machine-learning potential model files and requires "
                "the 'allow_unsafe_potentials' input to be True (plus a passing scan verdict)."
            )

        # filename sanitization (CWE-78)
        entry["args"] = sanitize_command_args(
            command, args, set(schema_entry.get("filename_args", []))
        )

    return normalized


def validate_parameters(
    parameters: dict[str, Any],
    settings: dict[str, Any] | None = None,
    allow_unsafe_commands: bool = False,
    allow_unsafe_potentials: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Full validation of the ``parameters`` (and ``settings``) inputs.

    :returns: ``(schema_version, normalized_commands)``
    """
    settings = settings or {}
    if not isinstance(parameters, dict):
        raise InputValidationError(
            "'parameters' must be a Dict node holding 'commands'"
        )
    if "commands" not in parameters:
        raise InputValidationError("'parameters' must contain a 'commands' list")
    schema_version = resolve_schema_version(parameters, settings)
    schema = load_schema(schema_version)
    commands = validate_command_list(
        parameters["commands"],
        schema,
        allow_unsafe_commands=allow_unsafe_commands,
        allow_unsafe_potentials=allow_unsafe_potentials,
    )
    return schema_version, commands
