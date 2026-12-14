"""Filename sanitization and command-line filtering (CWE-78 mitigation).

LAMMPS opens compressed output files (``*.gz`` etc.) through
``popen("gzip ... > \\"<filename>\\"")`` (``src/platform.cpp:1193``), so a
filename containing shell metacharacters is an OS command-injection vector
(CWE-78). Until upstream sanitizes this, the plugin rejects dangerous
characters in every filename argument *before* the input script is rendered.

Rules (per spec §1):

- reject any filename arg containing one of ``" $ ` ; & | < > ^ %``
- reject a leading ``|`` (pipe)
- reject ``..`` path traversal
- additionally, any argument that *looks like* a filename (contains a path
  separator or a file extension) is sanitized even when the schema does not
  mark its position as a filename (e.g. variadic ``pair_coeff`` args)

The LAMMPS command-line parameters ``-mdi``, ``-in`` and ``-pk`` are filtered
from ``settings.additional_cmdline_params`` (the plugin always sets ``-in``
itself, and ``-mdi``/``-pk`` load external code).
"""

from __future__ import annotations

import re

from aiida.common.exceptions import InputValidationError

# Characters that must never appear in a filename passed to LAMMPS.
FORBIDDEN_FILENAME_CHARS = frozenset('" $ ` ; & | < > ^ %')

# Filename-looking argument: contains a path separator or ends with a short
# extension (covers .gz, .dat, .bin, .dump, .lammpstrj, ...). The extension
# must start with a letter so plain numbers like "2.5" are not misdetected.
_FILENAME_LOOK_RE = re.compile(r"[/\\]|\.[A-Za-z][A-Za-z0-9]{0,7}$")

# Command-line flags that load external code or override the input script.
FILTERED_CMDLINE_PARAMS = ("-mdi", "-in", "-pk")


def sanitize_filename(name: str, context: str = "") -> str:
    """Validate a filename argument; raise ``ValidationError`` if dangerous.

    :param name: the filename argument as it will appear in the LAMMPS script
    :param context: description of where the filename appears (for the error)
    """
    label = f" in {context}" if context else ""
    if not isinstance(name, str) or not name:
        raise InputValidationError(f"Empty or non-string filename{label}: {name!r}")
    bad = FORBIDDEN_FILENAME_CHARS.intersection(name)
    if bad:
        raise InputValidationError(
            f"Filename {name!r}{label} contains forbidden shell metacharacter(s) "
            f"{sorted(bad)} (CWE-78 popen injection mitigation)"
        )
    if name.startswith("|"):
        raise InputValidationError(f"Filename {name!r}{label} must not start with '|'")
    if ".." in name.split("/") or ".." in name.split("\\"):
        raise InputValidationError(
            f"Filename {name!r}{label} must not contain '..' path segments"
        )
    return name


def looks_like_filename(arg: str) -> bool:
    """Heuristic: does this argument look like a file path?"""
    return bool(_FILENAME_LOOK_RE.search(arg))


def sanitize_command_args(
    command: str, args: list[str], filename_positions: set[int]
) -> list[str]:
    """Sanitize all filename-like args of one command.

    :param command: LAMMPS command name
    :param args: argument list (without the command name)
    :param filename_positions: arg positions the schema marks as filenames
    """
    sanitized = []
    for pos, arg in enumerate(args):
        if pos in filename_positions or looks_like_filename(arg):
            sanitize_filename(arg, context=f"'{command}' argument {pos}")
        sanitized.append(arg)
    return sanitized


def filter_cmdline_params(params: list[str]) -> list[str]:
    """Drop ``-mdi`` / ``-in`` / ``-pk`` from extra command-line parameters.

    Both the flag token and its value (the next token, when it does not start
    with ``-``) are removed, as well as ``-flag=value`` forms.
    """
    filtered: list[str] = []
    skip_next_value = False
    for token in params:
        if skip_next_value and not token.startswith("-"):
            skip_next_value = False
            continue
        skip_next_value = False
        if any(
            token == flag or token.startswith(flag + "=")
            for flag in FILTERED_CMDLINE_PARAMS
        ):
            if "=" not in token:
                skip_next_value = True
            continue
        filtered.append(token)
    return filtered
