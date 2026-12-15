#!/usr/bin/env python3
"""Scrape a pinned LAMMPS source checkout and emit a versioned command-list JSON schema.

The schema is generated from the official LAMMPS documentation sources that ship
in the pinned source tree (``doc/src/*.rst`` for commands, arity, enums and
filename arguments) and from the style-registration macros in ``src/**/*.h``
for style families and their ``required_package``.

Usage::

    python tools/scrape_lammps_schema.py --lammps-src /path/to/lammps \
        --output src/aiida_lammps/validation/schemas/lammps-<release>.json

The CI drift job re-runs this against the pinned LAMMPS commit and fails if
the bundled schema would change.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import re
import subprocess
import sys

# The toctree of doc/src/commands_list.rst plus the general-command category
# pages list the command doc pages (one per LAMMPS input-script command). The
# style-family pages (Commands_pair/fix/compute/dump/...) list styles, not
# commands, and are deliberately not used here.
COMMAND_LIST_PAGES = [
    "commands_list.rst",
    "Commands_all.rst",
    "Commands_input.rst",
    "Commands_parse.rst",
    "Commands_structure.rst",
]
# Doc page names that differ from the actual command name.
COMMAND_NAME_FIXUPS = {"kim_commands": "kim"}

# Tokens in a syntax line that mark the start of optional keyword/value tails.
KEYWORD_TOKENS = {"keyword", "keywords", "args", "arg", "value", "values", "..."}

# style family command name -> (macro prefix, file prefix)
STYLE_FAMILIES = {
    "pair_style": ("PairStyle", "pair_"),
    "bond_style": ("BondStyle", "bond_"),
    "angle_style": ("AngleStyle", "angle_"),
    "dihedral_style": ("DihedralStyle", "dihedral_"),
    "improper_style": ("ImproperStyle", "improper_"),
    "kspace_style": ("KSpaceStyle", "kspace_"),
    "fix": ("FixStyle", "fix_"),
    "compute": ("ComputeStyle", "compute_"),
    "dump": ("DumpStyle", "dump_"),
    "region": ("RegionStyle", "region_"),
    "atom_style": ("AtomStyle", "atom_"),
    "integrate_style": ("IntegrateStyle", None),
    "minimize_style": ("MinimizeStyle", None),
    "comm_style": ("CommStyle", None),
    "neighbor_style": ("NeighborStyle", None),
    "neigh_modify_style": (None, None),  # not a style command; placeholder
}
STYLE_FAMILIES.pop("neigh_modify_style")

# Commands that are style commands: the first arg selects a style from the family.
STYLE_COMMANDS = {
    "run_style": "integrate_style",
    "min_style": "minimize_style",
    "pair_style": "pair_style",
    "bond_style": "bond_style",
    "angle_style": "angle_style",
    "dihedral_style": "dihedral_style",
    "improper_style": "improper_style",
    "kspace_style": "kspace_style",
    "fix": "fix",
    "compute": "compute",
    "dump": "dump",
    "region": "region",
    "atom_style": "atom_style",
}

DOC_ENTRY_RE = re.compile(r":doc:`([^`<]+?)\s*<([^>]+)>`")
# \b is required: without it "PairStyle(" also matches "NPairStyle("
# (neighbor-list styles), polluting the pair_style family with half/full/skip/...
STYLE_MACRO_RE_TMPL = r"\b{macro}\(\s*([^,)]+)\s*,"
SYNTAX_BLOCK_RE = re.compile(
    r"^Syntax\s*\n[-\"']+\s*\n\n\.\. code-block:: LAMMPS\n\n((?:   .*\n|\n)+)",
    re.MULTILINE,
)
# ``* arg = *a* or *b* or *c*`` enum declaration lines in command docs
ENUM_LINE_RE = re.compile(r"^\* ([\w\-/]+) = (.+)$", re.MULTILINE)
ENUM_ITEM_RE = re.compile(r"\*([^*\n]+)\*")
# ``* arg = ... file ...`` marks a filename argument
FILENAME_HINT_RE = re.compile(r"\b(file|filename|path|directory)\b", re.IGNORECASE)


def git_commit(src: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(src), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def lammps_version(src: Path) -> str:
    version_h = src / "src" / "version.h"
    if version_h.exists():
        m = re.search(r'#define\s+LAMMPS_VERSION\s+"([^"]+)"', version_h.read_text())
        if m:
            return m.group(1)
    return "unknown"


def scrape_commands(doc_src: Path) -> list[str]:
    """All command names from the command-list doc pages."""
    commands: set[str] = set()
    for page in COMMAND_LIST_PAGES:
        path = doc_src / page
        if not path.exists():
            continue
        text = path.read_text()
        # toctree entries (commands_list.rst): three-space indented names
        for m in re.finditer(r"^   ([a-z_0-9]+)\s*$", text, re.MULTILINE):
            page_name = m.group(1)
            commands.add(COMMAND_NAME_FIXUPS.get(page_name, page_name))
        # category pages: :doc:`label <target>` entries
        for _label, target in DOC_ENTRY_RE.findall(text):
            target = target.strip()
            if re.fullmatch(r"[a-z_0-9]+", target):
                commands.add(COMMAND_NAME_FIXUPS.get(target, target))
    return sorted(commands)


def parse_command_doc(path: Path) -> dict:
    """Parse one command's .rst for syntax alternatives, arg enums, filename args."""
    text = path.read_text(encoding="utf8", errors="replace")
    info: dict = {
        "syntax": [],
        "min_args": 0,
        "max_args": None,
        "enums": {},
        "filename_args": [],
    }
    m = SYNTAX_BLOCK_RE.search(text)
    syntax_lines: list[list[str]] = []
    if m:
        for line in m.group(1).splitlines():
            line = line.strip()
            if line:
                syntax_lines.append(line.split())
                info["syntax"].append(line)
    if not syntax_lines:
        return info

    # drop the command name itself (first token) from arity/position accounting
    syntax_lines = [tokens[1:] for tokens in syntax_lines if tokens]

    def required_count(tokens: list[str]) -> int:
        """Number of leading required args: up to the first optional tail.

        A tail starts at the first token that is a keyword placeholder
        (``keyword``/``values``/...), or at the first token of a trailing
        variadic run (``attribute1 attribute2 ...``).
        """
        n = len(tokens)
        for i, tok in enumerate(tokens):
            if tok in KEYWORD_TOKENS or tok.endswith("..."):
                # walk back over attribute-like tokens (e.g. attribute1) that
                # belong to the variadic run rather than to the fixed prefix
                j = i
                while j > 0 and re.fullmatch(r"[a-z_\-]+\d+", tokens[j - 1]):
                    j -= 1
                return j
        return n

    def arity(tokens: list[str]) -> tuple[int, int | None]:
        variadic = any(t.endswith("...") or t in KEYWORD_TOKENS for t in tokens)
        return required_count(tokens), (None if variadic else len(tokens))

    arities = [arity(t) for t in syntax_lines]
    info["min_args"] = min(a[0] for a in arities)
    maxes = [a[1] for a in arities if a[1] is not None]
    if any(a[1] is None for a in arities):
        info["max_args"] = None
    elif maxes:
        info["max_args"] = max(maxes)

    first_syntax = syntax_lines[0]
    # enum declarations: ``* arg = *a* or *b*`` — arg position from first syntax line
    for argname, value in ENUM_LINE_RE.findall(text):
        items = [i.strip() for i in ENUM_ITEM_RE.findall(value)]
        if len(items) >= 2 and argname in first_syntax:
            pos = first_syntax.index(argname)
            info["enums"][str(pos)] = sorted(set(items))
        # filename detection
        if FILENAME_HINT_RE.search(value) and argname in first_syntax:
            pos = first_syntax.index(argname)
            if pos not in info["filename_args"]:
                info["filename_args"].append(pos)
    return info


def scrape_styles(lammps_src: Path) -> dict:
    """Style families from src/**/*.h registration macros; package = parent dir."""
    families: dict[str, dict] = {}
    src_dir = lammps_src / "src"
    for family, (macro, _prefix) in STYLE_FAMILIES.items():
        if macro is None:
            continue
        styles: dict[str, dict] = {}
        pattern = re.compile(STYLE_MACRO_RE_TMPL.format(macro=macro))
        for header in sorted(src_dir.rglob("*.h")):
            try:
                text = header.read_text(encoding="utf8", errors="replace")
            except OSError:
                continue
            for m in pattern.finditer(text):
                style = m.group(1).strip().strip('"')
                if not style:
                    continue
                pkg = header.parent.name if header.parent != src_dir else None
                # skip accelerated variants (file lives in GPU/INTEL/KOKKOS/OPENMP/OPT dirs)
                if pkg in ("GPU", "INTEL", "KOKKOS", "OPENMP", "OPT"):
                    prev = styles.get(style)
                    if prev is not None and prev.get("required_package") is None:
                        continue
                    acc = {
                        "GPU": "g",
                        "INTEL": "i",
                        "KOKKOS": "k",
                        "OPENMP": "o",
                        "OPT": "t",
                    }.get(pkg, "")
                    if acc:
                        prev_acc = styles.setdefault(
                            style, {"required_package": None, "accelerated": ""}
                        )
                        if acc not in prev_acc["accelerated"]:
                            prev_acc["accelerated"] += acc
                    continue
                entry = styles.setdefault(style, {"required_package": pkg})
                entry.setdefault("accelerated", "")
        families[family] = {
            "command": family if family in STYLE_COMMANDS else None,
            "styles": dict(sorted(styles.items())),
        }
    return families


def build_schema(lammps_src: Path, release: str) -> dict:
    doc_src = lammps_src / "doc" / "src"
    commands = scrape_commands(doc_src)
    page_fixups = {v: k for k, v in COMMAND_NAME_FIXUPS.items()}
    command_table: dict[str, dict] = {}
    for cmd in commands:
        entry = parse_command_doc(doc_src / f"{page_fixups.get(cmd, cmd)}.rst")
        entry["command"] = cmd
        if cmd in STYLE_COMMANDS:
            entry["style_family"] = STYLE_COMMANDS[cmd]
        command_table[cmd] = entry

    schema = {
        "schema_version": f"lammps-{release}",
        "lammps_release": lammps_version(lammps_src),
        "generated_from": f"lammps source tree @ {git_commit(lammps_src)}",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "style_commands": STYLE_COMMANDS,
        "commands": command_table,
        "style_families": scrape_styles(lammps_src),
    }
    return schema


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lammps-src",
        type=Path,
        required=True,
        help="Path to the pinned LAMMPS source checkout",
    )
    parser.add_argument(
        "--release",
        default=None,
        help="Release slug for schema_version (default: from version.h)",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Where to write the JSON schema"
    )
    args = parser.parse_args(argv)

    release = args.release or lammps_version(args.lammps_src)
    # release slug: strip spaces, e.g. "13 Nov 2026" -> "13Nov2026"
    release_slug = re.sub(r"\s+", "", release)
    schema = build_schema(args.lammps_src, release_slug)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )
    n_cmds = len(schema["commands"])
    n_styles = sum(len(f["styles"]) for f in schema["style_families"].values())
    print(
        f"Wrote {args.output}: {n_cmds} commands, {n_styles} styles, schema_version={schema['schema_version']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
