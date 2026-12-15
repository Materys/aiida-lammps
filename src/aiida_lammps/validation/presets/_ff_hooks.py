"""Validate hook for the bundled ``forcefield`` system preset.

Bundled JSON presets cannot carry code, so ``forcefield.json`` references this
hook through the dotted-path ``validate`` key (resolved with :mod:`importlib`
in :func:`aiida_lammps.validation.presets.SystemPreset.from_spec`). The hook
signature is fixed by
:func:`aiida_lammps.validation.presets.validate_preset_inputs`::

    hook(preset, system, structure, potential, commands) -> str | None

The hook may return an error string (raised as ``InputValidationError`` by the
caller), return ``None``, or raise itself.

``potential_control`` visibility
----------------------------------
The hook signature does **not** include the ``potential_control`` input, so
its presence cannot be tested here. That is acceptable for the ``forcefield``
preset: ``potential_control`` is only meaningful for ReaxFF runs (the
``reactive`` preset, whose injected ``pair_style reaxff <cfile>`` references the
control file -- see :func:`aiida_lammps.validation.presets._hooks.validate_reactive`
for the full discussion). For ``forcefield`` a ``potential_control`` input is
simply ignored by the injected commands (no command references
``potential_control.dat``); ``LammpsBaseCalculation.prepare_for_submission``
still rejects ``potential_control`` given *without* a ``potential`` input, and
writes ``potential_control.dat`` when both are given. No additional check is
possible from inside the hook, which is why this is documented here instead of
enforced.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

# Pair-style rules of classical force fields usable with ``atom_style full``
# (fixed partial charges in the data-file q column + a long-range Coulomb
# kspace solver): the CHARMM / OPLS-AA / AMBER LJ+Coulomb combinations, the
# CLASS2 family, and the plain Coulomb/Buck/Born/Morse styles. A rule matches
# on equality or as a ``rule/...`` prefix, so accelerator suffixes
# (``/omp``, ``/gpu``, ``/kk``, ...) of the bundled schema styles are covered.
_CLASSIC_FF_PAIR_STYLE_RULES = (
    "lj/charmm",
    "lj/charmmfsw",
    "lj/class2",
    "lj/cut/coul",
    "lj/long/coul",
    "lj/sdk/coul",
    "lj/gromacs/coul",
    "lj/spica/coul",
    "lj/expand/coul",
    "buck/coul",
    "buck/long/coul",
    "born/coul",
    "coul/long",
    "coul/cut",
    "buck",
    "born",
    "morse",
)


def _style_matches(style: str, rules: tuple[str, ...]) -> bool:
    """A pair style matches a rule on equality or as a ``rule/...`` prefix."""
    return any(
        style == rule or style.startswith(rule + "/") for rule in rules
    )


@lru_cache(maxsize=1)
def _special_bonds_keywords() -> frozenset[str]:
    """The ``special_bonds`` keyword enums of the bundled default schema.

    ``validate_command_list`` only enforces enums at positions below the
    command's ``min_args`` tail, and ``special_bonds`` has ``min_args: 0``, so
    the keyword is *not* enum-checked there -- the preset hook checks the
    ``special_bonds`` system field against this set instead.
    """
    from aiida_lammps.validation.validator import (
        default_schema_version,
        load_schema,
    )

    schema = load_schema(default_schema_version())
    entry = schema["commands"].get("special_bonds", {})
    keywords = entry.get("enums", {}).get("0", [])
    return frozenset(keywords)


def validate_forcefield(
    preset: Any,
    system: dict[str, Any] | None,
    structure: Any,
    potential: Any,
    commands: list[dict[str, Any]] | None,
) -> str | None:
    """Validate hook of the bundled ``forcefield`` preset.

    Checks the preset-vs-potential consistency that the declarative fields
    cannot express on their own:

    1. the optional ``special_bonds`` system field must be one of the
       ``special_bonds`` keyword enums of the bundled schema (``charmm`` and
       ``amber`` among them) -- the default ``charmm`` comes from the preset's
       ``field_defaults`` and lands in the ``{system_special_bonds}``
       injection context key;
    2. an MLIP model file (``potential.is_mlip``) is never a classical force
       field -- the preset renders charges into the data file and injects
       ``kspace_style pppm``, which an MLIP potential cannot use (the
       ``pair_style_deny: ["mliap"]`` declarative check fires first when the
       effective pair style is mliap; this check catches MLIP potentials
       regardless of how their pair style is declared);
    3. a ``potential`` whose declared ``pair_style`` is not a classical
       force-field style (and whose ``model_family`` is not ``forcefield``, the
       family ``lammps.typing`` stamps on its FF potential nodes) is rejected,
       because the preset's ``atom_style full`` + q column + ``pair_modify``/
       ``kspace_style pppm`` setup assumes a charge-carrying FF potential.

    The ``requires_bonds`` / ``requires_typed`` structure checks are declarative
    (enforced by :func:`validate_preset_inputs` itself) and are not repeated
    here. The ``potential_control`` input cannot be seen by this hook -- see the
    module docstring.

    :returns: an error message string, or ``None`` when the inputs are valid.
    """
    system = system or {}
    commands = commands or []

    # 1) special_bonds field value must be a bundled-schema keyword.
    if "special_bonds" in system:
        value = system["special_bonds"]
        allowed = _special_bonds_keywords()
        if value not in allowed:
            return (
                f"system preset {preset.name!r}: field 'special_bonds' must be one of "
                f"{sorted(allowed)} (the 'special_bonds' keyword enums of the bundled schema), "
                f"got {value!r}"
            )

    if potential is not None:
        pair_style = getattr(potential, "pair_style", "") or ""
        model_family = (getattr(potential, "model_family", "") or "").lower()

        # 2) MLIP model files are never classical force fields.
        if getattr(potential, "is_mlip", False):
            return (
                f"system preset {preset.name!r} is a classical force-field preset "
                f"(atom_style full with charges in the data file, kspace_style pppm) and "
                f"cannot run with an MLIP model file: the 'potential' input has is_mlip true "
                f"(pair_style {pair_style!r}, model_family {model_family!r}); use the 'mlip' "
                "preset for MLIP potentials, or pass a classical force-field potential "
                "(e.g. pair_style lj/charmm/coul/long) with this preset"
            )

        # 3) The potential's declared pair style must be a classic FF style
        #    (cheap determination: the style token + the model family).
        tokens = pair_style.split()
        style = tokens[0] if tokens else None
        if (
            style is not None
            and model_family != "forcefield"
            and not _style_matches(style, _CLASSIC_FF_PAIR_STYLE_RULES)
        ):
            return (
                f"system preset {preset.name!r} needs a classical force-field potential "
                f"(pair_style in the CHARMM/OPLS/AMBER/CLASS2 families, e.g. "
                f"lj/charmm/coul/long or lj/cut/coul/long, or a potential node with "
                f"model_family 'forcefield' as produced by 'lammps.typing'), but the "
                f"'potential' input declares pair_style {style!r}; choose the preset "
                f"matching the potential (e.g. 'reactive' for reaxff, 'mlip' for MLIP)"
            )

    return None
