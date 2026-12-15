"""Validate hooks for the bundled system presets.

Bundled JSON presets cannot carry code, so they reference a hook through the
dotted-path ``validate`` key, resolved with :mod:`importlib` in
:func:`aiida_lammps.validation.presets.SystemPreset.from_spec`
(e.g. ``"aiida_lammps.validation.presets._hooks.validate_reactive"``).

The hook signature is fixed by
:func:`aiida_lammps.validation.presets.validate_preset_inputs`::

    hook(preset, system, structure, potential, commands) -> str | None

- ``preset``: the resolved :class:`SystemPreset`;
- ``system``: the ``system`` Dict contents (or ``None``);
- ``structure``: the ``structure`` input node (or ``None``);
- ``potential``: the ``potential`` input node (or ``None`` when the run uses
  inline ``pair_coeff`` parameters);
- ``commands``: the *augmented* (preset injections applied) and validated
  command list.

The hook may return an error string (raised as ``InputValidationError`` by
the caller), return ``None``, or raise itself. Note that the hook does **not**
receive the ``potential_control`` input -- see :func:`validate_reactive` for
how presence of the ReaxFF control file is enforced.
"""

from __future__ import annotations

from typing import Any


def _style_matches(style: str, rules: tuple[str, ...]) -> bool:
    """A pair style matches a rule on equality or as a ``rule/...`` prefix."""
    return any(
        style == rule or style.startswith((rule + "/", rule + " ")) for rule in rules
    )


def validate_reactive(
    preset: Any,
    system: dict[str, Any] | None,
    structure: Any,
    potential: Any,
    commands: list[dict[str, Any]] | None,
) -> str | None:
    """Validate hook of the bundled ``reactive`` (ReaxFF) preset.

    Checks the preset-vs-potential consistency that the declarative fields
    cannot express on their own:

    1. an MLIP potential (``is_mlip``) is never a ReaxFF potential;
    2. the ``potential`` node's declared ``pair_style`` must be in the preset's
       ``pair_style_allow`` list (the preset injects ``pair_style reaxff
       ...``, so the *effective* pair style of the rendered run is always
       reaxff -- a potential declaring e.g. ``lj/cut`` would be silently
       misused by the injected ``pair_coeff * * <ffield> <species>``);
    3. the injected ``pair_coeff * * <ffield> <species>`` references the
       ffield file, which ``prepare_for_submission`` writes only when a
       ``potential`` input exists -- give a clear error when it does not.

    Control-file (``potential_control``) enforcement
    ------------------------------------------------
    The hook signature is fixed by the registry and does not include the
    ``potential_control`` input, so its presence cannot be tested here
    directly. It is enforced in two complementary ways:

    - ``potential_control`` given without ``potential``: rejected with a
      clear ``InputValidationError`` by
      ``LammpsBaseCalculation.prepare_for_submission`` ("'potential_control'
      was given but no 'potential' input ...").
    - ``potential`` given without ``potential_control`` (the reverse): the
      preset always injects ``pair_style reaxff {control_filename}`` -- the
      first argument of ``pair_style reaxff`` is the control file *cfile*
      (``doc/src/pair_reaxff.rst``; LAMMPS would accept ``NULL``, but the
      preset deliberately references the file) -- and the calculation writes
      ``potential_control.dat`` only when the ``potential_control`` input is
      present. A run that omits ``potential_control`` therefore fails at LAMMPS
      time with LAMMPS' own "Cannot open ReaxFF control file" error. This
      accepted-and-documented behavior is the simplest correct one available to
      a hook that cannot see the input port (the alternative -- a mirrored
      ``system`` field -- would only restate what the port already says).

    :returns: an error message string, or ``None`` when the inputs are valid.
    """
    commands = commands or []
    allowed = tuple(preset.pair_style_allow or ())

    # 1) MLIP model files are never ReaxFF potentials.
    if potential is not None and getattr(potential, "is_mlip", False):
        return (
            f"system preset {preset.name!r} is for ReaxFF reactive runs and requires "
            f"pair_style in {list(allowed)}, but the 'potential' input is an MLIP model file "
            f"(is_mlip true, pair_style {getattr(potential, 'pair_style', '')!r}); MLIP "
            "potentials are not allowed with the reactive preset"
        )

    # 2) The potential's declared pair style must be an allowed one.
    if potential is not None and allowed:
        tokens = (getattr(potential, "pair_style", "") or "").split()
        style = tokens[0] if tokens else None
        if style is not None and not _style_matches(style, allowed):
            return (
                f"system preset {preset.name!r} requires pair_style in {list(allowed)} "
                f"but the 'potential' input declares pair_style {style!r}; pass the ReaxFF "
                "ffield as 'potential' (pair_style 'reaxff', with the control file as "
                "'potential_control') or choose a preset matching the potential"
            )

    # 3) The injected pair_coeff references the ffield file; without a
    #    'potential' input that file is never written. Lazy import: the
    #    calculation module imports this package, so importing it at module
    #    level would be circular.
    from aiida_lammps.calculations.base import (
        POTENTIAL_CONTROL_FILENAME,
        POTENTIAL_FILENAME,
    )

    references_ffield = any(
        entry.get("command") == "pair_coeff"
        and POTENTIAL_FILENAME in (entry.get("args") or [])
        for entry in commands
    )
    if potential is None and references_ffield:
        return (
            f"system preset {preset.name!r} injects 'pair_coeff * * {POTENTIAL_FILENAME} ...' "
            "which needs the ReaxFF ffield file, but no 'potential' input was given; pass the "
            "ffield as a LammpsPotentialData 'potential' input (and the ReaxFF control file "
            f"as 'potential_control', written as {POTENTIAL_CONTROL_FILENAME})"
        )

    return None
