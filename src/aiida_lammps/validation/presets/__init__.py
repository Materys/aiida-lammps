"""System-preset registry for the v2 ``lammps.base`` calculation.

A *system preset* is a declarative table entry describing how a system should be
initialized (required/optional ``system`` input fields, ``atom_style``,
potential constraints, and commands to inject into the setup prefix of the
command list). Presets come from two sources, merged by :func:`load_presets`:

- **bundled**: JSON files next to this module (``*.json``), in the same style as
  the bundled versioned command schemas in ``validation/schemas/``);
- **third-party**: entry points in the ``aiida_lammps.system_presets`` group
  (declared in ``pyproject.toml``). An entry point must load to a mapping with
  the same keys as a bundled JSON preset; a ``validate`` callable hook is also
  accepted for entry-point presets.

The base calculation resolves the optional ``system`` input through
:func:`resolve_system` and injects the preset's commands with
:func:`augment_commands` *before* command-list validation (in both the namespace
validator and ``prepare_for_submission``), so injected commands pass through
the same schema, denylist and filename-sanitization pipeline as user commands.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import importlib
import importlib.metadata
import json
from pathlib import Path
import re
from typing import Any

from aiida.common.exceptions import InputValidationError, ValidationError

from aiida_lammps.topology import MOLECULE_IDS_ARRAY, infer_molecules
from aiida_lammps.validation.renderer import (
    MOLECULE_GROUP_PREFIX,
    _setup_prefix_len,
    molecule_group_name,
)
from aiida_lammps.validation.validator import _normalize_commands

#: Entry-point group third-party packages use to register system presets.
ENTRY_POINT_GROUP = "aiida_lammps.system_presets"

#: Commands LAMMPS accepts many times in one input script (besides ``fix``):
#: coefficient lines for different type pairs/ids coexist.
_MULTI_INSTANCE_COMMANDS = frozenset(
    {
        "pair_coeff",
        "bond_coeff",
        "angle_coeff",
        "dihedral_coeff",
        "improper_coeff",
    }
)

#: Directory holding the bundled declarative preset table (``*.json``).
PRESETS_DIR = Path(__file__).parent

#: Keys a preset spec (bundled JSON or entry point) may declare.
_SPEC_KEYS = frozenset(
    {
        "name",
        "description",
        "required_fields",
        "optional_fields",
        "atom_style",
        "pair_style_allow",
        "pair_style_deny",
        "is_mlip",
        "requires_bonds",
        "requires_typed",
        "requires_ports",
        "default_force_field",
        "command_injections",
        "validate",
        "context_hook",
        "field_defaults",
    }
)


@dataclass(frozen=True)
class CommandInjection:
    """One command a preset injects into the setup prefix of the command list."""

    command: str
    args: tuple[str, ...] = ()

    def render(self) -> str:
        """The command as it will appear on one input-script line."""
        return " ".join([self.command, *self.args])


@dataclass(frozen=True)
class SystemPreset:
    """A resolved system preset (bundled or entry-point)."""

    name: str
    description: str = ""
    required_fields: tuple[str, ...] = ()
    optional_fields: tuple[str, ...] = ()
    atom_style: str | None = None
    pair_style_allow: tuple[str, ...] | None = None
    pair_style_deny: tuple[str, ...] = ()
    is_mlip: bool = False
    requires_bonds: bool = False
    requires_typed: bool = False
    requires_ports: tuple[str, ...] = ()
    default_force_field: str | None = None
    command_injections: tuple[CommandInjection, ...] = ()
    validate_hook: Callable[..., Any] | None = None
    context_hook: Callable[..., Any] | None = None
    field_defaults: Mapping[str, Any] = field(default_factory=dict)
    source: str = "bundled"

    @property
    def allowed_fields(self) -> tuple[str, ...]:
        """Fields accepted in the ``system`` dict: ``preset`` plus the preset's fields."""
        return ("preset", *self.required_fields, *self.optional_fields)

    @classmethod
    def from_spec(
        cls, name: str, spec: Mapping[str, Any], source: str = "bundled"
    ) -> SystemPreset:
        """Build a preset from a declarative spec mapping (JSON dict or entry point)."""
        if not isinstance(spec, Mapping):
            raise ValidationError(
                f"System preset {name!r} ({source}) must be a mapping, got {type(spec).__name__}"
            )
        unknown = sorted(set(spec) - _SPEC_KEYS)
        if unknown:
            raise ValidationError(
                f"System preset {name!r} ({source}) declares unknown key(s) {unknown}; "
                f"known keys: {sorted(_SPEC_KEYS)}"
            )

        def _str_tuple(key: str) -> tuple[str, ...]:
            value = spec.get(key, [])
            if not isinstance(value, list) or not all(
                isinstance(v, str) for v in value
            ):
                raise ValidationError(
                    f"System preset {name!r} ({source}): {key!r} must be a list of strings, got {value!r}"
                )
            return tuple(value)

        atom_style = spec.get("atom_style")
        if atom_style is not None and not isinstance(atom_style, str):
            raise ValidationError(
                f"System preset {name!r} ({source}): 'atom_style' must be a string or null, got {atom_style!r}"
            )

        default_force_field = spec.get("default_force_field")
        if default_force_field is not None and not isinstance(default_force_field, str):
            raise ValidationError(
                f"System preset {name!r} ({source}): 'default_force_field' must be a string or null, got {default_force_field!r}"
            )

        allow = spec.get("pair_style_allow")
        if allow is not None and (
            not isinstance(allow, list) or not all(isinstance(v, str) for v in allow)
        ):
            raise ValidationError(
                f"System preset {name!r} ({source}): 'pair_style_allow' must be a list of strings or null, got {allow!r}"
            )

        raw_injections = spec.get("command_injections", [])
        if not isinstance(raw_injections, list):
            raise ValidationError(
                f"System preset {name!r} ({source}): 'command_injections' must be a list, got {raw_injections!r}"
            )
        injections: list[CommandInjection] = []
        for i, inj in enumerate(raw_injections):
            if not isinstance(inj, Mapping) or not isinstance(inj.get("command"), str):
                raise ValidationError(
                    f"System preset {name!r} ({source}): command_injections[{i}] must be a mapping "
                    f"with a string 'command' key, got {inj!r}"
                )
            args = inj.get("args", [])
            if isinstance(args, str):
                args = args.split()
            if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
                raise ValidationError(
                    f"System preset {name!r} ({source}): command_injections[{i}] 'args' must be a "
                    f"list of strings, got {args!r}"
                )
            injections.append(CommandInjection(inj["command"], tuple(args)))

        field_defaults = spec.get("field_defaults", {})
        if not isinstance(field_defaults, Mapping) or not all(
            isinstance(k, str) for k in field_defaults
        ):
            raise ValidationError(
                f"System preset {name!r} ({source}): 'field_defaults' must be a mapping "
                f"of field name to default value, got {field_defaults!r}"
            )

        def _resolve_hook(key: str) -> Callable[..., Any] | None:
            hook = spec.get(key)
            if isinstance(hook, str):
                # bundled JSON presets reference the hook by dotted path
                module_path, _, attr = hook.rpartition(".")
                try:
                    hook = getattr(importlib.import_module(module_path), attr)
                except (ImportError, AttributeError) as exc:
                    raise ValidationError(
                        f"System preset {name!r} ({source}): cannot resolve {key!r} dotted path "
                        f"{hook!r}: {exc}"
                    ) from exc
            if hook is not None and not callable(hook):
                raise ValidationError(
                    f"System preset {name!r} ({source}): {key!r} must be callable, a dotted "
                    f"path string, or null, got {hook!r}"
                )
            return hook

        validate_hook = _resolve_hook("validate")
        context_hook = _resolve_hook("context_hook")

        return cls(
            name=name,
            description=str(spec.get("description", "")),
            required_fields=_str_tuple("required_fields"),
            optional_fields=_str_tuple("optional_fields"),
            atom_style=atom_style,
            pair_style_allow=tuple(allow) if allow is not None else None,
            pair_style_deny=_str_tuple("pair_style_deny"),
            is_mlip=bool(spec.get("is_mlip", False)),
            requires_bonds=bool(spec.get("requires_bonds", False)),
            requires_typed=bool(spec.get("requires_typed", False)),
            requires_ports=_str_tuple("requires_ports"),
            default_force_field=default_force_field,
            command_injections=tuple(injections),
            validate_hook=validate_hook,
            context_hook=context_hook,
            field_defaults=dict(field_defaults),
            source=source,
        )


def _iter_entry_point_specs():
    """Yield ``(name, spec, source)`` for every entry point in the group."""
    for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        try:
            spec = ep.load()
        except Exception as exc:
            raise ValidationError(
                f"Could not load system preset entry point {ep.name!r} ({ep.value!r}): {exc}"
            ) from exc
        name = spec.get("name") if isinstance(spec, Mapping) else None
        yield (str(name) if name else ep.name), spec, f"entry-point:{ep.name}"


def load_presets() -> dict[str, SystemPreset]:
    """All registered presets: bundled JSON table plus the entry-point group.

    Entry-point presets are merged after the bundled ones (a third-party preset
    may override a bundled name).
    """
    presets: dict[str, SystemPreset] = {}
    for path in sorted(PRESETS_DIR.glob("*.json")):
        with open(path, encoding="utf8") as handle:
            spec = json.load(handle)
        if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
            raise ValidationError(
                f"Bundled system preset {path.name} must be a JSON object with a string 'name' key"
            )
        name = spec["name"]
        presets[name] = SystemPreset.from_spec(
            name, spec, source=f"bundled:{path.name}"
        )
    for name, spec, source in _iter_entry_point_specs():
        presets[name] = SystemPreset.from_spec(name, spec, source=source)
    return presets


def available_presets() -> dict[str, SystemPreset]:
    """Mapping of preset name -> :class:`SystemPreset` (bundled + entry points)."""
    return load_presets()


def get_preset(name: str) -> SystemPreset:
    """Look up a preset by name.

    :raises InputValidationError: unknown name, listing the available presets.
    """
    all_presets = load_presets()
    try:
        return all_presets[name]
    except KeyError:
        raise InputValidationError(
            f"Unknown system preset {name!r}; available presets: {', '.join(sorted(all_presets))}"
        ) from None


def resolve_system(system: Any) -> SystemPreset:
    """Resolve and field-validate the ``system`` input dict.

    Checks that ``system`` is a mapping with a string ``preset`` key, that the
    preset exists, and that no unknown fields are given (unknown field -> error
    listing the preset's allowed fields; missing required field -> error).

    :raises InputValidationError: on any resolution/field failure.
    """
    if not isinstance(system, Mapping):
        raise InputValidationError(
            f"'system' must be a dict with a 'preset' key, e.g. {{'preset': 'atomic'}}; got {system!r}"
        )
    if "preset" not in system:
        raise InputValidationError(
            f"'system' must contain a 'preset' key naming the system preset, "
            f"e.g. {{'preset': 'atomic'}}; got keys {sorted(system)}"
        )
    name = system["preset"]
    if not isinstance(name, str) or not name:
        raise InputValidationError(
            f"Invalid 'preset' in 'system', must be a non-empty string, got {name!r}"
        )
    preset = get_preset(name)
    allowed = set(preset.allowed_fields)
    unknown = sorted(str(k) for k in system if k not in allowed)
    if unknown:
        raise InputValidationError(
            f"Unknown field(s) {unknown} in 'system' for preset {name!r}; "
            f"allowed fields for preset {name!r}: {list(preset.allowed_fields)}"
        )
    missing = sorted(f for f in preset.required_fields if f not in system)
    if missing:
        raise InputValidationError(
            f"system preset {name!r} requires field(s) {missing} in 'system'; "
            f"allowed fields for preset {name!r}: {list(preset.allowed_fields)}"
        )
    return preset


_WHOLE_PLACEHOLDER_RE = re.compile(r"^\{([a-z_][a-z_0-9]*)\}$")


def resolve_injection_args(
    args: tuple[str, ...], context: Mapping[str, Any] | None, preset_name: str
) -> list[str]:
    """Expand ``{placeholder}`` tokens in injection args against the runtime context.

    A whole-arg placeholder ``{key}`` whose context value is a list/tuple expands
    into multiple args (e.g. ``{species}`` -> one arg per element); any other
    occurrence is replaced by the string form of the value. Unknown keys raise.
    """
    context = context or {}
    out: list[str] = []
    for arg in args:
        whole = _WHOLE_PLACEHOLDER_RE.match(arg)
        if whole:
            key = whole.group(1)
            if key not in context:
                raise InputValidationError(
                    f"system preset {preset_name!r}: injection arg {arg!r} needs context key "
                    f"{key!r}, which is not provided; available: {sorted(context)}"
                )
            value = context[key]
            if isinstance(value, list | tuple):
                if value and all(
                    isinstance(v, list | tuple) and len(v) == 2 for v in value
                ):
                    # a list of (id, label) pairs (e.g. atom_type_labels)
                    # flattens into separate args: [1, "CT"], [2, "HC"] -> 1 CT 2 HC
                    for pair in value:
                        out.extend(str(v) for v in pair)
                else:
                    out.extend(str(v) for v in value)
            else:
                out.append(str(value))
        elif "{" in arg:
            flat = {
                k: (
                    " ".join(str(v) for v in val)
                    if isinstance(val, list | tuple)
                    else str(val)
                )
                for k, val in context.items()
            }
            try:
                out.append(arg.format(**flat))
            except KeyError as exc:
                raise InputValidationError(
                    f"system preset {preset_name!r}: injection arg {arg!r} needs context key "
                    f"{exc.args[0]!r}, which is not provided; available: {sorted(context)}"
                ) from exc
        else:
            out.append(arg)
    return out


def augment_commands(
    commands: Any, preset: SystemPreset, context: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Inject the preset's commands into the setup prefix of the command list.

    Runs *before* :func:`~aiida_lammps.validation.validator.validate_command_list`
    so injected commands are themselves schema-checked, denylisted and
    sanitized. Injected commands are placed at the end of the leading setup
    prefix, so the auto-inserted ``read_data`` still lands after them.

    ``context`` provides runtime values for ``{placeholder}`` tokens in the
    injection args (see :func:`resolve_injection_args`), e.g.
    ``{"potential_filename": "potential.dat", "species": ["H", "C"]}``.

    Conflict rules:

    - a user command with the same name and the same args -> injection skipped;
    - a user command with the same name but different args -> ``InputValidationError``;
    - multi-instance commands (``fix`` and the ``*_coeff`` commands) are
      special-cased, because LAMMPS allows many of them in one script:
      ``fix`` compares only the fix ID (``args[0]``) -- same ID with same args
      skips the injection, same ID with different args is an
      ``InputValidationError``, any other fix ID coexists with the injected one
      (e.g. the rigid/CG preset's ``fix aiida_rigid`` plus a user thermostat
      ``fix aiida_md all nvt ...``); the ``*_coeff`` commands compare the whole
      arg list -- an identical line skips the injection, any different coeff
      line coexists (e.g. the ``rigid/water`` preset's water ``pair_coeff`` lines
      plus user/solute coeff lines);
    - a user ``atom_style`` conflicting with the preset's declared ``atom_style``
      -> ``InputValidationError`` (same value is fine).

    :returns: the normalized, augmented command list (new list; input not mutated).
    :raises InputValidationError: on conflicts or malformed commands.
    """
    normalized = _normalize_commands(commands)

    if preset.atom_style is not None:
        for entry in normalized:
            if entry["command"] == "atom_style" and entry["args"]:
                user_style = entry["args"][0]
                if user_style != preset.atom_style:
                    raise InputValidationError(
                        f"system preset {preset.name!r} requires atom_style {preset.atom_style!r} "
                        f"but the command list sets atom_style {user_style!r} "
                        "(conflicting atom_style); remove the atom_style command or "
                        "choose a preset matching it"
                    )

    injected: list[dict[str, Any]] = []
    for injection in preset.command_injections:
        entry = {
            "command": injection.command,
            "args": resolve_injection_args(injection.args, context, preset.name),
        }
        if any(e == entry for e in injected):
            continue  # duplicate injection within the preset itself
        existing = [e for e in normalized if e["command"] == injection.command]
        if injection.command == "fix":
            # LAMMPS semantics are per fix ID: several fixes with distinct IDs
            # coexist, so only the ID (args[0]) may conflict, not the whole arg list.
            fix_id = entry["args"][0] if entry["args"] else None
            same_id = [e for e in existing if e["args"] and e["args"][0] == fix_id]
            if any(e["args"] == entry["args"] for e in same_id):
                continue  # same fix ID with the same args: injection skipped
            if same_id:
                raise InputValidationError(
                    f"system preset {preset.name!r} injects {injection.render()!r} but the command "
                    f"list already defines fix ID {fix_id!r} with different args "
                    f"{[e['args'] for e in same_id]} (conflict); remove one of them"
                )
            injected.append(entry)
            continue
        if injection.command in _MULTI_INSTANCE_COMMANDS:
            # coeff lines are multi-instance in LAMMPS: an identical line skips
            # the injection, any different coeff line coexists with it
            if any(e["args"] == entry["args"] for e in existing):
                continue
            injected.append(entry)
            continue
        if any(e["args"] == entry["args"] for e in existing):
            continue  # same command with the same value: injection skipped
        if existing:
            raise InputValidationError(
                f"system preset {preset.name!r} injects {injection.render()!r} but the command "
                f"list already contains {injection.command!r} with different args "
                f"{[e['args'] for e in existing]} (conflict); remove one of them"
            )
        injected.append(entry)

    if not injected:
        return normalized
    pos = _setup_prefix_len(normalized)
    return [*normalized[:pos], *injected, *normalized[pos:]]


def style_matches(style: str, rules: tuple[str, ...]) -> bool:
    """A pair style matches a rule on equality or as a ``rule/...`` / ``rule ...`` prefix.

    Shared by the registry (:func:`validate_preset_inputs`) and the bundled preset
    hooks, so accelerator suffixes (``/omp``, ``/gpu``, ``/kk``) and styles with
    extra tokens (``lj/cut 2.5``) match consistently everywhere.
    """
    return any(
        style == rule or style.startswith((rule + "/", rule + " ")) for rule in rules
    )


def _pair_style_of(commands: list[dict[str, Any]], potential: Any) -> str | None:
    """The pair style in effect: first ``pair_style`` command, else the potential's."""
    for entry in commands:
        if entry.get("command") == "pair_style" and entry.get("args"):
            return entry["args"][0]
    if potential is not None:
        pair_style = getattr(potential, "pair_style", "") or ""
        return pair_style.split()[0] if pair_style.split() else None
    return None


def _atom_style_of(commands: list[dict[str, Any]]) -> str:
    """The effective atom_style of a command list (first ``atom_style`` command)."""
    for entry in commands:
        if entry.get("command") == "atom_style" and entry.get("args"):
            return str(entry["args"][0])
    return "atomic"


def _distinct_molecule_ids(structure: Any) -> list[int]:
    """Distinct positive molecule IDs of a structure: the ``molecule_ids``
    array when present, else inferred from the ``bonds`` array (1-based
    connected components; 0 = no molecule and is skipped)."""
    if MOLECULE_IDS_ARRAY in set(structure.get_arraynames()):
        ids = structure.get_array(MOLECULE_IDS_ARRAY)
    else:
        ids = infer_molecules(structure).molecule_ids
    return sorted({int(m) for m in ids if int(m) > 0})


def _check_molecule_group_refs(
    preset: SystemPreset,
    system: Mapping[str, Any] | None,
    structure: Any,
    commands: list[dict[str, Any]] | None,
) -> None:
    """Validate ``aiida_mol_<id>`` references in ``system`` fields (e.g. the
    rigid/CG ``constraints`` field).

    ``lammps.base`` auto-emits one ``group aiida_mol_<id> molecule <id>`` per
    distinct molecule ID (right after ``read_data``) when the atom_style is
    molecular/full, so such a reference is valid only for those atom styles
    and only for molecule IDs actually present in the structure. Any other
    string stays a plain LAMMPS group ID (e.g. ``all``).
    """
    refs: list[str] = []
    for value in (system or {}).values():
        if isinstance(value, list):
            refs.extend(
                str(v)
                for v in value
                if isinstance(v, str) and v.startswith(MOLECULE_GROUP_PREFIX)
            )
    if not refs or structure is None:
        return
    style = _atom_style_of(commands or [])
    if style not in ("molecular", "full"):
        raise InputValidationError(
            f"system preset {preset.name!r}: entry {sorted(set(refs))[0]!r} references an "
            f"auto-emitted molecule group, but lammps.base only emits "
            f"'group {MOLECULE_GROUP_PREFIX}<id> molecule <id>' for atom_style "
            f"molecular/full (effective atom_style here: {style!r})"
        )
    available = _distinct_molecule_ids(structure)
    unknown = sorted(
        {
            ref
            for ref in refs
            if not ref[len(MOLECULE_GROUP_PREFIX) :].isdigit()
            or int(ref[len(MOLECULE_GROUP_PREFIX) :]) not in available
        }
    )
    if unknown:
        raise InputValidationError(
            f"system preset {preset.name!r}: unknown molecule group(s) {unknown}; "
            f"lammps.base emits 'group {MOLECULE_GROUP_PREFIX}<id> molecule <id>' only "
            "for the molecule IDs present in the structure (available: "
            f"{[molecule_group_name(i) for i in available] or 'none'})"
        )


def validate_preset_inputs(
    preset: SystemPreset,
    system: Mapping[str, Any] | None,
    structure: Any = None,
    potential: Any = None,
    commands: list[dict[str, Any]] | None = None,
) -> None:
    """Semantic preset checks against the actual calculation inputs.

    Enforces the declarative constraints of the preset:

    - ``requires_bonds``: the structure must carry a ``bonds`` named array;
    - ``requires_typed``: the structure must carry a ``typing`` named array
      (error message points at the ``lammps.typing`` calcfunction);
    - ``is_mlip``: a ``potential`` input with ``is_mlip`` true is required;
    - ``pair_style_allow`` / ``pair_style_deny``: checked against the effective
      pair style (first ``pair_style`` command, else the potential's);
    - ``aiida_mol_<id>`` references in ``system`` fields (e.g. rigid/CG
      ``constraints``): valid only for molecular/full atom styles and only for
      molecule IDs present in the structure (``lammps.base`` auto-emits one
      ``group aiida_mol_<id> molecule <id>`` per distinct molecule ID);
    - ``validate_hook``: called as ``hook(preset, system, structure, potential,
      commands)``; may return an error string, return None, or raise.

    :raises InputValidationError: on any failed check.
    """
    commands = commands or []
    _check_molecule_group_refs(preset, system, structure, commands)
    if structure is not None:
        arraynames = set(structure.get_arraynames())
        if preset.requires_bonds and "bonds" not in arraynames:
            raise InputValidationError(
                f"system preset {preset.name!r} requires the structure to carry a 'bonds' "
                "array (per-atom connectivity, 0-based index pairs); supply it on the "
                "StructureData or choose a preset that does not need topology"
            )
        if preset.requires_typed and "typing" not in arraynames:
            raise InputValidationError(
                f"system preset {preset.name!r} requires a typed structure (a per-atom "
                "'typing' array); run the 'lammps.typing' calcfunction first, or use the "
                "lammps.base workchain which runs it automatically"
            )
    if preset.is_mlip:
        if potential is None:
            raise InputValidationError(
                f"system preset {preset.name!r} requires a 'potential' input holding an "
                "MLIP model file"
            )
        if not getattr(potential, "is_mlip", False):
            raise InputValidationError(
                f"system preset {preset.name!r} requires an MLIP potential "
                f"(is_mlip true, e.g. pair_style mliap unified); got pair_style "
                f"{getattr(potential, 'pair_style', '')!r}"
            )
    style = _pair_style_of(commands, potential)
    if style is not None:
        if preset.pair_style_deny and style_matches(style, preset.pair_style_deny):
            raise InputValidationError(
                f"system preset {preset.name!r} forbids pair_style {style!r} "
                f"(deny list: {list(preset.pair_style_deny)})"
            )
        if preset.pair_style_allow is not None and not style_matches(
            style, preset.pair_style_allow
        ):
            raise InputValidationError(
                f"system preset {preset.name!r} requires pair_style in "
                f"{list(preset.pair_style_allow)} but got {style!r}"
            )
    if preset.validate_hook is not None:
        result = preset.validate_hook(preset, system, structure, potential, commands)
        if isinstance(result, str) and result:
            raise InputValidationError(result)


def field_default_context(
    preset: SystemPreset, system: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Injection context keys ``system_<field>`` for preset field defaults not set in ``system``."""
    system = system or {}
    return {
        f"system_{key}": value
        for key, value in preset.field_defaults.items()
        if key not in system
    }
