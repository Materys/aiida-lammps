"""Hooks for the bundled ``rigid/water`` system preset.

``rigid/water`` runs a classical solute (typed by e.g. OPLS-AA) together with
rigid 3-point water, the LAMMPS-native way (official TIP3P how-to): the water
parameters are NOT in a force-field file but injected as ``pair_coeff`` /
``bond_coeff`` / ``angle_coeff`` lines, with charges in the data file's q column
and geometry in the Bonds/Angles sections. Two hooks are referenced from
``rigid/water.json`` by dotted path:

- :func:`validate_rigid_water` (the preset's ``validate`` hook);
- :func:`water_context` (the preset's ``context_hook``), which contributes the
  injection context keys ``water_type_O`` / ``water_type_H`` / ``water_bond_type``
  / ``water_angle_type`` (the data-file type ids of the water kinds / bonded
  types), the literal water parameters (``water_eps_O``, ``water_sigma_O``,
  ``water_bond_K``, ``water_bond_r0``, ``water_angle_K``, ``water_angle_theta``,
  all ``units real``), and the default ``system_constraints`` (the auto-emitted
  ``aiida_mol_<id>`` groups of the water molecules, so the solute stays
  flexible unless the user asks otherwise).
"""

from __future__ import annotations

from typing import Any

from aiida.common.exceptions import InputValidationError
import numpy as np

from aiida_lammps import topology, water
from aiida_lammps.data.potential import KIND_LAMMPS_TYPE_KEY
from aiida_lammps.parsers.utils import atom_type_id_map
from aiida_lammps.validation.renderer import LAMMPS_MAX_GROUPS, molecule_group_name


def _model_of(preset, system) -> water.WaterModel:
    """The water model selected by the ``system`` dict (or the preset default)."""
    name = (system or {}).get(
        "water_model", preset.field_defaults.get("water_model", water.DEFAULT_WATER_MODEL)
    )
    if not water.is_water_model(name):
        raise InputValidationError(
            f"system preset {preset.name!r}: unknown water_model {name!r}; available: "
            f"{sorted(water.WATER_MODELS)}"
        )
    return water.WATER_MODELS[name]


def _water_bonded_type_id(
    preset, structure, inference, mask, entries, type_array_name: str, what: str
) -> int:
    """The single bonded type id used by the water ``what`` entries (default 1)."""
    type_array = None
    if type_array_name in set(structure.get_arraynames()):
        type_array = np.asarray(structure.get_array(type_array_name)).reshape(-1)
    molecule_ids = inference.molecule_ids
    ids = {
        int(type_array[i])
        for i, entry in enumerate(entries)
        if type_array is not None
        and len(type_array) == len(entries)
        and mask[entry].all()
        and len({int(molecule_ids[a]) for a in entry}) == 1
    }
    if not ids:
        # no type array (or no water entries): the writer defaults to type 1
        return 1
    if len(ids) > 1:
        raise InputValidationError(
            f"system preset {preset.name!r}: water {what} entries carry several type "
            f"ids {sorted(ids)}; the preset injects one {what} coeff line and needs a "
            "single water type (assign one via lammps.typing's water_model)"
        )
    return ids.pop()


def water_context(preset, system, structure, potential) -> dict[str, Any]:
    """``context_hook`` of the ``rigid/water`` preset: type ids + literal parameters."""
    if structure is None:
        return {}
    model = _model_of(preset, system)
    type_order = list(potential.species) if potential is not None else None
    id_map = atom_type_id_map(structure, type_order=type_order)
    for label in (model.oxygen_label, model.hydrogen_label):
        if label not in id_map:
            raise InputValidationError(
                f"system preset {preset.name!r}: the structure has no kind with "
                f"lammps_type {label!r} (water model {model.name!r}); run the "
                f"'lammps.typing' calcfunction with water_model={model.name!r} (the "
                "base workchain does this automatically), or supply a typed structure "
                "whose water kinds carry that label"
            )
    inference = topology.infer_molecules(structure)
    mask = water.water_atom_mask(structure, inference)
    derived = topology.derive_topology(inference.bonds, len(structure.sites))
    context: dict[str, Any] = {
        "water_type_O": id_map[model.oxygen_label],
        "water_type_H": id_map[model.hydrogen_label],
        "water_bond_type": _water_bonded_type_id(
            preset, structure, inference, mask, inference.bonds, "bond_types", "bond"
        ),
        "water_angle_type": _water_bonded_type_id(
            preset, structure, inference, mask, derived.angles, "angle_types", "angle"
        ),
        "water_eps_O": f"{model.eps_oxygen:.10g}",
        "water_sigma_O": f"{model.sigma_oxygen:.10g}",
        "water_bond_K": f"{model.bond_k:.10g}",
        "water_bond_r0": f"{model.bond_r0:.10g}",
        "water_angle_K": f"{model.angle_k:.10g}",
        "water_angle_theta": f"{model.angle_theta:.10g}",
    }
    if "constraints" not in (system or {}):
        # default: rigidify exactly the water molecules, leave the solute flexible
        water_ids = water.water_molecule_ids(structure, inference)
        if len(water_ids) > LAMMPS_MAX_GROUPS:
            # LAMMPS allows at most 32 groups, so per-molecule aiida_mol_<id> groups
            # cannot cover many waters: rigidify via the single type-based
            # 'aiida_water' group injected by the preset instead
            context["system_constraints"] = ["aiida_water"]
        else:
            context["system_constraints"] = [
                molecule_group_name(m) for m in water_ids
            ]
    return context


def validate_rigid_water(
    preset: Any,
    system: dict[str, Any] | None,
    structure: Any,
    potential: Any,
    commands: list[dict[str, Any]] | None,
) -> str | None:
    """``validate`` hook of the ``rigid/water`` preset.

    Checks what the declarative fields cannot express:

    1. a valid ``water_model`` (unknown name -> error listing the models);
    2. the structure contains at least one water (H2O) molecule category, and
       every water atom's kind carries the model's O/H ``lammps_type`` label
       (i.e. typing with ``water_model`` actually ran);
    3. ``units real``: the injected water coefficients are kcal/mol / A / e.

    :returns: an error message string, or ``None`` when the inputs are valid.
    """
    commands = commands or []
    model = _model_of(preset, system)

    if structure is not None:
        if "bonds" not in set(structure.get_arraynames()):
            return None  # requires_bonds reports this with its own message
        inference = topology.infer_molecules(structure)
        water_categories = water.find_water_categories(structure, inference)
        if not water_categories:
            return (
                f"system preset {preset.name!r} requires at least one water (H2O) molecule "
                "in the structure (detected by topological similarity over the 'bonds' "
                "array); none was found"
            )
        mask = water.water_atom_mask(structure, inference)
        expected = {model.oxygen_label, model.hydrogen_label}
        bad = []
        for i, site in enumerate(structure.sites):
            if not mask[i]:
                continue
            label = (getattr(structure.get_kind(site.kind_name), "properties", {}) or {}).get(
                KIND_LAMMPS_TYPE_KEY
            )
            if label not in expected:
                bad.append((i, label))
        if bad:
            named = ", ".join(f"{i} (lammps_type={label!r})" for i, label in bad[:5])
            return (
                f"system preset {preset.name!r}: water atom(s) {named} do not carry the "
                f"water model {model.name!r} labels {sorted(expected)}; run the "
                f"'lammps.typing' calcfunction with water_model={model.name!r} first (the "
                "base workchain does this automatically)"
            )

    for entry in commands:
        if (
            entry.get("command") == "units"
            and entry.get("args")
            and str(entry["args"][0]) != "real"
        ):
            return (
                f"system preset {preset.name!r} injects water coefficients in "
                f"'units real' (kcal/mol, Angstrom, e) but the command list sets "
                f"units {entry['args'][0]!r}; use units real or choose another preset"
            )
    return None
