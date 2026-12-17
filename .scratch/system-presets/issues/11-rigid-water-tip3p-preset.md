# 11: `rigid/water` preset — OPLS-AA solute + rigid TIP3P/SPC-E water, LAMMPS-native parameters

**Status:** resolved

**Motivation:** in LAMMPS there is no force-field file like GROMACS' `ffnonbonded.itp` —
water parameters are set directly in the input script (`pair_coeff` / `bond_coeff` /
`angle_coeff`) and in the data file (`Atoms # full` with q, `Bonds`, `Angles`, `Masses`),
following the official LAMMPS TIP3P how-to (https://docs.lammps.org/Howto_tip3p.html).
The preset registry already controls both halves (schema-validated `command_injections`
+ the `full`-style `structure.dat` writer from ticket 02), so this needs no new file-format
machinery — only a preset carrying the water parameter table as data plus a type-ID mapping.
Note: `opls-aa+tip3p` is deliberately NOT in the `lammps.typing` registry (foyer's bundled
`oplsaa.xml` is GROMACS class-based and cannot merge with openmm template water XMLs, see
commit 4d7ff60); the LAMMPS-native coeff-command route sidesteps that.

## Proposal: bundled preset `rigid/water`

### Fields (all optional; unknown keys rejected as usual)

- `water_model`: `"opls-tip3p"` (default; OPLS-AA water: O eps=0.1521 kcal/mol, sigma=3.166 A,
  q=-0.834/+0.417), `"tip3p"` (Jorgensen: sigma=3.1506), `"spce"` (eps=0.1552, sigma=3.166,
  q=-0.8476/+0.4238). Geometry: r0=0.9572 A / 104.52 deg (tip3p, opls-tip3p), 1.0 A / 109.47 deg
  (spce). H: eps=0, sigma=0. All parameter sets live as data in the preset spec / a bundled
  table — same trust level as bundled presets.
- `special_bonds`: default `"amber"` — the schema enum token equal to the how-to's
  `special_bonds lj/coul 0.0 0.0 0.5` (OPLS 1-4 scaling; water has no 1-4 pairs, so this
  only governs the solute).
- `constraints`: same semantics as `rigid/CG` (`aiida_mol_<id>` auto groups), but the
  **default is the water molecule groups only, not `all`** (solute stays flexible).
  Requires a dynamic default computed from the structure's water similarity categories
  (static `field_defaults` cannot express it) — build it in
  `LammpsBaseCalculation._preset_context` next to `atom_type_labels`.

### Command injections (setup prefix, before auto `read_data`, full schema/denylist pass)

```
atom_style full
bond_style harmonic
angle_style harmonic
special_bonds {system_special_bonds}            # default amber
pair_modify mix geometric                        # OPLS combining rules
kspace_style pppm 1.0e-4
pair_coeff {water_type_O} {water_type_O} <eps_O> <sigma_O>
pair_coeff {water_type_H} {water_type_H} 0.0 0.0
bond_coeff {water_bond_type} 450.0 <r0>
angle_coeff {water_angle_type} 55.0 <theta0>
fix aiida_rigid {system_constraints} rigid molecule
```

All commands exist in the bundled schema (`pair_coeff`/`bond_coeff`/`angle_coeff` take free
numeric args; `special_bonds amber` is an enum token; `fix ... rigid molecule` already used
by `rigid/CG`). `pair_style lj/cut/coul/long` and `units real` stay user-supplied.

**Decision: keep `bond_style harmonic` / `angle_style harmonic`, NOT the how-to's
`bond_style zero`.** The how-to's `zero` style only works for its pure-water box: with
`fix rigid` the bond/angle forces inside rigid bodies are skipped anyway, but our preset
runs an OPLS-AA solute in the same box and the solute's bonded terms need real harmonic
coeffs (one bond style is global per run — `zero` would silently kill the solute's bonded
forces). The `bond_coeff`/`angle_coeff` lines must exist regardless (LAMMPS requires a coeff
per type present in the data file — the how-to writes `bond_coeff 1 0.9572` even with
`zero`), so the water values 450.0/0.9572 and 55.0/104.52 are injected as harmless
placeholders under `fix rigid molecule`. Keeping harmonic also leaves `fix shake` reachable
via a future `solver: rigid|shake` field, since SHAKE needs real K/r0/theta0. Correctness of
the water exclusions comes from `special_bonds amber` (1-2 and 1-3 fully excluded), not
from the bond style.

### Declarative constraints + validate hook

- `atom_style: "full"`, `requires_bonds: true`, `requires_typed: true` (solute typed via
  `lammps.typing`, `default_force_field: "opls-aa"`); the hook allows untyped atoms ONLY
  inside water molecule categories.
- `pair_style_allow`: coul/long-capable LJ styles (`lj/cut/coul/long`, `lj/charmm/coul/long`,
  ...), `pair_style_deny: ["mliap"]`. Hook also rejects a `units` command that is not `real`
  (coefficient table is kcal/mol / A / e) and requires at least one H2O molecule category.

### The one new code path: water type-ID assignment

Water is identified per **molecule similarity category** (ticket 03 WL bucketing,
representative = H2O), never per element (the solute contains O too). Pure helper
`assign_water_parameters(structure, water_model)`:

- assigns water kinds distinct `lammps_type` labels + the next free atom-type IDs,
- water bonds/angles get the next free bond/angle type IDs,
- writes the water charges (-0.834/+0.417 etc.) into the `charges` array -> q column,
- feeds new injection context keys `{water_type_O}`, `{water_type_H}`, `{water_bond_type}`,
  `{water_angle_type}`.

The `full`-style writer (ticket 02) already renders `Atoms # full` (id mol type q x y z),
`Bonds`, `Angles`, `Masses` — exactly the how-to data-file layout; masses come from the kinds.

### Workchain

Auto-typing step types only non-water molecule categories with OPLS-AA, then runs
`assign_water_parameters`; bare CalcJob only validates (CalcJob cannot launch processes)
and raises an actionable error, same as the `forcefield` preset.

### Tests

- Seam 1: golden `input.in` + `structure.dat` for a small solute+water box per `water_model`.
- Seam 2: hook tests — missing water category, non-coul/long pair style, MLIP potential,
  `units` != real, untyped solute, bad `constraints` refs.
- Seam 3: pure-function tests of `assign_water_parameters` (type-ID allocation, charges,
  category detection) — no Foyer/OpenMM needed in CI.

**Blocked by:** 01 (registry), 02 (full writer), 03 (molecule inference/grouping), 06 (forcefield preset), 08 (rigid/CG)

---

**Resolution:** implemented as the bundled `rigid/water` preset (`validation/presets/rigid_water.json`
+ hooks in `validation/presets/_water_hooks.py`, parameter tables in the new `aiida_lammps/water.py`):

- `atom_style full`, `requires_bonds` + `requires_typed`, `pair_style_allow`
  `lj/cut/coul/long`/`lj/coul/long`, MLIP denied; fields `water_model` (default `opls-tip3p`),
  `special_bonds` (default `amber`), `constraints` (default = the water `aiida_mol_<id>` groups,
  supplied by the preset's new generic `context_hook` registry key, wired in `base.py` with
  setdefault semantics in both validation paths).
- Injections: `atom_style full`, `labelmap`, `bond_style/angle_style harmonic` (decision from the
  discussion above: NOT the how-to's `bond_style zero` — the solute needs real bonded coeffs),
  `special_bonds {system_special_bonds}`, `pair_modify mix geometric`, `kspace_style pppm 1.0e-4`,
  water `pair_coeff`/`bond_coeff`/`angle_coeff` with literal parameters and type ids from the
  context hook, `fix aiida_rigid {system_constraints} rigid molecule`. `*_coeff` commands are now
  multi-instance in `augment_commands`, so solute coeff lines coexist with the water lines.
- Water detection by H2O similarity category (`water.find_water_categories`); water is typed from
  `WATER_MODELS` via the new `water_model` input of `lammps.typing` (the FF backend is never called
  for water categories); the base workchain forwards `water_model` when the preset declares the field.
  Design simplification vs the original plan: no separate `assign_water_parameters` step — the
  water-aware `lammps.typing` covers both mixed and water-only boxes (`water.relabel_water_kinds`
  remains as the pure helper for kind relabeling).
- Validate hook enforces: valid `water_model`, at least one H2O category, water kinds carrying the
  model labels, `units real`.
- Tests: `tests/test_water.py`, `tests/test_preset_rigid_water.py` (golden `input.in`/`structure.dat`,
  context/validate/augment unit tests), water_model tests in `tests/test_typing.py`, workchain tests
  in `tests/test_workflows.py`. Full suite: 371 passed, 5 skipped; ruff findings unchanged vs baseline.
