# System presets, auto-typing, and typed structure files

`lammps.base` accepts an optional **`system`** input ({class}`~aiida.orm.nodes.data.dict.Dict`) that selects a
*system preset*: a declarative recipe that validates the inputs, injects the required setup commands
(which still pass through the full schema / denylist / filename-sanitization pipeline), and renders
`structure.dat` in exactly the layout the chosen `atom_style` and preset need. Without `system`,
behavior is byte-identical to a plain run; `lammps.raw` remains the unrestricted escape hatch.

```python
inputs["system"] = orm.Dict({"preset": "forcefield"})
```

## The preset registry

Presets live in a registry with two sources:

- **bundled presets**, a declarative JSON table in `aiida_lammps.validation.presets` (same style as the
  bundled versioned command schemas). Bundled today: `atomic`, `mlip`, `reactive`, `forcefield`,
  `rigid/CG`, `rigid/water`. (`hybrid` is deferred — see [limitations](#limitations).)
- **entry points** in the `aiida_lammps.system_presets` group, so third parties can register custom
  presets with a declarative spec (required/optional fields, `atom_style`, pair-style allow/deny lists,
  `requires_bonds` / `requires_typed` flags, command injections, and a `validate` hook) without
  touching the validator core:

  ```toml
  [project.entry-points."aiida_lammps.system_presets"]
  my_preset = "my_package.presets:MY_PRESET_SPEC"
  ```

Each preset declares its typed `required_fields` / `optional_fields` (unknown keys are rejected with the
list of allowed keys), its `atom_style`, and `command_injections`. Augmentation runs *before* command
list validation in both the namespace validator (at process instantiation) and
`prepare_for_submission` (never trusting validated-once state), so injected commands are themselves
schema-checked, denylisted and sanitized. A user command with the same name and a *different* value is a
conflict (`InputValidationError`); the same value means the injection is skipped.

## The `system` input fields

- `preset` (required): the preset name, e.g. `"atomic"`, `"forcefield"`, `"rigid/CG"`, `"rigid/water"`.
- per-preset optional fields, e.g. `special_bonds` for `forcefield` (default `"charmm"`, `"amber"` also
  valid) and `constraints` for `rigid/CG` (default `["all"]`); for `rigid/water`: `water_model`
  (default `"opls-tip3p"`; `"tip3p"`/`"spce"` also bundled), `special_bonds` (default `"amber"` =
  `lj/coul 0.0 0.0 0.5`) and `constraints` (default: the water molecule groups only, so the solute
  stays flexible).

## The StructureData array contract

On the aiida-core fork, `StructureData` carries arbitrary named arrays; the presets, the writer and the
typing calcfunction communicate through these (bonds are **user input only** — never inferred from
coordinates):

| array | shape | meaning |
|---|---|---|
| `bonds` | (M, 2) | 0-based atom index pairs (unambiguous 1-based input is also accepted and shifted down) |
| `bond_types` | (M,) | per-bond type id (1-based; defaults to 1) |
| `angles` | (M, 3) | `(a, c, b)` with the central atom `c` in the middle |
| `angle_types` | (M,) | per-angle type id (1-based; defaults to 1) |
| `dihedrals` | (M, 4) | `(a, b, c, d)`, end atoms canonically ordered `a < d` |
| `dihedral_types` | (M,) | per-dihedral type id (1-based; defaults to 1) |
| `impropers` | (M, 4) | `(i, a, b, c)`, central atom `i` first, `a < b < c` |
| `improper_types` | (M,) | per-improper type id (1-based; defaults to 1) |
| `typing` | (N,) | per-atom force-field atom-type id (presence also means "already typed") |
| `charges` | (N,) | per-atom partial charge (rendered into the q column) |
| `molecule_ids` | (N,) | per-atom molecule id, **1-based**, 0 = no molecule (inferred from `bonds` when absent) |

Kinds carry two properties: `potential_symbol` (the element symbol used for the species cross-check and
atom-type numbering — kinds sharing a symbol share one atom type) and `lammps_type` (the force-field type
label, rendered into the `Atom Type Labels` data section when every kind carries it, enabling
`labelmap`-style readable labels).

`structure.dat` is rendered with exactly the columns/sections the selected `atom_style` supports
(`atomic`/`charge`/`molecular`/`full`) **and** the arrays present on the structure: the q column only
for charge-capable styles, the molecule column only for molecular styles, the Bonds/Angles/Dihedrals/
Impropers sections only for bond-capable styles. Missing type arrays default to type 1 in the writer.
The angles/dihedrals/impropers arrays are derived from the `bonds` graph (paths of length 2/3/4) by
{func}`aiida_lammps.topology.derive_topology`; the typing calcfunction stores them on its output
structure, or you can set them yourself.

## Typing with `lammps.typing`

The {func}`~aiida_lammps.typing.lammps_typing` **calcfunction** supplies the missing typing:

```python
from aiida_lammps.typing import lammps_typing
result = lammps_typing(structure=structure, force_field=orm.Str("opls-aa"))
typed = result["structure"]     # new StructureData: typing/charges/molecule_ids + topology arrays
potential = result["potential"] # LammpsPotentialData carrying the force-field file / coeff file

# optional: type water (H2O similarity categories) from a bundled rigid model instead of
# the force field (used by the 'rigid/water' preset; the base workchain passes it automatically)
result = lammps_typing(structure=structure, force_field=orm.Str("opls-aa"),
                       water_model=orm.Str("opls-tip3p"))  # or "tip3p" / "spce"
```

- inputs: a `StructureData` with a `bonds` array (required) and a `force_field` name (default
  `"opls-aa"`). The bundled registry is **static** — every supported force field has a fixed
  registered name; there is no free-form `prefix:<spec>` syntax (custom force fields go through
  `register_force_field(name, backend)`). Bundled names, by engine family (all engines and
  parameter files are imported/parsed lazily on first use of a name):
  - **OpenFF SMIRNOFF** (openff-toolkit; offxml files shipped by `openff-forcefields`):
    `"smirnoff"`/`"sage"` (default = latest stable Sage-line offxml, `openff-2.3.0`),
    `"openff-2.3.0"`/`"2.2.1"`/`"2.2.0"`/`"2.1.0"`/`"2.0.0"`, `"parsley"`/`"openff-1.3.0"` (Parsley; openff-1.5.1 is not shipped by openff-forcefields).
    SMIRNOFF charges are assigned via am1bcc — openff-toolkit >= 0.19 does this natively
    (openff-amber-ff-ports); older toolkits need AmberTools (`antechamber`) on PATH.
  - **Foyer** (SMARTS-based OpenMM XML): `"opls-aa"`/`"oplsaa"`.
  - **OpenMM-direct** (template-based XML typed with `openmm.app.ForceField` directly —
    charges are in the XML files, no AmberTools; openmm matches residue templates by
    graph, so atom/residue names are not required): `"amber19"` (ff19SB+tip3p),
    `"amber14"` (ff14SB+tip3p), `"charmm36"` (protein+NA+CGenFF+lipid+water — CGenFF's
    `UNK` template matches arbitrary small molecules by graph), `"charmm36-2024"`,
    `"lipid21"`, `"lipid17"`, and the standalone 3-point water models `"tip3p"`, `"spce"`
    (4/5-point models like tip4pew/tip5p/opc are NOT registered — their charge sits on a
    virtual site, which plain LAMMPS pair styles cannot represent), and the pre-combined
    "organic FF + water" names `"amber19-spce"`, `"amber14-spce"`. Parameter files come
    from the installed `openmm` app-data dir and
    the `openmmforcefields` package (lipids).
  - **Combination syntax**: `"ff1+ff2+..."` combines bundled names of the same engine
    (e.g. `"amber19+spce"`, `"openff-2.3.0+..."`); mixed engines are rejected. An
    explicit standalone water model (`tip3p`/`spce`) in a combination replaces the
    water XML bundled in another part (e.g. `"amber19+spce"` loads ff19SB + SPC/E,
    not ff19SB + TIP3P + SPC/E), so exactly one water model is loaded; combining two
    water models is an error. OpenMM XML lists get their conflicting
    `NonbondedForce` 1-4 scales normalized on load (`_normalize_14_scales`, anchored
    on the non-water scales so a water-first order cannot zero the protein's 1-4
    interactions). Note: OPLS-AA + water is not offered — foyer's bundled
    `oplsaa.xml` is GROMACS class-based (no SMARTS) and cannot merge with openmm
    template water XMLs; use openff (bundles water) or amber for solvated organics.
  - **AmberTools**: `"gaff2-bcc"`/`"gaff2-resp"` — GAFF2 WITH real charges via
    `antechamber`+`parmchk2` (conda package). This is the canonical GAFF charge model (more
    reliable for GAFF than the OpenFF route, which itself needs AmberTools for am1bcc);
    the bare openmmforcefields GAFF XMLs carry no templates and are NOT registered.
  Deliberately NOT registered: legacy AMBER (`amber03`/`amber10`/`amber99sb`/
  `amber99sbildn` — superseded by ff14SB/ff19SB), `uff`/`dreiding`/`charmm36m` (their XMLs
  no longer ship with openmm 8.x), polarizable/implicit-solvent
  `amoeba2013`/`eef1`/`absinth`, and bare charge-free GAFF XML. All registered names are
  charge-bearing (`lj/cut/coul/long`, or `lj/charmm/coul/long` for the CHARMM family —
  pair with `atom_style full`). Check each parameter file's license before redistributing
  it.
- **grouped typing**: molecules are inferred from `bonds` and bucketed by topological similarity
  (Weisfeiler-Lehman signature + explicit isomorphism check), and the force field runs **once per
  category** on the category representative; per-atom results are back-mapped to all members through
  the isomorphism mapping. A box of N identical chains costs one force-field call.
- **skip-if-typed**: a structure that already carries a `typing` array is returned unchanged (a copy)
  and no backend is invoked — repeated runs are idempotent and user-supplied typing is respected.
- the typed structure gets 1-based `typing` ids in order of first appearance (matching the atom-type
  numbering of `structure.dat`), `charges`, `molecule_ids`, the derived topology arrays, the
  `bond_types`/`angle_types`/`dihedral_types`/`improper_types` arrays (assigned from the FF handlers
  when the backend provides them; 1-based, matching the coeff-section type columns; default 1
  otherwise), and kinds rebuilt with `lammps_type` / `potential_symbol` properties.
- untyped atoms raise a `TypingError` naming the atoms and suggesting the alternative force field.
- the base workchain runs this calcfunction automatically when the preset needs a typed structure and
  the input lacks the `typing` array; a bare `CalcJob` cannot launch processes, so it only validates
  typedness and raises an actionable error pointing at `lammps.typing`.

### Coefficient files

Backends that can export their force field to LAMMPS also emit a **coeff file** — a LAMMPS data-file
fragment with `Pair Coeffs` / `Bond Coeffs` / `Angle Coeffs` / `Dihedral Coeffs` / `Improper Coeffs`
sections, **label-keyed by the force-field type labels and in LAMMPS `real` units** (kcal/mol, Å,
degrees): extracted from the engine's own LAMMPS export (`Interchange.to_lammps`, openff-interchange)
for `smirnoff`, or built in-process from the typed structure / openmm System
({func}`~aiida_lammps.typing._coeff_sections_from_typed`) for `opls-aa` (Foyer), the OpenMM-direct
backends (`amber19`, `charmm36`, ...) and `gaff2-bcc` (parmed 4.x ships no LAMMPS writer anymore).
The coeff file becomes the content of the emitted `potential` node, while the serialized
force-field object (e.g. the OpenFF XML) is kept on the node under the `force_field_source`
attribute as provenance only. Coeff extraction is lazy and best-effort: if it fails,
typing/charges are still returned and the coeff file is left empty; a `TypingError` is raised
only when typing itself is impossible.

**Consumption at run time**: the lj/harmonic/charmm/cvff LAMMPS styles in the bundled build do
*not* read coeff files via `pair_coeff * * <file>` — they take inline numeric args (coeff files are
only read by data-file coeff sections and manybody styles like reaxff/mliap). So
`lammps.base` expands any `*_coeff ... potential.dat ...` command into one inline `*_coeff`
command per coeff entry, remapping labels to the `structure.dat` type ids
({func}`~aiida_lammps.validation.renderer.expand_potential_coeff_commands`), and auto-inserts the
matching style commands (`bond_style harmonic`, `angle_style harmonic`, `dihedral_style charmm`,
`improper_style cvff`, `pair_style` from the potential node) when absent. Coeff sections present on
the potential but never referenced by a coeff command are emitted too (before the first `run`),
and a coeff-carrying potential with no referencing `pair_coeff` at all is an input error.
Also note the data-file ordering rules this relies on: `Atom Type Labels` is written **before**
`Masses` (LAMMPS `read_data` rejects labels read after a type-using section), and `labelmap` commands
are moved to **after** `read_data` (LAMMPS requires the box to exist before `labelmap`).

## The `[typing]` extra and the daemon profile

The force-field backends import their engines **lazily**, so `aiida-lammps` itself has no hard
dependency on them; they belong to the optional **typing** extra (Foyer + parmed for
`opls-aa`; OpenMM + parmed for `amber19`/`charmm36`/lipids/water models; openff-toolkit +
openff-forcefields + openff-interchange + RDKit for `smirnoff`/`openff-*`; AmberTools
`antechamber`+`parmchk2` on PATH for `gaff2-bcc`/`gaff2-resp`). Force-field parameter files
are parsed lazily on first use of each name (cached in-process afterwards), never at import:

```bash
pip install 'aiida-lammps[typing]'   # or install foyer / openff-toolkit / openff-interchange / rdkit directly
```

A calcfunction runs in the Python environment of the profile that executes it — for daemon-submitted
processes that is the **daemon profile**. The typing dependencies must therefore be installed into the
daemon profile's environment, otherwise the backend raises a `TypingError` telling you exactly which
package is missing. For profiles without the extra, the alternative is to run typing through a
`CalcJob` on a dedicated typing code.

## Compatibility matrix

| preset | connectivity (`bonds`) | potential |
|---|---|---|
| `atomic` | optional (ignored by the writer — no topology sections for `atom_style atomic`) | any LAMMPS-offered single-file potential, or inline `pair_coeff` |
| `mlip` | optional (ignored) | MLIP model file only (`is_mlip` + `allow_unsafe_potentials` + passing potcheck scan) |
| `reactive` | optional (ignored — `atom_style charge` has no topology) | ReaxFF: control file (`potential_control`) + ffield (`potential`), two files |
| `forcefield` | **required** | classical force field with built-in charges (OPLS-AA / SMIRNOFF / AMBER / CHARMM / GAFF2-bcc / water models), e.g. produced by `lammps.typing`; MLIP rejected |
| `rigid/CG` | **required** (molecule inference) | any pair potential (LAMMPS-offered OK), plus the `constraints` field |
| `rigid/water` | **required** | coul/long-capable LJ pair style (`lj/cut/coul/long`/`lj/coul/long`), no potential file needed — water coeffs are injected inline; MLIP rejected. Requires a typed structure whose water kinds carry the water-model labels (via `lammps.typing(water_model=...)`) |
| `hybrid` | required (per-region assignment) | per-region potentials — **deferred, not implemented** |

`forcefield` additionally requires a typed structure (`typing` array); run `lammps.typing` first (the
base workchain does this automatically). Its `default_force_field` (`"opls-aa"`) is the default the
base workchain passes to `lammps.typing` as `typing_force_field` when you do not set it explicitly.

Per-preset notes:

- **`atomic`** declares no `atom_style` (`null`), so it never constrains a user `atom_style` command —
  with or without `system`, the rendered files are byte-identical in all cases (the writer defaults to
  `atom_style atomic` when no `atom_style` command is present).
- **`reactive`** declares `requires_ports: ["potential", "potential_control"]`: a missing port is an
  `InputValidationError` naming the port at process instantiation and again in `prepare_for_submission`
  (never a LAMMPS runtime failure). Atom-type ids in `structure.dat` follow the potential's `species`
  order, so the injected `pair_coeff * * potential.dat <species...>` positional element mapping is
  always correct, whatever the site order of the structure.
- **`forcefield`** injects `labelmap atom <id label> ...` (ids = the atom-type numbers of
  `structure.dat`, labels = the kinds' `lammps_type`), so coeff files and `pair_coeff` can use the
  force-field labels instead of bare type ids.
- **`rigid/CG`**: the similarity categories used by the *grouped typing* step (`lammps.typing`)
  are a typing concern only — the injected `fix ... rigid molecule` does **not** use them: with
  `bodystyle molecule`, LAMMPS groups atoms by their **molecule ID** (inferred from `bonds`), so
  every molecule in a `constraints` group is one rigid body regardless of similarity categories.
- **`rigid/water`** is the LAMMPS-native way to run a classical solute (e.g. OPLS-AA) with rigid
  3-point water, following the official LAMMPS TIP3P how-to: there is no force-field file for the
  water — the preset injects `pair_coeff`/`bond_coeff`/`angle_coeff` lines with the bundled
  parameters (units real) and the charges/geometry land in the q column and Bonds/Angles sections
  of `structure.dat`. `bond_style`/`angle_style` stay `harmonic` (not the how-to's `zero`): the
  solute needs real bonded coeffs, `fix rigid` suppresses the water's internal forces anyway, and
  the coeff lines must exist regardless. Water molecules are detected by topological similarity
  (H2O category), never by element alone, and are typed from `aiida_lammps.water.WATER_MODELS`
  via `lammps_typing(water_model=...)` — the force field is never asked to type them (foyer's
  OPLS-AA XML cannot merge with water XMLs anyway). The preset declares a `context_hook`
  (`_water_hooks.water_context`) that supplies the injection context keys (`water_type_O`, ...);
  `context_hook` is a generic registry key any preset may declare.

## Limitations

- **`hybrid` is deferred**: the `labelmap` / `Atom Type Labels` groundwork is in place (and used by
  the `forcefield` preset), but per-region molecule assignment and per-region potentials are not
  implemented.
- **Coeff extraction status**: coeff files are extracted from the engine's LAMMPS export for
  `smirnoff` (openff-interchange `Interchange.to_lammps`) when openff-interchange is installed.
  The OpenMM-XML backends (`opls-aa`, `amber19`, `charmm36`, ...) currently emit no coeff file:
  parmed 4.x ships no LAMMPS data writer anymore, so their potential node carries the XML files
  as content/provenance instead. Extraction failures never fail typing (the serialized FF stays
  on the node as provenance). Bonded type ids are 1-based and match the coeff-section type columns
  for backends that emit the coeff file from the same labels.
- Bonds are never perceived from coordinates; supply the `bonds` array yourself.
- A bare `CalcJob` cannot run the typing calcfunction (a calculation cannot launch processes) — use the
  base workchain, or run `lammps.typing` separately.
