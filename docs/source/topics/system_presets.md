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
  `rigid/CG`. (`hybrid` is deferred — see [limitations](#limitations).)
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

- `preset` (required): the preset name, e.g. `"atomic"`, `"forcefield"`, `"rigid/CG"`.
- per-preset optional fields, e.g. `special_bonds` for `forcefield` (default `"charmm"`, `"amber"` also
  valid) and `constraints` for `rigid/CG` (default `["all"]`).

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
```

- inputs: a `StructureData` with a `bonds` array (required) and a `force_field` name (default
  `"opls-aa"`). Bundled registry: `"opls-aa"`/`"oplsaa"` (Foyer OPLS-AA), `"smirnoff"`/`"sage"`/
  `"smirnoff-2.2.1"`, `"2.2.0"`, `"2.1.0"`, `"2.0.0"` and `"openff-<version>"` (OpenFF Sage),
  `"parsley"`/`"smirnoff-1.5.1"`/`"1.4.0"` (OpenFF Parsley), `"uff"`, `"dreiding"`, `"amber14"`,
  `"charmm36"`/`"charmm36m"`, `"amber03"`/`"amber10"`/`"amber99sb"`/`"amber99sbildn"`,
  `"uff"`, `"dreiding"` (OpenMM XML via Foyer; amoeba2013/eef1/absinth are polarizable or
  implicit-solvent and deliberately not registered), `"smirnoff99frosst"`, `"gaff"`/`"gaff2"`/`"gaff-2.2"` (GAFF2 bare XML via
  `openmmforcefields` — q=0, charge-free, `lj/cut`; only correct for nonpolar systems),
  `"gaff-bcc"`/`"gaff2-bcc"`/`"gaff2-resp"` (GAFF2 WITH charges via AmberTools
  `antechamber`+`parmchk2` on PATH, conda package; parmed exports the LAMMPS coeff file;
  `lj/cut/coul/long`), `"trappe"` (united-atom,
  q=0), `"espaloma"` (ML, via `openff-esp`). Versioned offxml names depend on the installed `openff-forcefields` package;
  `uff`/`dreiding`/`amber14`/`charmm36` on the installed `openmm` package. Dynamic families (parameter files loaded lazily, only when used):
  `"smirnoff:<offxml-name>"` / `"openff:<offxml-name>"` for ANY offxml shipped by
  `openff-forcefields` (Sage `openff-2.x`, Parsley `openff-1.x`, smirnoff99Frosst, ... — list
  them at runtime with `openff.toolkit...get_available_force_fields()`; default
  `openff-2.1.0`). OpenFF loads only offxml; OpenMM XML is NOT convertible to offxml, it goes
  through the foyer route instead,
  `"foyer:<builtin-or-xml-path>"` for any OpenMM XML force field (foyer builtins such as
  `oplsaa`, `openmm-data:<rel>` for the openmm app-data dir (amber14, charmm36, dreiding,
  uff), `ommff:<xml>` for the openmmforcefields package (gaff-2.x), or a plain path), and
  `"espaloma:<model>"` (best effort, via `openff-esp`; register a custom backend with
  `register_force_field` for full control). Charge-free FFs — `trappe`, `uff`, `dreiding`, and bare `gaff`/`gaff2` XML — yield q=0
  (default pair style `lj/cut`, pair with `atom_style molecular` presets); use the
  `gaff-bcc`/`gaff2-resp` variants when charges matter. All other registered FFs
  carry charges (`lj/cut/coul/long` or `lj/charmm/coul/long`, pair with `atom_style full`).
  Check each parameter file's license before redistributing it.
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
sections extracted (by the standalone pure-Python parser
{func}`~aiida_lammps.typing.extract_coeff_sections`) from the engine's own LAMMPS export:
`Interchange.to_lammps` (openff-interchange) for `smirnoff`, the parmed LAMMPS data writer for
`opls-aa`/Foyer. The coeff file becomes the content of the emitted `potential` node (the
`pair_coeff`/`bond_coeff` target), while the serialized force-field object (e.g. the OpenFF XML) is
kept on the node under the `force_field_source` attribute as provenance only. Coeff extraction is lazy
and best-effort: if the export engine is not installed, typing/charges are still returned and the coeff
file is simply left empty; a `TypingError` is raised only when typing itself is impossible.

## The `[typing]` extra and the daemon profile

The force-field backends import their engines **lazily**, so `aiida-lammps` itself has no hard
dependency on them; they belong to the optional **typing** extra (Foyer + OpenMM + parmed for
`opls-aa`/`foyer:*`; openff-toolkit + openff-forcefields + openff-interchange + RDKit for
`smirnoff:*`; nothing extra for `trappe`). Force-field parameter files are parsed lazily on
first use of each name (cached in-process afterwards), never at import:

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
| `forcefield` | **required** | classical force field with built-in charges (OPLS-AA / SMIRNOFF / TraPPE), e.g. produced by `lammps.typing`; MLIP rejected |
| `rigid/CG` | **required** (molecule inference) | any pair potential (LAMMPS-offered OK), plus the `constraints` field |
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

## Limitations

- **`hybrid` is deferred**: the `labelmap` / `Atom Type Labels` groundwork is in place (and used by
  the `forcefield` preset), but per-region molecule assignment and per-region potentials are not
  implemented.
- **Coeff extraction status**: coeff files are extracted from the engine's LAMMPS export for
  `smirnoff` (openff-interchange) and `opls-aa` (parmed) when those packages are installed; extraction
  failures never fail typing (the serialized FF stays on the node as provenance). Bonded type ids are
  1-based and match the coeff-section type columns for backends that emit the coeff file from the same
  labels.
- **TraPPE shipped-params gap**: the bundled `trappe` backend keeps its label scheme (element + bond
  count, q = 0) but ships no parameter table, so it emits no real coeff file yet — its potential node
  remains a comment header until TraPPE's shipped parameters are wired in.
- Bonds are never perceived from coordinates; supply the `bonds` array yourself.
- A bare `CalcJob` cannot run the typing calcfunction (a calculation cannot launch processes) — use the
  base workchain, or run `lammps.typing` separately.
