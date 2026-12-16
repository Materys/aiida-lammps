Status: resolved

# LLV2-15 — `system.preset` initialization modes, auto-typing, and preset-driven `structure.dat`

Parent ticket for the system-presets feature. The authoritative spec is
`.scratch/system-presets/spec.md`; the work is broken into vertical-slice tickets
`.scratch/system-presets/issues/01`–`10` (blocking edges recorded in each ticket).

- Spec: `.scratch/system-presets/spec.md`
- Tickets: `.scratch/system-presets/issues/01-preset-registry-system-input-atomic.md` … `10-e2e-verification-docs.md`
- Seams (confirmed with user): golden `prepare_for_submission` tests per preset; namespace-validator unit tests; stubbed typing-core tests (+ one `[typing]`-gated integration test)

## Comments

Original design notes from the feasibility discussion (superseded by the spec; kept as history):

Goal: make `lammps.base` able to execute almost any uploaded system automatically.
A new `system` Dict input carries `preset` plus per-preset fields; a declarative,
extensible preset registry drives validation, command injection, and `structure.dat`
generation. Depends on the aiida-core fork's arbitrary StructureData arrays
(`set_array`/`get_array`, `array|<name>` attributes) and arbitrary `Kind.properties`.

### Decisions (settled)

- **Bonds are user input only.** No bond perception (no ASE natural_cutoffs, no RDKit
  `DetermineBonds`). A structure either carries a `bonds` named array (M,2) plus
  optional `bond_types` (M,), or it has no topology. Presets that need topology
  (`forcefield`, `reactive`, `rigid`, `hybrid`) fail validation with a message
  telling the user to supply the `bonds` array. Molecule IDs are inferred from the
  `bonds` array by connected components (minimum-image convention) and categorized
  by canonical graph signature (WL hash / RDKit canonical ranks) for similarity
  grouping; with no bonds, all atoms get molecule id 0 and no topology sections
  are written.
- **Charges are inserted via the data file, not commands.** The structure writer
  gains a per-atom `charges` named array source for the `q` column of
  `atom_style charge/full` (fallback: kind `properties['charge']`, else 0.0).
  - `forcefield`: charges come from the `lammps.typing` calcfunction output
    (Foyer OPLS-AA / OpenFF SMIRNOFF — both assign per-atom charges from the FF given
    connectivity; TraPPE yields q=0, united-atom). Untyped structure + forcefield
    preset = `InputValidationError` pointing at `lammps.typing`.
  - `reactive` (ReaxFF): q column written as 0.0 (or from `charges` if present);
    `fix qeq/reaxff` overwrites charges every step (examples/reaxff/RDX ships q=0.0).
- **`labelmap` approved**: typed kinds carry `properties['lammps_type']`, rendered as
  `labelmap atom <label> <id>` + `Atom Type Labels` section, bridging to `hybrid`.
- A CalcJob cannot launch a calcfunction: auto-typing happens as an outline step in
  the base workchain; bare `lammps.base` only validates typedness.
- **Group inference + similarity typing**: `bonds` array -> connected components
  (minimum-image convention) -> canonical graph signature (Weisfeiler-Lehman hash over
  element + bond order; verified with a VF2/networkx isomorphism check to guard against
  hash collisions). Molecule IDs are assigned per component; isomorphic molecules share
  a similarity category. The typing calcfunction types one representative molecule
  per category and back-maps per-atom `typing`/`charges` to all members via the
  isomorphism mapping. OPLS types are topology-based, so this is exact; OpenFF
  AM1-BCC charges are per-molecule anyway, so grouping matches the chemistry.
- **`typing` array = already typed**: presence of a `typing` (N,) int array makes the
  workchain skip the typing step and satisfies the `forcefield` preset validation.
- **No input pollution**: the `structure.dat` writer emits only the columns/sections
  the selected atom_style supports (LAMMPS atom-vec field flags) AND the preset
  requires. `reactive`/`charge` never gets `Bonds/...` sections even when a `bonds`
  array exists; `atomic` never gets q/molecule columns.

### Preset registry

- Bundled declarative table (same style as the bundled command schemas) + entry-point
  group `aiida_lammps.system_presets` for third-party presets. Each entry declares:
  `required`/`optional` fields with types, `atom_style`, pair_style allow/deny +
  `is_mlip` flag, `requires_bonds`, `requires_typed`, `command_injections`, and a
  `validate(structure, potential, system)` hook. The validator core iterates the
  registry — no hard-coded switch on preset names.
- The namespace validator and `prepare_for_submission` both: resolve preset →
  field-validate `system` → run preset `augment_commands` BEFORE command-list
  validation (injected commands are themselves denylisted/sanitized/validated; they
  land in the setup prefix so auto `read_data` ordering still holds) →
  preset-vs-potential consistency next to the species check (forcefield + MLIP →
  `InputValidationError`; reactive + non-ReaxFF → error; mlip + non-MLIP → error).

### Presets

| preset | requires | atom_style | injected commands |
|---|---|---|---|
| atomic | structure, potential | atomic | (current behavior) |
| mlip | structure, MLIP potential node | atomic | gate: `is_mlip` + `allow_unsafe_potentials` |
| forcefield | typed structure (charges/typing arrays), bonds, FF potential | full | `special_bonds charmm` (or amber), `pair_modify mix geometric` (OPLS), `kspace_style pppm 1e-4`, `labelmap` |
| reactive | structure + bonds optional, ReaxFF potential (control + ffield = 2 files) | charge | `fix qeq/reax …`, auto `pair_coeff * * <ffield> <elements in ffield order>` — type ids ordered by potential symbol |
| rigid/CG | structure + bonds + constraints | molecular | `fix rigid …` per molecule category |
| hybrid | per-region assignment | hybrid + labelmap | last (deferred) |

### structure.dat generation

- Extend the structure writer beyond `atomic`/`charge` to `molecular`/`full`:
  molecule-id column (from `molecule_ids` array or 0), `q` column (from `charges`
  array), image flags on wrapped atoms, and `Bonds/Angles/Dihedrals/Impropers` sections
  + header counts from the named arrays. No `extra/bond/per/atom` needed — `read_data`
  auto-sizes per-atom bond storage on its first pass.
- Field filtering per atom_style (LAMMPS atom-vec flags): `atomic` -> id type x y z;
  `charge` -> + q; `molecular` -> id molecule type x y z + topology; `full` ->
  id molecule type q x y z + topology. Header counts only for included fields.
- Extend the data-file parser symmetrically so `structures` outputs round-trip typed.
- ReaxFF needs two files (control + ffield): second potential input for the reactive preset.
- Restart: existing `read_data`→`read_restart` rewrite unchanged; topology runs prefer `write_restart`.

### Typing calcfunction (`lammps.typing`)

- `@calcfunction`: inputs structure (with `bonds` array — required) + `force_field`
  enum (`opls-aa` via Foyer [default], `smirnoff` via OpenFF, `trappe`); outputs a new
  StructureData with `charges`, `typing`, `molecule_ids`, topology arrays, kinds with
  `properties['lammps_type']`, plus a potential node for the FF file.
- Grouped typing: connected components → WL buckets → Foyer/OpenFF once per bucket on
  one representative → back-map via the isomorphism mapping. Skip if `typing` present.
- Foyer/OpenFF/rdkit behind an optional `[typing]` extra; calcfunctions run in the
  daemon's Python env (profile requirement); CalcJob-on-a-typing-code alternative.
- Base workchain outline gains an optional typing step when the preset needs a typed
  structure and the input lacks the arrays.

### Acceptance (now covered per-ticket in issues 01-10)

- Golden `input.in` / `structure.dat` per preset; preset-vs-potential rejections;
  molecule inference on a small box; typing on ethanol; grouped typing call count;
  pollution tests; parser round-trip.

### Out of scope

- Bond perception from positions (bonds are user input).
- `special_bonds reaxff` (no such keyword in the pinned LAMMPS; reactive uses defaults).

---

**Resolution:** all child tickets 01-10 resolved on the `v2-system-presets` integration branch
(final slice `v2sp-t10`: coeff-file extraction, topology typing, consolidated per-preset E2E
golden smoke tests, docs topic page `docs/source/topics/system_presets.md`). Spec seams green:
golden `prepare_for_submission` outputs per preset, namespace-validator error tests, stubbed
typing-core tests; suite 305 passed / 1 skipped / 4 deselected. Known remaining gaps are
documented in the docs limitations section (hybrid deferred; TraPPE shipped-params gap).
