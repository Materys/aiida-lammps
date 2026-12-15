Status: ready-for-agent

# Spec: system presets, auto-typing, and preset-driven structure.dat generation for lammps.base

## Problem Statement

`lammps.base` today only runs systems the user fully prepares by hand: an untyped
StructureData is rendered with `atom_style atomic`/`charge` only, there are no
molecule IDs, no topology sections, no charges, and every LAMMPS command must be
written explicitly. Users uploading an arbitrary molecular system (polymer melt,
solvent box, reactive mixture) cannot get a runnable simulation without manually
typing atoms, assigning charges, inferring molecules, and choosing the right
`atom_style` / `read_data` layout — and several presets are impossible to get right
by hand (ReaxFF needs a control file plus an ffield whose `pair_coeff` element order
must match the atom-type numbering; force fields need `atom_style full`, topology
sections, `special_bonds`, and `kspace_style`). The aiida-core fork now supports
arbitrary named arrays on StructureData and arbitrary Kind properties, which makes
a declarative "system preset" input feasible.

## Solution

Add an optional `system` Dict input to `lammps.base` carrying a `preset` name plus
per-preset fields, backed by an extensible preset registry (bundled declarative table
plus an `aiida_lammps.system_presets` entry-point group — no hard-coded switch in the
validator core). When a preset is given, the plugin validates the preset fields and
the preset-vs-potential consistency, injects the required setup commands (which still
pass through the full denylist/sanitization/schema pipeline), and renders
`structure.dat` with exactly the columns and sections the selected `atom_style` and
preset need. Missing typing is supplied by a `lammps.typing` calcfunction that groups
molecules by topological similarity and runs the force field once per group (Foyer
OPLS-AA, OpenFF SMIRNOFF, TraPPE), writing per-atom `typing`/`charges` arrays; a
structure already carrying a `typing` array is never re-typed. With no `system`
input, behavior is byte-identical to today, and `lammps.raw` remains the unrestricted
escape hatch — presets add power, they do not restrict the command list.

## User Stories

1. As a user uploading an untyped molecular structure with a bonds array, I want to select the `forcefield` preset and have the system typed automatically (OPLS-AA via Foyer or SMIRNOFF via OpenFF), so that I get a runnable `atom_style full` simulation without manual atom typing.
2. As a user with a box of N identical polymer chains, I want the force field applied once per similarity group and the result broadcast to all equivalent molecules, so that typing large systems does not take N times longer than necessary.
3. As a user supplying bonds as a structure array, I want molecule IDs inferred from connectivity (categorized by topological similarity), so that `atom_style molecular`/`full` runs work without manual molecule assignment.
4. As a user running ReaxFF, I want the plugin to inject `fix qeq/reaxff …`, write the q column (zeros, overwritten by QEq at runtime), and generate `pair_coeff` in the ffield element order, so that reactive runs start correctly without charge setup.
5. As a user whose structure already carries a `typing` array, I want typing skipped entirely, so that my supplied typing is respected and repeated runs are idempotent.
6. As a user, I want the `forcefield` preset combined with an MLIP potential node to fail validation with a clear `InputValidationError`, so that I get an actionable message instead of a broken run.
7. As a user, I want `structure.dat` to contain only the columns/sections my `atom_style` supports and my preset requires — e.g. no `Bonds` section for `atom_style charge` even when a bonds array exists — so that LAMMPS never errors on unexpected sections.
8. As a user, I want readable force-field type labels via `labelmap` and the `Atom Type Labels` data section, so that data files and logs are interpretable and `hybrid` styles become reachable later.
9. As a platform operator, I want preset-injected commands to pass through the same denylist, filename sanitization, and schema validation as user commands, so that presets cannot weaken the security posture.
10. As a user who does not pass `system`, I want `lammps.base` to behave exactly as before, so that existing workflows and golden files are unaffected.
11. As a user with a fully custom script, I want `lammps.raw` and `allow_unsafe_commands` to remain available, so that presets are a convenience, never a cage.
12. As a user selecting a topology-needing preset on a structure without a `bonds` array, I want a validation error naming the missing array, so that I know exactly what to supply.
13. As a workchain user, I want the base workchain to run the typing calcfunction automatically when the preset needs a typed structure; as a bare-calc user I want an `InputValidationError` telling me to run typing first, because a CalcJob cannot launch another process.
14. As a user with a positional potential (ReaxFF ffield, EAM), I want atom-type numbering to follow the potential's element order (via the kind potential-symbol mechanism), so that auto-generated `pair_coeff` matches the potential file.
15. As a third-party developer, I want to register a custom preset through an entry-point group with a declarative spec (required/optional fields, atom_style, potential constraints, command injections, validate hook), so that new initialization modes slot in without touching the validator core.
16. As a user restarting from a restart file in a topology preset, I want the existing read_data→read_restart rewrite to keep working, so that presets compose with restarts.
17. As a user parsing `write_data` outputs of `full`-style runs, I want a typed StructureData back (charges, molecule IDs, topology), so that outputs round-trip.
18. As a user running rigid-body dynamics, I want molecule groups categorized by similarity, so that `fix rigid` can be applied per molecule category with the `rigid/CG` preset.
19. As a user whose command list sets an `atom_style` conflicting with the preset's, I want a clear conflict error (same value = injection skipped), so that the rendered input is never internally inconsistent.
20. As a user, I want charges rendered into the q column from the per-atom `charges` array (kind-property fallback, else 0.0), and manual `set … q` overrides to remain possible via the command list.

## Implementation Decisions

- **New optional input**: `system` (Dict) on `lammps.base` with a `preset` key plus per-preset fields. Omitting it preserves current behavior exactly. Strict field validation: unknown keys are rejected with the list of allowed keys.
- **Preset registry**: a bundled declarative JSON table (same style as the bundled versioned command schemas) plus an entry-point group `aiida_lammps.system_presets` for third-party presets. Each preset declares: typed `required`/`optional` fields; `atom_style`; pair-style allow/deny and an `is_mlip` flag; `requires_bonds` / `requires_typed`; `command_injections`; and a `validate(structure, potential, system)` hook. The base calculation's namespace validator and `prepare_for_submission` both iterate the registry — no switch on preset names, and validation runs twice (never trust validated-once state, mirroring the potential re-scan pattern).
- **Command injection order**: the preset's `augment_commands` runs *before* command-list validation in both places, so injected commands (`atom_style`, `special_bonds`, `kspace_style`, `fix qeq/reaxff`, auto `pair_coeff`, `labelmap`) are themselves schema-checked, denylisted, and sanitized. Injections land in the setup prefix so the existing auto-`read_data` ordering still places `read_data` after `atom_style`. A user command with the same name and a different value is a conflict → `InputValidationError`; same value → injection skipped.
- **Preset-vs-potential consistency** lives next to the existing species cross-check: `forcefield` + MLIP potential (`is_mlip`) → error; `reactive` + non-ReaxFF pair style → error; `mlip` preset requires an MLIP potential plus the existing `allow_unsafe_potentials` opt-in. ReaxFF needs two files (control + ffield), so the reactive preset takes a second potential input (control file); `pair_coeff` is auto-generated from the potential's species in ffield order.
- **StructureData as the typing/topology carrier** (aiida-core fork arrays): `bonds` (M,2) + optional `bond_types`, `angles`/`dihedrals`/`impropers` + type arrays, per-atom `typing` (N,) int, `charges` (N,), `molecule_ids` (N,); kinds carry `properties['lammps_type']` and the existing potential-symbol property. ASE round-trips these arrays, which is the interchange to Foyer/OpenFF.
- **Bonds are user input only** — no bond perception from coordinates anywhere in the plugin.
- **Molecule inference**: connected components of the bonds graph under the minimum-image convention → molecule IDs; components bucketed by a Weisfeiler-Lehman canonical signature (element + bond order) into similarity categories, with an explicit isomorphism verification (VF2) to guard against hash collisions. No bonds → all molecule IDs 0, no topology sections.
- **structure.dat writer** extended beyond `atomic`/`charge` to `molecular`/`full` (and `hybrid` via labelmap later), with field filtering on two axes: the atom-vec field flags of the selected `atom_style` (q only for charge-capable styles, molecule only for molecular styles, topology sections only for bond-capable styles) AND the preset's required/ignored arrays — extra arrays are never rendered. Image flags (nx ny nz) are emitted for wrapped atoms; header counts only for included sections; no `extra/bond/per/atom` needed because `read_data` auto-sizes per-atom bond storage on its first pass. Atom-type numbering follows the potential-symbol order for positional potentials.
- **Typing calcfunction** (`lammps.typing`, a `@calcfunction`): inputs = structure (bonds array required) + `force_field` enum (`opls-aa` via Foyer, `smirnoff` via OpenFF, `trappe`); skips entirely if a `typing` array is present. **Default force field: `opls-aa` via Foyer**, declared per-preset in the registry (`default_force_field`), because OPLS-AA carries its charges intrinsically in the FF parameters — no QM charge step, deterministic, and bundled with Foyer, so the `[typing]` extra only needs Foyer+OpenMM (no Psi4-class backend). `smirnoff` (OpenFF/Sage) is the broader-coverage alternative but its AM1-BCC charges need a charge backend; `trappe` is united-atom with q=0. If the chosen FF cannot type an atom, the calcfunction raises an error listing the untyped atoms and suggesting the alternative FF. Groups molecules by similarity, runs the force field once per category on one representative, back-maps per-atom `typing`/`charges` to all members via the isomorphism mapping; outputs a new StructureData with `typing`, `charges`, `molecule_ids`, topology arrays, `lammps_type` kind properties, plus a potential node for the FF file. Foyer/OpenFF/rdkit are an optional extra (`aiida-lammps[typing]`); the calcfunction runs in the daemon's Python environment (profile requirement to document), with a CalcJob-on-a-typing-code alternative.
- **Charges**: always via the data-file q column (from `charges` array → kind-property fallback → 0.0). `forcefield` gets charges from typing; `reactive` ships q=0.0 because `fix qeq/reaxff` overwrites charges each step; `set … q` remains available for manual patches.
- **Workchain integration**: the base workchain outline gains an optional typing step that runs when the preset needs a typed structure and the input lacks the `typing` array. A bare CalcJob cannot launch processes, so it only validates typedness and raises an actionable error.
- **Parser symmetry**: the data-file parser learns `full`-style sections (q, molecule IDs, topology) so `structures` outputs round-trip typed.
- **Restart**: the existing `read_data`→`read_restart` rewrite is unchanged; topology runs should prefer `write_restart` (restart files carry topology natively).
- **Bundled presets**: `atomic` (current behavior), `mlip` (MLIP gate), `forcefield` (typed structure + bonds + FF potential → `atom_style full`, `special_bonds charmm`/amber, `pair_modify mix geometric` for OPLS, `kspace_style pppm`, `labelmap`), `reactive` (bonds + ReaxFF potential → `atom_style charge`, `fix qeq/reaxff`, auto `pair_coeff`), `rigid/CG` (bonds + constraints → `atom_style molecular`, `fix rigid` per molecule category), `hybrid` (deferred, groundwork via labelmap).
- **Preset × input compatibility matrix** (connectivity = `bonds` array present; "LAMMPS-offered potential" = single-file pair potential shipped with LAMMPS, e.g. EAM/Tersoff/SW/LJ):

  | preset | connectivity | potential |
  |---|---|---|
  | atomic | optional (ignored by the writer — no topology sections for `atom_style atomic`) | any LAMMPS-offered single-file potential, or inline `pair_coeff` |
  | mlip | optional (ignored) | MLIP model file only (`is_mlip` + `allow_unsafe_potentials` + scan `allow`) |
  | reactive | optional (ignored — `atom_style charge` has no topology) | ReaxFF: control file + ffield, two files |
  | forcefield | **required** | FF with built-in charges (OPLS-AA / SMIRNOFF / TraPPE), produced via typing |
  | rigid/CG | **required** (molecule inference) | any pair potential, LAMMPS-offered OK, plus constraints input |
  | hybrid | **required** (per-region molecule assignment) | per-region potentials |

## Testing Decisions

- **Seam 1 (highest, golden end-to-end)**: `prepare_for_submission` golden `input.in` and `structure.dat` per preset (atomic, mlip, forcefield, reactive, rigid) — prior art: the golden input.in diff tests from the command-list feature. Assert rendered bytes, not internals.
- **Seam 2 (validator)**: unit tests of the namespace validator for preset field errors, preset-vs-potential conflicts, missing `bonds`/`typing` arrays, and command-conflict detection — prior art: the existing validator/denylist tests. Assert on error message strings.
- **Seam 3 (typing core)**: pure-function tests of the typing calcfunction internals (components, WL bucketing, collision guard, isomorphism back-map, skip-if-`typing`-present) with a stubbed force-field backend so CI needs no Foyer/OpenFF; plus one optional slow integration test (tiny molecule through OPLS-AA and SMIRNOFF) gated behind the `[typing]` extra.
- **Pollution tests**: reactive preset on a structure with a bonds array → q column present, no Bonds/Angles/… sections; atomic preset on a structure with `charges`/`molecule_ids` → neither column rendered.
- **Round-trip test**: write_data output of a `full`-style run parses back into a typed StructureData.
- **Grouped-typing test**: a box of N identical chains → force field invoked once per similarity category (call count), all chains receive identical `typing`/`charges`.
- All tests assert external behavior (rendered files, error strings, output arrays), never implementation details.

## Out of Scope

- Bond perception from coordinates (ASE cutoffs, RDKit DetermineBonds) — bonds are user input only.
- Implementing the `hybrid` preset itself (per-region assignment) — deferred; only the labelmap groundwork lands now.
- A `special_bonds reaxff` keyword — does not exist in the pinned LAMMPS; reactive runs use defaults per the shipped examples.
- `extra/bond/per/atom` headroom — `read_data` auto-sizes per-atom bond storage.
- Auto-running typing inside the bare CalcJob — architecturally impossible (a CalcJob cannot submit processes); workchain-only.
- Typing schemes that depend on intermolecular environment (must be excluded from similarity bucketing) — future flag in the preset spec.
- Any change to `lammps.raw`, potcheck, or the trajectory/restart output namespaces.

## Further Notes

- Security: presets are data (bundled table) plus code (entry points); entry-point presets carry the same trust level as the plugin itself. Injected commands never bypass validation because augmentation precedes it.
- Performance: similarity-grouped typing is the main lever against slow Foyer/OpenFF runs on large systems.
- Environment: the typing extra must be installed in the daemon profile for calcfunction typing; document this and the CalcJob alternative.
