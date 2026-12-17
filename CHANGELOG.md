# Changelog

## v2.0.0 (unreleased) — BREAKING

- New bundled system preset **`rigid/water`**: classical solute + rigid 3-point water the LAMMPS-native way (official TIP3P how-to) — water parameters injected as `pair_coeff`/`bond_coeff`/`angle_coeff` lines (bundled `opls-tip3p`/`tip3p`/`spce` tables in `aiida_lammps.water`, units real), charges in the q column, `fix aiida_rigid ... rigid molecule` defaulting to the water molecule groups; new `water_model` input on `lammps.typing`; new generic `context_hook` preset registry key; `*_coeff` commands are multi-instance during preset augmentation. Also fixes from the 4d7ff60 review: `_normalize_14_scales` anchors on the non-water 1-4 scales (water-first `ff1+ff2` no longer zeroes the protein's 1-4), an explicit standalone water model in a `+` combination replaces the bundled water XML (exactly one water model loads), and combination error messages name the offending part.
- `lammps.base` is now a schema-driven, single-run generator: the input is an ordered command list (`parameters.commands`, list of `{command, args}`) validated against a versioned bundled JSON schema (one per pinned LAMMPS release, selected via `settings.schema_version`).
- `lammps.raw` is re-implemented as a **gated escape hatch**: the verbatim `script` is not schema-validated but is scanned line-by-line against the denylist (opt-out `allow_unsafe_commands`), every `files` entry is potcheck-scanned (`deny` absolute, MLIP needs `allow_unsafe_potentials`), and filenames/extra cmdline params get the same CWE-78 treatment as `lammps.base`. The v1 block-dict `parameters` input and the `metadata.options.*_filename` inputs are **dropped**.
- Hard denylist of dangerous LAMMPS commands/styles (shell, python, plugin load, mdi, imd/ipi, geturl, kim, dump movie/molfile, pair_style runner, variable getenv/file/atomfile), opt-out per run via `allow_unsafe_commands` (default False).
- CWE-78 mitigation: all filename args sanitized against the `.gz` popen injection; `-mdi`/`-in`/`-pk` filtered from `additional_cmdline_params`.
- ML potential files are scanned at upload and re-scanned at calc time by the scan-only `potcheck` Rust scanner; MLIP files / `pair_style mliap unified` additionally require `allow_unsafe_potentials` (default False); a `deny` verdict is absolute. No prebuilt binary is shipped in git: the native binary is built with cargo (tox/CI build it right after `pip install`; `find_binary` lazily builds it as a fallback). The wasm build is only for the platform upload worker, not this repo's CI.
- `LammpsPotentialData` now carries only `pair_style`, `species`, `model_family`, `scan_verdict`; the `potential` input of `lammps.base` is optional (built-in pair styles with inline `pair_coeff` need no potential file).
- New `LammpsBinaryTrajectory` data type (`lammps.binary_trajectory`): raw binary dump with chunked random access; binary is the default trajectory, legacy zip only for explicit non-`.bin` dumps.
- All generated files are dynamic outputs keyed by name/id: `outputs.trajectories.<dump_id>`, `outputs.structures.<write_data_name>`, `outputs.restartfiles.<restart_name>` (no duplicate singular outputs).
- `lammps.relax` / `lammps.md` are standalone high-level templates on top of `lammps.base`: setup commands via `lammps.parameters.commands`, run configured through `relax.*` / `md.*` knobs (`md.algo`/`md.integrator`/`md.integrator_constraints`/`md.velocity`/`md.steps`) translated into appended `run_style`/`fix`/`velocity`/`run` commands.
- `lammps.relax` ports the v1 variable-cell **meta-convergence** loop: with `relax.volume=True` it appends `fix box/relax` (from `relax.shape`/`relax.target_pressure`/`relax.max_volume_change`/`relax.nreset`) and submits one `lammps.base` workchain per meta iteration until the relative cell-volume change is below `relax.volume_convergence` (bounded by `relax.max_meta_convergence_iterations`); each iteration re-reads the previous `write_data` structure (image-flag aware parser).
- Restarts auto-rewrite the command list (`read_data` -> `read_restart`, `reset_timestep`); v1-inherited exit codes (309/400/401/402) kept; mid-script failure attaches partial results.
- Dependency pin: aiida-core fork `rikigigi/aiida-core @ da606c11a` (`Kind.properties`); degrades gracefully on upstream aiida-core 2.7.x. Python >= 3.10.
- `lammps.typing` force-field registry is now **static** (no free-form `smirnoff:<ff>` / `foyer:<spec>` / `espaloma:<model>` syntax; custom FFs via `register_force_field`). Registered: `opls-aa`/`oplsaa` (Foyer), `smirnoff`/`sage`/`parsley`/`openff-<2.3.0..2.0.0, 1.5.1>` (OpenFF), `amber19`/`amber14`/`charmm36`/`charmm36-2024`/`lipid17`/`lipid21`/`tip3p`/`spce` (new OpenMM-direct backend typing template XMLs with `openmm.app.ForceField` — charges from the XML, no AmberTools; 4/5-point water models not registered, LAMMPS cannot represent their virtual sites), `gaff2-bcc`/`gaff2-resp` (AmberTools). Dropped as unreliable/absent in current engines: `uff`, `dreiding`, `charmm36m`, legacy `amber03/10/99sb/99sbildn`, `smirnoff99frosst`, `gaff-bcc`, `trappe`, `espaloma`. Default OpenFF force field is now `openff-2.3.0`.
- See `docs/source/topics/migration_v2.md` for the v1 -> v2 migration guide.
- `lammps.typing` now emits a **LAMMPS coeff file** on the potential node (label-keyed `Pair/Bond/Angle/Dihedral/Improper Coeffs` sections, LAMMPS `real` units) for the Foyer, OpenMM-direct and GAFF-BCC backends, and the calc expands `*_coeff ... <potential.dat> ...` commands into inline id-keyed coeff commands at submission (`expand_potential_coeff_commands` in `validation/renderer.py`), auto-inserting the needed `pair/bond/angle/dihedral/improper_style` commands. Details:
  - multi-term (CHARMM/AMBER/OpenFF) torsions are exported as one coeff line per Fourier term with per-term dihedral type labels (`<base>`, `<base>~2`, ...; the quartet is listed once per term in the data file; weight 1.0 on the first term only, so the 1-4 nonbonded is counted once per quartet — matching the engine's `lj14scale`/`coulomb14scale`);
  - CHARMM Urey-Bradley 1-3 terms (carried as extra bonds by the OpenMM XMLs) are exported as 5-arg `Angle Coeffs` and `angle_style charmm` is selected automatically;
  - OpenMM-direct typing keeps distinct atom types separate (`parmed.openmm.load_topology(..., condense_atom_types=False)`) and includes wildcard torsions that parmed flags as impropers;
  - data files are written with `Atom Type Labels` before `Masses` and `labelmap` after `read_data` (LAMMPS requirements).
  - Verified end-to-end against OpenMM: ethanol typed with `charmm36` run through the real calc helpers + LAMMPS reproduces the OpenMM `Context` potential energy to 4e-5 relative (168.182 vs 168.175 kcal/mol).
  - Foyer/OPLS-AA R-B torsions (`rb_torsions`, c0..c5) are converted to charmm-style Fourier terms (`_rb_to_fourier`, verified against `openmm.RBTorsionForce`); the charmm-dihedral 1-4 weight is 1.0 only for CHARMM-family XMLs, 0.0 for amber/OPLS/OpenFF/GAFF (1-4 then comes from `special_bonds` in the pair style). Foyer oplsaa ethanol through the real calc helpers + LAMMPS: 153.315 vs 153.328 kcal/mol (rel diff 9e-5).
  - The OpenFF/SMIRNOFF backend now builds its coeff file directly from the SMIRNOFF parameter handlers (SMIRKS labels, sanitized to be coeff-file-safe: whitespace stripped, `#` -> `at`), replacing the openff-interchange `to_lammps` path which produced numeric ids / failed without positions. Handler tag names fixed (`Bonds`/`Angles`/`ProperTorsions`/`ImproperTorsions`); multi-term torsions use the per-term `~N` labels. Verified: openff-2.3.0 ethanol through the real calc helpers + LAMMPS gives 178.308 vs 178.312 kcal/mol (rel diff 2e-5, manual SMIRNOFF reference).
  - Registry: `parsley` now maps to the bundled `openff-1.3.0` offxml; `openff-1.5.1` dropped (not shipped by openff-forcefields). Note: openff <= 2.2.x needs AmberTools on PATH for am1bcc charges; openff-2.3.0 has native am1bcc.
  - Force-field combination: `"ff1+ff2+..."` names combine bundled FFs of the same engine (openmm XML lists get conflicting `NonbondedForce` 1-4 scales normalized via `_normalize_14_scales`; openff offxml lists are passed as a list to `ForceField`). Pre-registered water combos: `amber19-spce`, `amber14-spce`. OPLS-AA + water is not offered: foyer's bundled `oplsaa.xml` is GROMACS class-based (no SMARTS) and cannot merge with openmm template water XMLs — use openff (bundles water) or amber for solvated organics, or `register_force_field` with a SMIRKS-format OPLS XML.


- Fixing an issue in the documentation caused by the fact that the molecular dynamics module file was called md, causing a confusion on whether it was the file extension of the actual file name. Changes the name of the file `src/aiida_lammps/workflows/md.py` for `src/aiida_lammps/workflows/molecular_dynamics.py`

## v1.0.2 2024-04-26

- Fixing an issue in which some LAMMPS vectorial properties were not working properly.
- Changed how the formatting of the dump command is done to prevent issues from vectorial quantities with undetermined size.
- Added the capability to override the dimension and boundary commands in LAMMPS.
- Pinning the version of jsonschema to avoid issues with python>=3.9.

## v1.0.1 2023-11-28

Minor internal improvements to the code base

## v1.0.0 2023-11-28

⬆️ Support for aiida-core >= 2.0.0

- drop support for python<3.8
- fix deprecation warnings

♻️ Refactoring of the plugin
- Removed the old Calculation interfaces and replaced them by a more flexible instances, either by passing a set of parameters that describe a single stage `LAMMPS` run (`LammpsBaseCalculation`) or by passing the input script directly (`LammpsRawCalculation`).
- Removed the old potential dataclasses, changed them by the `LammpsPotential` class where a potential file can be passed and tagged with a set of attributes to improve qurying.
- Improved the parsing to better handle errors, custom global and site dependent computes.
- Documentation style chaned to MysT
- Coding style changed to black.


✨ Added `LammpsRawCalculation`
This is a `CalcJob` that can handle calculations in which the `LAMMPS` input script and necessary files are explicitly given.

✨ Added `LammpsBaseCalculation`
This is a `CalcJob` that takes a set of parameters and constructs the `LAMMPS` input file for a single stage calculation.

✨ Added `LammpsBaseWorkChain`
A `WorkChain` wrapper for the `LammpsBaseCalculation` to harness the `BaseRestartWorkchain` from `aiida-core` and allow error correction and automatic restarting of the calculation.

✨ Added `LammpsMDWorkChain`
A `WorkChain` that deals specifically with MD runs in `LAMMPS`.

✨ Added `LammpsRelaxWorkChain`
A `WOrkChain` that deals with structural optimization via the `minimize` method in `LAMMPS`.


## v0.8.0  2020-09-29

✨ Support for aiida-core >= 1.4.0

- drop support for python<3.5
- remove `six` dependency
- fix deprecation warnings
- improve pre-commit code style
- add Github CI, tox.ini and docker-compose.yml for improved test infrastructure

♻️ Refactor potential plugins:
Potential plugins are now structured as a class, which inherit from an abstract base class.

✨ Add `MdMultiCalculation`:
This is a generalisation of MdCalculation, which can sequentially run 1 or more integration 'stages', that may have different integration styles and dump rates

✨ implement `LammpsTrajectory`: Instead of using `aiida.orm.TrajectoryData` use a bespoke data object, that directly stores the trajectory file. The trajectory file is also read/stored in step chunks, so will not over exert the memory buffer, and is stored in a compressed zip file. In testing, this halved the memory footprint.

## v0.4.1b3  2019-06-26

Support for aiida-core v1.0.0b3
