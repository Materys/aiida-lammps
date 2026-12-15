Status: resolved

# LLV2-09 — Workchains `lammps.relax` / `lammps.md` on the flat v2 interface


- Remade on top of `lammps.base` (additive `lammps.commands` input); relax = convergence
  loop, md = template. No legacy block-dict mapping — breaking change (§11).
- **Acceptance**: relax converges on a test system through a walltime kill + auto
  restart; md produces the templated command list; both expose the two
  `allow_unsafe_*` inputs. Depends on LLV2-03, LLV2-08.

## Resolution (updated after clarification)

lammps.base remains the low-level building block (ordered command list). relax/md
are standalone high-level templates: setup via `lammps.parameters.commands`, run
configured through `relax.*` (etol/ftol/maxiter/maxeval) and `md.*` (steps/algo/
integrator/integrator_constraints/velocity/run_keywords) knobs, translated into
appended `minimize`+`write_restart` (relax) and `run_style`/`fix`/`velocity`/`run` (md)
commands; md.algo/md.integrator validated against the bundled schema. MD e2e with real
LAMMPS verified (generated input.in shown in test run). Both expose lammps.allow_unsafe_*.

## Resolution (meta-convergence port)

v1 variable-cell meta-convergence ported into v2 `lammps.relax`: `relax.volume` /
`relax.shape` / `relax.target_pressure` / `relax.max_volume_change` / `relax.nreset`
render the `fix aiida_box ... box/relax ...` command; with `relax.volume=True` the
workchain runs an outer meta loop submitting one `LammpsBaseWorkChain` per iteration
(each re-reading the previous `write_data aiida_final.dat` structure) and stops when
the relative cell-volume change is below `relax.volume_convergence` or
`relax.max_meta_convergence_iterations` is reached. Fix required in
`parsers/utils.py::parse_lammps_data_file`: modern `write_data` appends image flags
(`id type x y z nx ny nz`) and a non-origin-aligned box after box/relax — the parser
now uses the `Atoms # <style>` header to locate the coordinate columns and shifts
positions by the box origin. E2e with real LAMMPS (13 Nov 2026 build): fcc LJ a=1.7 ->
a=1.5496, 2 meta iterations, relative volume diff 7.6e-6 < 1e-3, exit 0
(`test_relax_meta_convergence_end_to_end`).

## Resolution (original flat version)

lammps.relax (appends minimize+write_restart, convergence loop) and lammps.md (templated run) flat on lammps.base via lammps.commands; both expose lammps.allow_unsafe_*; relax e2e run exit 0 with trajectory+restartfile outputs.
