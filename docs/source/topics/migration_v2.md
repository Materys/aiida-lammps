# Migrating from aiida-lammps v1 to v2

aiida-lammps **v2 is a breaking change**. This guide shows how to convert v1
code to the v2 interface.

## Breaking changes at a glance

| v1 | v2 |
|---|---|
| `lammps.raw` calculation (raw input script) | still available, but **gated**: the script is denylist-scanned and filename-sanitized, `files` are potcheck-scanned — use `lammps.base` with a command list for full schema validation |
| block-dict `parameters` (`md`/`minimize` namelists) | ordered `commands` list of `{command, args}` validated against a versioned schema |
| `metadata.options.*_filename` inputs | **dropped** — fixed filenames (`input.in`, `structure.dat`, `potential.dat`, `lammps.out`, `log.lammps`) |
| text-dump trajectory zip only | binary trajectory (`.bin`) by default with random access; legacy zip only for explicit non-`.bin` dumps |
| potential metadata (KIM tags, `atom_style`, `units` on the node) | `LammpsPotentialData` carries only `pair_style`, `species`, `model_family`, `scan_verdict`; the model file is scanned at creation and re-scanned at calc time |
| `lammps.relax` / `lammps.md` block-dict inputs | flat on top of `lammps.base`: additive `lammps.commands` |

## 1. From `lammps.raw` / raw script to a command list

v1:

```python
script = orm.SinglefileData(io.StringIO("units lj\natom_style atomic\n...\nrun 100\n"))
calc = CalculationFactory("lammps.raw")
```

v2 — write the same script as an ordered command list:

```python
commands = [
    {"command": "units", "args": ["lj"]},
    {"command": "atom_style", "args": ["atomic"]},
    {"command": "lattice", "args": ["fcc", "0.8442"]},
    {"command": "region", "args": ["box", "block", "0", "20", "0", "20", "0", "20"]},
    {"command": "create_box", "args": ["1", "box"]},
    {"command": "create_atoms", "args": ["1", "box"]},
    {"command": "mass", "args": ["1", "1.0"]},
    {"command": "pair_style", "args": ["lj/cut", "2.5"]},
    {"command": "pair_coeff", "args": ["1", "1", "1.0", "1.0", "2.5"]},
    {"command": "fix", "args": ["1", "all", "nve"]},
    {"command": "run", "args": ["100"]},
]
calc = CalculationFactory("lammps.base")
inputs = {"parameters": orm.Dict({"commands": commands}), ...}
```

If you really need the verbatim script (exotic or new commands outside the
schema), `lammps.raw` is still there as a gated escape hatch — same `script` /
`files` / `filenames` inputs as v1, but the script is scanned line-by-line
against the denylist (opt-out: `allow_unsafe_commands=True`), every `files`
entry is potcheck-scanned (`deny` is absolute; MLIP needs
`allow_unsafe_potentials=True`), and filenames / extra cmdline params are
sanitized/filtered as in `lammps.base`:

```python
calc = CalculationFactory("lammps.raw")
run_get_node(calc, code=code, script=script_node, files={"structure": structure_file}, ...)
```

The command list is validated against the bundled schema of your LAMMPS
release before submission (unknown commands, wrong arity and bad style names
fail fast). Select the schema explicitly with `settings.schema_version`
(default: latest bundled), e.g. `orm.Dict({"schema_version": "lammps-13Nov2026"})`.

`read_data` is auto-inserted if absent; when a structure input is given, the
plugin writes `structure.dat` (and `potential.dat`) for you.

## 2. From block-dict `parameters` to commands

v1:

```python
parameters = orm.Dict({"md": {"system": {...}, "control": {...}, "ensemble": {...}}})
```

v2: express the same run as commands (`fix nvt ...`, `run ...`). Multi-stage
protocols (relax then MD) are simply repeated action commands in one list.
Restarts auto-rewrite `read_data` → `read_restart <file>` and inject
`reset_timestep 0`, so a walltime-killed run resumes without editing the input.

## 3. Security opt-ins (new in v2)

Dangerous LAMMPS commands/styles (`shell`, `python`, `plugin load`, `mdi`,
`geturl`, `kim`, `fix imd/ipi`, `pair_style runner`, `dump movie/molfile`,
`variable getenv/file/atomfile`, …) are denylisted at validation. Permit them
for one run with:

```python
inputs["allow_unsafe_commands"] = orm.Bool(True)
```

Machine-learning potential files (MACE/NequIP/SevenNet `.pth` etc.) and
`pair_style mliap unified` require **both** a passing scan and:

```python
inputs["allow_unsafe_potentials"] = orm.Bool(True)
```

A `deny` scan verdict is absolute — no flag overrides it. Output filenames
are sanitized against the CWE-78 `.gz` popen injection; shell metacharacters
in filenames are rejected before rendering.

## 4. Potential data

v1:

```python
potential = LammpsPotentialData.get_or_create(path, pair_style="eam/fs", species=["Fe"], atom_style="atomic", units="metal", ...)
```

v2 — the factory runs the potcheck scan at creation:

```python
potential = LammpsPotentialData.from_file("Fe_2.eam.fs", pair_style="eam/fs", species=["Fe"])
```

The node carries only `pair_style`, `species`, `model_family`, `scan_verdict`.
`atom_style`/`units` are now plain commands in the command list. The `potential`
input is **optional**: omit it when using a built-in pair style with inline
`pair_coeff` parameters (`pair_coeff * * 0.1 1.0`) -- `potential.dat` is then not
written and no scan/species check runs; referencing `potential.dat` in a command
without a `potential` input is rejected. Specifying *neither* (no `potential` and no
`pair_style` command) is rejected at validation time; specifying *both* is allowed
(the file is still scanned, with a warning if no command references it). Species are
validated against the structure's kinds (`Kind.properties` on the aiida-core
fork, e.g. `potential_symbol`), degrading gracefully on upstream aiida-core.

## 5. Trajectories

Binary by default (`lammps.binary_trajectory`, raw `.bin` with chunked random
access: `get_step(i)`, `get_step_header(i)`, `get_headers()`, `iter_steps()`,
`iter_step_data()`; step shape `{timestep, natoms, cell, pbc, fields}`). An
explicit non-`.bin` dump filename still produces the legacy zip trajectory
with the same read API shape. Dump column names are stored as node attributes
(`field_names`, `aliases`).

Every generated file is a queryable output via dynamic namespaces (the key
IS the name/id, so there are no duplicate singular outputs -- a node can carry
only one CREATE link): `outputs.trajectories.<dump_id>` (one entry per `dump`
command), `outputs.structures.<name>` (one per `write_data`, parsed to
StructureData), `outputs.restartfiles.<name>` (one per `write_restart`/`restart`).
Access them as `node.outputs.trajectories["d1"]` etc.

## 6. Workflows

```python
# v2: lammps.base stays the low-level building block; relax/md are standalone
# high-level templates — pass the setup commands via lammps.parameters.commands
# and configure the run through the relax.* / md.* knobs, which the workchain
# translates into appended commands.
run_get_node(LammpsRelaxWorkChain,
    lammps={"code": code, "structure": s, "potential": pot,
             "parameters": orm.Dict({"commands": base_commands}),
             "metadata": {"options": {"resources": {"num_machines": 1}}}},
    relax={"etol": orm.Float(1e-6), "ftol": orm.Float(1e-6),
           "maxiter": orm.Int(1000), "maxeval": orm.Int(10000),
           # optional variable-cell (meta-convergence) relax, as in v1:
           "volume": orm.Bool(True),
           "target_pressure": orm.Dict({"iso": 0.0}),
           "max_volume_change": orm.Float(0.05),      # vmax for fix box/relax
           "max_meta_convergence_iterations": orm.Int(5),
           "volume_convergence": orm.Float(0.01)})

run_get_node(LammpsMDWorkChain,
    lammps={"code": code, "structure": s, "potential": pot,
             "parameters": orm.Dict({"commands": base_commands}), ...},
    md={"steps": orm.Int(1000), "algo": orm.Str("verlet"),          # -> run_style verlet
        "integrator": orm.Str("npt"),                                # -> fix aiida_md all npt ...
        "integrator_constraints": orm.Dict({"temp": [300, 300, 100], "iso": [0.0, 0.0, 1000]}),
        "velocity": orm.Dict({"temp": 300, "seed": 87287})})         # -> velocity all create ...
```

`lammps.relax` appends `minimize <etol> <ftol> <maxiter> <maxeval>` +
`write_restart` + `write_data` (convergence loop with auto-restart). With
`relax.volume=True` it appends `fix box/relax` (from `relax.volume`/`relax.shape`/
`relax.target_pressure`/`relax.max_volume_change`/`relax.nreset`) and runs the
v1-style **meta-convergence** loop: one `lammps.base` workchain per iteration,
comparing the cell volume between iterations until the relative difference is
below `relax.volume_convergence` (or `relax.max_meta_convergence_iterations`
is reached). `lammps.md` appends
`run_style`/`fix`/`velocity`/`run` from the `md.*` knobs (each only if not
already in the command list; `md.algo`/`md.integrator` are validated against
the bundled schema). Both expose `lammps.allow_unsafe_commands` /
`lammps.allow_unsafe_potentials`.

## 7. Dependency pin

v2 targets the Materys aiida-core fork (adds `Kind.properties`):

```
aiida-core @ git+https://github.com/rikigigi/aiida-core@da606c11a67b4033b51c0102323e701789a5f2b8
```

locally installed editable from `~/Projects/aiida/aiida-core` (branch
`rebase-20261019`). The plugin degrades gracefully on upstream aiida-core
2.7.x (`getattr(kind, "properties", {})`).
