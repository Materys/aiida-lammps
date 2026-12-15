Status: resolved

# LLV2-14 — Collect ALL generated files as dynamic outputs (not just the primary dump)

Today the parser emits only: `trajectory` (primary = last dump, preferring `.bin`),
`structure` (last `write_data`), `restartfile` (first `write_restart`/`restart`).
Everything else stays only in `retrieved`. Users running multiple dumps /
multiple `write_data` / multiple restarts get no queryable outputs for them.

- Add dynamic output namespaces to `lammps.base` and `lammps.raw` (shared
  `define_calc_outputs`): `trajectories.<dump_id>` (LammpsBinaryTrajectory for
  `.bin`, LammpsTrajectory for text), `structures.<write_data_filename>`
  (StructureData), `restartfiles.<restart_filename>` (SinglefileData).
  Keys sanitized to `[A-Za-z0-9_]`. The singular `trajectory` / `structure` /
  `restartfile` outputs stay (primary/last/first) for backward compatibility.
- Parser (`parsers/base.py`): iterate ALL dump / write_data / restart commands
  whose files are in `retrieved`, not just the primary ones.
- **Acceptance**: parser unit test with 2 dumps + 2 write_data + 2 restarts ->
  all six namespace entries present plus the three singular outputs; e2e with
  real LAMMPS asserting `outputs.trajectories` has both dump entries; full suite
  green on fork + upstream; ruff clean; docs/CHANGELOG updated.


## Resolution

`define_calc_outputs` (shared by lammps.base and lammps.raw) now declares
dynamic namespaces `trajectories` (per dump id; .bin -> LammpsBinaryTrajectory,
text -> LammpsTrajectory), `structures` (per write_data file, parsed via
parse_lammps_data_file), `restartfiles` (per write_restart/restart, SinglefileData);
keys sanitized with `link_key`. Parser iterates ALL dump/write_data/restart
commands whose files are retrieved. Singular `trajectory`/`structure`/`restartfile`
kept (primary/last/first); each singular is a separately parsed node because a
node can carry only one CREATE link (caught by the e2e). Tests:
`test_parser_collects_all_generated_files_as_dynamic_outputs` (2 bin dumps + 1 text
dump + 2 write_data + 2 restarts) and the raw e2e asserts `outputs.trajectories`
has both dumps. Full suite green on fork + upstream; ruff clean.


## Resolution (follow-up: namespaces only, no singular duplicates)

AiiDA has no "reference" output: every output is a node with its own CREATE
link and a node can carry only one, so singular `trajectory`/`structure`/
`restartfile` outputs would have been duplicate nodes. Since v2 is unreleased,
the singular outputs were dropped entirely -- the namespaces ARE the outputs
and the key is the name/id. Consumers updated: `workflows/base.py` restart logic
resolves restartfile/structure via `restartfile_output_for`/`structure_output_for`
(key = link_key of the filename recorded in results / last write_data command);
`workflows/relax.py` reads the last write_data structure from
`outputs.structures`. Access pattern on real nodes: `node.outputs.trajectories["d1"]`
(dotted `in` checks don't work on the outputs manager -- use the namespace view).
