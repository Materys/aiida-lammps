Status: resolved

# LLV2-13 — Re-implement `lammps.raw` as a gated escape hatch

v2 evicted `lammps.raw` (v1 `LammpsRawCalculation`: verbatim `script` input written
as `input.in`, optional `files`/`filenames`, own parser). Re-implement it, but as an
explicit opt-in that keeps v2's safety model intact. The only thing raw bypasses is
command-list *syntax* validation; everything else stays guarded.

- New `LammpsRawCalculation` (`src/aiida_lammps/calculations/raw.py`) + entry point
  `lammps.raw` in `pyproject.toml`. Inputs mirror v1: `script` (SinglefileData,
  required), `files` (namespace of SinglefileData, optional), `filenames` (Dict,
  optional), `settings` (Dict: `additional_cmdline_params`,
  `additional_retrieve_list`), plus v2's `allow_unsafe_commands` /
  `allow_unsafe_potentials` (default False).
- Gating at prepare time:
  - the script text is scanned line-by-line (comments stripped, `&` continuations
    joined) and each line's command+args checked with
    `validation.denylist.find_denylist_hit`; any hit is rejected unless
    `allow_unsafe_commands=True` (same opt-out semantics as base);
  - every file in `files` is scanned with `potcheck.scan_and_gate`
    (`deny` absolute; MLIP requires `allow_unsafe_potentials`);
  - `filenames` values and any filename-looking arg in the script are run through
    `sanitize_filename` (CWE-78); `additional_cmdline_params` through
    `filter_cmdline_params`;
  - the script itself is written verbatim as `input.in` (no schema validation —
    that is the point of raw).
- Outputs/exit codes: same as `lammps.base` (parser_name default `lammps.base`);
  `parsers/base.py::_input_commands` falls back to parsing the retrieved `input.in`
  into a command list when the node has no `parameters` input, so trajectory /
  structure / restartfile outputs and retrieve-list discovery
  (`validation.renderer.output_filenames`) work for raw scripts too; `input.in`
  is added to the retrieve list.
- **Acceptance**: raw script runs e2e with real LAMMPS (exit 0, `results` output,
  trajectory/structure outputs when the script dumps them); denylisted script
  rejected unless `allow_unsafe_commands=True`; `deny` potential file in `files`
  rejected; filename metachar in `filenames` rejected; full suite green on
  upstream 2.7.x + fork; ruff clean; migration guide + CHANGELOG updated.

## Resolution

`LammpsRawCalculation` (`src/aiida_lammps/calculations/raw.py`) + entry point
`lammps.raw`. v1 interface kept (`script`, `files`, `filenames`, `settings`);
v2 gating added: script lines parsed by `parsers/utils.py::script_to_commands`
(comments + `&` continuations, shlex quoting) and checked with
`find_denylist_hit` (opt-out `allow_unsafe_commands`); filename-looking args
with shell metachars rejected via `sanitize_filename`; every `files` entry
potcheck `scan_and_gate` (`deny` absolute, MLIP needs `allow_unsafe_potentials`);
`filenames` values sanitized, keys cross-checked against `files`;
`additional_cmdline_params` filtered. Outputs/exit codes shared with base via
`define_calc_outputs`/`define_calc_exit_codes`; parser (`lammps.base`) derives
the command list from retrieved `input.in` when there is no `parameters` input
and builds placeholder `kind<N>` (symbol X) structures from `write_data` when
there is no `structure` input. E2E with real LAMMPS verified (exit 0, results +
5-step .bin trajectory + structure). 11 tests in tests/test_raw.py; full suite
green on upstream 2.7.x and fork 2.9.3; ruff clean.
