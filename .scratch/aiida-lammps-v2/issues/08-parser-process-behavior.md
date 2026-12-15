Status: resolved

# LLV2-08 — Parser & process behavior


- Generic `lammps.out` parser; outputs: binary trajectory ALWAYS by default — the default dump template always emits `.bin`; legacy zip only for an explicit non-`.bin` dump filename — same read API shape, §14,
  variables output optional. Outputs: fixed ports, producer-dependent ones required=False and unset when the command list has no producing command (spec §7/§11); `write_data` in the list → final StructureData parsed from the written data file. Multiple `dump` commands: primary = LAST in the list (holds the final state; last frame = end-of-run), preferring the last `.bin` dump if any; it becomes the `trajectory` output, the rest stay in `retrieved`.  Exit codes inherited from v1 (309 run error, 400 walltime,
  401/402 minimize non-convergence; §8). Mid-script failure → hard error with partial
  results attached. Restart auto-rewrite of the command list: `read_data` →
  `read_restart <file>`, `reset_timestep` injected (§8, §15 Q3). Binary restartfiles.
- **Acceptance**: parser fixtures incl. failing runs (exit 309 with partial outputs),
  walltime-killed run (400), minimize non-convergence (401/402); restart rewrite unit
  test. Depends on LLV2-03, LLV2-07. Final StructureData must reuse the input kinds (Kind objects, incl. `properties` on the fork) — test that kind properties survive.

## Resolution

v2 parser: generic lammps.out parse, 309 with partial results attached, 400 walltime, 401/402 minimize non-convergence; binary trajectory default, last dump primary (prefer .bin); write_data -> StructureData reusing input Kinds (properties survive, tested on fork+upstream); restart auto-rewrite read_data->read_restart + reset_timestep; restartfile output.
