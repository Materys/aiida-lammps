Status: ready-for-agent

# Spec: aiida-lammps v2 — schema-driven, datacenter-safe LAMMPS plugin

## Problem Statement

The current aiida-lammps plugin is outdated relative to modern aiida-core and LAMMPS:
it only exposes a fixed block-dict input (plus a raw-script escape hatch), stores
trajectories as zips of text dumps, has no validation of the LAMMPS input script, and
gives no answer to the fact that the plugin runs on a cloud platform where users upload
untrusted machine-learning potential files (MACE, .pth, pickle/torch containers). LAMMPS
itself contains verified command-injection and code-execution vectors (shell/python/
plugin/mdi commands, pickle-loading `pair_style mliap unified`, and a confirmed CWE-78
OS-command injection via `.gz` output filenames passed to `popen`). A platform deployment
needs a hard security posture without losing the flexibility of full LAMMPS input.

## Solution

Refresh the plugin as aiida-lammps v2 (breaking change):

- `lammps.base` becomes a schema-driven, single-run generator: the user provides an
  ordered command list validated against a versioned schema (one bundled JSON schema per
  pinned LAMMPS release, generated from the official docs, selected via
  `settings.schema_version`). Multi-stage runs are repeated action commands in one node;
  restarts auto-rewrite the command list (`read_data` → `read_restart`, `reset_timestep`).
- A hard denylist of dangerous LAMMPS commands/styles (shell, python, plugin load, mdi,
  imd/ipi, geturl, kim, dump movie, molfile, runner, variable getenv/file/atomfile) is
  enforced at validation; the only opt-out is the per-run input `allow_unsafe_commands`
  (default False). Output filenames are sanitized against the CWE-78 popen injection.
- Machine-learning potentials are always scanned — at upload (wasm sandbox) and re-scanned
  at calc time by a scan-only Rust scanner (potcheck): an allowlist pickle VM that never
  executes the payload. MLIP files and `pair_style mliap unified` additionally require
  the per-run input `allow_unsafe_potentials` (default False) AND a scan verdict of
  `allow`; `deny` is absolute. Data-only potentials (ACE .yace, SNAP, EAM, …) need no
  flag. DeepMD is unsupported. No conversion utility is shipped.
- Trajectories default to a new binary-trajectory data type wrapping the raw LAMMPS
  binary dump with chunked random access; dump parameters (column names, aliases) are
  stored as node attributes. Text dumps keep the legacy zip trajectory with the same
  read API shape.
- `lammps.relax` and `lammps.md` are remade flat on top of `lammps.base` (additive
  `lammps.commands` input). `lammps.raw` is evicted. v1 filename options are dropped.
- The plugin targets the aiida-core fork with `Kind.properties` (per-element potential
  metadata) and degrades gracefully on upstream aiida-core.
- The platform enforces per-user permissions by forcing/validating the two
  `allow_unsafe_*` inputs at job submit; the plugin contains no platform or per-user
  logic.

## User Stories

1. As a regular AiiDA user, I want to write the full LAMMPS input as an ordered command
   list, so that I can use any LAMMPS command without a raw-script escape hatch.
2. As a regular AiiDA user, I want the command list validated against the schema of my
   LAMMPS release, so that typos and wrong arities are caught before submission.
3. As a regular AiiDA user, I want to select the schema version explicitly, so that my
   input is validated against the LAMMPS build I actually run.
4. As a regular AiiDA user, I want multi-stage protocols (e.g. relax then MD) in one
   calculation, so that restarts and chaining stay clean inside one node.
5. As a regular AiiDA user, I want restarts to auto-rewrite my command list
   (`read_data` → `read_restart`, `reset_timestep`), so that a walltime-killed run
   resumes without me editing the input.
6. As a regular AiiDA user, I want to opt into a denylisted command for one run via an
   explicit input, so that the default stays safe but I am not blocked when I own the
   machine.
7. As a platform user, I want to upload a MACE/NequIP/SevenNet model and use it via
   `pair_style mliap unified`, so that I don't have to convert it myself.
8. As a platform user, I want every uploaded model scanned in a sandbox before it is
   stored, so that a malicious pickle cannot execute on upload or compute nodes.
9. As a platform user, I want the scan re-run at calculation time, so that a forged
   scan verdict on a node cannot smuggle in a dangerous file.
10. As a platform user, I want MLIP execution to require my explicit per-run opt-in,
    so that dangerous pair styles are never used by default.
11. As a platform user, I want denied files to be unexecutable under any flag, so that
    a proven-malicious payload has no override.
12. As a platform operator, I want per-user permission enforced at job submit by
    forcing the opt-in inputs, so that the plugin stays platform-agnostic.
13. As a platform operator, I want output filenames sanitized, so that the upstream
    `.gz` popen command injection cannot be triggered through the plugin.
14. As a user, I want trajectories stored as compact binary with random access per
    step, so that large MD trajectories are cheap to store and fast to slice.
15. As a user, I want the same read API for binary and text trajectories, so that
    downstream code does not care which format was produced.
16. As a user, I want dump column names and aliases recoverable from the calc, so that
    positional binary dumps remain interpretable.
17. As a user, I want `lammps.relax` and `lammps.md` with the same flat command-list
    interface, so that high-level workflows compose with `lammps.base`.
18. As a user, I want clear errors when LAMMPS fails mid-script, with partial results
    attached, so that I can diagnose without losing the run.
19. As a user migrating from v1, I want a migration guide, so that I can update my code
    to the breaking v2 interface.
20. As a user, I want the potential's element mapping validated against the structure
    kinds, so that species mismatches fail before submission.
21. As a developer, I want CI that re-scrapes the LAMMPS docs and flags schema drift,
    so that bundled schemas stay in sync with pinned releases.
22. As a developer, I want golden input-script diff tests, so that renderer changes are
    reviewable and intentional.

## Implementation Decisions

- `lammps.base` keeps its name and becomes the v2 command-list calculation; `lammps.raw`
  is evicted (no raw-script path, no legacy block-dict mapper). v2 is breaking.
- Input shape: a Dict port holding `schema_version` and an ordered `commands` list of
  `{command, args}` objects; `settings.schema_version` takes precedence over the
  top-level key. Action commands are repeatable (multi-stage in one node).
- New per-run Bool inputs on `lammps.base`, inherited unchanged by `lammps.relax` /
  `lammps.md`: `allow_unsafe_commands` (permits denylisted commands for this run),
  `allow_unsafe_potentials` (permits MLIP model files and `pair_style mliap unified`,
  only together with a passing scan). Both default False. No profile options, no
  per-user mechanism in the plugin.
- Versioned schema: one bundled JSON schema per pinned LAMMPS release, generated at
  build time by scraping the official docs (commands + style families +
  `required_package`); strict on names/arity/enums, loose on free-form args.
- Denylist enforced at validation with hard error naming the offending commands;
  entries verified against LAMMPS source (shell→system(), python command/variables/
  fixes, plugin load dlopen, mdi TCP listener, fix imd/ipi sockets, geturl, kim,
  dump movie popen, dump molfile/region2vmd dlopen, pair_style runner, variable
  getenv/file/atomfile). `include`/`jump` allowed with filename rules.
- CWE-78 mitigation (until upstream fixes): every filename arg sanitized (reject
  shell metacharacters and `..`), cmdline params `-mdi`/`-in`/`-pk` filtered.
- Potential pipeline: upload scan in a wasm sandbox (fuel/memory/deadline limited) by
  the potcheck crate (pure Rust, no fs/process/network; ABI = bytes in → JSON report
  out); verdicts `allow`/`deny`. Calc-time re-scan with the shipped native binary;
  mliap requires `allow_unsafe_potentials=true` AND verdict `allow`; `deny` absolute.
  The AiiDA potential data type carries only `pair_style`, `species`, `model_family`,
  `scan_verdict` (auto-detected); full reports stay in platform metadata. Integrity of
  stored files relies on AiiDA's content-addressed repository (no calc-time re-hash).
  Species check against structure kinds via `kind.properties` from the aiida-core fork,
  degrading via `getattr` on upstream. Optional 1-atom `run 0` pre-flight, off by
  default. No ACE converter in v2; DeepMD unsupported.
- New `LammpsBinaryTrajectory` data type (entry point `lammps.binary_trajectory`):
  raw LAMMPS binary dump stored unparsed; attributes `field_names`, `aliases`,
  `magic`, `revision`, `endian`, `number_steps`, `time_steps`, `step_offsets` (built by
  one linear scan, cached); API `get_step(i)`, `iter_steps()`, `iter_step_data()`;
  step shape `{timestep, natoms, cell, pbc, fields: {col: ndarray}}`. Binary is the
  default trajectory; explicit text dumps produce the legacy zip trajectory with the
  same read API. Dump parameters come from the calc's dump commands, not the binary.
- Process behavior: generic output parser; v1-inherited exit codes (run error 309,
  walltime 400, minimize non-convergence 401/402); mid-script failure = hard error with
  partial results; restart auto-rewrite of the command list; binary restartfiles.
- Dependency pin: aiida-core fork `rikigigi/aiida-core @ da606c11a`; code degrades on
  upstream 2.7.x.
- Workchains: exactly `lammps.base` / `lammps.relax` / `lammps.md`, the latter two flat
  on top of `lammps.base`.

## Testing Decisions

- Test external behavior only: rendered `input.in` golden diffs, validation errors,
  parser outputs, trajectory reads — not internal state.
- Denylist tests: every denylisted entry rejected by default and permitted only with
  the flag; CWE-78 regression with the confirmed `.gz` payloads (quote/`$()`/backtick
  variants) rejected by filename rules.
- Potential pipeline tests: benign pickle → `allow`; `posix.system` payload → `deny` and
  not executed (host and wasm-under-wasmtime); benign model without the flag → mliap
  refused; with flag → emitted; `deny` with flag → refused; forged verdict attribute →
  calc-time re-scan rejects; species mismatch rejects.
- Trajectory tests: round-trip against a real binary dump; chunked read equals full
  read; truncated/corrupt file raises cleanly.
- Parser fixtures: failing run (309 + partial outputs), walltime kill (400), minimize
  non-convergence (401/402), restart auto-rewrite.
- CI: schema drift re-scrape; full suite green on the fork pin and on upstream 2.7.x.
- Ticket breakdown with per-ticket acceptance criteria: see
  `aiida-lammps-v2-tickets.md` (LLV2-01 … LLV2-11).

## Out of Scope

- The Materys platform side (GenericAsset upload window, wasm upload worker, S3 storage,
  per-user permission enforcement at submit). Contract only: upload-report JSON +
  auto fields + bundle zip.
- Any model conversion utility (MACE→ACE etc.): removed from the plan.
- Upstream LAMMPS fixes and the security report to LAMMPS developers: not part of this
  plan (plugin-side mitigation is mandatory regardless).
- DeepMD `.pb` support and `pair_style runner`.
- Retro-compatibility shims for the v1 interface.

## Further Notes

- Full reviewed plan of record: `aiida-lammps-v2-spec.md` (15 sections, decisions locked
  in §11/§15). Ticket list: `aiida-lammps-v2-tickets.md`.
- Verified upstream facts: CWE-78 `.gz` popen injection confirmed by executing payloads
  against a locally built LAMMPS; denylist evidence cites LAMMPS source file:line.
- potcheck prototype already exists (scan-only VM, native + wasm builds, host and wasm
  tests passing) and is the starting point for the scanner ticket.
- To publish this spec to the project issue tracker with the `ready-for-agent` label,
  the tracker setup is needed first (`/setup-matt-pocock-skills`); nothing has been
  published.
