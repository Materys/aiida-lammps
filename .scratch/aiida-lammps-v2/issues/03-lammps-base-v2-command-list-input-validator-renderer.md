Status: resolved

# LLV2-03 — `lammps.base` v2: command-list input, validator, renderer


- Replace v1 block-dict input with the ordered command list (§6 JSON shape). Ports:
  `structure`, `potential` (LammpsPotentialData), `parameters` (Dict holding
  `schema_version` + `commands`), `settings.schema_version` (takes precedence, §4/§15
  Q6), plus new inputs `allow_unsafe_commands` / `allow_unsafe_potentials` (Bool, default
  False, §6).
- Validation pipeline (§7): schema_version → jsonschema + per-command checks → denylist
  (§2, gated by `allow_unsafe_commands`) → filename sanitization (§1) → cmdline filter
  (`-mdi`, `-in`, `-pk`) → potential checks (§3) → optional phase-order warnings. Render
  `input.in`; auto-write `structure.dat` + `potential.dat`; auto-insert `read_data` if
  absent. v1 `metadata.options.*_filename` inputs dropped. Evict `lammps.raw` (§11).
- **Acceptance**: golden `input.in` diff tests; denylist tests (each §2 entry rejected,
  allowed when flag set); CWE-78 injection regression (`.gz` payloads from
  `/tmp/lmpsec` rejected by filename rules); schema_version precedence test. Depends on
  LLV2-02.

## Resolution

lammps.base v2: parameters.commands ordered list validated (schema_version via settings precedence, arity/enums/styles, denylist, sanitization), renderer emits input.in with golden diff tests; auto read_data + default .bin dump before first run; lammps.raw evicted; allow_unsafe_commands/allow_unsafe_potentials Bool inputs.
