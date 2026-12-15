# 05: `mlip` preset

**What to build:** formalize the existing MLIP gate as a registry preset: `system={'preset':
'mlip'}` requires a potential node with `is_mlip` true, a passing potcheck scan, and the per-run
`allow_unsafe_potentials` opt-in — all validated up front with clear errors. Structure may carry a
`bonds` array or not (ignored by the writer under `atom_style atomic`).

**Blocked by:** 01 (preset registry core)

**Status:** ready-for-agent

- [ ] mlip preset + MLIP potential + opt-in -> golden `input.in` identical to today's gated MLIP path
- [ ] mlip preset + non-MLIP potential -> `InputValidationError`
- [ ] mlip preset + MLIP potential without `allow_unsafe_potentials` -> `InputValidationError`
- [ ] Structure with or without connectivity both accepted (bonds never rendered)
- [ ] Validator unit tests for each rejection message
