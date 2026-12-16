# 01: Preset registry core, `system` input, and the `atomic` preset (tracer bullet)

**What to build:** a user can pass `system={'preset': 'atomic'}` to `lammps.base` and get exactly
today's behavior, end to end. This is the tracer bullet that every other preset ticket builds on:
the preset registry (a bundled declarative table in the same style as the bundled command schemas,
plus an `aiida_lammps.system_presets` entry-point group so third parties can register presets), the
optional `system` Dict input on the base calculation, and the validation pipeline that resolves the
preset, validates its declared required/optional fields (unknown preset or unknown field -> clear
error), and runs the preset's command-injection hook BEFORE command-list validation in both the
namespace validator and `prepare_for_submission` (so injected commands pass through schema,
denylist, and filename sanitization; injected setup commands land in the setup prefix so auto
`read_data` ordering still holds; a user command conflicting with an injected one ->
`InputValidationError`, same value -> injection skipped). The `atomic` preset is the first registry
entry and changes nothing.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [ ] Golden `input.in` + `structure.dat` with `system={'preset': 'atomic'}` are byte-identical to a run without `system`
- [ ] Omitting `system` entirely keeps current behavior byte-identical (no regression in existing golden tests)
- [ ] Unknown preset name -> `InputValidationError` listing available presets
- [ ] Unknown key inside `system` -> error listing the preset's allowed fields
- [ ] A third-party preset registered via the entry-point group loads, validates, and renders
- [ ] An injected denylisted command is still rejected (injection happens before validation, never after)
- [ ] Conflicting user `atom_style` vs preset `atom_style` -> `InputValidationError`; identical value -> injection skipped
- [ ] Validator unit tests (seam 2) cover all the error messages above

---

**Resolution (ticket 01):** Implemented in ticket 01 slice: preset registry (bundled JSON table + `aiida_lammps.system_presets` entry-point group), optional `system` Dict input on `lammps.base`, injection-before-validation pipeline in both the namespace validator and `prepare_for_submission`, `atomic` tracer bullet byte-identical to a no-system run (golden tests in tests/test_presets.py).
