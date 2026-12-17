# 12: fix review findings on commit 4d7ff60 (FF combination syntax + pre-combined water force fields)

**Origin:** two-axis code review (code-review skill) of `git diff 28f1388...4d7ff60`, run on branch
`v2-auto-typing`. Standards axis: 0 hard violations, 5 judgement-call smells. Spec axis: the headline
feature is implemented faithfully, but 3 items look wrong and 3 are partial. This ticket collects the
actionable findings; all are in `src/aiida_lammps/typing.py` + `tests/test_typing.py` unless noted.

**Status:** resolved

## Bugs (spec axis, "implemented but looks wrong")

- [ ] **`_normalize_14_scales` is order-dependent.** It anchors on the FIRST file's
  `<NonbondedForce>` tag and rewrites later tags to it. `"spce+amber19"` therefore rewrites
  `protein.ff19SB.xml`'s `coulomb14scale`/`lj14scale` to water's `0.0/0.0`, zeroing all protein 1-4
  nonbonded interactions — physically wrong. "Harmless for water" only holds when water is last.
  Fix: anchor the reference tag on a non-water / non-zero-scale tag (e.g. the max scales, or the
  first tag whose scales are not both 0.0), not blindly the first file. Add a water-first ordering
  unit test asserting the protein tag is left untouched.
- [ ] **`ff1+ff2` can load two water models.** `_FORCE_FIELD_SPECS["amber19"]` already bundles
  `tip3p.xml`, so the docs' example `"amber19+spce"` resolves to ff19SB + tip3p + spce — duplicate
  water templates at `openmm.app.ForceField` match time. Only the pre-registered `amber19-spce`
  (no tip3p) is safe. Fix: when combining, drop an already-bundled water XML from parts that add
  their own water (or reject the combination with a clear message); exercise `"amber19+spce"`
  resolution in a test.
- [ ] **Combination error path drops the actionable part name.** `unknown = [p for p in parts if p
  not in _FORCE_FIELD_SPECS]` is computed but not included in the raised message. Include it.
- [ ] **`gaff2-bcc`/`gaff2-resp` are registered in `FORCE_FIELD_BACKENDS` but absent from
  `_FORCE_FIELD_SPECS`**, so `"gaff2-bcc+spce"` fails with "unknown force field 'gaff2-bcc+spce'"
  while the message lists `gaff2-bcc` as registered — self-contradictory. Either register their
  specs or emit a "registered but not combinable" message.

## Partial / docs

- [ ] `get_force_field_backend` docstring still says "no free-form syntax" / "raises if name is
  not registered"; update for `ff1+ff2` resolution.
- [ ] No test that a combined backend actually TYPES (only resolution is tested). Add one
  integration test (gated behind the typing extra / openmm availability) running a tiny molecule
  through a combined name.
- [ ] Drive-by in this commit: `docs/source/topics/system_presets.md` parsley line
  (`openff-1.5.1` -> `openff-1.3.0`) belongs to an earlier commit; leave as is (harmless).

## Standards smells (judgement calls)

- [ ] **Duplicated registry literals:** nine bundled FFs repeat their spec string in both
  `register_force_field(...)` and `_FORCE_FIELD_SPECS[name] = ...`. Introduce one
  `_register_bundled(name, kind, spec)` helper that does both.
- [ ] **Dead branch:** the new `foyer-xml:` prefix in `_resolve_ff_files` has no caller in the
  repo. Wire it up or remove it.
- [ ] **Primitive obsession / data clump:** `_FORCE_FIELD_SPECS: dict[str, tuple[str, str]]` read
  positionally (`[0]`/`[1]`); use a small `NamedTuple(kind, spec)`.
- [ ] **Duplicated error string** in the two branches of `get_force_field_backend`; hoist it.
- [ ] Minor: local `import os` in `_normalize_14_scales` though `os` is imported at module top;
  `tempfile.mkdtemp` result is never cleaned up (use a context/tempdir cleanup or
  `tempfile.TemporaryDirectory`).

**Blocked by:** none

---

**Resolution:** all findings fixed in `src/aiida_lammps/typing.py` (+ tests in `tests/test_typing.py`):

- `_normalize_14_scales` now picks the reference `<NonbondedForce>` tag as the first one whose
  scales are NOT both zero (water never becomes the reference, in either combination order);
  regression test `test_normalize_14_scales_water_first_keeps_protein_scales`.
- `_combined_spec` strips the water XML bundled in another part when an explicit standalone water
  model (`tip3p`/`spce`) is combined, deduplicates files, and rejects two water models
  (`test_combined_spec_loads_exactly_one_water_model`); `"amber19+spce"` now loads ff19SB + SPC/E only.
- Combination errors name the offending part(s); registered-but-not-combinable names (gaff2-*)
  get a "registered but not combinable" message (`test_combination_error_messages_name_the_part`).
- `get_force_field_backend` docstring documents the `ff1+ff2` resolution.
- Standards smells: `_register_bundled(name, kind, spec)` deduplicates the registry literals;
  `_FORCE_FIELD_SPECS` values are a `ForceFieldSpec` NamedTuple; the unknown-FF error is hoisted
  into `_unknown_force_field_error`; the local `import os` is gone and rewritten-XML temp dirs are
  removed at process exit (`atexit`). The `foyer-xml:` prefix stays (documented spec language of
  `_resolve_ff_files` for custom registered foyer backends) and is covered by
  `test_resolve_ff_files_plain_parts_passthrough`.
- Docs (`system_presets.md`) note the one-water-model rule and the non-water 1-4 anchor.
