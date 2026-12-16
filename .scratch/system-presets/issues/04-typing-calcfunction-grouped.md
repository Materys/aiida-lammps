# 04: `lammps.typing` calcfunction with similarity-grouped typing

**What to build:** a `@calcfunction` that takes a structure (with `bonds` array — required) and a
`force_field` enum (`opls-aa` via Foyer as the default, `smirnoff` via OpenFF, `trappe`), and returns a
new typed StructureData carrying per-atom `typing` (int), `charges`, `molecule_ids`, topology
arrays, kinds with a `lammps_type` property, plus a potential node for the force-field file. It
skips entirely when the input already has a `typing` array (presence of `typing` prevents typing —
idempotent, respects user-supplied typing). Typing is grouped: one representative molecule per
similarity category is typed, the force field is invoked once per category, and results are
back-mapped to all members via the isomorphism mapping. Foyer/OpenFF/rdkit live behind an optional
`[typing]` extra; the calcfunction runs in the daemon's Python environment (document the profile
requirement), with a CalcJob-on-a-typing-code alternative noted in docs. Untyped atoms -> error
listing them and suggesting the alternative force field.

**Blocked by:** 03 (molecule inference and similarity grouping)

**Status:** resolved

- [ ] Stubbed force-field backend: box of N identical chains -> backend invoked exactly once per category (assert call count), all chains receive identical `typing`/`charges`
- [ ] Input structure already carrying a `typing` array -> passed through untouched (no backend call)
- [ ] Output arrays have correct shapes/dtypes and the `lammps_type` kind properties are set
- [ ] Atom the FF cannot type -> error naming the untyped atoms and the alternative FF
- [ ] Optional integration test (ethanol through real Foyer OPLS-AA) gated behind the `[typing]` extra
- [ ] Unit tests run in CI without Foyer/OpenFF installed (stub backend, seam 3)

---

**Resolution (ticket 04):** Implemented in ticket 04 slice: `lammps.typing` calcfunction with injectable `FORCE_FIELD_BACKENDS`, grouped typing (one backend call per similarity category, isomorphism back-map), skip-if-`typing`-present passthrough, stubbed-backend tests in tests/test_typing.py.
