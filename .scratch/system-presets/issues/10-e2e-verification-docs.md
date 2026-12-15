# 10: End-to-end verification and docs

**What to build:** the closing slice: all three test seams green across all presets (golden
`prepare_for_submission` outputs per preset; namespace-validator error tests; stubbed typing-core
tests), one runnable demo per bundled preset (atomic, mlip, forcefield, reactive, rigid/CG), and a
docs topic page covering presets, the StructureData typing/topology array contract (`bonds`,
`typing`, `charges`, `molecule_ids`, …), the `lammps.typing` calcfunction, the `[typing]` extra and
its daemon-profile requirement, and the compatibility matrix (which presets accept connectivity
and which potential kinds). The `hybrid` preset stays out of scope (deferred; labelmap groundwork
lands via ticket 06).

**Blocked by:** 01, 02, 03, 04, 05, 06, 07, 08, 09

**Status:** ready-for-agent

- [ ] Full test suite green: seams 1-3 as defined in the spec
- [ ] One demo/verification per bundled preset runs end to end
- [ ] Docs page published covering presets, array contract, typing, extras, compatibility matrix
- [ ] Spec's out-of-scope list still holds (no bond perception, no hybrid, no auto-typing in bare CalcJob)
