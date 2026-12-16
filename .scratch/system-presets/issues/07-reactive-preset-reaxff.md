# 07: `reactive` preset (ReaxFF)

**What to build:** the `reactive` preset for ReaxFF runs. ReaxFF needs two files (control file +
ffield), so the base calculation gains a second optional potential input for the control file under
this preset. Rendering injects `atom_style charge`, `fix qeq/reaxff …`, and an auto-generated
`pair_coeff * * <ffield> <elements in ffield order>`; atom-type numbering follows the
potential-symbol order so the positional mapping is correct (ticket 02). The q column is written
(zeros — QEq overwrites at runtime) and NO topology sections are emitted even if a `bonds` array
is present (`atom_style charge` has no topology). Structure with or without connectivity is
accepted. Reactive + non-ReaxFF potential -> `InputValidationError`.

**Blocked by:** 01 (registry), 02 (writer with charge-style field filtering and symbol-ordered types)

**Status:** resolved

- [ ] reactive + control + ffield inputs -> golden `input.in` with `atom_style charge`, injected `fix qeq/reaxff`, and auto `pair_coeff` in ffield element order
- [ ] Golden `structure.dat` has q column and no Bonds/Angles/… sections even when the structure carries bonds
- [ ] reactive preset + non-ReaxFF potential -> `InputValidationError`
- [ ] Missing control file -> clear validation error
- [ ] Structure with or without a `bonds` array both accepted
- [ ] Golden tests (seam 1) + validator tests (seam 2)

---

**Resolution (ticket 07):** Implemented in ticket 07 slice: bundled `reactive` preset (atom_style charge, pair_style reaxff with control file, auto pair_coeff in ffield species order, fix qeq/reaxff) with golden tests in tests/test_preset_reactive.py.
