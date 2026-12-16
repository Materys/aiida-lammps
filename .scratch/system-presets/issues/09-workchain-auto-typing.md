# 09: Workchain auto-typing step

**What to build:** the base workchain outline gains an optional typing step: when the resolved
preset requires a typed structure (e.g. `forcefield`) and the input structure lacks a `typing`
array, the workchain runs the `lammps.typing` calcfunction first and feeds its output to the
calculation; if the structure is already typed, the step is skipped. A bare `lammps.base` CalcJob
cannot launch processes, so it only validates typedness and raises an `InputValidationError` with
an actionable message ("run lammps.typing first / use the workchain").

**Blocked by:** 01 (registry), 04 (typing calcfunction), 06 (forcefield preset)

**Status:** resolved

- [ ] Workchain + forcefield preset + untyped structure -> typing calcfunction runs, then the calc, end to end
- [ ] Workchain + already-typed structure -> typing step skipped (calcfunction not called)
- [ ] Bare calc + forcefield preset + untyped structure -> `InputValidationError` with the actionable message
- [ ] Workchain tests assert on process flow and outputs, not internals

---

**Resolution (ticket 09):** Implemented in ticket 09 slice: the lammps.base workchain outline runs the typing calcfunction automatically when the preset needs a typed structure and the input lacks the `typing` array; bare CalcJob validates typedness only.
