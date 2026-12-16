# 06: `forcefield` preset

**What to build:** the `forcefield` preset: requires a typed structure (a `typing` array — produced
by the typing calcfunction or supplied by the user), a `bonds` array, and a non-MLIP force-field
potential. Validation rejects untyped structures with an `InputValidationError` pointing at
`lammps.typing`, rejects MLIP potentials (`is_mlip` cross-check next to the species check), and
rejects missing bonds. Rendering injects `atom_style full`, `special_bonds charmm` (or amber),
`pair_modify mix geometric` for OPLS, `kspace_style pppm 1.0e-4`, and `labelmap` from the
`lammps_type` kind properties, and writes a full-style `structure.dat` with topology sections and
charges. Injected commands pass through the full validation pipeline (ticket 01 guarantee).

**Blocked by:** 01 (registry), 02 (molecular/full writer), 04 (typing calcfunction)

**Status:** resolved

- [ ] Typed structure + bonds + FF potential -> golden `input.in` with the injected setup commands, and golden full-style `structure.dat` (q column, molecule IDs, Bonds/… sections)
- [ ] Untyped structure -> `InputValidationError` naming `lammps.typing`
- [ ] `is_mlip` potential + forcefield preset -> `InputValidationError`
- [ ] Missing `bonds` array -> `InputValidationError` naming the array
- [ ] `labelmap` + `Atom Type Labels` rendered from `lammps_type` kind properties
- [ ] Golden tests (seam 1) + validator tests (seam 2)

---

**Resolution (ticket 06):** Implemented in ticket 06 slice: bundled `forcefield` preset (atom_style full, requires_bonds/requires_typed, special_bonds field default charmm, pair_modify mix geometric, kspace_style pppm, FF-vs-MLIP hook) with golden tests in tests/test_preset_forcefield.py.
