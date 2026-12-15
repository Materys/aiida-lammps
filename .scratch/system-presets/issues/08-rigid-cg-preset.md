# 08: `rigid/CG` preset

**What to build:** the `rigid/CG` preset for rigid-body / coarse-grained runs: requires a `bonds`
array (molecule inference, ticket 03) and a constraints input (which molecule categories or groups
are rigid); renders `atom_style molecular` with inferred `molecule_ids`, topology sections only if
the bonded style needs them, and injects `fix rigid …` per molecule similarity category. The pair
potential can be any LAMMPS-offered single-file potential. Missing bonds -> `InputValidationError`.

**Blocked by:** 01 (registry), 02 (molecular writer), 03 (molecule inference/grouping)

**Status:** ready-for-agent

- [ ] Bonds + constraints -> golden `input.in` with `atom_style molecular` and `fix rigid` per molecule category, and golden `structure.dat` with molecule IDs
- [ ] Identical molecules share one rigid category (grouping from ticket 03)
- [ ] Missing `bonds` array -> `InputValidationError` naming the array
- [ ] Works with a LAMMPS-offered pair potential (e.g. LJ)
- [ ] Golden tests (seam 1) + validator tests (seam 2)
