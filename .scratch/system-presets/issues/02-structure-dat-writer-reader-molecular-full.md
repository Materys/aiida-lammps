# 02: structure.dat writer/reader for `molecular`/`full` with field filtering

**What to build:** the structure-file writer accepts `atom_style molecular` and `full` (today it
rejects everything but `atomic`/`charge`) and renders exactly the fields the selected atom style
supports: q column only for charge-capable styles, molecule column only for molecular styles,
`Bonds/Angles/Dihedrals/Impropers` sections + header counts only for bond-capable styles, image
flags (nx ny nz) on wrapped atoms, and atom-type numbering following the potential-symbol order
(needed for positional potentials such as ReaxFF/EAM). With no topology arrays, molecule IDs are 0.
The data-file parser learns the same sections so `write_data` outputs round-trip into typed
StructureData (charges, molecule IDs, topology). The `atomic`/`charge` output stays byte-identical.

**Blocked by:** None (can start immediately — the writer filters on the atom_style argument itself)

**Status:** resolved

- [ ] Golden `structure.dat` for a small molecule with a bonds array under `atom_style full`: header counts, Masses, Atoms with `id molecule type q x y z`, Bonds section
- [ ] `atom_style charge` never emits topology sections even when a `bonds` array is present on the structure
- [ ] `atom_style atomic` never emits q/molecule columns even when `charges`/`molecule_ids` arrays exist
- [ ] Image flags emitted for atoms outside the box
- [ ] Round-trip: parse(write_data output of a full run) preserves charges, molecule IDs, topology
- [ ] Existing atomic/charge golden tests unchanged (byte-identical)
- [ ] No `extra/bond/per/atom` emitted (read_data auto-sizes per-atom bond storage)

---

**Resolution (ticket 02):** Implemented in ticket 02 slice: `generate_lammps_structure`/`parse_lammps_data_file` extended to `molecular`/`full` (q column, molecule column, Bonds/Angles/Dihedrals/Impropers sections + type arrays, image flags, Atom Type Labels); round-trip covered by parser tests.
