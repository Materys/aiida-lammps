Status: resolved

# LLV2-07 — `LammpsBinaryTrajectory` data type


- `src/aiida_lammps/data/binary_trajectory.py`, entry point `lammps.binary_trajectory`
  (§14): raw `.bin` in repository; attributes `field_names`, `aliases` (from the calc's
  `dump`/`dump_modify` args at parse time), `magic`, `revision`, `endian`,
  `number_steps`, `time_steps`, `step_offsets` (one linear scan, cached). API:
  `get_step(i)`, `get_step_header(i)` (header-only, one-row structured ndarray, npy-savable), `get_headers()` (all step headers), `iter_steps()`, `iter_step_data()`; step shape
  `{timestep, natoms, cell, pbc, fields: {col: ndarray}}`. Binary format per
  `tools/binary2txt.cpp` (magic `DUMPATOM`/`DUMPCUSTOM`/`DUMPGRID`, endian 0x0001,
  revision 0x0002). Bounds-check all offsets against file size (untrusted output).
- **Acceptance**: round-trip against a real binary dump produced by
  `/home/seba/Projects/lammps/build-min/lmp`; chunked read equals full read; corrupt
 /truncated file raises cleanly. Depends on LLV2-03.

## Resolution

LammpsBinaryTrajectory (entry point lammps.binary_trajectory): raw .bin in repository, attributes field_names/aliases/magic/revision/endian/number_steps/time_steps/step_offsets; get_step/get_step_header/get_headers/iter_steps/iter_step_data; bounds-checked vs file size; round-trip vs real lmp dump, chunked==full, corrupt raises cleanly.
