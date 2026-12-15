Status: resolved

# LLV2-06 — `LammpsPotentialData` + scan gating


- New data type carrying only `pair_style`, `species`, `model_family`, `scan_verdict`
  (§3). Factory runs the scan at creation (client-side native potcheck).
- Calc-side: before rendering, ALWAYS re-run native potcheck scan on the potential file
  (§3 invariant — node attributes are user-writable). MLIP files / `pair_style mliap
  unified` require `allow_unsafe_potentials=true` AND re-scan verdict `allow`; `deny`
  is absolute, no override. Data-only potentials (pace/snap/eam/…) need no flag.
  Species-vs-structure check reads `kind.properties` (degrade via `getattr`, §13).
- Optional 1-atom `run 0` pre-flight, off by default (kept per review).
- **Acceptance**: unit tests — benign model + flag → mliap emitted; benign model without
  flag → refused; denied model with flag → refused; forged `scan_verdict` attribute +
  malicious file → calc-time re-scan rejects; species mismatch rejects. Depends on
  LLV2-03, LLV2-05.

## Resolution

LammpsPotentialData v2 carries only pair_style/species/model_family/scan_verdict; factory scans at creation; calc-time re-scan always runs (forged verdict rejected); mliap/MLIP needs allow_unsafe_potentials + allow verdict, deny absolute; species check via kind.properties (getattr degrade); optional preflight_run0 setting (off by default).


## Resolution (follow-up: potential input now optional)

`lammps.base` `potential` input is `required=False`: with a built-in pair style and
inline `pair_coeff` params no potential file is written and no scan/species check
runs; a command referencing `potential.dat` without a `potential` input is
rejected at prepare time. Covered by `test_prepare_without_potential_inline_pair_coeff`,
`test_potential_dat_reference_without_potential_rejected` and the e2e
`test_end_to_end_run_without_potential_file` (real LAMMPS, exit 0).


## Resolution (follow-up: explicit neither/both semantics)

- Neither: no `potential` input AND no `pair_style` in `parameters.commands` ->
  rejected at input validation and again at prepare time ("No potential specified").
- Both: `potential` input + inline `pair_coeff` -> allowed; the file is still written
  and scanned, and a warning is logged when no command references `potential.dat`
  (file unused by LAMMPS). Referencing `potential.dat` without a `potential`
  input remains an error.
