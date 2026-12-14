Status: ready-for-agent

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

