Status: resolved

# LLV2-10 — Tests & CI


- Golden `input.in` diffs; denylist tests; CWE-78 injection regression; potcheck host +
  wasm (wasmtime) tests; schema drift CI; parser fixtures (§9).
- **Acceptance**: full suite green on the fork pin and on upstream 2.7.x (degrade path).
  Depends on all above.

## Resolution

112 tests green on fork pin (2.9.3) and upstream 2.7.0: golden input.in, denylist each entry, CWE-78 regression, potcheck host+wasm, schema drift CI, parser fixtures (309/400/402/304), binary trajectory round-trip, real LAMMPS e2e run; CI matrix covers fork + upstream 2.7.x.
