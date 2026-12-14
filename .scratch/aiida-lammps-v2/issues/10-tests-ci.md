Status: ready-for-agent

# LLV2-10 — Tests & CI


- Golden `input.in` diffs; denylist tests; CWE-78 injection regression; potcheck host +
  wasm (wasmtime) tests; schema drift CI; parser fixtures (§9).
- **Acceptance**: full suite green on the fork pin and on upstream 2.7.x (degrade path).
  Depends on all above.

