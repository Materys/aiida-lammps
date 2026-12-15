Status: resolved

# LLV2-05 — potcheck scanner crate (scan-only; conversion removed)


- Complete `/home/seba/.vibe/scratchpad-scan/potcheck-wasm/` → move into the plugin at
  `tools/potcheck/` (home decided, §11): scan-only pickle VM, zip/safetensors/text dispatch,
  auto-detect `pair_style`/`species`/`model_family`, JSON report (format, sha256,
  globals, dangerous_globals, tensors, verdict `allow`/`deny`, auto fields). ABI
  `potcheck_alloc`/`potcheck_scan(ptr,len,out_len,out_cap)`/`potcheck_free` (§15 Q6).
- Build native binary (shipped with the plugin for calc-time re-scan) AND
  `wasm32-unknown-unknown` (for the platform upload worker, out of scope here).
- **Acceptance**: 6/6 existing host tests pass; wasm under Node/wasmtime: benign pickle
  → `allow`, `posix.system` payload → `deny` and not executed. No conversion code.

## Resolution

potcheck crate moved to tools/potcheck (scan-only pickle VM, zip/safetensors/text, auto pair_style/species/model_family), potconv removed; native binary shipped at src/aiida_lammps/potcheck/bin/potcheck + wasm32 build; 8/8 cargo tests, wasm harness benign->allow / posix.system->deny under Node; python binding aiida_lammps.potcheck.
