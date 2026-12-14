Status: ready-for-agent

# LLV2-11 — Docs & migration guide


- v2 is breaking: `lammps.raw` evicted, block-dict input dropped, v1
  `metadata.options.*_filename` dropped, relax/md interfaces changed. Migration guide
  with example conversions (§6, §11).
- **Acceptance**: every v1 example in the docs has a v2 counterpart; release notes list
  the breaking changes. Depends on LLV2-03, LLV2-09.
