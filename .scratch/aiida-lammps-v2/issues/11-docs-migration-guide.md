Status: resolved

# LLV2-11 — Docs & migration guide


- v2 is breaking: `lammps.raw` evicted, block-dict input dropped, v1
  `metadata.options.*_filename` dropped, relax/md interfaces changed. Migration guide
  with example conversions (§6, §11).
- **Acceptance**: every v1 example in the docs has a v2 counterpart; release notes list
  the breaking changes. Depends on LLV2-03, LLV2-09.

## Resolution

docs/source/topics/migration_v2.md migration guide, v2 examples (base/restart-file/restart-folder/relax/md), raw evicted pointers, CHANGELOG v2.0.0 breaking-change list.
