Status: resolved

# LLV2-02 — Schema scraper + first bundled schema


- Build-time scraper of docs.lammps.org (`Commands_all.html`, ~197 commands, 9
  categories + style families with `required_package`) →
  `src/aiida_lammps/validation/schemas/lammps-<release>.json` with `schema_version`,
  `lammps_release`, generated-from/at, command/style tables, denylist (§4, §5).
- Strict on names/arity/enums, loose on free-form args. CI job re-scrapes and flags drift.
- **Acceptance**: one bundled schema for a pinned LAMMPS release; schema validates a
  sample command list; CI drift job exists. Depends on LLV2-01.

## Resolution

tools/scrape_lammps_schema.py scrapes the pinned LAMMPS checkout (115 commands, 2986 styles, required_package from src tree) -> bundled src/aiida_lammps/validation/schemas/lammps-13Nov2026.json; CI drift job .github/workflows/schema-drift.yml re-scrapes pinned commit e6dfbdf57f and diffs.
