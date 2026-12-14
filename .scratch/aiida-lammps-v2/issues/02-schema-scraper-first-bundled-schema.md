Status: ready-for-agent

# LLV2-02 — Schema scraper + first bundled schema


- Build-time scraper of docs.lammps.org (`Commands_all.html`, ~197 commands, 9
  categories + style families with `required_package`) →
  `src/aiida_lammps/validation/schemas/lammps-<release>.json` with `schema_version`,
  `lammps_release`, generated-from/at, command/style tables, denylist (§4, §5).
- Strict on names/arity/enums, loose on free-form args. CI job re-scrapes and flags drift.
- **Acceptance**: one bundled schema for a pinned LAMMPS release; schema validates a
  sample command list; CI drift job exists. Depends on LLV2-01.

