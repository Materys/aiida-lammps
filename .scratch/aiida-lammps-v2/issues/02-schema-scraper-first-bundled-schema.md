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

## Resolution (scraper audit follow-up)

Audit of every STYLE_FAMILIES macro against the pinned source found one more
macro-name/regex error of the same class as `MinStyle` -> `MinimizeStyle`:
`STYLE_MACRO_RE_TMPL` lacked a word boundary, so `PairStyle(` also matched
`NPairStyle(` and 255 neighbor-list styles (half/..., full/..., skip, copy, trim)
polluted the `pair_style` family — the validator would have accepted
`pair_style skip` etc. Fixed with `\b` in the macro regex and regenerated:
pair_style 1450 -> 1195 styles (0 real pair styles lost, 0 npair remain), all
other families byte-identical, 115 commands unchanged, total 2753 styles.
Regression test `test_npair_styles_not_accepted_as_pair_styles`. Full suite green
on upstream 2.7.x and fork 2.9.3.
