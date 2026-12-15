Status: ready-for-agent

# LLV2-12 — Keyword-level validation of free-form command args

Follow-up from review of LLV2-03: today `validate_command_list` checks names,
arity, fixed-position enums, style names, the denylist and filename
sanitization, but the free-form keyword/value tails of commands (e.g.
`run 100 start 0 stop 1000 every 1000 "print ..."`, `dump_modify ...`,
`fix nve temp ...`) are accepted loose. LAMMPS only rejects them at runtime
(exit 309). This ticket adds static checking of those tails.

- Scraper (`tools/scrape_lammps_schema.py`, `parse_command_doc`): also parse
  the `.. parsed-literal::` block of each command's doc page into a
  per-command `keywords` table in the bundled schema: keyword name -> value
  spec (`n_values`, optional `enum` list like `pre: [no, yes]`, `numeric`
  flag where the doc says "timestep"/"distance"/number). Regenerate
  `lammps-13Nov2026.json`; the schema-drift CI job must cover the new field.
- Validator (`validation/validator.py`): after arity/enum/style checks, walk
  the tail args from the first keyword position; each keyword must be in the
  command's `keywords` table (or be a denylisted/unknown -> error), consume
  exactly its `n_values` args, match `enum` when present, and parse as
  number when `numeric`. Gate behind `settings.strict_keywords` (default True
  for bundled schemas; False keeps current loose behavior). A per-command
  override map for the few commands whose keywords are not in the docs.
- Renderer unchanged; golden `input.in` diff tests must not change for valid
  inputs.
- **Acceptance**: `run 100 boguskeyword` rejected; `run 100 pre maybe`
  rejected (enum); `dump_modify d1 sort id extra_junk_keyword` rejected;
  valid keyword tails (`run 100 start 0 stop 1000 every 1000 "print 'x'"`)
  still validate and render identically; `strict_keywords: false` preserves
  the old loose behavior; full suite still green on fork pin and upstream
  2.7.x. Depends on LLV2-02, LLV2-03.
