Status: resolved

# LLV2-04 — Filename sanitization & cmdline filter (CWE-78 mitigation)


- Reject in every filename arg: `" $ ` ; & | < > ^ %`, leading `|`, `..` (§1). Schema
  marks which args are filenames. Filter `-mdi`/`-in`/`-pk` in
  `settings.additional_cmdline_params`.
- **Acceptance**: payload set `'x";id > pwned.txt;".gz'`, `$(...)`, backticks all
  rejected pre-render; unit tests per command with filename args. Fold into LLV2-03 if
  preferred, but keep the injection regression tests mandatory. Depends on LLV2-02.

## Resolution

sanitize.py rejects " $ ` ; & | < > ^ % + leading | + .. in all filename args (schema-marked positions + filename-looking args); -mdi/-in/-pk filtered from additional_cmdline_params. CWE-78 regression: all /tmp/lmpsec metachar payloads rejected pre-render (tests).
