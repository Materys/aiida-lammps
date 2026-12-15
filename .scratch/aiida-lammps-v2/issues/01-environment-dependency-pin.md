Status: resolved

# LLV2-01 — Environment & dependency pin


- Branch `v2` in `aiida-lammps`. `pyproject.toml`: `aiida-core` pinned to the Materys
  fork `rikigigi/aiida-core @ da606c11a` (editable from `~/Projects/aiida/aiida-core`,
  branch `rebase-20261019`), python >=3.10 (§8, §13).
- Verify plugin imports and `verdi` works against the fork; verify the code degrades on
  upstream 2.7.x via `getattr(kind, 'properties', {})` (§13).
- **Acceptance**: fresh env installs from the pin; `pytest` collection runs; a smoke test
  on upstream aiida-core 2.7.0 passes with `kind.properties` absent.

## Resolution

Branch aiida-lammps-v2; pyproject pins rikigigi/aiida-core@da606c11a (editable local rebase-20261019), python>=3.10, v2.0.0. Verified on fork 2.9.3 (Kind.properties) and upstream 2.7.0 (getattr degrade); entry points load, verdi works, 112 tests green on both.
