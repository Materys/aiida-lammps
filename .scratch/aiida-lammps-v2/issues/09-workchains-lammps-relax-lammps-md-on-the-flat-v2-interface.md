Status: ready-for-agent

# LLV2-09 — Workchains `lammps.relax` / `lammps.md` on the flat v2 interface


- Remade on top of `lammps.base` (additive `lammps.commands` input); relax = convergence
  loop, md = template. No legacy block-dict mapping — breaking change (§11).
- **Acceptance**: relax converges on a test system through a walltime kill + auto
  restart; md produces the templated command list; both expose the two
  `allow_unsafe_*` inputs. Depends on LLV2-03, LLV2-08.

