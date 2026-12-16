# 03: Molecule inference and similarity grouping (pure functions)

**What to build:** pure, testable functions over a structure's `bonds` array that (a) compute
connected components under the minimum-image convention and produce a per-atom `molecule_ids` array
(no bonds -> all zeros), and (b) bucket components into similarity categories via a
Weisfeiler-Lehman canonical signature over (element, bond order), with an explicit isomorphism
check (VF2/networkx) guarding against hash collisions — non-isomorphic members of a colliding
bucket are split out. Also the isomorphism mapping between a category representative and each
member, which ticket 04 uses to back-assign typing and which the rigid/CG preset uses for
per-category grouping. No bonds are ever inferred from coordinates — bonds are user input only.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [ ] Water/ethanol box with known bonds -> expected `molecule_ids` per atom
- [ ] N identical chains (polystyrene-like) -> exactly one similarity bucket; isomorphism mapping to each member is a valid graph isomorphism
- [ ] Hash-collision guard: artificially colliding signatures still verify isomorphism before grouping
- [ ] Structure without a `bonds` array -> all molecule IDs 0, no error
- [ ] Molecules crossing periodic boundaries are unwrapped correctly (minimum image)
- [ ] Unit tests assert on arrays/ids only, not internals

---

**Resolution (ticket 03):** Implemented in ticket 03 slice: `topology.infer_molecules` (connected components, 1-based molecule ids, minimum-image unwrapping) and `group_molecules_by_similarity` (WL signatures + VF2-style isomorphism guard) with pure-function tests in tests/test_topology.py.
