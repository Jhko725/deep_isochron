---
type: change
status: landed 2026-12-03; review pending
updated: 2026-12-03
---

# `manuscript-plan` — Phase E replanned around the manuscript

## Summary

The branch rewrites the experiments of Phase E in `docs/roadmap.md` as a manuscript
plan of seven ordered items, S1 to S7. It changes no code.

Two things prompted the replan, both on 2026-12-03. Joon brought the list of systems and
studies that the manuscript still needs. He also brought Koyama & Kobayashi 2026, a
published paper with the same headline idea: a normal form fitted to oscillatory time
series through a learned map. The plan therefore records what that paper does and where
this manuscript stands apart from it.

Reversible: the branch is three documents and one bibliography entry, and `git revert`
restores the earlier plan.

## Files

- `docs/roadmap.md` — the manuscript plan under Phase E: the positioning against Koyama
  & Kobayashi 2026, the table S1–S7 and its order. The rows M and E7, the order line and
  *Parked* follow it, and the rows O3 and O7 no longer say "review pending" for two
  merged branches.
- `docs/references.md` — the entry `Koyama & Kobayashi 2026`.
- `docs/index.md` — the row of this document.
- `docs/changes/2026-12-03-manuscript-plan.md` — this document.

## Design

Each decision below was taken with Joon in the planning chat of 2026-12-03.

- **The plan orders O4, O5 and O6 by the experiment that first needs each.** The
  earlier order ran O3 → O4 → O5 → O6 before the experiments. The fixed-point metric,
  the dense-sampling study and the Winfree runs need no new reference object, the
  regularity study needs the PRC of O4 alone, and the isostable coordinate and its
  response curve are needed only for the van der Pol comparison. Rejected: finishing
  O4 to O6 first, which delays the three items that need nothing.
- **The fixed-point metric comes first.** The argument for the Bautin form over the
  cubic Hopf form rests on matching the eigenvalues at the equilibrium, and the
  accessors already exist (`ConjugateLatentDynamics.equilibrium`,
  `eigenvalues_origin`, `find_equilibrium`).
- **Winfree $a = 0$ and $a > 0$ are run as predicted failures.** The model's own
  docstring says that $a = 0$ has no hyperbolic counterpart. The conjugacy still exists
  on the punctured plane, so the run measures how close to the origin a network stays
  correct. Rejected: leaving $a = 0$ out as "not a conjugacy target".
- **The regularity study compares $C^0$, $C^2$ and $C^\infty$.** $C^1$ is left out
  until the three show a difference worth resolving, and is listed under *Parked*.
- **The $C^\infty$ family is not chosen here.** The existing analytic bijections have
  fixed parameter counts (`num_params` of 3, 5 and 4 in `model/invertible/analytic.py`),
  while the splines grow with `num_bins`. The roadmap lists four candidate families as
  survey targets and leaves the choice, and the definition of an equal compute budget,
  to a design round of its own. Rejected: surveying now, ahead of the items that need
  no survey.
- **Observation noise is in the plan, late.** It was about to be parked. The comparison
  with a method built for noise makes a modest experiment necessary.
- **The van der Pol benchmark uses the other paper's metrics.** The numbers are then
  comparable with their tables without rerunning their method.
- **Systems of dimension above two are deferred**, and listed under *Parked* with the
  reason.

## Bugs fixed

None.

## Tests

No code changed, so no test ran. `uv run just check` passes on the branch, including
the reference check on the new key and the math check on the new formulas.

## Open issues

- **Two statements in the plan are deductions, not cited results.** The count of
  conjugacy invariants (claim 3 of the positioning) and the two Winfree predictions
  (S3) were derived in the planning chat. The roadmap marks both. The first is checked
  against the literature before the manuscript states it.
- **The locator of the homoclinic system is not re-checked.** S7 gives "Kuznetsov 2004,
  Eq. 6.8" as Joon named it.
- **The hairpin mismatch has no definition yet.** S2 needs a number beside the figure.
- **The relative order of S6 and S7 is provisional**, and whether to ask the authors of
  Koyama & Kobayashi 2026 for their code is Joon's decision.
- **The headers of Phases B, C and D still say "current".** All three are merged. The
  branch leaves them, since their merge dates were not looked up.
- **This document is in the format that `master` has today.** Once `conventions-sync`
  merges, its checks expect a status from the closed vocabulary, review rounds in
  place of *Files*, and the new bibliography entry in `references.bib`. Whichever of
  the two branches merges second carries those three edits.
- **The stacked branches append to the same table of `docs/index.md`.** Each takes one
  conflict of the keep-both kind when this branch reaches it through `master`.

## Review notes

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/roadmap.md` — the manuscript plan S1–S7 with its positioning and order; the rows M, E7, O3 and O7, the order line and *Parked* follow it. | | |
| `docs/references.md` — the entry `Koyama & Kobayashi 2026`. | | |
| `docs/index.md` — the row of this document. | | |
| `docs/changes/2026-12-03-manuscript-plan.md` — this document. | | |
