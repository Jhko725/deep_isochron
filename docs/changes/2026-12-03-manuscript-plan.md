---
type: change
status: merged
updated: 2026-12-05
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

The branch also adds the manuscript as a git submodule at `paper/`. The manuscript is
the private repository `Jhko725/isochron_manuscript`, which is linked to the Overleaf
project where Andrus Giraldo and Joon write it.

Reversible: the branch is documents, one bibliography entry and one submodule, and
`git revert` restores the earlier state.

## Files

- `docs/roadmap.md` — the manuscript plan under Phase E: the positioning against Koyama
  & Kobayashi 2026, the table S1–S7 and its order. The rows M and E7, the order line and
  *Parked* follow it, and the rows O3 and O7 no longer say "review pending" for two
  merged branches.
- `docs/references.md` — the entry `Koyama & Kobayashi 2026`.
- `docs/index.md` — the row of this document.
- `docs/changes/2026-12-03-manuscript-plan.md` — this document.
- `.gitmodules` (new) — the submodule `paper`, with the HTTPS address of the manuscript
  repository.
- `paper` (new) — the submodule entry, at the manuscript's commit `7467764`.
- `docs/architecture.md` — the `paper/` entry after `isochron2pbvp/`.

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
- **The manuscript is a submodule, not a directory.** Overleaf's GitHub link treats a
  whole repository as one project, and this repository is public while the manuscript
  is not. A submodule also records which manuscript commit goes with which code
  commit. Rejected: a `paper/` directory in this repository. The address is the HTTPS
  form, and a collaborator who uses SSH keys rewrites it in his own git configuration.

## Bugs fixed

None.

## Tests

No code changed, so no test ran. `uv run just check` passes on the branch with the
submodule added, including the reference check on the new key and the math check on
the new formulas.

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
- **A recursive clone needs access to the private manuscript.** `git clone --recursive`
  of this public repository fails at `paper/` for anyone who is not a collaborator on
  the manuscript. A plain clone is unaffected, and CI does not fetch submodules.
- **Moving the pin is a commit here.** After the manuscript changes, `paper` still
  points at the old commit until `git add paper` records the new one.
- **Nothing is generated into `paper/` yet.** Figures and settings tables written from
  this repository into the manuscript are a later step.
- **Follow-up: one bibliography for both repositories.** Agreed on 2026-12-03, to
  build once `conventions-sync` has merged, since `docs/references.bib` exists only
  there. Its entry keys already have the form of the manuscript's (`langfield2014`).
  - `docs/references.bib` is the source, because the reference check runs in CI, which
    cannot see the private submodule.
  - A `just` recipe copies it to `paper/references.bib`, which nobody edits in Overleaf.
    The copy step strips the "not verified" notes, or the flagged entries are verified
    first, since BibTeX would print the notes in the reference list.
  - The manuscript gets a second file, `extra.bib`, for entries added while writing, and
    cites both files. Its entries are promoted into the source from time to time. The
    manuscript's entries that the source lacks, such as `hannam2024` and `lusch2018`,
    start there.
  - A check compares the two copies when the submodule is checked out and skips when
    it is not.
- **The stacked branches append to the same table of `docs/index.md`.** Each takes one
  conflict of the keep-both kind when this branch reaches it through `master`.

## Review notes

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/roadmap.md` — the manuscript plan S1–S7 with its positioning and order; the rows M, E7, O3 and O7, the order line and *Parked* follow it. | Refined the roadmap part on denser sampling near the unstable equilibrium. The roadmap main body seems also still outdated. Maybe rewriting might be better? When I open the roadmap, want to see the current active roadmap. Change logs can come later. | To be discussed. |
| `docs/references.md` — the entry `Koyama & Kobayashi 2026`. | Confirmed | None |
| `docs/index.md` — the row of this document. | Confirmed | None |
| `docs/changes/2026-12-03-manuscript-plan.md` — this document. | Confirmed | None |
| `.gitmodules` (new) — the submodule `paper` and its address. | Confirmed | None |
| `paper` (new) — the manuscript repository as a submodule, at commit `7467764`. | Would be handy to have a just recipe that pulls in the latest change on the submodule or the repo README containing such scripy. | To be discussed. |
| `docs/architecture.md` — the `paper/` entry. | Confirmed | None |

Status before 2026-12-05: landed 2026-12-03; review pending
