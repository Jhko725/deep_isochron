---
type: change
status: in-progress
updated: 2026-12-13
sources:
  - "Evaluation design interview, Q1–Q33"
  - "[Proposed ADR-0021](../design/0021-scientific-evaluation.md)"
---

# Evaluation

## Summary

This branch opens with Stage A, the design review that precedes the evaluation
refactor. Stage A proposes one architectural decision and four mathematical designs,
and it changes documents only. Under the proposal, a phase error that is logged
during training can be reproduced from the saved checkpoint, because the trainer and a
notebook call the same comparison. A researcher can then examine a smaller region
around a missing hairpin of an isochron without changing the data that trained the
model.

## Design

The [proposed ADR-0021](../design/0021-scientific-evaluation.md) separates a
calculation from the decisions that use it. Each comparison is a function of arrays,
so the same function compares phase values from a model and a reference, or from two
numerical solvers. A second function takes a saved model, evaluates it at the points
of the reference and then calls the first. The alternative, metric classes organized
by how the trainer batches data, would make it awkward to compare two stored fields without
a loader.

The experiment supplies the references and chooses which summaries to log. Only
designated losses on held-out observations can rank checkpoints or stop a run, where the
current trainer checks almost every logged value for finiteness before it saves. The first proposed tests check that a
restored run reproduces the logged phase error, and that disabling the monitor leaves
the training updates and the selected checkpoints unchanged.

The four designs give the mathematics that the comparisons rest on.
[Phase comparison](../design/phase-comparison.md) aligns the phase convention of a
model with that of a reference.
[Conjugacy residuals](../design/conjugacy-residuals.md) test whether the learned map
preserves time. [Isochron comparison](../design/isochron-comparison.md) measures a
missed fold of a curve. [Observation measures](../design/observation-measures.md)
trace how each observation contributes to the training loss. Each design ties its
calculation to the experiment that motivates it, and every proposal remains open for
review.

The round can be undone by reverting its commits, since no code depends on the drafts.

The drafts were then revised for clarity and supplemented from the design interview on
the branch `evaluation-clarity`, which is cut from `evaluation` for review. The
additions are derivations and reasons that the interview gave and the drafts left out.
Two figures were computed for the revision by integrating the default FitzHugh–Nagumo
system, namely its period and its Floquet exponent, and neither has a row in
`verification.md` yet.

Joon decided on 2026-12-13 that the term is "unstable equilibrium". The glossary has
a row for it, and `design/isochrons.md` uses it where it wrote "the source". His
answers to Q20 of the interview are recorded in the conjugacy draft: the spatial flow
comparison belongs to the first implementation round, the comparisons take arbitrary
arrays of physical times, and the comparison at equal fractions of the periods is an
optional offline diagnostic.

## Bugs fixed

This round fixes no executable behavior.

## Tests

The baseline at `afa63ad` passed `uv run --frozen just check`. The same
command passed on the drafts. The documentation checker found 0 problems in
82 documents, the math checker found 0 in the 10 changed Markdown files,
and all 92 cited keys resolved. This round changes no executable code.
The numerical test suite was not run.

After the revision of the drafts for clarity, the five document checks were run on
their own: `check_md_math.py`, `check_docs.py`, `check_references.py`,
`check_changes.py` and `check_spelling.py` each reported 0 problems, and `codespell`
reported none in the revised files. The whole of `just check` was not rerun on the
revision.

## Open issues

- The repository has no draft status for a decision. The proposed ADR is a
  design note until review. No existing ADR has changed.
- **[unconfirmed]** The proposed order of implementation branches and the
  choices under Decisions in the four designs await review. The global spatial
  measure and the primary training loss remain scientific questions.
- **[unconfirmed]** The revision adds five questions under Decisions: the fixed
  evaluation region, the errors by phase before a single number for a foliation, the
  Bautin winding coefficient, the definition of an early window and the two
  normalizations of trajectory-dependent window weights. The definition in
  the new glossary row for the unstable equilibrium is also unconfirmed.
- The numerical oracles are proposed. No successful scientific run follows
  from documentation checks.

## Review notes

### Round 1: from `afa63ad`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-12-05-test-scope.md` — close the merged predecessor | Confirmed | None |
| `docs/changes/2026-12-13-evaluation.md` — open the evaluation branch review; rewrite *Summary* and *Design* in full sentences with links to the drafts | Confirmed | None |
| `docs/design/0021-scientific-evaluation.md` — propose the boundaries between analysis, validation and selection; open with the decision, state *Motivation* as evidenced points and define observation loss and monitor; add from the interview the evaluation populations, the kinds of computation, the compatibility levels and the validity conventions | Confirmed | None |
| `docs/design/phase-comparison.md` — define sign, offset, coverage and transects; open with the definition, call the fit an alignment and its sign an orientation throughout, and say why one offset serves the whole basin; write the phases as $\Theta$ and $\widehat\Theta$, and add the two section alignments, the dependence of the error on the alignment, the four validity cases and the link between phase error and curve displacement | Confirmed | None |
| `docs/design/conjugacy-residuals.md` — derive the two defects, transport checks and source controls; open with the definition, and use residual, elapsed time and unstable equilibrium as the only terms for those concepts; add the table of four residuals, the projection identity, the period drift, the frequency and two-interval arguments, the winding of the isochrons at the equilibrium and the reading of the four ablation runs | Confirmed | None |
| `docs/design/isochron-comparison.md` — survey distances and bound the error from sampling a polyline; open each stage with what it does, and name the two curves the sampled curve and the target; add the failure modes of a hairpin, the two discretizations of an AUTO isochron, the accuracy already measured in `isochrons.md` and the consistency check under the flow | Confirmed | None |
| `docs/design/observation-measures.md` — derive the window objective and controlled sampling contrasts; open with the three choices that the loss separates, and use initial condition, window start and prediction as the only terms for those concepts; add the two measures of the loss, the reasons window sampling comes first, the constraints of short and long horizons, the sampler's definition of an early window and the figures for FitzHugh–Nagumo | The document seems to address multiple topics at once, making it hard to read. | To be discussed. |
| `docs/references.bib` — add three sources on curve comparison | Confirmed | None |
| `docs/references.md` — regenerate the bibliography | Confirmed | None |
| `docs/roadmap.md` — place the design review before implementation and revise S1–S4, M, E8 and T4; restate the added passages and cells in full sentences | Confirmed | None |
| `docs/glossary.md` — add the row for the unstable equilibrium | Confirmed the glossary. | Removed unconfirmed marker, short edit mentioning the phaseless set. |
| `docs/design/isochrons.md` — write "unstable equilibrium" where the document wrote "the source" | Confirmed | None |
| `docs/index.md` — link the drafts and the branch review; describe the drafts in the terms that they now use | Confirmed | None |
