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

Stage A specifies how to compare a learned oscillator with an independent
reference during training and after restoration. The first proposed check is
to reproduce a phase monitor from a checkpoint and verify that disabling the
monitor leaves training and selection unchanged. This round changes documents only.

## Design

The proposed decision separates scientific comparisons from training control.
The previous metric hierarchy grouped calculations by the way training consumed
them. That split makes a comparison of two stored curves harder to reuse.
Here a primitive accepts numerical inputs, a convenience function evaluates a
model and an experiment binds the references. The four designs spell out the
quantities, denominators and tests. The drafts can be revised or withdrawn
before the implementation handoff, with no change to a saved run.

## Bugs fixed

This round fixes no executable behavior.

## Tests

The baseline at `afa63ad` passed `uv run --frozen just check`. The same
command passed on the drafts. The documentation checker found 0 problems in
82 documents, the math checker found 0 in the 10 changed Markdown files,
and all 92 cited keys resolved. This round changes no executable code.
The numerical test suite was not run.

## Open issues

- The repository has no draft status for a decision. The proposed ADR is a
  design note until review. No existing ADR has changed.
- **[unconfirmed]** The proposed order of implementation branches and the
  choices under Decisions in the four designs await review. The global spatial
  measure and the primary training loss remain scientific questions.
- The numerical oracles are proposed. No successful scientific run follows
  from documentation checks.

## Review notes

### Round 1: from `afa63ad`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-12-05-test-scope.md` — close the merged predecessor | | |
| `docs/changes/2026-12-13-evaluation.md` — open the evaluation branch review | | |
| `docs/design/0021-scientific-evaluation.md` — propose the boundaries between analysis, validation and selection | | |
| `docs/design/phase-comparison.md` — define sign, offset, coverage and transects | | |
| `docs/design/conjugacy-residuals.md` — derive the two defects, transport checks and source controls | | |
| `docs/design/isochron-comparison.md` — survey distances and bound the error from sampling a polyline | | |
| `docs/design/observation-measures.md` — derive the window objective and controlled sampling contrasts | | |
| `docs/references.bib` — add three sources on curve comparison | | |
| `docs/references.md` — regenerate the bibliography | | |
| `docs/roadmap.md` — place the design review before implementation and revise S1–S4, M, E8 and T4 | | |
| `docs/index.md` — link the drafts and the branch review | | |
