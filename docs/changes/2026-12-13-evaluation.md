---
type: change
status: in-progress
updated: 2026-12-21
sources:
  - "[Evaluation handoff](../plans/2026-12-21-evaluation.md)"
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

### Decisions of 2026-12-15

Joon settled the open questions of the drafts in a design interview on 2026-12-15.
Each decision is marked **[decided 2026-12-15]** where its draft states it.

- **The direction of the proposed ADR-0021 is approved.** Only the training loss, the
  parameters and designated observation losses control a run. Capabilities are checked
  with `hasattr` in the first version. A reference of another system than the model's
  gives a warning. Every validation event is a checkpoint candidate. The note becomes
  ADR-0021 in the commit that implements it, because an ADR describes the current
  design (ADR-0019).
- **Phase.** The standard alignment is the time average over the reference cycle. The
  alignment takes an explicit orientation with the default $+1$, and the existing
  search stays available by explicit request. Models are compared on one fixed region
  with coverage and no penalty.
- **Conjugacy.** The transport residuals subtract the model's own rates, and a result
  stores the phase velocity and the amplitude rate. The first draft said that the
  true rates would mix the period error into the residual. The two versions differ
  by the constant frequency error, and the revision states which one has zero mean on
  the cycle. The Bautin winding coefficient is not logged in training. The spatial
  flow comparison is in the first round.
- **Bijections.** Every trainable bijection is the identity at zero raw parameters,
  and a bijection without trainable parameters is exempt. An anchor is a fixed rigid
  motion followed by a trainable map that preserves the anchor. The rejected
  alternative was a second law for normalized maps. The wrapper is built in
  `evaluation-experiments`, and ADR-0002 is amended then.
- **Windows.** A window is early when it starts before the transient boundary, in the
  sampler and in validation, with no option for the old sampler ranges. The boundary
  is stored per trajectory. The loss takes one array of weights over the predictions,
  default equal. Weights by elapsed time and the normalization across trajectories are
  deferred until a dataset distinguishes them. A requested duration is rounded to the
  nearest interval, printed and recorded, with no error and no warning threshold.
- **Isochrons.** Both directed distances with arc-length summaries are the first
  comparison. Both curves are clipped by default, a distance to an artificial end is
  flagged as an upper bound, and errors are reported by phase.
- **Documents.** A derivation or a note states once that its claims are our own and
  labels only the exceptions (`document-conventions.md`). The experiment designs move
  from the drafts into two planned reports. `conjugacy-residuals.md` is restructured
  on the pattern of `normal-forms.md`, as the template for the other round-one
  drafts. `observation-measures.md` is reordered into one section per topic now, and
  its sections move into ADR-0008 and `validation-split.md` when the
  `observation-sampling` round implements them.

Of these, the bijection rule, the observation-only control of training and the
definition of an early window are hard to reverse and belong in ADRs. They enter
ADR-0002, ADR-0021 and ADR-0008 with their implementations. Undoing this round of
documents is a revert of its commits.

### Decisions of 2026-12-21

Joon reviewed the restructured `conjugacy-residuals.md` and took six decisions on
it.

- **The question.** The document tests whether a model has learned a smooth
  conjugacy, and each comparison tests the conjugacy equation in one form. The first
  restructure said that the residuals test whether the map preserves time. That was
  wrong, since a residual is also nonzero for a wrong orbit.
- **The order.** The four comparisons come first, and the limits of sampled
  observations follow them. The two sentences that proposed a jittered-sampling
  control are removed and not parked, because the experiment may never be run.
- **One vocabulary.** A comparison names the two objects compared, and a residual
  is a quantity inside it. The section headings take the nouns of the API types.
  The rejected alternative named the types after the residuals, which fits poorly
  because each result also holds the quantities that the residuals are computed
  from.
- **The anchor.** The construction that fixes the learned equilibrium moves to the
  equilibrium-ablation report, since it changes the model and is not a comparison.
- **The invariants.** One result, `InvariantComparison`, holds the equilibria, the
  spectra, the periods and the Floquet exponents. The first restructure described
  the comparison of the period and the exponent without a result that held them.
  The rejected alternative was a fifth result type for the cycle.
- **The pattern.** `document-conventions.md` gains three rules for a derivation: it
  opens with its question, a section carries the noun of the API type that
  implements it, and material that defines no quantity follows the quantities.

These decisions change documents only, and a revert of the commit undoes them.

Joon then asked for the same pattern in the two remaining round-one drafts.
`phase-comparison.md` is a derivation and follows the pattern in full: its question,
a table of symbols, one section for each of the phase alignment, the phase
comparison and the phase transect, the implied API and the tests. The proposed
ADR-0021 keeps the sections of an ADR, because it moves to `decisions/` with its
implementation and `check_docs.py` requires those headings there. It takes from the
pattern what fits an ADR: its question, one statement of provenance, a table of the
terms that the design documents share, a table of the result types of each group of
comparisons, and the tests under *Consequences*. **[unconfirmed]** The alternative
was a derivation-style rewrite of the note, which would have to be undone at the
move.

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

The same five checks and `codespell` were run after the edits of 2026-12-15 and
reported no problem, with 84 documents checked. The whole of `just check` and the test
suite were not run, since no code changed.

The same five checks and `codespell` were run after the edits of 2026-12-21 and
reported no problem, with 84 documents checked. The whole of `just check` and the
test suite were again not run, since no code changed.

The same five checks and `codespell` were run after the restructure of
`phase-comparison.md` and the proposed ADR-0021 on 2026-12-21 and reported no
problem, with 84 documents checked. `just check` and the test suite were not run.

Baseline at `0c99e907d712970afe8df155f4202f8f5d184595` on CPU, Python 3.13.5.
The three dev groups in the handoff passed 46, 71 and 52 tests. The handoff
checker flagged zero mentions. The first whole-tree check reformatted two
Markdown examples in the phase and conjugacy designs. Their formatting will
land with the corresponding API changes. AUTO built with local GNU Fortran 14.

## Open issues

- The proposed ADR-0021 is a design note until the `evaluation` round implements it.
  No existing ADR has changed.
- `phase-comparison.md` and the proposed ADR-0021 follow the pattern of
  `conjugacy-residuals.md` since 2026-12-21 and await Joon's review.
- The three rules for a derivation that `document-conventions.md` gained on
  2026-12-21 were applied to `conjugacy-residuals.md` only. `normal-forms.md` and
  `cubic-bspline.md` predate them and were not checked against them.
- The names in §7 of `conjugacy-residuals.md`, §6 of
  `phase-comparison.md` and §8 of `observation-measures.md` are proposals for the
  handoffs. `phase-comparison.md` renames two symbols: the sets of valid points are
  $V_{\rm ref}$ and $V_{\rm pred}$, and the signed phase error is $\delta\Theta_i$.
- The period and the Floquet exponent of FitzHugh–Nagumo in the equilibrium ablation
  report come from a standalone integration and are unverified until the `evaluation`
  round adds their test.
- The global spatial measure for phase errors, the training and validation losses,
  and the distance from the unstable equilibrium down to which the reference is
  reliable remain scientific questions.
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

### Round 2: from `fac5f55`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-12-13-evaluation.md` — record the decisions of 2026-12-15 in *Design* and rewrite *Open issues*. On 2026-12-21: record the six decisions on `conjugacy-residuals.md` and the restructure of the two other drafts | Confirmed | None |
| `docs/design/conjugacy-residuals.md` — restructure on the pattern of `normal-forms.md`: a symbols table, one quantity per section, the implied API and tests; state the transport residuals with the phase velocity and correct the claim about the true rates; move the ablation runs to an experiment report; write the anchor as a fixed translation and an origin-fixing map. After the review of 2026-12-21: state the question as the smooth conjugacy and the four forms of its equation; name the sections after the comparisons of the API; put the limits of sampled observations after the invariants and remove the jittered-sampling control; move the anchor to the ablation report; replace `EquilibriumComparison` by `InvariantComparison`, which also holds the periods and the Floquet exponents | Confirmed | None |
| `docs/design/observation-measures.md` — put the composed loss first and give each of the three topics its own section; mark the decisions on windows, weights, duration and identity; move the experiment design to an experiment report; add the implied API and tests. On 2026-12-21: follow the new section number of the limits of sampled observations in `conjugacy-residuals.md` | Confirmed. | None |
| `docs/design/phase-comparison.md` — mark the decisions on the standard alignment, the explicit orientation and the fixed region; note the supplied offset and the deferred phase condition; remove *Decisions*. On 2026-12-21: restructure on the pattern of `conjugacy-residuals.md`, with the question, a table of symbols, one section each for the phase alignment, the phase comparison and the phase transect, the implied API and the tests; state the provenance once | Confirmed | None |
| `docs/design/isochron-comparison.md` — mark the decisions on the first comparison, clipping and errors by phase; flag a distance to an artificial end as an upper bound; remove *Decisions* | Confirmed. Of the design documents, this one is the most certain as how and to what extend we compare the isochrons is contingent on how well the model can reproduce complex isochrons of the slow-fast FitzHugh-Nagumo system. We keep the current design for now, and revisit if the need changes. | None |
| `docs/design/0021-scientific-evaluation.md` — record the approval of 2026-12-15, the `hasattr` check as a first version, and the move to `decisions/` with the implementation. On 2026-12-21: open with the question; state the provenance once; add the shared terms and the result types of each group of comparisons; name the observation loss by one term; list the tests under *Consequences* | Confirmed | None |
| `docs/experiments/2026-12-15-equilibrium-ablation.md` — plan the four runs that separate the location of the equilibrium from the normal-form parameters. On 2026-12-21: take over the construction that fixes the equilibrium from `conjugacy-residuals.md` and follow its new section numbers | Confirmed | None |
| `docs/experiments/2026-12-15-equilibrium-sampling.md` — plan the replacement and augmentation comparisons of initial conditions near the unstable equilibrium | Confirmed | None |
| `docs/document-conventions.md` — a derivation or a note states its provenance once and labels only the exceptions. On 2026-12-21: a derivation opens with its question, a section carries the noun of the API type that implements it, and material that defines no quantity follows the quantities | Confirmed | None |
| `docs/roadmap.md` — add the two follow-up items and the two planned experiments, and park three deferred options | Confirmed | None |
| `docs/index.md` — list the experiment reports and update two descriptions. On 2026-12-21: describe `conjugacy-residuals.md` by its four comparisons, and update the descriptions of `phase-comparison.md` and the proposed ADR-0021 | Confirmed | None |

### Round 3: from `0c99e90`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/changes/2026-12-13-evaluation.md` — open the approved implementation plan and third review round. separate observation losses, reference monitors and nonfinite checks. retain per-criterion winners, snapshots and resumable state across restarts. verify analytic and numerical replay in fresh processes | | |
| `docs/index.md` — open the approved implementation plan and third review round | | |
| `docs/plans/2026-12-21-evaluation.md` — open the approved implementation plan and third review round | | |
| `docs/roadmap.md` — open the approved implementation plan and third review round. score subsequent observations and preserve weighted spatial support. calibrate once and compare phase on weighted grids and transects. expose intrinsic model rates and verify the FitzHugh–Nagumo reference. compare flows, fields, transport and equilibrium invariants. separate observation losses, reference monitors and nonfinite checks. verify analytic and numerical replay in fresh processes | | |
| `docs/architecture.md` — score subsequent observations and preserve weighted spatial support. calibrate once and compare phase on weighted grids and transects. compare flows, fields, transport and equilibrium invariants. separate observation losses, reference monitors and nonfinite checks. migrate callers to shared calibration and retire the combined evaluator | | |
| `docs/decisions/0009-trainer-losses-schedules-checkpoints.md` — score subsequent observations and preserve weighted spatial support | | |
| `src/deep_isochron/analysis/comparison/__init__.py` — score subsequent observations and preserve weighted spatial support. calibrate once and compare phase on weighted grids and transects. compare flows, fields, transport and equilibrium invariants. migrate callers to shared calibration and retire the combined evaluator | | |
| `src/deep_isochron/analysis/comparison/prediction.py` — score subsequent observations and preserve weighted spatial support | | |
| `src/deep_isochron/analysis/domains.py` — score subsequent observations and preserve weighted spatial support | | |
| `src/deep_isochron/training/losses.py` — score subsequent observations and preserve weighted spatial support | | |
| `tests/test_comparison.py` — score subsequent observations and preserve weighted spatial support. calibrate once and compare phase on weighted grids and transects. expose intrinsic model rates and verify the FitzHugh–Nagumo reference. compare flows, fields, transport and equilibrium invariants. migrate callers to shared calibration and retire the combined evaluator. report calibration failures and test optional quantities and transport projection | | |
| `tests/test_training.py` — score subsequent observations and preserve weighted spatial support. separate observation losses, reference monitors and nonfinite checks. retain per-criterion winners, snapshots and resumable state across restarts. verify analytic and numerical replay in fresh processes. migrate callers to shared calibration and retire the combined evaluator | | |
| `scripts/checks/check_changes.py` — ignore blank reviewer cells so adding rows under a Codex identity cannot close the round | | |
| `docs/design/phase-comparison.md` — apply the pinned formatter to the design examples. migrate callers to shared calibration and retire the combined evaluator | | |
| `docs/design/conjugacy-residuals.md` — apply the pinned formatter to the design examples | | |
| `src/deep_isochron/analysis/__init__.py` — calibrate once and compare phase on weighted grids and transects. expose intrinsic model rates and verify the FitzHugh–Nagumo reference | | |
| `src/deep_isochron/analysis/comparison/phase.py` — calibrate once and compare phase on weighted grids and transects. report calibration failures and test optional quantities and transport projection | | |
| `src/deep_isochron/analysis/model.py` — calibrate once and compare phase on weighted grids and transects. expose intrinsic model rates and verify the FitzHugh–Nagumo reference. migrate callers to shared calibration and retire the combined evaluator. report calibration failures and test optional quantities and transport projection | | |
| `docs/experiments/2026-12-15-equilibrium-ablation.md` — expose intrinsic model rates and verify the FitzHugh–Nagumo reference | | |
| `docs/verification.md` — expose intrinsic model rates and verify the FitzHugh–Nagumo reference | | |
| `src/deep_isochron/model/autoencoder.py` — expose intrinsic model rates and verify the FitzHugh–Nagumo reference | | |
| `src/deep_isochron/model/conjugacy.py` — expose intrinsic model rates and verify the FitzHugh–Nagumo reference | | |
| `tests/helpers.py` — expose intrinsic model rates and verify the FitzHugh–Nagumo reference | | |
| `tests/test_analysis_ode.py` — expose intrinsic model rates and verify the FitzHugh–Nagumo reference | | |
| `src/deep_isochron/analysis/comparison/conjugacy.py` — compare flows, fields, transport and equilibrium invariants. report calibration failures and test optional quantities and transport projection | | |
| `src/deep_isochron/systems/normal_forms/integration.py` — compare flows, fields, transport and equilibrium invariants | | |
| `configs/train.yaml` — separate observation losses, reference monitors and nonfinite checks. retain per-criterion winners, snapshots and resumable state across restarts. verify analytic and numerical replay in fresh processes | | |
| `src/deep_isochron/experiment/__init__.py` — separate observation losses, reference monitors and nonfinite checks | | |
| `src/deep_isochron/experiment/data.py` — separate observation losses, reference monitors and nonfinite checks | | |
| `src/deep_isochron/experiment/references.py` — separate observation losses, reference monitors and nonfinite checks | | |
| `src/deep_isochron/experiment/run.py` — separate observation losses, reference monitors and nonfinite checks. retain per-criterion winners, snapshots and resumable state across restarts. verify analytic and numerical replay in fresh processes. migrate callers to shared calibration and retire the combined evaluator | | |
| `src/deep_isochron/experiment/validation.py` — separate observation losses, reference monitors and nonfinite checks. retain per-criterion winners, snapshots and resumable state across restarts. verify analytic and numerical replay in fresh processes. report calibration failures and test optional quantities and transport projection | | |
| `src/deep_isochron/training/__init__.py` — separate observation losses, reference monitors and nonfinite checks. migrate callers to shared calibration and retire the combined evaluator | | |
| `src/deep_isochron/training/validation.py` — separate observation losses, reference monitors and nonfinite checks. migrate callers to shared calibration and retire the combined evaluator. report calibration failures and test optional quantities and transport projection | | |
| `scripts/diagnostics/find_nan.py` — separate observation losses, reference monitors and nonfinite checks. retain per-criterion winners, snapshots and resumable state across restarts. verify analytic and numerical replay in fresh processes | | |
| `src/deep_isochron/training/trainer.py` — separate observation losses, reference monitors and nonfinite checks. retain per-criterion winners, snapshots and resumable state across restarts. verify analytic and numerical replay in fresh processes | | |
| `tests/test_baseline.py` — separate observation losses, reference monitors and nonfinite checks | | |
| `tests/test_experiment.py` — separate observation losses, reference monitors and nonfinite checks. retain per-criterion winners, snapshots and resumable state across restarts. verify analytic and numerical replay in fresh processes. migrate callers to shared calibration and retire the combined evaluator | | |
| `tests/test_replay.py` — separate observation losses, reference monitors and nonfinite checks | | |
| `justfile` — retain per-criterion winners, snapshots and resumable state across restarts. verify analytic and numerical replay in fresh processes | | |
| `src/deep_isochron/training/checkpoint.py` — retain per-criterion winners, snapshots and resumable state across restarts. verify analytic and numerical replay in fresh processes | | |
| `scripts/evaluation_replay.py` — retain per-criterion winners, snapshots and resumable state across restarts. verify analytic and numerical replay in fresh processes | | |
| `docs/design/0021-scientific-evaluation.md` — migrate callers to shared calibration and retire the combined evaluator | | |
| `docs/design/observation-measures.md` — migrate callers to shared calibration and retire the combined evaluator | | |
| `prototype.ipynb` — migrate callers to shared calibration and retire the combined evaluator | | |
| `src/deep_isochron/analysis/comparison/amplitude.py` — migrate callers to shared calibration and retire the combined evaluator | | |
| `src/deep_isochron/plotting/isochrons.py` — migrate callers to shared calibration and retire the combined evaluator | | |
