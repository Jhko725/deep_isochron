---
type: change
status: landed
updated: 2026-12-24
sources:
  - "[Evaluation handoff](../plans/2026-12-21-evaluation.md)"
  - "Evaluation design interview, Q1–Q33"
  - "[ADR-0021](../decisions/0021-scientific-evaluation.md)"
---

# Evaluation

## Summary

A restored model reproduces the phase error measured during training, with
the same calibration and the same region. A notebook can then apply that
calibration to another grid. Observation losses select checkpoints. Scientific
diagnostics report the model's behavior without affecting its updates.

## Design

The [ADR-0021](../decisions/0021-scientific-evaluation.md) separates a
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

### Implementation choices

`Experiment.validate` is a callable. Keeping the trainer's `evaluate=`
keyword lets manual loops pass the same closure. An NPZ archive records
the phase field, its masks and the recipe that produced it. A JSON line
per event preserves alignment settings even after a configuration change.
Orbax stores selection criteria with the run and a snapshot flag at each
step. No additional service or continuation process is needed for replay.

An eager flow comparison drops zero and preserves the order of other
lags. A traced dynamic axis must arrive without zero because JAX requires
a fixed result length. The physical-only prediction path carries no latent
arrays. The finite check synchronizes one scalar before each step can be
saved. It keeps the parameter tree on the device.

### Decisions of 2026-12-15

Joon settled the open questions of the drafts in a design interview on 2026-12-15.
Each decision is marked **[decided 2026-12-15]** where its draft states it.

- **The direction of the ADR-0021 is approved.** Only the training loss, the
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

The old prediction mean included the supplied input. For an exact input
and N observed times including that input, multiply the old mean by
N/(N − 1) to compare the same errors. Otherwise recompute from the
subsequent observations. Final prediction and reconstruction retain their
targets. Rankings can change because every validation is now eligible,
including events between periodic saves. Empty diagnostic buckets no
longer control training. Bare checkpoint directories also retain the
criterion names and directions needed to restore a winner from a template.

The review checker counted new empty cells as reviewer edits for authors
outside its original author list. It now recognizes both Codex and Claude
as authors and co-authors while preserving the rule for human reviewers.

## Tests

### Design history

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
`phase-comparison.md` and the ADR-0021 on 2026-12-21 and reported no
problem, with 84 documents checked. `just check` and the test suite were not run.

### Implementation

Baseline at `0c99e907d712970afe8df155f4202f8f5d184595` on CPU, Python 3.13.5.
The three dev groups in the handoff passed 46, 71 and 52 tests. The handoff
checker flagged zero mentions. The first whole-tree check reformatted two
Markdown examples in the phase and conjugacy designs. Their formatting
landed with the corresponding API changes. AUTO built with GNU Fortran 14.

The migration group passed 92 tests. `just smoke` reopened step 20 in a
separate checkout. All 17 slow tests passed, including the full AUTO
comparison and the autoencoder training test. The [guide](../guides/evaluation.md)
ran in a fresh checkout at `cfa524c`. The two independent replay processes
matched their logged errors within 1e-12, with both criteria selecting step
6. The notebook continued a copy to step 8. The [verification table](../verification.md)
records the numerical results and oracles.

`just check` passed, including the hooks and type check. All 12 quick
AUTO tests passed. The full default run had 616 passes, the full CI run
619. Each also had one expected failure and two failures. The expected
failure is the existing near-zero second derivative in
`test_analytic.py`. Both runs caught the review checker regression above.
One worker in each run exited during a test, radial projection in the
default profile and sequential inversion in CI.

With fewer workers, the corrected review tests and interrupted tests
passed on their respective profiles. Default reruns passed 64 and 18
tests. CI reruns passed 64 and 3 tests. These groups overlap. They
include the later reference-mask and capability tests. Neither full
profile was rerun in its entirety after the fixes.

The final test index lists 331 functions. The review below covers 39
changed functions, including the replacement for the earlier author-only
test. The original design reviews remain unchanged.

### Changed tests

The test index and the independent checks below cover the changed functions.
Paths are relative to `tests/`.

| Test | Verdict | Condition | Evidence |
|---|---|---|---|
| `test_analysis_ode.py::test_fhn_reference_invariants` | keep | | `test_analysis_ode.py:716` The divergence integral and periodic Schur method agree across shooting meshes. |
| `test_analysis_ode.py::test_invariants_at_distinct_rates` | keep | | `test_analysis_ode.py:729` Hopf rates 1 and 1.5 fix separate spectra, periods and decay. |
| `test_baseline.py::test_phase_autoencoder_learns_the_hopf_phase` | keep | | `test_baseline.py:187` Learning is checked against the analytic Hopf phase and intrinsic frequency. |
| `test_check_changes.py::test_review_commits_are_those_agents_did_not_write` | keep | | `test_check_changes.py:40` A disposable Git history isolates human review rows from both agent identities. |
| `test_comparison.py::test_prediction_targets` | keep | | `test_comparison.py:25` The known errors 1 and 4 exclude the input from prediction. |
| `test_comparison.py::test_domain_reduction` | keep | | `test_comparison.py:35` Direct enumeration gives five supported points and a weighted mean of six. |
| `test_comparison.py::test_orientation_and_coverage` | keep | | `test_comparison.py:48` A reversed clock with missing points fixes both coverage denominators. |
| `test_comparison.py::test_offset_identifiability` | keep | | `test_comparison.py:60` Antipodal samples distinguish cancellation from a supplied offset. |
| `test_comparison.py::test_transect_and_batches` | keep | | `test_comparison.py:83` Known crossing positions separate chunk boundaries from missing data. |
| `test_comparison.py::test_deformation` | keep | | `test_comparison.py:100` A diagonal map has stretches 3 and 2 and determinant −6. |
| `test_comparison.py::test_hopf_routes` | keep | | `test_comparison.py:118` Exact rotation and linearization at the origin check three propagation routes. |
| `test_comparison.py::test_affine_field_and_small_time` | keep | | `test_comparison.py:146` A prescribed affine drift fixes the sign of both residuals. |
| `test_comparison.py::test_sampled_rotation` | keep | | `test_comparison.py:179` Integer samples agree even though the derivative at zero differs. |
| `test_comparison.py::test_signed_amplitude_scale` | keep | | `test_comparison.py:206` Symmetric points give scale −3 with a remaining constant bias. |
| `test_comparison.py::test_perturbed_cycle_calibration` | keep | | `test_comparison.py:217` A cosine has variance one half over a period. |
| `test_comparison.py::test_transport_projection_and_cycle_mean` | keep | | `test_comparison.py:231` The projected drift agrees with the measured velocity defect. |
| `test_comparison.py::test_optional_flow_under_jit` | keep | | `test_comparison.py:258` Linear motion checks signed dynamic lags without a latent map. |
| `test_comparison.py::test_phase_only_capabilities` | keep | | `test_comparison.py:279` An unknown domain stays unknown and a missing map cannot supply latent predictions. |
| `test_experiment.py::test_validation_split_follows_the_mixed_sampler` | keep | | `test_experiment.py:173` The sampler configuration fixes the split used in the logged buckets. |
| `test_experiment.py::test_from_config_then_manual_training_loop_reopens_with_load_run` | keep | | `test_experiment.py:211` Restoring the hand-driven loop reproduces its final step. |
| `test_experiment.py::test_hand_built_model_reopens_through_a_template` | keep | | `test_experiment.py:235` A bare directory resolves a custom winner without a run config. |
| `test_experiment.py::test_run_create_refuses_an_existing_run_and_resume_is_explicit` | keep | | `test_experiment.py:268` Refusing accidental replacement protects the original three updates. |
| `test_experiment.py::test_criteria_fixed_on_resume` | keep | | `test_experiment.py:297` Byte equality protects selection history after a rejected change. |
| `test_experiment.py::test_resume_preserves_monitor_events_and_updates` | keep | | `test_experiment.py:343` An uninterrupted control checks the resumed state and prior reference. |
| `test_plotting.py::test_supplied_phase_calibration` | keep | | `test_plotting.py:599` An imposed eighth turn fixes both the isochron gap and squared grid error. |
| `test_replay.py::test_reference_identity` | keep | | `test_replay.py:15` Quarter-turn labels and a stale grid check reference isolation. |
| `test_replay.py::test_reference_conventions_and_system` | keep | | `test_replay.py:35` Incompatible units and orbit lengths cannot silently change the score and disabled monitors make no calls. |
| `test_training.py::test_trainer_stops_on_exhausted_loader_and_evaluates_on_schedule` | keep | | `test_training.py:289` Seven batches impose evaluation steps 3, 6 and 7. |
| `test_training.py::test_evaluation_on_exact_models_is_exact` | keep | | `test_training.py:352` Exact charts and a shifted frequency distinguish numerical error from mismatch. |
| `test_training.py::test_non_finite_validation_metric_stops_the_run_before_checkpointing` | keep | | `test_training.py:383` A rejected loss protects the previous good state while empty buckets remain legal. |
| `test_training.py::test_latent_extent_reports_where_the_data_are_sent` | keep | | `test_training.py:426` Known input extrema determine the expected latent range. |
| `test_training.py::test_evaluator_splits_the_prediction_error_by_window_start` | keep | | `test_training.py:469` The two bucket sums must recover the whole validation loss. |
| `test_training.py::test_search_with_missing_phase` | keep | | `test_training.py:529` A known reversal and supplied offset determine the supported alignment. |
| `test_training.py::test_orbax_checkpointer_round_trip` | keep | | `test_training.py:542` The saved optimizer and schedule reproduce the state and missing scores cannot compete. |
| `test_training.py::test_final_step_is_checkpointed_regardless_of_the_save_policy` | keep | | `test_training.py:584` A three-step run ends between snapshots and must still restore step three. |
| `test_training.py::test_monitor_independence` | keep | | `test_training.py:643` An unmonitored control fixes all training updates. |
| `test_training.py::test_bad_parameters_stop_before_saving` | keep | | `test_training.py:661` A nonfinite optimizer update must stop before replacing a good state. |
| `test_training.py::test_retention_union_after_reopen` | keep | | `test_training.py:670` A literal score sequence fixes the retained set and protects the first winner across reopening. |
| `test_training.py::test_validation_failure_propagation` | keep | | `test_training.py:702` The required set is checked before a broken diagnostic can mask the error. |

### Round 4 progress

- 1. Map arrays over shared domains and carry explicit support (`ed5f1d3`). Four primitive tests passed. Migrate observation scores next.

- 2. Score prediction horizons separately from reconstruction (`88d51c4`). Four targeted loss and gradient checks passed. Next fit paired phases.

- 3. Separate circular alignment and signed amplitude fits (`5319586`). Six targeted tests passed. Replace the remaining spatial comparison callers next.

- 4. Align model phases and interpolate isolated crossings in physical distance (`6d86c02`). Four plotting, section and transect tests passed. A batched section test passed after replacing an invalid test fixture with the real Hopf cycle. Next separate flow prediction.

- 5. Separate signed lag prediction from field and transport residuals (`d473dd4`). The comparison suite passed all 15 tests. Keep the unit-circle JVP pending evidence for both seam conventions. Next verify invariant orientation.

- 6. Separate intrinsic invariants and require signed rotation data (`973a632`). Review found no remaining Python callers of retired modules. All 27 targeted checks passed. Fixed tuple typing and unsupported latent dynamics, then ty passed. Next archive independent references.

- 7. Build and verify independent version 3 phase archives (`ac83416`). Both generation commands ran and seven targeted tests passed, including moved and damaged archives. Version 2 files retain their original reader at 104f14d. Next bind numerical monitor inputs.

- 8. Coordinate observation losses and independent numerical monitors (`8c3d9b6`). Seven tests including B12 passed. After correcting a host grid fixture, three targeted checks passed including the earlier failure. Protocols are runtime checkable. Next migrate events.

- 9. Forward explicit validation events and migrate diagnostic keys (`9febd16`). At the second review 13 targeted tests, ty and diff checks passed. Checked final flush, duplicate keys, empty buckets and resumed event history. Next check compiled failures and retention.

- 10. Guard compiled updates and retain earliest best and periodic checkpoints (`77e770b`). 56 dev tests passed, including eight injected failures with reopen. The guard uses the returned step because typed keys reject numeric sentinels. Orbax callbacks supply CheckpointInfo, so use the common read-only record protocol. Next check integration and replay.

- 11. Integrate replay and preserve phase derivatives at rounding seams (`8354bdf`). The new seam oracle found a zero derivative near a negative sub-ulp turn. Shifting a rounded one down by one preserves the lift derivative. Direct and unit-circle derivatives now agree for both model types. Next run complete profiles and replay.

- 12. Record full evaluation checks and prepare Round 4 for review (`4a3e344`). All CPU profiles, AUTO, smoke and replay passed with the known expected failure in both main profiles. Joon reviews the published branch.

### Round 4 verification

The branch started at `104f14d`. The unit entries above use the published
commit IDs. GitHub assigned new IDs when replaying the bundle. Each of
the twelve published trees matches its source tree exactly. The full runs
below used the tree now at `8354bdf`. Only documentation changed in
`4a3e344`. The six targeted baseline modules
passed 79 tests before implementation. Counts below are separate runs and
overlap. No thresholds changed for verification.

Linux CPU, Python 3.13.5, JAX 0.11.1, Equinox 0.13.8, Orbax Checkpoint
0.12.4, Optax 0.2.8 and NumPy 2.5.3. The runs used the frozen environment,
float64, a local JAX compilation cache, one OpenBLAS thread and three
pytest workers for the main profiles. Slow and AUTO runs used two workers,
GNU Fortran 14.2 and AUTO at `44cc1c42a888179bdbd608a40613caee9cbc4675`.
The environment emitted a uv lock warning on startup. No install or
dependency change was needed during the runs.

| Command | Result |
|---|---|
| `just check` | Passed after fixing three stale design links. Includes all hooks and ty. |
| `just test default` | 649 passed, one expected failure, five warnings. |
| `just test ci` | 649 passed, one expected failure, five warnings. |
| `just test-slow ci` | 17 passed, two warnings. |
| `just test-auto full` | 13 passed, four warnings. |
| `just smoke` | Generated data, trained and reopened step 20. |

An environment restart interrupted earlier attempts at 66% in the default
profile and 16 of 17 cases in the slow suite. Neither attempt contributes
to the table. The conditioning comparison was also restarted from scratch.

No tests skipped. Warnings concern a deprecated type hint and AUTO's NumPy
shape assignment. The strict expected failure in `tests/test_analytic.py` pins the existing
second derivative underflow of sinh conjugation at `1e-158`.

#### Reference and resume evidence

Ran `python scripts/generate_reference.py directory=../refs` and repeated
with `reference=numerical reference.grid.size=3 reference.samples=16
reference.read_samples=64 reference.t_end=20.0` in separate Hydra output
directories. The analytic grid had 64 finite readings. On the numerical
grid all nine raw readings were finite and eight passed convergence.

Ran the four commands in the [evaluation guide](../guides/evaluation.md)
with fresh directories `../bautin-one` and `../fhn-one`. For each system
the phase, latent and physics monitors together left all training state
arrays, both selection scores at steps 2, 4 and 6, and both winners
(step 6) exactly unchanged. Conditioning stayed off in those examples. A separate Bautin run
enabled it with an 8 × 8 grid and per-layer reporting. All 75 state
arrays, both score histories and both winners matched the control, with
eight per-layer diagnostic values logged. Fresh processes
recomputed shortest-arc MSE and both coverages by direct weighted sums
with absolute tolerance `1e-12` and zero relative tolerance.

| System | Original 6 × 6 MSE (turns²) | Local 8 × 8 MSE (turns²) | Reference and prediction coverage |
|---|---:|---:|---|
| Bautin | 0.082538926949 | 0.082430582301 | 1 and 1 on both grids |
| FitzHugh–Nagumo | 0.010565835453 | 0.039702639656 | 1 and 1 on both grids |

The local grids reuse the same calibration orbit and fit but change the
physical region. The difference cannot isolate discretization error.
For FitzHugh–Nagumo both solves gave period 11.2278867621. Maximum distance
was below 1.3e-9 and maximum phase discrepancy below 7.1e-10 turns.

In separate copies of the monitored Bautin run, added 0.125 turns to the
archived phase without changing its checksum, or supplied a negative
weight. Both resumes failed and file names and SHA-256 hashes matched
the pre-attempt snapshot in each copy. A third copy with a missing source
path, the original digest filename and weight 2 continued from step 6
to 8 with the same identity and four events.

#### Update cost and failure containment

Compared the trees at `104f14d` and `77e770b` with no competing test runs. Used
`Trainer.train`, default optimizer, two conjugacy blocks or the default
autoencoder, model and state seeds 0 and 1 and `DelayedLogger(ListLogger())`.
Each batch repeated 32 unit-circle windows with 20 equally spaced times
in [0, 1] and initial angles equally spaced in [0, 6]. Warmed five updates,
then measured five runs of 60 updates from the same state and blocked
on the returned state at each timing boundary.

| CPU median ms/update | Baseline | Compiled guard | Final loss on both |
|---|---:|---:|---:|
| Conjugacy | 19.36 | 19.38 | 0.36867715 |
| Autoencoder | 9.93 | 8.58 | 0.00587138 |

An earlier concurrent run varied from 21.34 to 24.80 and 10.74 to 14.80
respectively. The isolated sample supports no precise speedup claim.
The subsequent change to the derivative of wrapped turns is outside
the guard comparison. No accelerator was available. To check asynchronous
device behavior, repeat the timing procedure and run
`just test ci tests/test_training.py` on an accelerator with x64 enabled.
Eight CPU failure injections cover nonfinite loss and nonfinite parameter
updates at ordinary, validation, periodic and final steps. Each recovered
the last good checkpoint.

#### Migration and choices for review

- Replace `map_points` with `batch_map`. The former `analysis.comparison`
  and `analysis.domains` modules are retired. Import the individual
  calibration, model, conjugacy, invariant and transect functions directly.
  Pass physical points to `phase_at_points` in place of `phase_grid`.
  Plotters accept reusable alignments and return `PhasePlotDiagnostics`.
- Prediction scoring drops the supplied initial state. Reconstruction keeps
  it. Replace `PredictionErrors`, `prediction_errors`, `trajectory_mse`
  and `final_mse` calls with explicit horizon slices and `squared_distance`.
  The metric key `val/final_mse` remains. Historical mean scores include
  the supplied input and need separate interpretation.
- Use `model/period`, `model/floquet_exponent`, `bijection/*` and separate
  reference and prediction coverages. Normal-form keys stay under `nf/`.
  Routine observation phase spread and amplitude scale are retired.
  Existing events stay intact. Read the settings on each validation event.
  The retention reader accepts legacy `_snapshot` and keeps criterion pairs
  in metric, direction order.
- **[unconfirmed]** Keep the original reader at `104f14d` for legacy NPZs.
  Version 3 requires a digest filename and verified payload. There is no
  in-place conversion or automatic cache search. This avoids inferring
  missing evidence. Unknown basin membership supplies no mask or proof.
- Winding requires signed rotation data. A spectrum alone cannot distinguish
  coefficients 1 and 5 in the agreed Bautin example. Spatial amplitude,
  curve distances, additional selection criteria and manuscript replication
  remain outside this review.

#### Review after publication

The checker counted blank review rows as feedback and reported
`4a3e344` as the latest review commit. The first fix handled bundle
replays alone. The same problem arose when a human added a blank row
in an ordinary commit or staged it for review.

The checker now ignores rows whose *Thoughts* and *Modifications* cells
are both empty. The tests for staged and committed changes failed before
this fix. All four tests in `tests/test_check_changes.py` passed under
the dev and ci profiles after it. Round 4 still starts at `104f14d`.

## Open issues

The manuscript's spatial measure, preferred losses and reliable inner radius
remain open. The current mixed sampler has the boundary discrepancy described
in [observation measures](../design/observation-measures.md). The sampling
round owns it. Curve distances, equilibrium experiments and manuscript
replication remain future work. Joon reviews the implementation and merges.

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
| `docs/changes/2026-12-13-evaluation.md` — record the numerical evidence, test review and remaining questions | Confirmed | None |
| `docs/index.md` — link the plan, decision and replay guide | Confirmed | None |
| `docs/plans/2026-12-21-evaluation.md` — preserve the approved handoff and record execution status | Confirmed | None |
| `docs/roadmap.md` — record implementation progress and defer curve comparisons and manuscript work | Confirmed | None |
| `docs/architecture.md` — map analysis, reference persistence and training responsibilities | Confirmed | None |
| `docs/decisions/0009-trainer-losses-schedules-checkpoints.md` — specify prediction denominators, finite losses and independent retention | Confirmed | None |
| `src/deep_isochron/analysis/comparison/__init__.py` — export the array comparisons | Confirmed | None |
| `src/deep_isochron/analysis/comparison/prediction.py` — isolate later-time errors from reconstruction | <ul><li>Not sure why we need a window flag for `prediction_errors`. The project should handle the contribution of the initial point in the trajectory error in a consistent way, so it seems confusing to support both options through a boolean flag. Ctrl+f seems so show that all current sites use window=True anyways. Another way to approach this is to let the call sites handle the initial point. The function only computes the error, and call sites are expected to pass in predictions excluding the initial point. <li>Not sold on the need for a PredictionErrors class. squared, mean, final are all simple array functions and not sure if we need to introduce an entire class just to support these operations. <li>Also, would like to provide more precise array shape annotations if possible. For prediction_errors, isn't the expected shape something like Float[Array, "* time dim"]?<ul>| To be discussed. |
| `src/deep_isochron/analysis/domains.py` — map independent points and combine weighted reductions with their actual support | Unhappy with the abstractions in place. map_points need better annotation since the function assumes a particular signature for the function Callable and the dimensions of points. Why do we need map_points instead of jax.lax.map? Doesn't jax.lax.map also handle pytrees? Don't like reduction and reduce_region. The new code is plagues with mask handling. I think what we need is a properly implemented masked array and basic primitives to operate on them (for example, map a Callable over them, with fillers for the masked out parts, etc.) | To be discussed. |
| `src/deep_isochron/training/losses.py` — use subsequent predictions in the observation objective | The existing trajectory_mse and final_mse functions overlap with the newly introduced prediction_errors functionality. Also, as mentioned earlier, not liking the PredictionError object, which feels like a bad abstraction. prediction_errors is just doing an array subtraction (and a shape check), and writing something like prediction_errors(x, y).mean as verbose as jnp.mean((x-y)**2) and more obscure since now the user has to inspect both the prediction_errors function and the PredictionError object to comprehend what exactly has been done. Maybe something like squared_error(reduction="mean", "final", etc) or trajectory_error(p=2, "inf", ...., reduction=...) would be a more sensible abstraction. Finally, a minor point, but step_weighted_consistency also contains a mean_squared_error logic, so might want to migrate that to the final abstraction we end up agreeing on. | To be discussed. |
| `tests/test_comparison.py` — check calibrations, signed scales, flow routes and missing capabilities | Confirmed | None |
| `tests/test_training.py` — check finite losses, probe errors, independent updates and durable winners | Confirmed | None |
| `scripts/checks/check_changes.py` — recognize agent authors and trailers while preserving human review rows | Confirmed | None |
| `docs/design/phase-comparison.md` — document ambiguity, orientation and masks in the public API | Confirmed | None |
| `docs/design/conjugacy-residuals.md` — document signed residuals, optional quantities and integration routes | Confirmed | None |
| `src/deep_isochron/analysis/__init__.py` — expose alignment and deformation without loading training | Confirmed | None |
| `src/deep_isochron/analysis/comparison/phase.py` — compute shortest arcs, coverage and connected lifts while preserving unknown domains | Lot's of complaints. <ul><li>Overall, the docstrings are too weak. For example, PhaseComparison is a class with 9 fields, and it is not clear at all from the code what these are supposed to be. This problem is present for all new code created in this round. <li>phase_errors and PhaseComparison are essentially gigantic wrappers around phase_difference. Do we even need all this? What are reference_membership and predicted_membership supposed to be? Why do we need a spatial weight here? Why separate region and converged masks? I was thinking a phase to be aligned, a reference phase, and may be a single mask or a Callable (to denote the basin boundary and/or signify low fidelity reference computations) would suffice. <li> There is too much indirection in the code. phase_error constructs PhaseComparison, whose errors property finally calls the phase_difference function that does the actual computation. This is horrible design. <li>Reading the compare_phase function, it seems like what we need is a masked_array abstraction instead of the current mess we have. Both the reference and model phase field could be paired with their validity masks, and feel like a small set of dedicated operation on the mask arrays would absolve the need for all the mask handling logic that bloats the current code. <li> Again PhaseTransect contains almost no documentation. The current docstring says that it is a segment in physical space with phase in both conventions. What are the both conventions? By segment, you mean a sampled curve? Not sure what the lift property is trying to do either. <li> In phase_transect, isn't points something like jnp.linspace(start, end, num_points)? <li> Why is transect_crossings suddenly implemented in numpy, and what is this trying to do?<ul> | To be discussed. |
| `src/deep_isochron/analysis/model.py` — fit a shared phase calibration and report local deformation | <ul><li>Minor, but can phase_sense use the gradient instead of the current finite difference calculation to determine the sense? <li>The require function is cute, but is it needed?Error-wise, the code would still raise during trace time... so the purpose of this function is to provide more explicit error message to the user and make the desired contract clearer in code? I can see both sides of the argument, so provide your input. <li> In phase_offset, why is the forward (presumably a boolean array checking for forward crossings) defined as such? Doesn't one only need to check for negative-to-positive sign change in the signed distance? <li> In line 80, bool(forward.any()) raises a tracer error, no? phase_offset function does not look jit/vmap compatible. <li> Why does PhaseAlignment have so many fields? Not sure if these are all necessary. Lack of documentation exacerbates the problem. What is resultant supposed to be? Why do we need weak, tie, weak_threshold, etc? Looks overly complex. Also, the same concept is being referred to as sense in phase_sense and orientation in PhaseAlignment. This needs sorting out. <li> Really don't like the abstraction and function boundary between align_phase and fit_phase_alignment. For example, method parameter is nearly being passed through, which is sympotomatic of a bad API boundary. Isn't moment function a masked version of circmean? The two functions read like multiple different logic crammed into one function (for example, reference becomes completely different value dependeing on the method dispatch). Maybe the strategy pattern might have resulted in a more clear code. <ul> | To be discussed. |
| `docs/experiments/2026-12-15-equilibrium-ablation.md` — record verified reference values without claiming experimental outcomes | Confirmed | None |
| `docs/verification.md` — report numerical oracles, refinement and fresh-process replay | Confirmed | None |
| `src/deep_isochron/model/autoencoder.py` — expose intrinsic period and decay | Prefer jaxtyping annotations with proper shapes whenever applicable. | Refined Array annotation to Float[Array, ""] for period and floquet_exponent. |
| `src/deep_isochron/model/conjugacy.py` — expose the induced physical vector field and model rates | Would prefer tighter Array shape annotations whenever possible. | Refined annotations for period and floquet_multiplier. |
| `tests/helpers.py` — set the tolerance from shooting and divergence refinement | Confirmed | None |
| `tests/test_analysis_ode.py` — check refinement and distinguish rates on separate systems | Confirmed | None |
| `src/deep_isochron/analysis/comparison/conjugacy.py` — compare flow, velocity, transport and equilibrium invariants | <ul><li>Need shape annotations for Arrays. Can model not be annotated as well? <li> There is the flow_to method on AbstractODE, so no need to append zero to t here. <li> What is the point of the _requested_lags function? <li> compare_flow is a bunch of if-else checks on top of _predict. Looks like bad API design. We already have the abstract integration abstraction. Can that not be used more effectively? Or use the strategy pattern? Also don't like the fact that the route related checks are being done in both compare_flow and _predict. Looks like a poor division of responsibility. <li> Don't like the fact that the rates function is trying to do two things at once. Better to make one function each for phase and amplitude.<ul>| To be discussed. |
| `src/deep_isochron/systems/normal_forms/integration.py` — preserve the derivative of the flow at the latent origin | Need better documentation. What is DG(0)? | To be discussed. |
| `configs/train.yaml` — configure two winners and optional independent reference monitoring | Confirmed | None |
| `src/deep_isochron/experiment/__init__.py` — export reference construction, persistence and validation assembly | Confirmed | None |
| `src/deep_isochron/experiment/data.py` — keep validation observations independent of reference generation | Confirmed | None |
| `src/deep_isochron/experiment/references.py` — store separate domain and convergence evidence in verified reference archives | Don't like the membership field name. in_basin seems more consistent with our terminology. Also remind me, what is the purpose of this module? To precompute and cache heavy phase_field computation? Not sure how compute_reference is supposed to be used. A lot of the functions in experiments reconstruct the target objects from config, but compute_reference requires point coordinates and a bunch of other keyword arguments. Seems to be somewhat different from the purpose of the experiment module. | To be discussed. |
| `src/deep_isochron/experiment/run.py` — validate resumes, preserve prior settings and resolve named winners | _check_resume has only one caller. Better to inline? Same for _validate_policy. | To be discussed. |
| `src/deep_isochron/experiment/validation.py` — log reference evidence and resolved settings for each optional monitor | Is this the only monitor we were discussing? Currently monitor is created via a closure. Would it be better to introduce an AbstractMonitor contract or protocol? (Callable of model that returns a dict[str, Float[Array, ""]]). Also, does EvaluationLog (don't like the name. Inconsistent with other Logger subclasses) belong here, or with the other loggers? | To be discussed. |
| `src/deep_isochron/training/__init__.py` — replace the combined evaluator export with validation | Confirmed | None |
| `src/deep_isochron/training/validation.py` — separate required observation losses and optional diagnostics | This module is really hard to read, and still seems to have an assortment of different things. Feel like the Validation loop is not properly abstracted with metrics baked in. Feel like the validation loop should return a dict of validation metrics (those that determine checkpointing) and a dict of monitored quantites. The loop shouldn't have to know what different monitors are, and should rely on a well-defined monitor contract. The fact that we need to manage extent seems also like a poor API design. Maybe monitors need some init method that allows them to look at the entire validation batch first? | To be discussed. |
| `scripts/diagnostics/find_nan.py` — adapt the nonfinite diagnostic to separate mappings | Confirmed | None |
| `src/deep_isochron/training/trainer.py` — check training and required losses and submit every eligible state once | Really don't like having a bunch of private methods, especially if there is only a single caller. _check_run_lengths seems to be better inlined. _check_first_batch also looks like an obvious candidate for inlining. Do we need the finite checks / can't this be done more elegantly, maybe in the take_step function than just cramming everything in the main train loop? Also, isn't _finite a jax.tree.all over a jax.tree.map? Also, why raise a FloatingPointError? What about equinox.error_if? Don't like the name snapshot. Isn';t it checkpointing? Never replace established terminology with new synonyms. | To be discussed. |
| `tests/test_baseline.py` — score the learned chart through the split validation interface | Confirmed | None |
| `tests/test_experiment.py` — verify unchanged runs on rejection, custom template restoration and stream continuity | Confirmed | None |
| `tests/test_replay.py` — check archived masks, disabled references and cross-system warnings | Confirmed | None |
| `justfile` — exercise periodic saves alongside observation winners in smoke training | Confirmed | None |
| `src/deep_isochron/training/checkpoint.py` — persist criteria and retain the union of snapshots, winners and latest state | OrbaxCheckpointer needs type annotation for its fields. Retention is part of the orbax contract (since this is cast to ocp.training....PreservationPolicy)? This should be documented in the docstring of Retention. Without adequate documentation, not clear what self.criteria is supposed to be, and what exactly winners is doing. | To be discussed. |
| `scripts/evaluation_replay.py` — train matching controls and replay grids with the original masks | Confirmed | None |
| `docs/design/observation-measures.md` — distinguish start-time buckets from the mixed sampling boundary | Confirmed | None |
| `prototype.ipynb` — use the new validation callable | Confirmed | None |
| `src/deep_isochron/analysis/comparison/amplitude.py` — fit one signed amplitude scale without translation | All of the comparison objects are defining residuals as methods. Necessary evil, or symptom of bad API design? Again, this module is a gigantic wrapper around amplitude_scale, which is just a single simple division with masks. The implementation overall seems bloated. | To be discussed. |
| `src/deep_isochron/plotting/isochrons.py` — reuse a supplied alignment for curve labels | _calibration is a nondescript name. Need a clearer name. | To be discussed. |
| `docs/decisions/0011-experiment-layer.md` — specify reference identity and resume restrictions | Confirmed | None |
| `docs/decisions/0012-analysis-layout.md` — place array comparisons and model adapters in analysis | Confirmed | None |
| `docs/decisions/0021-scientific-evaluation.md` — adopt the scientific evaluation decision and retain its history | Confirmed | None |
| `docs/guides/evaluation.md` — show training, replay, refinement and continuation on a separate copy | Confirmed for now. | None |
| `docs/guides/experiments.md` — update experiment creation and checkpoint restoration examples | Confirmed | None |
| `tests/test_check_changes.py` — distinguish agent commits from human review commits in a fresh repository | Confirmed | None |
| `tests/test_plotting.py` — verify that plotting and grid scoring preserve an imposed eighth-turn bias | Confirmed | None |

### Round 4: from `104f14d`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/architecture.md` — replace the comparison package in the module map with the files that fit phases, sample models and measure residuals, and show where validation builds on them | | |
| `docs/changes/2026-12-13-evaluation.md` — record the published commits for each unit, the two replay scores, the failed-resume checks and the CPU timings | | |
| `docs/roadmap.md` — record the twelve evaluation units and the follow-up review of the published branch in the Done ledger | | |
| `src/deep_isochron/utils/batching.py` — add `batch_map` to flatten shared leading axes, map in bounded batches and restore those axes on every output leaf | | |
| `src/deep_isochron/utils/masked.py` — keep raw samples beside a validity mask, fill all inputs on their joint invalid domain and restart phase unwrapping after gaps | | |
| `src/deep_isochron/utils/numerics.py` — sum squared differences over the coordinate axis, compute angles in radians and preserve the phase derivative when a turn rounds to one | | |
| `tests/test_masked.py` — check gradients through joint fillers, signed and zero mass, mixed-rank batch outputs and half-turn ties across gaps | | |
| `src/deep_isochron/analysis/comparison/__init__.py` — remove the package exports for prediction, phase, amplitude and conjugacy comparisons as their callers move to the defining modules | | |
| `src/deep_isochron/analysis/comparison/prediction.py` — remove `PredictionErrors` and the window switch so each scoring site chooses its prediction horizons explicitly | | |
| `src/deep_isochron/training/losses.py` — exclude the supplied start from physical and latent prediction errors, retain the final horizon and include the start in reconstruction | | |
| `src/deep_isochron/training/validation.py` — reuse each batch of predictions for overall and early or late losses, weight by window count and reject duplicate monitor keys | | |
| `tests/test_comparison.py` — check isolated transect hits, opposite small-time residual signs, winding with equal spectra and phase derivatives at the wrap in both models | | |
| `tests/test_training.py` — exercise validation key collisions, failed calibration with intact coverage, delayed event flushing and recovery from eight nonfinite updates | | |
| `scripts/evaluation_replay.py` — compare monitored and control runs, reopen the winning step and recompute phase MSE and both coverages before scoring a smaller region | | |
| `src/deep_isochron/analysis/__init__.py` — drop the phase helper re-exports and point callers to `align_phase_on_cycle` in `analysis.model` | | |
| `src/deep_isochron/analysis/calibration.py` — fit a circular offset on paired readings, return both orientation losses with a deterministic tie rule and fit a signed amplitude scale | | |
| `src/deep_isochron/analysis/comparison/amplitude.py` — remove `AmplitudeComparison` so callers can reuse a scale fitted on one domain to score another | | |
| `src/deep_isochron/analysis/model.py` — apply known basin masks to raw phase, fit on one open cycle or refine the nearest forward section crossing, and retain deformation diagnostics | | |
| `src/deep_isochron/experiment/validation.py` — resolve a verified local reference before looking outside the run and bind the region, weights and conditioning grid when building monitors | | |
| `src/deep_isochron/plotting/isochrons.py` — reuse a supplied alignment for both plots, mask shortest-arc residuals on common support and return `PhasePlotDiagnostics` | | |
| `tests/test_plotting.py` — check that an imposed eighth-turn offset survives both direct scoring and plotting without a second fit | | |
| `src/deep_isochron/analysis/comparison/phase.py` — remove `PhaseComparison` and its supplied-offset fitting path now that a known alignment can be applied directly | | |
| `src/deep_isochron/analysis/transect.py` — interpolate target crossings in physical arc length, counting isolated endpoints and tangencies once and excluding plateaus and gaps | | |
| `src/deep_isochron/model/autoencoder.py` — read the sign of latent `omega` for section sampling and reject dynamics without a phase direction | | |
| `src/deep_isochron/model/conjugacy.py` — return +1 from `phase_direction` because the normal form already accounts for rotation direction | | |
| `src/deep_isochron/plotting/__init__.py` — export `PhasePlotDiagnostics` in place of the plotting result named `PhaseComparison` | | |
| `tests/test_phase.py` — check section alignment under batching, the equilibrium mask on a supplied mesh and rejection of float32 phase readings | | |
| `src/deep_isochron/analysis/comparison/conjugacy.py` — remove the combined flow, field, transport and invariant comparisons after moving their numerical operations to separate modules | | |
| `src/deep_isochron/analysis/conjugacy.py` — predict signed lags independently from zero, keep solver status per lag and reuse the pushforward for field residuals | | |
| `src/deep_isochron/systems/normal_forms/integration.py` — explain why the flow derivative at the stationary origin is the matrix exponential of the latent field Jacobian | | |
| `docs/decisions/0012-analysis-layout.md` — assign paired fits, transects, flows and intrinsic quantities to separate analysis modules and move shared masks and batching to utilities | | |
| `docs/decisions/0021-scientific-evaluation.md` — specify how callers combine one alignment, explicit support and signed residuals while keeping observation losses separate from monitors | | |
| `src/deep_isochron/analysis/domains.py` — retire `map_points`, `Reduction` and `reduce_region` in favor of `batch_map` and reductions on `MaskedArray` | | |
| `src/deep_isochron/analysis/invariants.py` — compute reference and learned invariants separately and require signed equilibrium and cycle rates for winding | | |
| `src/deep_isochron/experiment/references.py` — separate the version 3 recipe digest from the payload checksum and verify coordinates, orbit labels and convergence evidence on load | | |
| `tests/test_analysis_ode.py` — compare periods and Floquet exponents at distinct rates and evaluate winding with explicit signed rates | | |
| `configs/generate_reference.yaml` — compose the standalone generator with Bautin data, an analytical reference and a separate output directory | | |
| `configs/reference/analytical.yaml` — set the analytical defaults to an 8 × 8 physical grid and 64 calibration samples from the selected system | | |
| `configs/reference/numerical.yaml` — configure the shooting start, mesh and tolerances separately from the read-off resolution, Newton steps and convergence thresholds | | |
| `configs/train.yaml` — move diagnostic switches under `validation.monitors`, enable physics and latent reports by default and separate reference generation from scoring | | |
| `docs/decisions/0011-experiment-layer.md` — require an explicit build or archive path and retain verified local copies when the monitored reference changes on resume | | |
| `ksiam_animations.ipynb` — build the animation mesh explicitly and mask unconverged `phase_at_points` readings before drawing the field | | |
| `prototype_analysis.ipynb` — update the O3 walkthrough and build its plotted field from the convergence mask and raw pointwise phase readings | | |
| `scripts/generate_reference.py` — enable float64, build the configured reference and print the path of the saved archive | | |
| `src/deep_isochron/analysis/ode/__init__.py` — export `phase_at_points` instead of the mesh-specific `phase_grid` | | |
| `src/deep_isochron/analysis/ode/phase.py` — evaluate arbitrary physical points in bounded batches and return raw phase, distance and discrepancy alongside the convergence mask | | |
| `src/deep_isochron/experiment/__init__.py` — expose `build_reference` in place of `compute_reference` alongside the archive reader and writer | | |
| `src/deep_isochron/experiment/isochrons.py` — point the description of the forward-integration route to `phase_at_points` | | |
| `src/deep_isochron/experiment/run.py` — record the prediction route and method, verify references before resume and save each selected identity with the run | | |
| `tests/test_experiment.py` — resume on a different grid and save interval, then reproduce the earlier score using that event’s archived inputs | | |
| `tests/test_replay.py` — reuse a local archive when its source moves, check the system warning and reject a phase payload altered by an eighth of a turn | | |
| `prototype.ipynb` — describe the notebook’s orientation choice by minimum circular spread after removal of the evaluator’s `phase/circ_std` key | | |
| `scripts/diagnostics/find_nan.py` — read the typed latent extent from `training.monitors` and skip absent diagnostics when printing a failing batch | | |
| `src/deep_isochron/training/monitors.py` — accumulate latent extrema and nonfinite counts, report learned physics and conditioning, and distinguish reference coverage from prediction coverage | | |
| `tests/test_baseline.py` — measure Hopf phase spread over both signs on held-out states with the final model and check the reconstruction gradient with a biased decoder | | |
| `docs/guides/evaluation.md` — give runnable Bautin and FitzHugh–Nagumo replay examples and show how to recover the winning event’s reference and scoring settings | | |
| `src/deep_isochron/experiment/logging.py` — show learned period, phase MSE and prediction coverage on the console alongside training and observation losses | | |
| `src/deep_isochron/training/loggers.py` — forward the event kind through composed and delayed loggers and append every validation with its settings and reference to `evaluation.jsonl` | | |
| `src/deep_isochron/training/trainer.py` — guard the compiled loss and updated parameters, synchronize before saving and avoid attaching stale scores to periodic saves | | |
| `docs/coding-standards.md` — replace the `Params` suffix rule with a named positional consumer and a field list in declaration order | | |
| `docs/decisions/0009-trainer-losses-schedules-checkpoints.md` — explain why the compiled guard uses the returned step and when periodic saves carry validation scores | | |
| `prek.toml` — rename the container hook’s summary to describe its check of `NamedTuple` field order | | |
| `scripts/README.md` — describe the tuple contract enforced by `check_containers.py` in the script index | | |
| `scripts/checks/check_containers.py` — compare each `NamedTuple` declaration with the field order in its docstring, regardless of the class name | | |
| `src/deep_isochron/model/invertible/affine.py` — document how `Shift.constrain` passes `loc` and `Affine.constrain` passes `loc` before `scale` | | |
| `src/deep_isochron/model/invertible/analytic.py` — list the positional parameters of `CubicRational`, `SinhConjugation` and `CubicConjugation` at their tuple definitions | | |
| `src/deep_isochron/model/invertible/linear.py` — record the `(U, V, s)` order used by `BiLipschitzLinear.constrain` | | |
| `src/deep_isochron/model/invertible/splines/cubic.py` — document that `CubicBSpline.constrain` passes knot widths before coefficient increments | | |
| `src/deep_isochron/model/invertible/splines/linear.py` — record the x-widths then y-widths order used by `LinearSpline.constrain` | | |
| `src/deep_isochron/model/invertible/splines/rational_quadratic.py` — document that `MonotonicRQSpline.constrain` passes derivatives after the two sets of bin widths | | |
| `src/deep_isochron/training/checkpoint.py` — normalize ordered metric and direction pairs to `Criterion`, retain the earliest best, periodic and latest steps and read legacy `_snapshot` flags | | |
| `tests/test_check_containers.py` — accept a documented tuple without a `Params` suffix and reject missing contracts and reversed fields | | |
| `configs/phase_field/fhn-easy.yaml` — update the easy FitzHugh–Nagumo preset’s comment to name `phase_at_points` | | |
| `configs/phase_field/fhn.yaml` — point the standard FitzHugh–Nagumo preset’s forward-integration comment to the pointwise reader | | |
| `docs/guides/experiments.md` — show how to enable per-layer conditioning, choose grid bounds and inspect `best_steps` after reopening a run | | |
| `docs/design/conjugacy-residuals.md` — derive the winding coefficients 1 and 5 for identical spectra and state the sign of each physical and latent residual | | |
| `docs/design/observation-measures.md` — work through the prediction denominator with the supplied start removed and identify the reconstruction term that keeps it | | |
| `docs/design/phase-comparison.md` — distinguish relative orientation from model direction and explain how failed calibration, gaps and exact transect hits affect scoring | | |
| `docs/document-conventions.md` — distinguish changes to reviewer feedback from edits to descriptions, row order and blank rows | | |
| `scripts/checks/check_changes.py` — filter out empty reviewer pairs before comparing the index or commit history and retain duplicate comments | | |
| `tests/test_check_changes.py` — check blank rows in the index and history, clearing one of two identical comments and changing feedback under agent and human authors | | |
