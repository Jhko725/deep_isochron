---
type: plan
status: executed
updated: 2026-12-21
sources:
  - "Isochrons Project document evaluation-handoff-2026-12-21.md"
  - "Joon's evaluation design interview, the decisions of 2026-12-15 and 2026-12-21, the agreed implementation review and follow-up decisions Q34–Q37"
  - "Jhko725/deep_isochron, evaluation at 0c99e907d712970afe8df155f4202f8f5d184595"
---

# Handoff for Astra 6.3 — Scientific evaluation during and after training

## 1. Header

A model can predict every held-out window well and still miss the bend of a FitzHugh–Nagumo isochron. We want to inspect the phase near that bend even when none of the held-out trajectories goes there. We also want to know whether the learned change of coordinates preserves the dynamics between observations. Both questions require comparisons at points and times chosen independently of training.

**First demonstration.** Train a small model on observations. Monitor phase error on an independent grid. Restore the selected checkpoint in a notebook and reproduce the logged value from the pointwise comparison. Refine the grid near the unstable equilibrium while keeping the alignment fixed. Repeat training with the monitor disabled and show that the updates and selected steps agree. Repeat the replay and independence checks with a stored numerical reference after the analytic case works.

Joon settled the design in the evaluation interview and subsequent reviews. This handoff, dated 2026-12-21, covers the first of three implementation rounds. Astra 6.3 owns the implementation. Joon reviews and merges.

Continue on the existing `evaluation` branch of `Jhko725/deep_isochron`. The reviewed tip is `0c99e907d712970afe8df155f4202f8f5d184595`. All line references use that commit. The earlier handoffs in `docs/plans/2026-11-25-conventions-sync.md` and `docs/plans/2026-12-05-test-scope.md` establish the format. The reviewed mathematical designs on this branch supersede the earlier interview summary. No previous chat is needed.

## 2. Out of scope and assumptions

**Confirmed scope.** The branch implements phase and conjugacy comparisons, deformation diagnostics, reference replay, observation losses, monitoring and checkpoint selection. The roadmap assigns the actual comparison of isochron curves to the third round. Correct the sentence before the result table in `docs/design/0021-scientific-evaluation.md` that places all three groups in this round.

Keep the following boundaries throughout implementation.

- `observation-sampling` owns nested data pools, initial-condition distributions, timestamps, duration rounding, per-trajectory boundaries, the correction to mixed sampling, radial coverage and configurable weights over prediction lags. This round excludes the input from prediction errors. Preserve the existing split of validation windows and document the known sampler discrepancy.
- `evaluation-experiments` owns curve clipping, projection, directed distances, refinement of AUTO continuation, the anchored bijection and the two equilibrium experiments. The anchor in `docs/experiments/2026-12-15-equilibrium-ablation.md` is the agreed construction. Leave ADR-0002 unchanged this round.
- Leave the choice of the manuscript's spatial measure, the preferred training and observation losses and the reliable inner radius of the numerical reference open. An example configuration makes a particular choice explicit. It settles none of those questions.
- Do not redesign the symbolic equations, the AUTO bridge, general plotting utilities or the epoch iterator. No sweep, jitter experiment or claim of hairpin recovery is due. Old checkpoints and generated artifacts may be regenerated.

**Settled behavior.** The follow-up decisions in E2, E4, E5 and E6 cover ambiguous alignment, optional quantities, validation defaults and resuming the same experiment. A new run may choose its own criteria. A resume preserves the original selection history. Initializing a new experiment from an existing checkpoint is deferred.

**Implementation proposals.** Joon agreed to the seven steps and their scientific scope. The exact new paths, field names and keyword spellings below are proposed engineering choices **[unconfirmed]**. Use them unless repository constraints give a concrete reason to change them. Record deviations with their reasons. Preserve the scientific meaning and the public examples together.

## 3. What the implementing session does

Astra 6.3 implements each unit in order. Keep a working training path throughout the migration. A unit may take several commits when a public interface has multiple consumers.

| Unit | Deliverable | Owner |
|---|---|---|
| 0 | Verify the base, measure the baseline and commit this plan | Astra 6.3 |
| E1 | Share prediction errors, spatial domains and reductions | Astra 6.3 |
| E2 | Implement phase alignment, field comparison and transects | Astra 6.3 |
| E3 | Expose model capabilities, deformation and reference invariants | Astra 6.3 |
| E4 | Compare flows, fields, transport and invariants | Astra 6.3 |
| E5 | Assemble references and separate observation losses from monitors | Astra 6.3 |
| E6 | Retain and restore checkpoints, then demonstrate replay | Astra 6.3 |
| E7 | Migrate the remaining consumers and remove the obsolete evaluator | Astra 6.3 |
| D | Finish the records, guide and verification, then present evidence | Astra 6.3 |

## 4. Before anything

Work in an isolated checkout so an ongoing experiment can keep importing its original code. Keep the old run directories intact. Write new smoke runs, caches and baselines to distinct locations. Never resume an old experiment just to test the new loader.

```bash
git status --short --branch
git fetch origin evaluation master
git rev-parse HEAD
git ls-remote origin refs/heads/evaluation
git log -1 --oneline
```

Check the branch and full hash against §1. If the branch has advanced, inspect the intervening changes and reconcile the handoff before editing. Preserve other people's commits and worktrees. Confirm write access before relying on a push. Follow `CLAUDE.md` and the applicable files under `.claude/rules/`. Use the repository's setup in a fresh clone.

```bash
uv run just setup
uv run just --list
```

Read `docs/index.md`, `docs/architecture.md`, the evaluation rows of `docs/roadmap.md` and `docs/changes/2026-12-13-evaluation.md`, including its review tables. The latest review commit says “Review complete”. Both rounds have reviewer entries. Preserve those entries even where older open-issue text predates the review.

Read `docs/coding-standards.md`, `docs/document-conventions.md`, `docs/findings.md` and `docs/glossary.md`. Read ADRs 0007, 0009, 0011–0013, 0019 and 0020, then the proposed ADR-0021. Use `docs/design/phase-comparison.md` §§6–7 and `docs/design/conjugacy-residuals.md` §§7–8 as the API and test checklists. Read the corresponding derivations before choosing signs, denominators or tolerances.

Run §7 before editing. At the reviewed tip, commit the approved draft verbatim as `docs/plans/2026-12-21-evaluation.md` (new). Add it to the index and link it from the existing change document's `sources`. Open the next review table under the heading ``### Round 3: from `0c99e90` `` with the standard Change, Thoughts and Modifications columns. If another review has landed, use the actual next round and latest review commit. Include the plan, index, change document and roadmap in this first commit. Apply §11A. Only the plan status changes later.

## 5. Rule text

The following text records the agreed boundaries for the decision and the guide. Apply each rule with the code that first satisfies it.

> A comparison returns the pointwise quantities from which a caller can derive scores. The experiment chooses the reference, points, weights and logged names. A model supplies its intrinsic quantities. A comparison can also operate directly on arrays.

> The initial observation supplies the state from which prediction begins. Training and evaluation score only subsequent predictions. Reconstruction of an observed state is a separate objective and can include the initial observation.

> Training loss, model parameters and designated observation losses control the checks for nonfinite values. Only designated losses on held-out observations rank checkpoints. A monitor reports a scientific diagnostic together with its coverage. Its value has no effect on updates, schedules, stopping or selection.

> Every validation event is eligible for every enabled selection criterion. By default the trainer keeps the earliest minimum of each of the mean and final prediction errors. A new run can disable either criterion independently. The active criteria stay fixed across resumes. Periodic snapshots add retained steps independently. A step remains available while any reason to retain it applies.

## 6. Units

### E1. Share prediction errors and reductions

The training loss and a notebook must agree on which samples count. Start with a common calculation before replacing the evaluator. Work in `analysis/comparison/` (new), `analysis/domains.py` (new), `training/losses.py` and the prediction paths of `training/evaluation.py:135-165`. Export public functions from their subpackages. Keep `analysis` independent of training, Hydra, run directories and plotting.

Use signed prediction minus reference errors with shape `(..., time, dim)`. Sum the squared components before averaging over prediction times and windows. Keep component and horizon errors available. Slice the input exactly once at the boundary between a full window and its prediction targets. An array already carrying only requested positive lags keeps its first prediction. Reject prediction windows with fewer than two observations.

At `training/losses.py:180-186` both data and latent predictions use the window. At `training/losses.py:210-229` the autoencoder also uses the general mean for reconstruction. Keep that general reduction intact and pass the correct slices from prediction callers. Preserve the existing consistency weights, initial center of mass and final prediction. The new mean can differ from historical values even for identical predictions.

For spatial comparisons, preserve every leading spatial axis. Flatten only independent points for `jax.lax.map` or `vmap`, then restore their shape. Keep time separate. Use Float64 JAX arrays through the calculation and dynamic array leaves in Equinox results. Keep static metadata out of differentiation. Host conversion belongs at an actual boundary such as persistence, logging or plotting.

A region mask composes with reference and prediction validity. Retain known domain membership, unknown membership, convergence and finiteness separately where available. A large finite condition number is meaningful. Mask invalid values before arithmetic. Accumulate weighted sums, counts and denominators across batches before dividing. Empty reductions return NaN and the actual count and weight, including the case of valid points with zero total weight. Reject negative weights. Introduce streaming only for reductions that need it.

**Evidence.** Squared errors 0, 1 and 4 give a prediction mean of 5/2 and final error 4. Perturb only the input reconstruction and show that its loss still changes. Compare a grid and its flattened points in unequal batches, including an empty region. Verify imports on a CPU without AUTO and verify that importing analysis does not load the trainer or Hydra.

### E2. Align once and compare phase on several domains

Move the calibration logic from `training/evaluation.py:64-124` to `analysis/model.py`, alongside the section construction at `analysis/model.py:40`. Put the comparisons in `analysis/comparison/phase.py` (new). During migration, existing callers can forward to the shared calculation.

| Result | Data to keep | Derived operations |
|---|---|---|
| `PhaseAlignment` | Sign, offset, method, calibration points or their provenance, weights, valid mass, resultant magnitude, fitting loss, ambiguity and candidate scores when searched | `to_reference` and `to_model` |
| `PhaseComparison` | Points where supplied, reference and aligned phases, weights, region, validity and available failure evidence | Signed error, both coverage fractions, mean squared error and its denominators |
| `PhaseTransect` | Parameter, coordinates, raw and aligned phases, validity | Lift on each connected valid interval |

Implement `fit_phase_alignment` and `phase_errors` on arrays. An array caller may have no physical coordinates. Allow the caller to supply them and have `align_phase` and `compare_phase` attach the actual points. Never fabricate coordinates from array indices. Let `phase_transect` reuse the alignment and let `transect_crossings` return variable-length positions on the host.

Average over one reference period uniformly in time, without repeating the endpoint. Default to orientation +1. Support a fixed negative sign, explicit search, a supplied offset, a directed section and paired calibration data. Fit by the circular mean and record both candidate scores on identical support during a search. Report a weak resultant or an orientation tie explicitly. Record the numerical tolerance for a vanishing resultant separately from the threshold for weak agreement in the resolved settings. A known offset bypasses fitting. Record the fitting loss separately from the reported shortest-arc error.

**When alignment fails (Q34).** Early in training, a nearly constant phase around the reference cycle can make the offsets cancel. For a given sign and positive valid calibration weight, retain the magnitude $R$ of the weighted complex mean and the minimized mean squared chordal loss $2(1-R)$. Both are independent of the fitted offset. Report them on the calibration set even if the offset is numerically indeterminate. Keep the two candidate scores when searching over signs.

When the resultant vanishes within numerical tolerance, mark the fitted offset and all quantities requiring that fit as undefined. Preserve raw predictions, calibration coverage and the reason for failure. A failed calibration alone says nothing about basin membership. A weak but numerically resolvable resultant still yields an offset and aligned errors, accompanied by a reliability flag. If the valid calibration weight is zero, the resultant and its loss are themselves undefined. A supplied offset needs no identifiable fit.

For reference phase p, raw phase q, sign s and offset b in turns, request the curve at (s p + b) modulo one and score the field after converting q to s(q − b) modulo one. Apply `phase_difference` after conversion. Use one fit per checkpoint and calibration set across grids, transects and plots. Refit when the model changes.

**Evidence.** Cover §7 of the phase design. A reversed label maps 0.9 to 0.3 and back with offset 0.2. Check the perturbed cycle against the section fit, the positive half-turn tie and unequal batches. Equal mass at offsets 0 and 0.5 gives a vanishing resultant and minimized loss 2 with no fitted phase error. Perturb the weights into the weak, resolvable range and verify that the flagged errors are available. Test zero valid mass separately. A perfect prediction on half the usable reference has zero error and coverage 0.5. Recover crossings at 0.1, 0.5 and 0.9 for the specified linear lift. Test a gap without unwrapping across it. Leave intersections with AUTO curves for the third round.

### E3. Expose intrinsic quantities and verify the references

The model supplies its own period. The experiment records which physical system supplied the observations. Keep those responsibilities separate so a saved model can be studied against another system without constructing a trainer.

Extend `model/conjugacy.py:47-77` and, for quantities it can supply, `model/autoencoder.py:98-142`. Expose the period, signed nontrivial Floquet exponent and available equilibrium and spectrum. Label latent quantities as such. Preserve the autoencoder's prediction and phase paths without assuming an invertible map. Check required methods with `hasattr` before entering transformed code. An unsupported request names the model and operation. Omit unsupported methods instead of installing stubs.

Give the conjugate model the induced physical right-hand side through a Jacobian-vector product of the inverse map with the latent field. Support the numerical routines of `analysis.ode` without requiring a symbolic or Fortran definition. For known basins use the preimage under the map. A permissive default for accepting initial conditions cannot establish that a phase exists.

Add a standalone deformation calculation in `analysis/model.py`. At the same physical points as the phase comparison, retain the Jacobian, singular values, determinant, condition number and latent radius. Keep singularities visible. Preserve useful layer diagnostics from `training/evaluation.py:273-316`. A deformation calculation requires no reference vector field.

Check the default FitzHugh–Nagumo system using `analysis/ode/equilibrium.py:23`, `analysis/ode/limit_cycle.py:303` and `analysis/ode/floquet.py:287-364`. Compare periodic Schur with the planar Liouville integral under refinement. State the mesh, solver settings and observed convergence. The standalone estimates of period 11.228 and exponent −2.414 in the ablation report are provisional. Derive tolerances from independent evidence. Update dependent table entries and `docs/verification.md` from verified results. If the routes disagree, diagnose conditioning before accepting a number.

**Evidence.** Use a known linear deformation with unequal singular values. Check that a phase-only model can participate in phase comparison and that a request for its missing inverse fails clearly. Verify the intrinsic quantities on analytic normal forms and run the FitzHugh–Nagumo check explicitly, even if marked slow. Do not train the ablation models here.

### E4. Compare the learned dynamics with the physical system

A model can reach all sampled endpoints while moving at the wrong speed between them. An incorrect orbit can also give a nonzero residual. Use the four comparisons of `docs/design/conjugacy-residuals.md` to distinguish these possibilities.

**Optional quantities (Q35).** Start with optional fields on the existing result types. Use `None` for a quantity unavailable from the model or omitted by the caller. Defer separate metadata for those two cases. A requested operation that the model cannot perform still raises a clear error. For example, ordinary physical prediction can return `None` for both latent trajectories, whereas an explicit request to test latent conjugacy requires the map.

Choose which fields are present before batching and keep that structure fixed across points. Within a computed array, represent an undefined value at a particular point with NaN and the appropriate mask or failure flag. Test both cases under JAX transformations. Revisit the structure if optional fields proliferate.

Implement the array primitives and the following convenience functions in `analysis/comparison/conjugacy.py` (new). Retain the fields of §7 of the design. Derive residuals from their operands as properties. Keep each quantity's validity separate, so undefined phase at an equilibrium cannot invalidate a correct flow.

| Function and result | Contract |
|---|---|
| `compare_flow(model, initial, times, reference, *, route="closed_form")` → `FlowComparison` | Retain starting states, elapsed times, both physical trajectories, available latent trajectories, actual route and solve status. |
| `compare_fields(model, system, points, *, batch_size=None)` → `FieldComparison` | Retain both physical fields and the two latent velocities. Derive both residuals, unsigned angle and log speed ratio. |
| `compare_transport(model, system, points, alignment, *, batch_size=None)` → `TransportComparison` | Retain phase velocity, amplitude rate, amplitude and the model's own rates. Support a requested subset when only one coordinate exists. |
| `compare_invariants(model, system, cycle)` → `InvariantComparison` | Keep both equilibria, cross-evaluated fields, the image of the reference equilibrium, both spectra, periods and signed exponents together. |

**Flow.** Accept observed windows, whole independent test trajectories and prescribed spatial starts with reference states computed from the equations. Accept arbitrary arrays of elapsed physical times. Keep the shared time axis distinct from the leading spatial axes. If windows have different time arrays, apply the single-window operation over windows. Keep references paired with their times through reordering. Allow a physical prediction without latent conjugacy data. An explicitly requested unavailable latent comparison is an error.

The model at `model/conjugacy.py:77` takes the first timestamp as the initial time. Include zero internally, remove it from the scores, restore the requested order and handle backward times separately wherever the flow exists. Test repeated and unsorted times. Prefer closed form when available. Compare with Cartesian latent integration and independent physical integration using the strategies in `systems/normal_forms/integration.py:70-190`. At latent zero check both the fixed value and the derivative given in §5.4. A constant branch can lose that derivative.

**Field.** The physical prediction error is prediction minus reference. The physical field residual is reference minus prediction. For small positive times the prediction error divided by time approaches the negative physical field residual. The latent defect divided by time approaches the latent field residual. At zero speed retain absolute errors and flag undefined angles and ratios. At a nonsmooth knot report the limitation of the derivative and keep the finite-time result.

**Transport and invariants.** Differentiate a local phase lift or its unit-circle representation along the true field. Apply orientation to the signed phase advance. Use the model's own period and signed exponent in the residuals. A stored velocity permits the alternative subtraction without another derivative. Compare spectra at each system's own equilibrium and cycle quantities at each system's own cycle. Compute winding only where defined and keep it out of routine training logs. Precompute expensive reference quantities once for a repeated monitor.

**Evidence.** Implement the independent checks of §8, including the rotation that agrees at integer strides, the affine perturbation, the chain rule, the small-time limits, the transport projection and the cycle mean with its winding assumption. Compare all numerical routes on a smooth analytic example. Test the flow at the equilibrium separately from its punctured phase domain. Cover unequal batches and both signs of time.

### E5. Bind validation inputs and isolate the training decisions

The first application is a fixed grid that remains unchanged when we vary the amount of training data. Move validation assembly out of `experiment/data.py:250` into `experiment/validation.py` (new). Keep dataset loading and deterministic held-out windows in the data layer. Put reusable observation reductions in `training/validation.py` (new). Use `experiment/run.py:357-430` to bind windows, observation objectives, independent references and optional monitors once.

**References.** Follow the configuration and persistence precedent of `experiment/isochrons.py:169-231`. Use `analysis/ode/phase.py:61-127` for a small numerical phase reference. Provide explicit compute, save and load operations in `experiment/references.py` (new). A missing requested reference raises an error before training. A notebook can compute a cheap reference directly.

Hash each reference's resolved physical system, coordinate convention, cycle origin, points or phases, numerical settings, algorithm version and dependency identities. Store and verify the inputs on load. Exclude worker count. A finer grid changes its own identity without invalidating unrelated references. Keep evaluation weights, masks and alignment settings with the comparison so its reduction is reproducible.

Reject incompatible coordinates or units without a supplied conversion. Reject internally inconsistent references. When the training system differs from a coherent reference, the experiment records both and warns. A learned period or basin that differs from the reference is itself a scientific result. Test all three cases.

**Validation.** Accept an ordinary callable in the trainer. A notebook can supply a closure, and Hydra can construct the same callable from a resolved configuration. The following sketch states the separation of inputs and outputs.

```python
validate = build_validation(cfg.validation, windows=loaders.val, references=refs)
observation_losses, monitors = validate(model)
```

**Defaults (Q37).** Minimize both held-out prediction losses by default. Use independent configuration switches for retention so a researcher can change either choice for a new run without editing code. Disabling retention for a loss leaves its computation and logging available. Keep the distinction between required losses and optional monitors explicit.

| Quantity | Default use |
|---|---|
| `val/mse` | Required observation loss and criterion for the best mean prediction error |
| `val/final_mse` | Required observation loss and criterion for the best final prediction error |
| Early and late errors | Monitor when the validation split is defined |
| Learned period and signed exponent | Monitor when available from the model |
| Scientific comparisons requiring references | Disabled even for analytic systems. Enable explicitly through Hydra or a notebook. |
| Jacobian conditioning | Optional monitor |
| Spatial flow, field and transport comparisons | Offline by default |

The ordinary training configuration must start without reading or building scientific references. Provide an opt-in configuration for the demonstration in §1. Test the default path on an analytic system and verify that it makes no reference calls.

Evaluate both mappings on one schedule. Allow a held-out objective that differs from the training objective. Keep `val/mse` and `val/final_mse` available. A caller explicitly designates required observation losses and selection criteria. Validate the names and distinct logging keys before use. Aggregate sums and masses across batches, including the last partial batch. Fit alignment once for the current model on its calibration points. Reuse it within the event. Hold no mutable model state in a comparison.

Replace the name-based exceptions at `training/trainer.py:118-170`. Check training loss and parameters for nonfinite values and required observation losses at validation. Prevent invalid states from becoming resumable or best. Preserve compiled training and avoid transferring the parameter tree to the host. If checking a device flag at a later synchronization point, retain any failure since the preceding check and verify it before every save.

An empty required set fails before the run. An empty diagnostic slice, an ambiguous alignment or a failed numerical phase estimate reports its status, count and coverage. A monitor value cannot select a step or alter the optimizer, random stream, schedule or stopping. Propagate unexpected computation errors. Keep expensive probes offline.

**Evidence.** With the same seed and observations compare training with no monitor, a finite monitor and a monitor returning NaN. Compare the parameter and optimizer updates, schedule state and selected steps. Inject a nonfinite required loss and a bad parameter separately. Show that the last good state survives. A faulty monitor that raises a programming error must still fail visibly. Check reference round trips, stale settings, independent grid changes and cross-system warnings.

### E6. Retain checkpoints and replay a comparison

A good validation step can occur between periodic saves. Separate eligibility from retention in `training/checkpoint.py:98-188`, `training/trainer.py:287` and `experiment/run.py:208-245`. The existing single metric and interval cannot by themselves express this policy. Inspect the installed Orbax version and test the chosen policy against real saved states.

Use `save_every=None` by default. Expose it through the trainer and configuration. Allow several named criteria, each referring to a designated observation loss and a minimum or maximum direction. Use the two defaults in E5. Replace a winner only on strict improvement. An exact tie keeps the earliest step, including when the tie occurs after reopening the run.

Offer every validation step for selection. Retain the union of latest resumable, best for each criterion and explicitly requested periodic steps. A periodic step between validations has no selection score. Never reuse a previous score for it. Avoid duplicate writes when a periodic, validation or final step coincides. Preserve final evaluation and saving, including a run without intermediate validation. Flush asynchronous writes before reporting a successful save or closing the run.

Extend `Run.restore`, `load_run` and `load_model` in `experiment/run.py:237-245` and `experiment/run.py:445-480`. Allow latest, an explicit retained step or a named best criterion. Reject conflicting selectors. Recover the winning steps after closing and reopening the process. Resume the optimizer, schedule, random state and training stream from the latest resumable state. Record the resolved step in every published comparison.

**Resume the same experiment (Q36).** Validate the resolved configuration against the saved run before writing new metadata or pruning checkpoints. The current resume path is `experiment/run.py:139-164`. A change to the meaning of a score makes earlier winners incomparable with later candidates.

| Change requested on resume | Behavior |
|---|---|
| Extend training, adjust logging frequency or change the periodic snapshot interval | Allow and record the change. |
| Add or remove scientific monitors, refine a probe grid or update its reference | Allow and preserve the settings and reference identities needed to replay earlier logged events. |
| Change training data, architecture, objective, held-out observations, validation windows or loss weights | Reject the resume and explain which setting requires a separate run. |
| Add, remove, enable, disable or redefine a selection criterion, including its direction | Reject the resume. Preserve every criterion and its full history for the run. |

Restoration for analysis may still load any retained step. Training resumes from the latest resumable state. Defer a separate operation that initializes a new training run from an old checkpoint.

**Evidence.** Exercise the two default winners, each criterion alone and both disabled on separate new runs. With both disabled, keep the latest state and any requested snapshots. Verify that an exact tie spanning a resume preserves the earlier step. Reject a changed criterion before any write and show that the original run still opens unchanged. Change a monitor grid on resume and replay an earlier event with its original settings.

Use a deterministic sequence in which the best step falls between snapshots. Make two criteria share a winner, then improve only one. Reopen the directory and restore both winners, the latest state and a retained periodic state. Repeat without periodic saves. Compare interrupted training with an uninterrupted run. Check that adding snapshots changes neither winners nor updates.

Demonstrate the first example of §1 with an analytic Bautin reference, then with a stored numerical phase field. For each case save the step, reference identity, calibration specification, region, weights, coverage and scalar. Restore in a separate process, recompute the result and compare against the logged reduction with a justified tolerance. For the refined grid, keep the checkpoint, underlying system and calibration fixed. Give the refined field its own identity and retain the original reference for replay.

### E7. Migrate the consumers and retire the evaluator

Trace imports and configuration keys again before deleting anything. The following table identifies the known consumers at the reviewed tip.

| Existing path | Migration |
|---|---|
| `training/evaluation.py:404-448` and `training/__init__.py` | Account for every output and public helper. Move reusable operations to analysis and keep observation aggregation with validation. Remove the broad evaluator after callers migrate. |
| `experiment/__init__.py`, `experiment/run.py:278-430` and `scripts/train.py` | Export the builder and wire the same callable through notebook and script entry points. |
| `plotting/isochrons.py:130-154` | Consume the supplied alignment or computed comparison. A figure must not refit on its display region. |
| `configs/train.yaml`, `justfile` and `tests/test_experiment.py:60` | Migrate the single metric and periodic override together, including the smoke recipe. |
| `prototype.ipynb`, `tests/test_baseline.py` and `tests/test_training.py` | Replace obsolete imports, update affected examples and retain independent numerical checks. |

Preserve useful early and late diagnostics, latent extent, learned parameters and deformation outputs. Document any changed name or denominator. Replace absolute amplitude correlation with a fitted nonzero multiplicative scale through the origin where paired amplitudes exist. Retain sign, fit domain and residuals. Defer a broader amplitude suite. Keep the phase error independent of amplitude availability.

**Evidence.** Search source, scripts, configs, notebooks and tests for stale imports and obsolete options. Run the smoke recipe in the isolated checkout and reopen its run. Demonstrate that the plotted phase and the logged score use the same calibration. Provide a minimal offline example that works with the saved model and reference alone.

## 7. Baseline

The planning session inspected the GitHub tip in §1. The eight commits after `78df90a` changed only 13 Markdown files. The local Git fetch failed certificate verification, so the planning session overlaid those 13 files from the GitHub connector on an isolated copy of `78df90a`. The Python sources and tests match the reviewed tip. The snapshot does not reproduce its Git history.

| Planning check | Observed result |
|---|---|
| `python scripts/checks/check_docs.py` | 84 documents, 0 problems |
| `python scripts/checks/check_references.py` | All 92 cited keys resolve, no broken relative links |
| `python scripts/checks/check_md_math.py` on the 13 changed files | 0 problems |
| `python -m pytest -q tests/test_training.py tests/test_experiment.py tests/test_analysis.py --hypothesis-profile=dev -m "not slow"` | 46 passed, 1 deselected in 174.64 s. One existing beartype warning concerns `typing.MutableMapping` in `experiment.compose`. |

These results cover the existing code only. The planning session did not run the full suite or verify the scientific values. The strict expected failure at `tests/test_analytic.py:95-103` concerns underflow in a second derivative. Preserve it unless independent evidence warrants a separate fix.

In the implementation checkout, start with the existing change document's Tests and Open issues. Set `HANDOFF` to the absolute path of this draft outside the checkout. Record the base hash, environment, commands, counts, skips and failures before E1. Run the tests for each additional consumer before editing it.

```bash
uv run python scripts/checks/check_handoff.py "$HANDOFF" --commit HEAD
uv run just check
uv run just test dev tests/test_training.py tests/test_experiment.py tests/test_analysis.py
uv run just test dev tests/test_models.py tests/test_normal_forms.py tests/test_analysis_ode.py
uv run just test dev tests/test_phase.py tests/test_imports.py tests/test_plotting.py tests/test_baseline.py
```

Separate existing failures from regressions. If AUTO or a compiler is unavailable, identify the affected skips. The phase replay must work without a live continuation process.

## 8. The documents unit

Update the branch change document in every commit. Add a Change cell for every touched file in the open review round, extending the existing cell on later edits. Leave Thoughts and Modifications to Joon unless asked. Keep the architecture map, index, verification rows, active decisions and ledger current as the related work lands. The final pass reconciles them.

1. Move the proposal to `docs/decisions/0021-scientific-evaluation.md` (new) when the implemented behavior supports the decision. Apply ADR-0019, including the current design, alternatives and history. Keep the third round's curve work in the roadmap. Update incoming links in current documents, including the change document's sources. Leave frozen plans and closed review tables intact.
2. Amend ADR-0009 for prediction targets, training control and retention, ADR-0011 for assembly, reference identity and restoration, and ADR-0012 for analysis ownership. Link to the owning decision instead of duplicating it. Reconcile the phase and conjugacy designs with the shipped signatures, failure modes and tests. Record status changes in the index.
3. Write `docs/guides/evaluation.md` (new). Show how to create or load a reference, configure a lightweight monitor, restore by criterion, recover the resolved step and repeat the reduction. Show how to disable either winner before starting a run, opt into a reference monitor and resume with the same criteria. Include a notebook example with a different grid and an example of a custom validation closure. Execute the examples against the documented configuration before marking the guide current.
4. Update `docs/verification.md` with independent oracles, tolerances, test locations and observed results. Update the invariant table of the planned ablation report with the verified values. Both experiment reports stay planned. Leave outcome sections unwritten.
5. Complete §11B, summarize changes to historical scores, record test counts and outstanding issues, and set the change status to `landed` only when the work is complete. Change the committed plan status to `executed` after the round's documents are written. Keep the body frozen. Joon decides the merge.

## 9. Gates

Between units, stage the intended new files so the hooks see them. Run the touched tests at the dev profile, including any new test files, then run the following checks. Keep unrelated edits out of the commit.

```bash
git diff --cached --check
uv run python scripts/checks/check_changes.py
uv run just check
```

After E2, show that a single alignment produces consistent scores on different batches. After E4, present the analytical checks and the independently computed FitzHugh–Nagumo values. After E6, present the restored steps and the two monitored versus unmonitored comparisons. Record the evidence as work proceeds. The units need no intermediate approval.

At the end, run `uv run just test-index` and apply the review procedure in `.claude/agents/test-reviewer.md` to the changed tests. Record a verdict for each changed test. Run the smoke recipe in an isolated checkout with fresh output paths, then the full tiers according to `docs/coding-standards.md:16-28`. Run the slow numerical checks explicitly. Report unavailable tiers and the limits they impose.

```bash
uv run just smoke
uv run just test default
uv run just test-slow dev
uv run just check
```

Run `uv run just test ci` when the branch is ready for merge review. Run `uv run just test-auto quick` if the changes affect the AUTO path. Record which checks actually ran. Review the final diff against the base and return the branch, commits, test outcomes, a reproducible replay example and remaining issues to Joon.

**Stop condition.** If a required result contradicts the agreed scientific contract after checking the implementation and independent oracle, pause the affected work and give Joon the smallest reproducer, the competing interpretations and the consequence of each. Continue independent work. Do not change the reference, tolerance or denominator merely to make a test pass.

## 10. Decisions and where they are recorded

| Decision | Reason | Permanent record |
|---|---|---|
| One calculation serves arrays, models, monitors and offline analysis | A notebook must reproduce a logged value and inspect its spatial distribution | ADR-0021 and ADR-0012 |
| Report alignment-independent agreement through a degenerate fit and flag weak usable fits | A vanishing resultant leaves the offset indeterminate even when its minimized loss is defined | Phase comparison §2 and ADR-0021 |
| Use optional fields for absent quantities and masks for pointwise failure | Physical prediction can be available without an invertible map | ADR-0021 and the guide |
| Keep calibration separate from phase errors | A local fit can remove a systematic lag | Phase comparison §§2–3 |
| Use one fixed region with both coverage fractions and no arbitrary missing-value penalty | A partial prediction can otherwise appear accurate | Phase comparison §3 and the guide |
| Exclude the initial state from prediction in E1 | It is supplied to the model | ADR-0009 and observation measures §2 |
| Include spatial flows and all four conjugacy results | Agreement at sampled times can conceal a wrong orbit or speed | Conjugacy residuals §§2–5 |
| Keep the learned rates and transport velocities | Both frequency conventions can be inspected without another derivative | Conjugacy residuals §4 |
| Retain standalone deformation analysis | Conditioning is meaningful without an independent field | ADR-0012 and the guide |
| Only observation losses select models | Reference equations and curves are available for scientific evaluation | ADR-0021 and ADR-0009 |
| Default to both prediction minima, keep the earliest tie and opt into reference monitors | One trajectory supports two checkpoint choices without reference data | ADR-0009 and the guide |
| Freeze criteria and score definitions across resume | Earlier and later candidates need comparable scores | ADR-0011 and ADR-0009 |
| Retain validation winners independently of periodic saves | A best step can fall between snapshots | ADR-0009 and ADR-0011 |
| Cache individual references with their dependencies | Refining one grid should leave unrelated reference computations usable | ADR-0011 |
| Defer automatic time weights and curve distances | The next rounds own sampling and geometry | Roadmap and the two later handoffs |

## 11. Roadmap text

### A. Apply in unit 0

In `docs/roadmap.md` replace branch row 3 with the following row. Keep the later branch order provisional.

```markdown
| 3 | `evaluation` | [The first implementation round](plans/2026-12-21-evaluation.md) brings phase and conjugacy comparisons into validation and offline analysis. | implementation in progress |
```

Replace the heading “Evaluation work proposed for review” and the introductory paragraphs above the three-round table with the following text.

```markdown
### Evaluation in three rounds

A model can miss the fold of a FitzHugh–Nagumo isochron even when it predicts
held-out observations well. We first measure the learned field independently
of the observations. We can then vary where those observations are collected
and compare the geometry that the model recovers. Each round has its own handoff.
```

Replace the first two body rows of that table. Leave the third row and the follow-up experiments in place.

```markdown
| `evaluation` | [Phase comparison](design/phase-comparison.md), [conjugacy comparisons](design/conjugacy-residuals.md), deformation, observation losses, checkpoint selection and offline replay | A restored run reproduces its monitor on analytic and stored numerical references. Disabling monitoring preserves updates and selected steps. |
| `observation-sampling` | [Observation measures](design/observation-measures.md), disjoint pools, nested subsets, timestamps, window starts, weights and coverage | Reproduce trajectories and windows, verify that sampling and validation classify starts alike and test explicit prediction weights. Automatic elapsed-time weights wait for irregular observations. |
```

Remove the T4 paragraph under Held. Replace the T4 row in Open review themes with the following text.

```markdown
| T4 | The training modules | Separate numerical comparisons from validation and checkpoint selection. The epoch iterator in `data/windows/batched.py` remains a separate question. | [Evaluation](changes/2026-12-13-evaluation.md) | training changes in progress on `evaluation` |
```

### B. Apply as the work lands

Use the actual date of each completed item for `<date>`. Append its row to Done with the corresponding work. Preserve the existing Stage A row. Add a row only when its claim is supported.

```markdown
| <date> | `evaluation` | Training and evaluation share prediction errors over the subsequent observations. Reconstruction keeps the initial observation. |
| <date> | `evaluation` | Phase alignment, phase comparison and transects share the same phase convention and report coverage. |
| <date> | `evaluation` | Model capabilities, deformation diagnostics and verification of the FitzHugh–Nagumo period and Floquet exponent. |
| <date> | `evaluation` | Flow, field, transport and invariant comparisons test the learned change of coordinates. |
| <date> | `evaluation` | Validation separates losses on observations from scientific monitors and records independent reference identities. |
| <date> | `evaluation` | Mean and final prediction errors each select the earliest minimum by default. Resuming keeps the criteria fixed. Replay and monitor independence were checked on analytic and stored numerical references. |
| <date> | `evaluation` | Training, plots and the evaluation guide use the shared comparisons. ADR-0021 records the decision. |
```

At completion, replace branch row 3, then rows M and E8 in the analysis table and T4 in Open review themes with their respective rows below. Keep S1 open until the manuscript comparisons themselves have run. A test of the reference values alone cannot complete S1.

```markdown
| 3 | `evaluation` | [Scientific evaluation](decisions/0021-scientific-evaluation.md) and the [guide](guides/evaluation.md) for monitoring and replay | landed on <date> |
| M | Extend shared phase, deformation and conjugacy analyses to curve distances and response functions. | Curve comparisons belong to `evaluation-experiments`. Retain O4 Fourier modes and normalization, O5–O6 amplitude and response work, and the S5 benchmark of Koyama & Kobayashi 2026, Eqs. 28–29. | Each added diagnostic can be repeated on a saved checkpoint with the same domain and weights. |
| E8 | Keep the [evaluation guide](guides/evaluation.md) and verification rows current as later comparisons land. | Generate `docs/figures/` from `scripts/figures.py` once the plots module exists. | The figures reproduce the documented comparisons. |
| T4 | The training modules | The trainer uses separate observation losses and monitors. The placement of the epoch iterator in `data/windows/batched.py` remains open. | [Evaluation](changes/2026-12-13-evaluation.md) | evaluation separation complete, epoch iterator unassigned |
```
