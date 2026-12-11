---
type: change
status: in-progress
updated: 2026-12-11
sources:
  - "[The handoff of the round](../plans/2026-12-11-metrics-contract.md)"
---

# `metrics-contract`

## Summary

The branch gives the validation metrics one contract, makes the loop of `Trainer.train` show its three roles (the step, the validation, the checkpoint), adds the fixed-point metric of manuscript item S1, and lets a saved run be evaluated outside training. It takes roadmap theme T4 and the code part of S1. The work follows the committed [plan](../plans/2026-12-11-metrics-contract.md), and this section is completed when the last unit has landed.

## Design

The decisions are D1 to D16 of the plan's section 10. This section is written from them when the last unit has landed.

## Bugs fixed

`uv run just test-index | head -1` printed a `BrokenPipeError` traceback after its one line. `main` of `scripts/checks/list_tests.py` now ends quietly when the reader closes the pipe.

## Tests

The baseline is the plan's section 7, at `afa63ad`. The reference for "no number changed" is the smoke run of `afa63ad`: `uv run just smoke` on 2026-12-11, whose 31 validation metrics at step 20 were read from the metrics file of the run's last checkpoint and saved outside the repository. Each later unit that must not change a number compares its own smoke run with that file. The counts are entered when the full tier has run.

## Open issues

- The round is under way. Unit 0 of the plan has landed, and units 1 to 8 follow.
- The plan differs from the Project document in two lines. The `ruff-format` hook formats the Python block of the plan's section 5 and removed the alignment spaces before the comments of `init` and `update`. No word changed.
- `scripts/checks/check_handoff.py` flags 21 mentions in the plan, run once at `afa63ad`. All 21 name a file that this round creates: `training/metrics.py`, `experiment/evaluate.py`, `scripts/evaluate.py`, the experiment report and the result file of the smoke run.

## Review notes

### Round 1: from `afa63ad`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/plans/2026-12-11-metrics-contract.md` — new: the handoff of the round, committed verbatim under a frontmatter block | | |
| `docs/changes/2026-12-11-metrics-contract.md` — new: this document | | |
| `docs/changes/2026-12-05-test-scope.md` — `status` set to `merged`, since Joon merged the branch in `afa63ad` | | |
| `docs/index.md` — the rows of this document and of the plan | | |
| `docs/roadmap.md` — part A of the plan's section 11: `metrics-contract` is row 3 and current, `plotting-shared` is row 4, the manuscript plan is row 5, and the held bullet on the training modules is removed | | |
| `scripts/checks/list_tests.py` — `main` ends quietly when its output pipe closes, so that `just test-index \| head -1` prints one line and no traceback | | |
| `src/deep_isochron/training/metrics.py` — new: the 15 metric functions of `evaluation.py` (`bounding_box_grid` to `_latent_metrics`), moved with their bodies unchanged. Then the metric contract, `AbstractMetric` with its two kinds `AbstractBatchMetric` (`init`, `update`, `result`) and `AbstractModelMetric`, and the six families as classes: `PredictionError`, `LatentExtent`, `PhaseAmplitudeAgreement`, `BijectionGrid`, `NormalFormPhysics` and `AutoencoderPhysics`, each calling the existing functions. `LatentExtent` and `BijectionGrid` start from a `None` accumulator, since their keys or shape depend on the model or the data. `BijectionGrid.result`, `NormalFormPhysics` and `AutoencoderPhysics` raise `TypeError` on a model they cannot read. Then the functions that one class alone used became part of it: the split and latent metrics, the extent combination and the phase-amplitude agreement moved into the methods of `PredictionError`, `LatentExtent` and `PhaseAmplitudeAgreement`, and `phase_amplitude_sums` and `bijection_grid_metrics` became the private jitted helpers `_phase_amplitude_sums` and `_bijection_grid_metrics` beside their classes, with their bodies unchanged. `learned_physics` is removed. `BijectionGrid.update` reshapes the samples to `(-1, dim)` before taking the bounds. The module has 548 lines | | |
| `src/deep_isochron/training/evaluation.py` — keeps `Evaluator` and `collect_batches`; imports the metric functions from `.metrics`; the module docstring is trimmed to what stays. Then `Evaluator(val_data, metrics)` is a frozen dataclass that names no metric: it sorts its metrics into the two kinds once by a `match` on the abstract classes, jits each batch metric's bound `update` once, updates every batch metric in one pass, calls every model metric, and raises `ValueError` on empty data and on a key that two metrics report. `nan_keys` is the union over its metrics. The fields `reference`, `grid_points`, `t_split` and `_grid`, the property `grid` and `_bounds` are removed | | |
| `src/deep_isochron/training/__init__.py` — `align_phases` and `PhaseAlignment` are imported from `.metrics`; the exported names are the same. Then the three abstract metric classes and the six metric classes are exported | | |
| `src/deep_isochron/plotting/isochrons.py` — imports `align_phases` and `PhaseAlignment` from `training.metrics` | | |
| `scripts/diagnostics/find_nan.py` — imports `latent_extent` from `training.metrics`; its docstring names `training.metrics.latent_extent` | | |
| `src/deep_isochron/analysis/model.py` — the docstring names `training.metrics.align_phases` | | |
| `tests/test_training.py` — the import of `align_phases`, `bounding_box_grid`, `circular_std` and `prediction_sums` is from `training.metrics`. Then a law that a batch metric's result does not depend on how the windows are batched, a test that the six classes report what the `Evaluator` reports, and the re-iteration check of the streamed source moved onto the classes. Then every `Evaluator` is constructed from a list of metrics, and the test that the classes report what the old `Evaluator` reported is replaced by a test that the `Evaluator` reports the union of what each of its metrics reports alone on the same batches, for a conjugacy model and for the exact autoencoder. The test on exact models no longer asserts that the autoencoder lacks the bijection metrics, since the metric list, not the `Evaluator`, now decides that | | |
| `tests/helpers.py` — the tolerance `TOL["batching"]` for a metric's sums over the same windows batched another way | | |
| `docs/architecture.md` — the `training/` listing has `metrics.py` beside `evaluation.py`. Then the `evaluation.py` and `metrics.py` entries describe `Evaluator(val_data, metrics)` and the metric classes, and `build_evaluator` is replaced by `training_metrics` and `evaluation_metrics` in the `data.py` entry and the construction diagram | | |
| `src/deep_isochron/experiment/data.py` — `build_evaluator` is replaced by `training_metrics(cfg, source, model)` and `evaluation_metrics(cfg, source, model)`, which return the same list in this round: `PredictionError` with the resolved `validation.t_split`, `LatentExtent`, `NormalFormPhysics` and `BijectionGrid(grid_points=32)` for a `ConjugateLatentDynamics`, `AutoencoderPhysics` for a `PhaseAmplitudeAutoencoder` with `PhaseAmplitudeLatentDynamics`, and `PhaseAmplitudeAgreement` when the data have a generating normal form | | |
| `src/deep_isochron/experiment/run.py` — `Experiment.from_config` constructs the `Evaluator` from `training_metrics` | | |
| `src/deep_isochron/experiment/__init__.py` — exports `training_metrics` and `evaluation_metrics` in place of `build_evaluator`; the module docstring says that they build the evaluator's metrics | | |
| `tests/test_baseline.py` — the autoencoder's `Evaluator` is constructed from its list of metrics | | |
| `docs/design/validation-split.md` — the implementation passage describes `PredictionError(t_split)` inside `Evaluator(val_data, metrics)`; `updated` is 2026-12-11 | | |
