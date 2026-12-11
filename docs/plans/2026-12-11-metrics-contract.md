---
type: plan
status: planned
updated: 2026-12-11
sources:
  - "Project document claude/metrics-contract-handoff-2026-12-11.md"
---

# Handoff: `metrics-contract`

## 1. Header

- **Goal:** give the validation metrics one contract, make the training loop show its three roles, add the fixed-point metric of manuscript item S1, and let a saved run be evaluated outside training.
- **How:** Implement with `orchestrate-implementation`.
- **Date:** 2026-12-11.
- **Design settled by:** Joon, in the grilling rounds of 2026-12-11 (questions Q1 to Q18).
- **Repository:** `Jhko725/deep_isochron`, default branch `master`.
- **Branch:** `metrics-contract` (new), created from `master` at `afa63ad`.
- **Line numbers** in this document refer to `afa63ad`.
- A decision below that carries no reason is a gap in this document. The implementing session asks Joon and does not fill it.

The round takes roadmap theme T4 (the training modules) and the code part of manuscript item S1 (the fixed point). Joon's review notes behind T4 are in `docs/changes/2026-11-25-conventions-sync.md`, in the rows of `trainer.py`, `evaluation.py` and `batched.py`.

What the planning session read at `afa63ad`:

- `Trainer.train` (`src/deep_isochron/training/trainer.py:287`) runs one loop with six helpers around it. `_evaluate_and_save` (line 137) evaluates, logs, stops on a non-finite metric and checkpoints, in that order. `_expected_nan` (line 119) holds two metric names that the `Evaluator` defines.
- `src/deep_isochron/training/evaluation.py` has 455 lines. About 300 are pure metric functions, and the rest is the `Evaluator` (line 350), whose `__call__` (line 404) names every metric family and branches on the model's type.
- `load_model` (`src/deep_isochron/experiment/run.py:480`) returns the model of a run at any saved step. No script evaluates a saved run.

## 2. Out of scope and assumptions

Out of scope:

- `_run_epochs` of `src/deep_isochron/data/windows/batched.py`. It stays where it is, and Joon reassesses it in his review (Q2).
- A callback system for the trainer. The logger and the checkpointer stay injected (Q3).
- A registry of metrics, and choosing metrics from a config list (Q1, Q16).
- The training runs of S1, their results, and the paper record. Joon runs the trainings on the cluster (Q11).
- Any change to a metric's key or value. The runs that Joon has logged stay comparable (Q13).
- The `TrainerState` and the checkpoint format. A run saved before this round loads after it.
- `isochron2pbvp/`, the plotting package except one import line, and the notebooks except where a call must follow a changed signature.

Assumptions, which Joon has not decided. Each is marked **[unconfirmed]** where the implementing session writes it down, outside the rows of *Review notes*.

- **A1.** The class names of section 5, and that `learned_physics` becomes two classes, `NormalFormPhysics` and `AutoencoderPhysics`. Joon decided that a metric holds no branch on the model's type (Q8), not the names.
- **A2.** `nan_keys` is a property of each metric, and the `Evaluator` exposes their union. Joon decided that each metric declares such keys (Q9), not the form.
- **A3.** The offline evaluation lives in a new module, `src/deep_isochron/experiment/evaluate.py`. `run.py` has 489 lines and the module limit is 600.
- **A4.** Other windows or another dataset are given to the offline evaluation as overrides in dot notation on the run's stored config, such as `data.out_dir=...` or `windows.length=20`. Swapping a whole config group is not supported in this round. Joon asked for the option (Q17), not for this form.
- **A5.** The result file is `evaluations/<name>/step_<n>.json` in the run directory. `name` defaults to `validation`, and it must be given when there are overrides, so that a result on other data cannot land under the default name. Joon decided on a file (Q18), not on its layout.
- **A6.** The config key for the equilibrium guess is `validation.equilibrium_guess`, empty by default (Q12).
- **A7.** `FixedPoint` joins the list only for a `ConjugateLatentDynamics` model, since only that model has an `equilibrium` (`src/deep_isochron/model/conjugacy.py:72`).
- **A8.** The experiment report of the documents unit is `docs/experiments/2026-12-11-fixed-point.md`, on the data configs `configs/data/winfree.yaml` and `configs/data/fhn.yaml`.

## 3. What the implementing session does

| Unit | What | Who |
|---|---|---|
| 0 | The branch, this handoff as a plan, the `test-scope` document closed, the change document, part A of the roadmap text, the broken pipe of the test index, and a record of the smoke run's metrics | Orchestrator, inline |
| 1 | Move the pure metric functions to `training/metrics.py` | Implementer, `sonnet` |
| 2 | The metric contract, and the five existing families as classes | Implementer, `opus` |
| 3 | The `Evaluator` takes a list of metrics, and the builder composes it | Implementer, `opus` |
| 4 | The trainer loop: `_validate`, `allow_nan`, `_initial_state` inlined | Implementer, `opus` |
| 5 | `FixedPoint`, its config key and its tests | Implementer, `opus` |
| 6 | The offline evaluation: `evaluate_run`, `scripts/evaluate.py`, the recipe | Implementer, `opus` |
| 7 | The planned experiment report, the reviewer on the changed tests, the full tier, the documents, then Joon's review | Orchestrator |
| 8 | After Joon's review: the body of ADR-0009 and the docstrings brought to the settled design | Orchestrator |

## 4. Before anything

- Attach `Jhko725/deep_isochron` with push access. Save the Project copy of this document to disk. Unit 0 commits it.
- In a fresh clone, run `uv run just setup`. A cloud session has no `gfortran`, so run `uv sync` and `uv run prek install` there. The tests marked `auto` then skip, and CI runs them.
- A cloud session has 2 cores and 7 GB. The quick tier at the `dev` profile took 345 s on 2026-12-11.
- `.claude/agents/implementer.md` and `.claude/agents/test-reviewer.md` exist. In the `test-scope` round the type `implementer` was not registered in the session, and each implementer ran as a general-purpose agent on the named model that read the agent file first. Do the same if the type is missing.
- `eqx.filter_jit` of a module instance fails after a pytree rebuild (`docs/findings.md`, finding 2). Jit a bound method, such as `eqx.filter_jit(metric.update)`.
- The rule for tests is `docs/coding-standards.md` § Tests. Every new test follows it: a raise has a test only when it protects a result, and that test carries `@pytest.mark.protects`.
- This session's connection to GitHub could not delete a branch on 2026-12-05. Deleting branches is Joon's.

## 5. Rule text

No rule of the repository's conventions changes. The text below is the contract that Joon agreed to, and the briefs of units 2 to 6 carry it.

```python
class AbstractMetric(eqx.Module):
    """One family of validation metrics. A subclass is one of the two kinds below."""

    @property
    def nan_keys(self) -> frozenset[str]:
        """The keys of this metric that are ``nan`` by design, so that a run must not
        stop on them. Empty unless a subclass says otherwise."""
        return frozenset()


class AbstractBatchMetric(AbstractMetric):
    """A metric accumulated over the validation batches."""

    @abstractmethod
    def init(self) -> PyTree: ...  # the empty accumulator
    @abstractmethod
    def update(self, acc: PyTree, model, batch) -> PyTree: ...  # one batch added
    @abstractmethod
    def result(self, acc: PyTree, model) -> dict[str, Float[Array, ""]]: ...


class AbstractModelMetric(AbstractMetric):
    """A metric read from the model alone."""

    @abstractmethod
    def __call__(self, model) -> dict[str, Float[Array, ""]]: ...
```

The concrete metrics, with the function each one wraps today and the keys it reports. No key and no value changes.

| Class | Kind | Fields | Wraps | Keys |
|---|---|---|---|---|
| `PredictionError` | batch | `t_split: float \| None` | `prediction_sums`, `_split_metrics` | `val/mse`, `val/final_mse`, and with a split `val/mse_early`, `val/mse_late`, `val/n_early`, `val/n_late` |
| `LatentExtent` | batch | none | `latent_extent`, `_combine_extent`, `_latent_metrics` | `latent/…` |
| `PhaseAmplitudeAgreement` | batch | `reference: AbstractNormalForm` | `phase_amplitude_sums`, `phase_amplitude_agreement` | `phase/circ_std`, `amplitude/corr` |
| `BijectionGrid` | batch | `grid_points: int` | `bounding_box_grid`, `bijection_grid_metrics` | the keys of `bijection_grid_metrics` |
| `NormalFormPhysics` | model | none | the first branch of `learned_physics` | `period`, `kappa`, `nf/<name>` |
| `AutoencoderPhysics` | model | none | the second branch of `learned_physics` | `period`, `kappa` |
| `FixedPoint` (new) | model | `equilibrium`, `eigenvalue` | none | `fixed_point/distance`, `fixed_point/eig_real_error`, `fixed_point/eig_imag_error` |

- `PredictionError.nan_keys` is `{"val/mse_early", "val/mse_late"}` when `t_split` is set, and empty otherwise.
- `BijectionGrid` accumulates the bounding box of the data in `update` and builds its grid in `result`. The `Evaluator` then needs no cached grid.
- `Evaluator(val_data, metrics)` runs one pass over the data, updates every batch metric, calls every model metric, and returns `dict[str, float]`. It raises when the data are empty, as today, and when two metrics report the same key. `Evaluator.nan_keys` is the union over its metrics.

## 6. Units

### Unit 0: the branch and its records (orchestrator, inline)

- Create `metrics-contract` from `master` at `afa63ad` and push it.
- Commit this handoff as `docs/plans/2026-12-11-metrics-contract.md` (new), under a frontmatter block with `type: plan`, `status: planned`, the date, and `sources` naming `claude/metrics-contract-handoff-2026-12-11.md`. Add its row to `docs/index.md`.
- Set the `status` of `docs/changes/2026-12-05-test-scope.md` to `merged`. Joon merged the branch in `afa63ad`.
- Start `docs/changes/2026-12-11-metrics-contract.md` (new), with `sources` linking the plan, and add its row to `docs/index.md`.
- Apply part A of section 11 to `docs/roadmap.md`.
- `scripts/checks/list_tests.py`: `main` (line 130) ends quietly when its output pipe closes, so that `uv run just test-index | head -1` prints one line and no traceback. Evidence: that command prints one line that starts with `tests/test_`, and nothing on standard error after it.
- Record the reference for "no number changed". Run `uv run just smoke`, and save the validation metrics that the run logs at its last step to `/tmp/smoke-before.json`. Units 3 and 4 compare against it.
- Evidence: `uv run just check` ends with `All checks passed!`.

### Unit 1: the metric functions move (implementer, `sonnet`)

Goal: `training/evaluation.py` keeps the `Evaluator` and `collect_batches`, and `training/metrics.py` (new) holds every other function of the file, unchanged.

May change: `src/deep_isochron/training/metrics.py` (new), `src/deep_isochron/training/evaluation.py`, `src/deep_isochron/training/__init__.py`, `src/deep_isochron/plotting/isochrons.py`, `scripts/diagnostics/find_nan.py`, `tests/test_training.py`, `docs/architecture.md`, the change document. Must not change: the body of any moved function.

Items:

1. Move to `training/metrics.py`: `bounding_box_grid`, `PhaseAlignment`, `align_phases`, `circular_std`, `prediction_errors`, `prediction_sums`, `latent_extent`, `_combine_extent`, `phase_amplitude_sums`, `phase_amplitude_agreement`, `circular_std_from_resultant`, `bijection_grid_metrics`, `learned_physics`, `_split_metrics` and `_latent_metrics` (lines 48 to 347 of `evaluation.py`). The module docstring says what the module holds.
2. Update the importers, which the planning session listed with grep: `src/deep_isochron/plotting/isochrons.py:36`, `scripts/diagnostics/find_nan.py:39`, `tests/test_training.py:53`, and `src/deep_isochron/training/__init__.py:15`. The names exported from `deep_isochron.training` stay the same.
3. `docs/architecture.md` lists `metrics.py` beside `evaluation.py` (line 172).
4. The mentions in prose stay correct: `src/deep_isochron/analysis/model.py:10` and `scripts/diagnostics/find_nan.py:11` name `training.evaluation.align_phases` and `training.evaluation.latent_extent`.

Evidence:

- `grep -rn "training.evaluation import\|from .evaluation import\|from ..training.evaluation" src scripts tests` shows only imports of `Evaluator` and `collect_batches`.
- `uv run just test dev tests/test_training.py tests/test_baseline.py tests/test_experiment.py` ends with `passed` and no `failed`. The three files collect 44 cases at `afa63ad`.
- `uv run just check` ends with `All checks passed!`.

### Unit 2: the contract and the six classes (implementer, `opus`)

Goal: `training/metrics.py` holds the three abstract classes of section 5 and the six existing metrics as classes. The `Evaluator` is not changed yet, so the suite still passes on the old path.

May change: `src/deep_isochron/training/metrics.py`, `src/deep_isochron/training/__init__.py`, `tests/test_training.py`, `tests/registry.py` if it lists the package's modules, the change document.

Items:

1. `AbstractMetric`, `AbstractBatchMetric` and `AbstractModelMetric`, as in section 5.
2. `PredictionError`, `LatentExtent`, `PhaseAmplitudeAgreement`, `BijectionGrid`, `NormalFormPhysics` and `AutoencoderPhysics`. Each wraps the functions named in section 5. A function that only one class uses becomes that class's method or a private helper beside it, and a function with another caller (`align_phases`, `latent_extent`, `prediction_sums`, `bounding_box_grid`, `circular_std`) stays public.
3. A model metric raises `TypeError`, naming the class, on a model it cannot read. `NormalFormPhysics` needs a `ConjugateLatentDynamics`, and `AutoencoderPhysics` a `PhaseAmplitudeAutoencoder` whose latent dynamics is a `PhaseAmplitudeLatentDynamics`. These raises have no test: they report a wrong argument (`docs/coding-standards.md` § Tests).
4. If the module passes 600 lines, stop and report. The split of the module is then Joon's decision.
5. One law in `tests/test_training.py` pins the contract on every batch metric: accumulating two halves of a list of batches and combining gives the result of one pass over the whole list. The existing test of the streamed evaluator (`tests/test_training.py:458`) holds the same idea for the old path, and it is rewritten onto the classes.

Evidence:

- `uv run just test dev tests/test_training.py` ends with `passed` and no `failed`.
- `uv run just check` ends with `All checks passed!`.

Decisions: the contract is a class hierarchy of `eqx.Module`s, like `AbstractLoss`, because a metric carries state such as its reference system (Q5, Q7). Two kinds under one root, because three families accumulate over batches and three read the model alone (Q7).

### Unit 3: the evaluator and the builder (implementer, `opus`)

Goal: `Evaluator(val_data, metrics)` knows no metric by name, and the experiment layer composes the list.

May change: `src/deep_isochron/training/evaluation.py`, `src/deep_isochron/training/metrics.py`, `src/deep_isochron/experiment/data.py`, `src/deep_isochron/experiment/run.py`, `tests/test_training.py`, `tests/test_baseline.py`, `tests/test_experiment.py`, `docs/design/validation-split.md`, `docs/architecture.md`, the notebooks for a changed call, the change document.

Items:

1. `Evaluator` (`evaluation.py:350`) takes `val_data` and `metrics: Sequence[AbstractMetric]`. The fields `reference`, `grid_points` and `t_split` go to the metrics that use them, and `_grid`, `grid` and `_bounds` are removed. It becomes a frozen dataclass. `__call__` has no `isinstance` and no metric name.
2. `Evaluator.__call__` raises `ValueError` on empty data, as today, and on a key that two metrics report. `Evaluator.nan_keys` is the union of its metrics' `nan_keys`.
3. The `Evaluator` is the host-side driver, so it jits what it calls: each batch metric's `update`, as a bound method.
4. `src/deep_isochron/experiment/data.py`: `build_evaluator` (line 250) is replaced by `training_metrics(cfg, source, model)` and `evaluation_metrics(cfg, source, model)`, each returning the list, and by the construction of the `Evaluator` at its one call site (`src/deep_isochron/experiment/run.py:410`). The two functions return the same list in this round. The list holds `PredictionError`, `LatentExtent`, the physics class of the model's type, `BijectionGrid` for a conjugacy model, and `PhaseAmplitudeAgreement` when `reference_normal_form(cfg.data)` gives a reference.
5. Every construction of an `Evaluator` in the tests follows: `tests/test_training.py` lines 352, 431, 443, 447, 458, 482, 485 and 487, and `tests/test_baseline.py:204`.
6. `docs/design/validation-split.md:56` describes `Evaluator(val_data, reference, t_split)`. Its body is rewritten to the new call, with no dated note beside the old text.

Evidence:

- `uv run just test dev tests/test_training.py tests/test_baseline.py tests/test_experiment.py` ends with `passed` and no `failed`.
- `uv run just test ci tests/test_experiment.py` ends with `passed` and no `failed`.
- `uv run just smoke` runs, and the validation metrics of its last step equal those of `/tmp/smoke-before.json`, key for key and value for value.
- `grep -n "isinstance" src/deep_isochron/training/evaluation.py` shows only the test for a grain dataset in `_batches`.

Decisions: the builder picks the metrics for the model it builds, so no metric branches on a model type (Q8). Two list functions exist from the start, so that the first expensive metric, the hairpin mismatch of S2, is added to one list and touches no other code (Q16).

### Unit 4: the trainer loop (implementer, `opus`)

Goal: the loop of `Trainer.train` shows three roles in order: the step, the validation, the checkpoint. The trainer knows no metric name.

May change: `src/deep_isochron/training/trainer.py`, `src/deep_isochron/experiment/run.py`, `tests/test_training.py`, `tests/test_experiment.py`, the change document.

Items:

1. `_evaluate_and_save` (`trainer.py:137`) becomes `_validate`: it evaluates the model, logs the metrics, raises `FloatingPointError` on a non-finite metric that is not allowed, and returns the metrics. The call to `ckpt.save` moves into the loop, beside each of the two calls (lines 361 and 374), with `force=True` for the final one.
2. `Trainer.train` takes `allow_nan: Collection[str] = ()`. A non-finite metric stops the run unless its key is in `allow_nan`. `_expected_nan` (line 119) is removed.
3. `Experiment.train` (`src/deep_isochron/experiment/run.py:342`) passes `allow_nan=self.evaluator.nan_keys`.
4. `_initial_state` (line 272) is inlined at its one call (line 339).
5. The existing test that a non-finite validation metric stops the run before the checkpoint keeps its `protects` marker. One assertion is added to it or beside it: with the split metrics in `allow_nan`, an empty bucket does not stop the run.

Evidence:

- `grep -n "_expected_nan\|_evaluate_and_save\|_initial_state\|val/mse" src/deep_isochron/training/trainer.py` prints nothing.
- `uv run just test dev tests/test_training.py tests/test_experiment.py` ends with `passed` and no `failed`.
- `uv run just smoke` runs, and its last validation metrics equal `/tmp/smoke-before.json`.

Decisions: the stop comes before the save so that the last checkpoint on disk is finite. That order is two lines in sequence here, where a callback system would make it the order of a list (Q3). The trainer takes the allowed keys as an argument, so a test can still pass a plain function as `evaluate` (Q9).

### Unit 5: the fixed-point metric (implementer, `opus`)

Goal: `FixedPoint` reports how well a conjugacy model finds the system's equilibrium and its eigenvalues there.

May change: `src/deep_isochron/training/metrics.py`, `src/deep_isochron/training/__init__.py`, `src/deep_isochron/experiment/data.py`, `configs/train.yaml`, `tests/test_training.py`, `tests/test_experiment.py`, the change document.

Items:

1. `FixedPoint(AbstractModelMetric)` has two fields: `equilibrium`, the system's, and `eigenvalue`, a complex scalar. For a `ConjugateLatentDynamics` model it reports:
   - `fixed_point/distance`: the Euclidean distance between `model.equilibrium()` (`src/deep_isochron/model/conjugacy.py:72`) and `equilibrium`.
   - `fixed_point/eig_real_error` and `fixed_point/eig_imag_error`: the real and imaginary parts of the learned eigenvalue minus the reference. The learned eigenvalue is the first entry of `model.latent_dynamics.eigenvalues_origin()` (`src/deep_isochron/systems/normal_forms/base.py:444`), which is $\rho(0) + i\,\omega(0)$ with $\omega(0)$ signed.
2. `FixedPoint.from_system(ode, guess)` builds the metric. It finds the equilibrium with `find_equilibrium` (`src/deep_isochron/analysis/ode/equilibrium.py:23`) and raises `ValueError` when Newton's method does not converge. It takes the Jacobian $J$ of `ode.rhs` there by `jax.jacfwd`, and stores $\alpha + i\,\beta\,\operatorname{sign}(J_{21})$, where $\alpha \pm i\beta$ are the eigenvalues of $J$ and $\beta > 0$. It raises `ValueError` when the eigenvalues are real.
3. `training_metrics` and `evaluation_metrics` add `FixedPoint` for a conjugacy model (assumption A7). The guess is `cfg.validation.equilibrium_guess` when given, else the mean of the validation data over all windows and times.
4. `configs/train.yaml` gets `equilibrium_guess: null` under `validation` (line 30), with a comment that says what the empty value means.
5. Tests, in `tests/test_training.py`:
   - On `WinfreeNormalForm` with $a < 0$ as the system and a model that is the identity bijection over the same normal form, the three numbers are zero to `TOL["identity"]`.
   - With the latent normal form's parameters moved by literal amounts, the two eigenvalue errors equal the closed-form differences of $\rho(0)$ and $\omega(0)$, written out in the test from the parameters.
   - With the latent rotation reversed, `fixed_point/eig_imag_error` is $-2\beta$. This is the signal that Joon wants kept.
   - With a bijection that translates by a literal vector, `fixed_point/distance` is that vector's length.
   - The raise for an unconverged Newton iteration has one test with `@pytest.mark.protects`, since without it a metric would be reported against a point that is not an equilibrium.

Evidence:

- `uv run just test dev tests/test_training.py tests/test_experiment.py` ends with `passed` and no `failed`.
- `uv run just smoke` runs, and its last validation metrics hold the three `fixed_point/` keys with finite values. The other keys still equal `/tmp/smoke-before.json`.

Decisions:

- The errors are signed, with no absolute value. The model preserves orientation by construction (`BiLipschitzLinear` keeps `det W > 0`, `src/deep_isochron/model/invertible/linear.py:68`), so a flipped sign means the model failed, and the metric must show it (Joon, Q10).
- The two members of a conjugate pair are matched by rotation sense. For a real 2×2 matrix with complex eigenvalues, $J_{12} J_{21} < 0$, and the flow turns counterclockwise exactly when $J_{21} > 0$. The planning session deduced this from the matrix and did not take it from a source.
- The guess defaults to the mean of the validation data and can be given in the config (Q12).

### Unit 6: evaluating a saved run (implementer, `opus`)

Goal: one command evaluates a run's checkpoint with the full metric list and writes the numbers into the run directory.

May change: `src/deep_isochron/experiment/evaluate.py` (new), `src/deep_isochron/experiment/__init__.py`, `scripts/evaluate.py` (new), `justfile`, `tests/test_experiment.py`, `scripts/README.md`, `docs/architecture.md`, `README.md`, the change document.

Items:

1. `evaluate_run(run_dir, step=None, *, overrides=(), name="validation") -> dict[str, float]` in `src/deep_isochron/experiment/evaluate.py` (new, assumption A3). It opens the run, applies `overrides` to the stored config (assumption A4), restores the state at `step` with `load_run` (`src/deep_isochron/experiment/run.py:445`), builds the source and the validation data with the builders that training uses, builds `Evaluator(val, evaluation_metrics(cfg, source, model))`, and calls it.
2. It writes `evaluations/<name>/step_<n>.json` in the run directory (assumption A5): the metrics, the step, the overrides, and the commit from `git_state` (`src/deep_isochron/utils/provenance.py:12`). It raises `ValueError` when `overrides` is not empty and `name` is `validation`.
3. `scripts/evaluate.py` (new) is a thin command: the run directory, `--step`, `--name`, and the overrides. It prints the metrics and the path of the file. The recipe `evaluate` in the `justfile` passes its arguments on.
4. Tests, in `tests/test_experiment.py`:
   - After a tiny run, `evaluate_run` at the last step returns the validation metrics that training logged at that step, key for key. The oracle is the training run's own log, which a different code path wrote.
   - With an override of the window length and a name, the file is written under that name, and the default file is untouched.
   - The raise of item 2 has one test with `@pytest.mark.protects`, since without it a result on other data would be filed as the run's validation result.

Evidence:

- `uv run just test dev tests/test_experiment.py` and `uv run just test ci tests/test_experiment.py` end with `passed` and no `failed`.
- After `uv run just smoke`, `uv run python scripts/evaluate.py <the smoke run directory>` prints the metrics and writes `evaluations/validation/step_20.json`, and its values equal the last validation metrics of the smoke run.
- `uv run just check` ends with `All checks passed!`.

Decisions: a metric too expensive for training runs after it, on a saved checkpoint (Joon, 2026-12-11). The default data are the run's own validation windows, so that the numbers match what training logged, and other windows or another dataset are an option, which tests away from the training distribution need (Q17). The numbers go to a file, because an experiment report cites a run for each number (Q18).

## 7. Baseline

At `afa63ad`:

- CI on `master` is green.
- The quick tier at the `dev` profile: 345 s, measured in the `test-scope` round on 2026-12-11. The suite has 307 test functions.
- `tests/test_training.py`, `tests/test_baseline.py` and `tests/test_experiment.py` collect 44 cases.
- One strict `xfail`: `tests/test_analytic.py::test_sinh_second_derivative_near_zero_is_finite`.
- `docs/changes/2026-12-05-test-scope.md` § Open issues names two things that touch this round. `pytest-cov` aborts on a single test file in a cloud session, so coverage is not measured here. The weighted branch of `build_window_source` (`src/deep_isochron/experiment/data.py:227-233`) has no test, by Joon's decision.

## 8. The documents unit

Unit 7, the orchestrator, after unit 6:

1. Write `docs/experiments/2026-12-11-fixed-point.md` (new) with `status: planned` and its first two sections (assumption A8). The question: does the trained conjugacy model find the equilibrium and its eigenvalues, on Winfree's model with $a < 0$ and on FitzHugh–Nagumo? The reference for FitzHugh–Nagumo is $0.1339 \pm 0.9163i$ (Langfield et al. 2014). The setup names the two data configs, the commit, and the command of unit 6. Add its row to `docs/index.md`.
2. Run `test-reviewer` on `tests/test_training.py`, `tests/test_experiment.py` and `tests/test_baseline.py`. A verdict other than `keep` is fixed, or is reported to Joon with the reason it stands.
3. Run the full tier once: `uv run just test default`, then `uv run just test ci`.
4. Write the change document: *Summary*, *Design* from section 10, *Tests* with the counts, *Open issues*, and the rows of *Review notes*.
5. `docs/roadmap.md`: part B of section 11.
6. `docs/architecture.md`: the `training/` and `experiment/` trees, and the new script.
7. The plan's `status` becomes `executed`.
8. Run `prose_check.py` of the `clear-prose` skill on the change document and the experiment report, fix every `fail`, and report the remaining counts.
9. Stop for Joon's review. Offer `retro`, and do not run it unasked.

Unit 8, after Joon's review and whatever it changes:

1. Rewrite the body of `docs/decisions/0009-trainer-losses-schedules-checkpoints.md` to the settled design: section 1 (the loop and what it injects) and section 5 (evaluation on held-out data, line 150), the rejected callback system under *Alternatives rejected*, and a *History* line. Joon wants an ADR to describe the design as it is (Q14), so a History line alone is not enough.
2. Read every docstring of `training/trainer.py`, `training/evaluation.py`, `training/metrics.py`, `experiment/data.py` and `experiment/evaluate.py` against the final code, and correct what no longer holds.
3. Run `uv run just check` and the test files of the touched modules.

## 9. Gates

- **After unit 3.** Units 1 to 3 are presented together: the contract as written, and the evidence that no number changed.
- **After unit 6.**
- **After unit 7, always.** Joon reviews the round. Unit 8 runs only after that review.
- The session stops when `/tmp/smoke-before.json` and a later smoke run differ in a key that the unit did not add.
- The session stops when `training/metrics.py` passes 600 lines.
- `check_handoff.py` flags the mentions of files that this round creates. The implementing session runs it once and confirms that it flags nothing else.

## 10. Decisions and where they are recorded

| # | Decision | Reason | Recorded in |
|---|---|---|---|
| D1 | The pure metric functions and the `Evaluator` are two modules (Q1) | Joon's review: the file mixed metrics with the object that runs them | change document; `docs/architecture.md` |
| D2 | `_run_epochs` stays in `batched.py` (Q2) | It has one caller. Joon reassesses in his review | change document |
| D3 | The loop shows step, validation and checkpoint in order, with the logger and checkpointer still injected and no callback system (Q3) | The stop must come before the save, and two lines in sequence say that more clearly than the order of a callback list. The `Logger` and `Checkpointer` contracts already work | ADR-0009, body and History (unit 8); change document |
| D4 | Metrics follow one contract, a hierarchy of `eqx.Module`s with a batch kind and a model kind (Q1, Q5, Q7) | Five families existed and S1 adds a sixth. Without a contract each one is a branch in `Evaluator.__call__` | ADR-0009 (unit 8); `training/metrics.py` |
| D5 | The builder composes the list for the model, and a metric raises on a model it cannot read (Q8) | No metric then branches on a model type | `experiment/data.py`; change document |
| D6 | Each metric declares the keys that are `nan` by design, and the trainer takes them as `allow_nan` (Q9) | The trainer held two metric names of the `Evaluator` | ADR-0009 (unit 8); `training/trainer.py` |
| D7 | `FixedPoint` reports the distance and the signed errors of the real and imaginary parts (Q10) | The model preserves orientation, so a flipped sign is a failure that the metric must show | `training/metrics.py`; the experiment report |
| D8 | The eigenvalue pair is matched by rotation sense, through the sign of $J_{21}$ (Q10) | A conjugate pair has no first member. The planning session deduced the rule and cites no source for it | `FixedPoint.from_system`, docstring; change document |
| D9 | The guess for the equilibrium is the mean of the validation data, or a config value (Q12) | The data of a planar oscillator circle the equilibrium, and a required key would be one more value to keep right per system | `configs/train.yaml`; change document |
| D10 | No existing metric key changes (Q13) | Joon's logged runs stay comparable | change document |
| D11 | After Joon's review, the body of ADR-0009 and the docstrings are brought to the settled design (Q14) | An ADR describes the design as it is | unit 8 |
| D12 | The round stops at the metric and its tests. Joon runs the trainings (Q11) | A cloud session has two cores | the experiment report, `planned` |
| D13 | Two list functions, `training_metrics` and `evaluation_metrics`, with the same content for now (Q16) | The second is the list of the evaluation script, and S2's hairpin mismatch will be its first extra entry | `experiment/data.py` |
| D14 | A saved run is evaluated by `evaluate_run` and `scripts/evaluate.py`, on its own validation windows by default and on other windows or data by option (Q17) | Not every metric belongs in training, and tests away from the training distribution need other data | `experiment/evaluate.py`; `README.md` |
| D15 | The offline numbers are written to a file in the run directory (Q18) | An experiment report cites a run for each number | `experiment/evaluate.py` |
| D16 | The fixed-point metric is part of this round, not a round of its own (Q6) | It is the contract's first new adopter | change document |

D3, D4 and D6 change a design that ADR-0009 records. They are entered in that ADR by unit 8, as a rewritten body and a History line, and no new ADR is written.

## 11. Roadmap text

**Part A, applied in unit 0.** In the table of `## The branches, in order` of `docs/roadmap.md`, row 3 is replaced by these two rows, and the manuscript plan becomes row 5:

```markdown
| 3 | `metrics-contract` | The training modules (theme T4) and the code of S1: one contract for the validation metrics, the trainer loop in three roles, the fixed-point metric, and the evaluation of a saved run. Planned in [`plans/2026-12-11-metrics-contract.md`](plans/2026-12-11-metrics-contract.md) | current |
| 4 | `plotting-shared` | The plotting functions that the manuscript figures will use, one function for each job (theme T2) | reassessed after `metrics-contract`, as Joon decided on 2026-12-11 |
```

The sentence "Joon set this order on 2026-12-05." gains: "On 2026-12-11 he put `metrics-contract` before `plotting-shared`." In the list under "Held, each with its reason", the bullet on the cleanup of the training modules is removed.

**Part B, applied in unit 7.** Row 3 ends in `landed on <date>`. In `## Open review themes`, the cell *Taken by* of theme T4 reads `` `metrics-contract`, done except `_run_epochs`, which stays ``. In the manuscript plan, the *Done when* cell of S1 gains: "The metric and `scripts/evaluate.py` landed with `metrics-contract`. The two runs are Joon's, planned in [`experiments/2026-12-11-fixed-point.md`](experiments/2026-12-11-fixed-point.md)." These rows are appended to the *Done* ledger with the date of the work:

```markdown
| <date> | `metrics-contract` | The validation metrics follow one contract (`AbstractBatchMetric`, `AbstractModelMetric`), and the `Evaluator` takes a list that the experiment layer composes. |
| <date> | `metrics-contract` | The trainer loop shows step, validation and checkpoint in order, and takes the keys that may be `nan` as `allow_nan`. |
| <date> | `metrics-contract` | `FixedPoint`: the learned equilibrium and its eigenvalues against the system's, with signed errors. |
| <date> | `metrics-contract` | `scripts/evaluate.py` evaluates a saved run and writes `evaluations/<name>/step_<n>.json`. |
```
