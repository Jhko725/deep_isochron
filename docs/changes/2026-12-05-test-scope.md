---
type: change
status: in-progress
updated: 2026-12-05
sources:
  - "[The handoff of the round](../plans/2026-12-05-test-scope.md)"
  - "[The first test review](../reviews/2026-12-05-test-scope.md)"
  - "[The second test review](../reviews/2026-12-05-test-scope-second.md)"
---

# `test-scope`

## Summary

The branch writes down what a test in `deep_isochron` is for, and slims the suite against that rule. Joon set the rule on 2026-12-05, after a survey of the suite at `3fc18c0` found 65 plotting tests that took a fifth of the run time and 40 tests that asserted only that an exception is raised.

The suite went from 368 test functions to 312, and the Python files under `tests/` from 9,706 lines to 8,485. On one machine with a warm compilation cache, the quick tier at the `dev` profile takes 295 s, where the suite of `3fc18c0` takes 433 s. The two plotting files went from 65 tests to 39, and from 168 s to 23 s, measured when they held 40.

The branch has four parts:

1. **The rule.** `docs/coding-standards.md` § Tests states it, and `.claude/rules/python.md` has its imperative form for a session that writes a test.
2. **The reviewer.** The agent `.claude/agents/test-reviewer.md` reads test files against the rule and returns one verdict per test, and `just test-index` prints the list of tests that it reads beside them. Its two runs are logged under `docs/reviews/`.
3. **The slimming.** The verdicts were applied file by file. Joon reviewed every row of the fifteen numerical files before any of them changed.
4. **The check.** `scripts/checks/check_tests.py` fails on a test that uses `pytest.raises` without `@pytest.mark.protects("<reason>")`, and on an import of a private name or from a private module of the package that `PRIVATE_IMPORTS` in `tests/helpers.py` does not list.

The work follows the committed [plan](../plans/2026-12-05-test-scope.md). Nothing that the library computes changed. One file under `src/` changed: the `auto` package exports four names of its private module.

## Design

No decision here meets the test for an ADR: each is a rule that a later round changes by editing one section, and each is undone by reverting its commit.

1. **A test stays when three things hold.** It pins something that this repository's code could get wrong, it asserts at a contract against an expected value from an independent source, and no other test pins the same thing. The rejected alternative keeps a list of forbidden patterns, which would have missed the tests that recompute their expected value the way the code does.
2. **A raise is tested only when it protects a result.** A check of raise-only tests was rejected, because most new raise tests are added inside a test that also asserts other things. Every test that uses `pytest.raises` carries a marker with its reason, and the check enforces the marker.
3. **Plotting keeps the tests of numbers and one smoke test per public figure function.** Joon judges the figures by eye, so an assertion on an artist protects nothing. An animation's smoke test saves a GIF at the smallest frame count. **[unconfirmed]**
4. **The numerical laws stay.** Slimming there removed repeats and assertions that restate the code, and no Hypothesis law was deleted for its cost. Two laws that took a random direction were deleted with Joon's agreement, because they never computed a gradient, and a gradient law for the vector bijections took their place.
5. **The reviewer judges and changes nothing.** An agent that judges and deletes would grade its own work. It reads an index of the suite, so that "no other test pins the same thing" can be decided within one call. The index is a script and a recipe, since a committed list goes stale.
6. **The reason sits beside the test.** A separate list of tests of raises was rejected, since it would have to follow every rename. The second review read each reason against the source and found seven untrue, which shows that a reason is a claim and needs the same review as an assertion.
7. **A private import is a listed exception.** `PRIVATE_IMPORTS` in `tests/helpers.py` maps each name to its reason, and the check also fails on a key that no test imports. **[unconfirmed]** Joon decided on 2026-12-05 that the check covers private modules too, and that the `auto` package exports what the tests took from `_env`.
8. **A review is its own document.** `docs/reviews/` holds one document per run of the reviewer, with Joon's replies and what was applied. The table was first planned as a Project document, then as a section of this document. It is separate because this document is read at the start of every session on the branch. Joon agreed to the split and decided on 2026-12-05 that the form of a review is not fixed yet, so `check_docs.py` knows the type and its status and requires no headings.
9. **The thirteen files that are not numerical were slimmed without waiting for Joon, and the fifteen numerical files after his review.** The same split was used for the second review. **[unconfirmed]**
10. **Coverage is compared before and after.** Each line that lost coverage is accepted with a reason or named as open, in *Tests* below. It is measured with `pytest-cov` through `uv run --with pytest-cov`, so no dependency is declared. **[unconfirmed]**
11. **A time budget per test is a matter for review.** A check on the duration was rejected, since Joon keeps limits of this kind flexible.

## Bugs fixed

None in the library. The second review found seven `protects` reasons that were not true of the code, each written by this branch one unit earlier. Two were reworded, and in five tests the raise only reported a bad argument and left the test.

## Tests

The baseline is the plan's section 7, measured by the planning session at `3fc18c0` in a cloud session with a cold compilation cache: `uv run pytest tests -n auto -m "not slow" --hypothesis-profile=dev` gave 748 passed, 12 skipped and 1 xfailed in 627 s.

**The full tier at `2230ffe`,** each run by the orchestrator on two cores with a warm cache:

- `uv run just test default`: 591 passed, 12 skipped and 1 xfailed in 468 s.
- `uv run just test ci`: 591 passed, 12 skipped and 1 xfailed in 784 s.
- `uv run just test dev`: 591 passed, 12 skipped and 1 xfailed in 295 s. The same command on the suite of `3fc18c0`, on the same machine and cache, gave 748 passed, 12 skipped and 1 xfailed in 433 s.
- `uv run python scripts/checks/check_tests.py`: `0 problem(s)`. `just check`: clean.
- The 12 skips are the tests marked `auto` and the gfortran tests, which this machine cannot run. Two edits sit inside a test marked `auto` (`tests/test_isochron.py`) and were checked by reading only. CI runs them.
- The slow tier was run only for the files of the first numerical unit, at `fc35aa3`: 7 passed and 1 skipped.

**Coverage.** The plan's command gave 5,847 of 6,181 statements executed (94.6%) at `4be6f1d`, before any deletion, and 5,761 of 6,182 (93.2%) at `2230ffe`. 100 lines in 41 files were executed before and are not now. 71 of them are argument checks, which the rule leaves untested.

| File under `src/deep_isochron/` | Lines | Why the loss is accepted |
|---|---|---|
| `analysis/cycle.py` | 73, 75 | argument check |
| `analysis/ode/auto/__init__.py` | 25, 38, 45 | not a loss: the file gained four export lines in `2518a8f`, so its line numbers moved |
| `analysis/ode/auto/codegen.py` | 71, 320 | argument check |
| `analysis/ode/auto/foliation.py` | 57 | argument check |
| `analysis/ode/auto/results.py` | 76, 78 | argument check |
| `analysis/ode/floquet.py` | 76 | `PeriodicSchur.multipliers`, which no code in the package calls (`floquet` computes the multipliers at floquet.py:306-307) and no test reads since the `vmap` lines left the Schur test. Joon decided on 2026-12-05 to remove the property, and it is gone |
| `analysis/ode/limit_cycle.py` | 363, 503 | argument check |
| `analysis/ode/poincare.py` | 221 | argument check |
| `analysis/ode/sections.py` | 55, 82 | argument check |
| `analysis/ode/shooting.py` | 146 | argument check |
| `data/dataset.py` | 275, 293 | argument check |
| `data/device.py` | 89 | the explicit-index branch of `resolve_device`, which is `jax.devices()[index]` |
| `data/generate.py` | 229 | argument check |
| `data/initial_conditions.py` | 116 | argument check |
| `data/windows/batched.py` | 34, 104, 240 | argument check |
| `data/windows/common.py` | 62 | argument check |
| `data/windows/elementwise.py` | 126, 144 | argument check |
| `experiment/data.py` | 101, 226-227, 235-236, 238 | line 101 is an argument check; lines 226-238 are the weighted and mixed branches of the batched window source, reached before only by shape checks. The mixed branch is run again by `test_validation_split_follows_the_mixed_sampler`, and the weighted branch stays untested, see *Open issues* |
| `experiment/isochrons.py` | 135, 240-243 | one argument check, and the first lines of `load_isochrons`, which the `auto` test of the pipeline runs in CI and this machine skips |
| `experiment/model.py` | 57 | argument check |
| `experiment/run.py` | 174 | argument check |
| `model/autoencoder.py` | 128, 135-136, 140 | `isochron_coordinate` and `isochron` of the autoencoder, reached before only by the test of shapes. They have a test again since `079f335`, the isochron law on the exact autoencoder |
| `model/invertible/linear.py` | 117 | argument check |
| `model/latent_dynamics.py` | 89 | `params()`, which returns the constructor values |
| `plotting/coupling_warp.py` | 123, 136, 138, 140 | argument check |
| `plotting/deformation/figures.py` | 104, 232, 263 | one argument check, and two drawing branches that the smoke tests do not reach |
| `plotting/deformation/sheet.py` | 67, 71, 75, 79, 83, 176, 181 | argument check |
| `plotting/inn_stack.py` | 81, 170, 197, 199, 201 | argument check |
| `plotting/phase_portrait/field.py` | 117, 119, 193 | argument check |
| `plotting/phase_portrait/kick.py` | 99, 101, 104 | argument check |
| `plotting/phase_portrait/sync.py` | 110, 112, 191 | argument check |
| `plotting/scales.py` | 53 | argument check |
| `plotting/schematic.py` | 149 | argument check |
| `plotting/schematic_layers.py` | 109, 160, 168, 170, 174, 179, 184 | argument check |
| `plotting/style.py` | 97, 116, 183 | two argument checks and the colorbar label, which is drawing code |
| `systems/normal_forms/base.py` | 116, 122 | argument check |
| `systems/normal_forms/integration.py` | 113, 204-205 | argument check |
| `systems/symbolic.py` | 76, 81, 89 | argument check |
| `training/evaluation.py` | 428 | argument check |
| `training/schedules.py` | 71, 75 | the constructor and `weights` of `StepSchedule`, which return their input as an array |
| `training/trainer.py` | 132, 284 | argument check |

**The steps of the round,** each on the commit named:

- **Coverage before any deletion, at `4be6f1d`.** The plan's command for unit 3 gave 748 passed, 12 skipped and 1 xfailed in 933 s, and 5,847 of 6,181 statements under `src/deep_isochron/` were executed (94.6%). The time is not comparable with the baseline, because coverage was on and a second process shared the two cores. The report is `/tmp/coverage-before.json` of the session and is not committed.
- **The test index, at `c24a391`.** `uv run python scripts/checks/list_tests.py | wc -l` prints 369: the 368 tests of `3fc18c0` and the test of the index itself. `uv run just test dev tests/test_checks.py` gave 9 passed.
- **`just check`:** clean at `c24a391`.

- **The two plotting files after unit 4, at `8737d2b`.** `uv run just test dev tests/test_plotting.py tests/test_phase_portrait.py` gave 41 passed in 23 s, against 74 passed in 168 s on the same machine and cache before the unit. The files hold 40 test functions, from 65. The plan expected about 25. The verdicts keep or trim 30 tests of numbers, and 10 smoke tests come on top: 7 of figure functions and 3 of animations.
- **The eleven other files after unit 5, at `7cc5fb5`.** `uv run just test dev` on the eleven files gave 122 passed and 2 skipped in 89 s, against 131 passed and 2 skipped in 112 s before the unit. `uv run just test ci tests/test_experiment.py` gave 22 passed in 44 s.
- **The suite at `7cc5fb5`.** The index has 337 lines, from 369, and the Python files under `tests/` have 8,832 lines, from 9,706.

- **Thirteen numerical files after the first part of unit 6, at `fc35aa3`.** `uv run just test dev` on the thirteen files gave 239 passed, 10 skipped and 1 xfailed in 172 s, against 266 passed in 198 s before. The 177 test functions became 158. Two edits sit inside a test marked `auto`, which this machine cannot run, and were checked by reading only.
- **The bijection and model tests after the second part of unit 6, at `1e97d02`.** `uv run just test dev tests/test_bijections.py tests/test_models.py tests/test_baseline.py tests/test_training.py` gave 218 passed in 64 s. The implementer watched the two new tests fail first: the phase normalization with twice the period, and the vector gradient law with the step negated.
- **The check of unit 7, at `952e389`.** `uv run python scripts/checks/check_tests.py` prints `0 problem(s)`, and `uv run just test dev tests/test_checks.py` gave 15 passed. The implementer planted one violation of each of the four rules in the real tree, and the check printed one problem for each. 53 test functions carry the `protects` marker, the same 53 that the index lists with the kind `raises`. `just check` is clean and runs the hook `check-tests`.
- **The suite at `952e389`.** The index has 311 lines, from 369.
- **The follow-up of unit 7, at `2518a8f`.** `uv run just test dev tests/test_checks.py tests/test_auto_env.py tests/test_imports.py tests/test_data.py` gave 32 passed and 1 skipped. A planted import from a private module was reported as one problem.
- **The second review, applied at `2230ffe`.** `uv run just test dev` on the eight files it touched gave 138 passed and 1 skipped in 74 s, against 146 passed in 106 s before, as the implementer reported. `uv run just test ci tests/test_experiment.py` gave 15 passed.

## Open issues

- **Eighteen rows of the second review wait for Joon.** They are in the numerical files: 10 `trim`, 4 `merge` and 4 `delete`. [The second review](../reviews/2026-12-05-test-scope-second.md) has them with an empty *Joon* column. The roadmap rows of the plan's part B, the plan's status `executed` and this document's status `landed` wait for his reply, so that the counts in them are final.
- **Two rows of the second review reverse the first.** `tests/test_phase_portrait.py::test_sync_labels_clear_the_foreground` and `tests/test_windows.py::test_window_batches_feed_to_device` were kept by the first review and are `delete` in the second. Both are judgments, so both wait for Joon.
- **The weighted sampler has no run in any tier.** Every training test stated `windows.sampling.kind=uniform`, while `configs/train.yaml` ships `mixed`. Joon decided on 2026-12-05 that one existing two-step run uses the mixed sampler, and that no test checks how config keys reach the arguments of the window source, since the properties of the sampling are laws in `tests/test_windows.py`. The weighted branch of `build_window_source` (`experiment/data.py:226-233`) is five lines of argument passing and stays untested. **[unconfirmed]**
- **The isochron law now holds on the exact autoencoder too,** as Joon decided on 2026-12-05, so `isochron` and `isochron_coordinate` of the autoencoder have a test again. Its phase and coordinate checks use `TOL["scalar_roundtrip"]` (1e-8) on both models, where the conjugacy model alone had `TOL["identity"]` (1e-12). The measured errors are about 2e-15 on both.
- **`pytest-cov` aborts on a single test file in this environment** (`absl` reports that `SetTimeZone` was already called). The whole-suite runs of this round worked, so the cause is not known.
- **`model.phase(model.equilibrium())` is `nan` only for a bijection that maps the equilibrium back to exactly 0.** With a perturbed `BiLipschitzLinear` the round trip leaves about `1e-16` and the phase is a number. The assertion was removed from the test on the perturbed bijection.
- **The reviewer's remarks on rows it kept are not acted on.** The second review lists them: the registry test of constructor arguments holds only for classes without a required argument, two tests reach private names through attribute access that the check does not see, the reason on the Orbax checkpointer test is unverified, and the isochron gap is computed twice in `plotting/isochrons.py`.
- **A `monkeypatch.setattr` on a private module by its dotted path is outside the check.** `tests/test_auto_env.py` sets `_env.DEFAULT_DIR` that way, because the test's case has no public route.
- **For the roadmap at closing.** Joon's idea of 2026-12-05: the polar template checks its factor `r` at class construction by evaluating $\rho$ at 0, so that the convention no longer rests on a test of a raise.
- **`uv run just test-index | head -1` prints its line and then a `BrokenPipeError` traceback.** The index is larger than a pipe buffer, and `list_tests.py` does not catch the error. The reviewer reads the whole output.
- **The agent type `implementer` was not registered in the session.** Each implementer was a general-purpose agent on `opus` that read `.claude/agents/implementer.md` first, so no hook blocked a push for it, and none pushed. The first review ran the same way. The second review ran as the registered agent `test-reviewer`.

## Review notes

### Round 1: from `3fc18c0`

| Change | Thoughts | Modifications |
|---|---|---|
| `docs/plans/2026-12-05-test-scope.md` — new: the handoff of the round, verbatim under a frontmatter block | | |
| `docs/changes/2026-12-05-sandbox-sync.md` — status `merged`, the marker on decision 4 removed, and one dated line saying that Joon confirmed it in `3fc18c0` | | |
| `docs/changes/2026-12-05-test-scope.md` — this document | | |
| `docs/index.md` — the rows of this document and of the plan | | |
| `docs/roadmap.md` — in the table of branches, `sandbox-sync` is merged and `test-scope` is current and links its plan | | |
| `.claude/rules/python.md` — the section *Tests*: the rule in its imperative form, from the plan's section 5.1 | | |
| `docs/coding-standards.md` — the section *Tests* after *Tiers and commands*: the three conditions and what they mean here, from the plan's section 5.2. Then the row of `check_tests.py` at the end of the table of § Deterministic checks. Then the rule *Private names* and the row of `check_tests.py` cover imports from a private module | | |
| `scripts/checks/list_tests.py` — new: prints the test index, one line per test function with its kinds, its length and the first sentence of its docstring | | |
| `justfile` — the recipe `test-index`, which runs `list_tests.py` | | |
| `.claude/agents/test-reviewer.md` — new: the reviewer agent, verbatim from the plan's section 5.3 | | |
| `tests/test_checks.py` — one test of the index on a test file written in `tmp_path`. Then the tests of `check_tests.py` on a `tests/` tree written in `tmp_path`: a clean file gives no problem, and a raise without a marker, a marker without a reason or with a blank one, a marker without a raise, an unlisted private import and a stale key each give one; the raise test of the keyword matcher carries its `protects` marker. Then the clean tree also imports from a listed private module, `_kept_module`, and a new case, an import from the unlisted private module `_hidden`, gives one problem | | |
| `scripts/README.md` — a paragraph after the `checks/` table on `list_tests.py`, which is not a check. Then the row of `check_tests.py` in the `checks/` table. Then the row of `check_tests.py` names imports from a private module | | |
| `docs/architecture.md` — `list_tests.py` in the `scripts/checks/` tree. Then `check_tests.py` in the `scripts/checks/` tree | | |
| `tests/test_plotting.py` — the reviewer's 52 verdicts applied (14 kept, 10 trimmed, 1 merged, 6 replaced, 21 deleted): the tests of artists, labels, `copy.replace` and bad arguments are gone; the identity case of the cell metrics is an `@example` of the linear-map law; one smoke test each for `plot_phase_field`, `plot_source_trajectories` (new), `plot_deformation`, `plot_deformation_strip`, `plot_coupling_warps`, `plot_inn_stack` and the four schematic drawers together; `animate_deformation` saves a GIF and inspects nothing; 31 tests. Then the second review: the hairpin test drops the model equilibrium and the index, which the function passes through; `test_schematic_couplings_move_points` is gone, since the spacing and slope tests already show that neither hand-set layer is the identity; `animate_deformation` saves a single layer, its smallest frame count; 30 tests | | |
| `tests/test_phase_portrait.py` — the reviewer's 13 verdicts applied (4 kept, 2 trimmed, 2 merged, 4 replaced, 1 deleted): the seeded phases are frame 0 of the moving-isochron test, the lap-1 mask is checked at all 40 clock phases of a lap, the two raise tests keep only the basin case each, and each animation saves a GIF at its fewest periods under `SMOKE_STYLE` (one frame per period, no pause or hold, 20 dpi); 9 tests. Then the `protects` marker on the 2 tests that use `pytest.raises`. Then the second review: the sync test drops the drawn isochron phases, whose expected value is the formula of `isochron_phases`, and is renamed `test_sync_points_advance_one_turn_per_period`; the field test drops the lap-1 masks, whose expected value restates `lap_mask`, and is renamed `test_field_scene_step_masks_match_the_closed_form`; 9 tests | | |
| `tests/test_training.py` — the reviewer's 22 verdicts applied (16 kept, 5 trimmed, 1 merged): the autoencoder pipeline test is gone, since `tests/test_experiment.py::test_autoencoder_run` is the quick tier's run of that model, loss and schedule; the trims drop the bad-argument raises of `Trainer.train` and `Evaluator`, the reference scalars that the evaluator reads from the same calls, the autoencoder block that `tests/test_baseline.py` repeats, a repeated validation check, and the unmasked `adamw` arm, which tested optax; the loss test is renamed `test_conjugacy_loss_exposes_its_terms_and_vanishes_on_the_exact_model`; 21 tests. Then the private `_exact_autoencoder` is gone, and the evaluation tests call `exact_autoencoder` of `tests/helpers.py`; still 21 tests. Then the `protects` marker on the 4 tests that use `pytest.raises`. Then the second review: the conjugacy loss test drops its weighted total, which `test_abstract_loss_weights_named_terms_in_order` pins; `test_schedules` drops `Constant` and `StepSchedule`, which return their input as an array; the final-checkpoint test drops a disjunction that accepted either outcome and the step of the returned state; 21 tests | | |
| `tests/test_experiment.py` — the reviewer's 15 verdicts applied (9 kept, 5 trimmed, 1 deleted): `test_resume_continues_steps_and_stream` is gone, since the warm-start test pins the step count and the loader test pins the slice; the trims drop shape-only lines, optax's state tuple, the unknown-kind and missing-template raises, the second `FileExistsError` route through `train`, and the default `t_split`; the loader test is renamed `test_loaders_split_and_resume_slice`; 14 tests. Then the `protects` marker on the 3 tests that use `pytest.raises`. Then the second review: `test_shipped_configs_compose` keeps only `wandb=online`, `wandb=offline` and `optimizer=adabelief`, which no other test composes; `test_build_source_requires_the_generated_file` is gone, since `build_source` has no generating path and its raise only gives a clearer message; the loader test drops the 9/3 split, which `tests/test_data.py` pins; the build test drops its type checks; the notebook-path test drops the `config.yaml` and metadata checks, which the smoke test pins; the resume test drops the resume into an empty directory, which raises in `Run.open` before the checkpoint guard, and its `protects` reason keeps the two raises that stay; 13 tests. Then, as Joon decided on 2026-12-05, the run of `test_validation_split_follows_the_mixed_sampler` uses the mixed sampler, so that the quick tier runs the sampler that `configs/train.yaml` ships as its default | | |
| `tests/test_experiment_isochrons.py` — the reviewer's 7 verdicts applied (4 kept, 2 trimmed, 1 deleted): the schema test keeps the two unknown-key cases and is renamed `test_schema_rejects_an_unknown_key`, the phases test keeps the both-set raise, and the `n_periods=0` conversion test is gone; 6 tests. Then the `protects` marker on the 3 tests that use `pytest.raises`. Then the second review: the reader half is gone, since `load_isochrons` has no compute path; the test is renamed `test_compute_never_overwrites_a_saved_foliation` and its `protects` reason names only the overwrite; 6 tests | | |
| `tests/test_data.py` — the reviewer's 14 verdicts applied (7 kept, 6 trimmed, 1 merged): `test_to_device_yields_device_arrays` is gone and its float64 check is in `tests/test_windows.py`; the trims drop the bad-argument raises, the jaxtyping hook's raise, the `copy.replace` check, and the shape, `u0` and seed-hash lines of `test_generate_bautin`; 13 tests. Then the `protects` marker on the 5 tests that use `pytest.raises`. Then the second review: the device test drops `resolve_device(0)`, which is `jax.devices()[0]`, and is renamed `test_resolve_device_defaults_to_the_only_device`; the `protects` reason of the dtype test was untrue, since without the raise `load` returns the stored float32 as it is, and now says so; 13 tests | | |
| `tests/test_windows.py` — the reviewer's 15 verdicts applied (10 kept, 4 trimmed, 1 deleted): `test_windows_pipeline_batches` is gone, the bad-argument raises and grain's slicing are dropped (the slicing test is renamed `test_window_batches_num_steps_and_pickling`), and `test_window_batches_feed_to_device` checks that `to_device` yields float64; 14 tests. Then the `protects` marker on the 7 tests that use `pytest.raises`. Then the second review: the validation test drops the batch sizes of grain's `.batch(4)`; the mixed-window test drops its `split_idx` raises, which `_check_range` would raise anyway, with its marker, and is renamed `test_mixed_windows_ratio`; the batched marginal test drops its two raises with its marker, since a weight beside a `start_range` is evaluated on that range and a bad `split_idx` fails in `_check_range`; the pickling test drops the `ceil` of `num_steps`, which the next test pins, and is renamed `test_window_batch_source_pickles`; 14 tests | | |
| `tests/test_checks.py` — `test_references_reject_an_entry_with_neither_key_nor_author` deleted, since its raise only gives a clearer message for a bad BibTeX entry; 6 tests | | |
| `tests/test_auto_env.py` — `test_missing_tree_raises_and_names_the_install_script` merged into `test_variables_then_default`, whose `auto_dir` raise now also matches ``scripts/install_auto.sh``; 3 tests. Then the `protects` marker on its test that uses `pytest.raises`. Then `auto_dir`, `AutoNotInstalled` and `pinned_commit` come from `deep_isochron.analysis.ode.auto` instead of `_env`, and the default-directory case patches `DEFAULT_DIR` by the dotted path of `_env` as a string, since `auto_dir` reads it from that module | | |
| `tests/test_auto_codegen.py` — `test_write_problem_lays_down_the_files` loses the `slot("nope")` and `epss=0.0` raises, which only report bad arguments; 14 tests. Then the `protects` marker on the 2 tests that use `pytest.raises`. Then the second review: `test_write_problem_lays_down_the_files` drops the comparisons with `auto_pars` and `parameter_map`, which `write_problem` calls to build those fields, and keeps the literals; the `protects` reason of the eleven-parameter test was untrue, since the block shifts and nothing overlaps, and now names the period moving off `PAR(11)`; 14 tests | | |
| `tests/test_splines.py` — the reviewer's 14 verdicts applied (13 kept, 1 deleted): `test_bspline_template_static_only_is_enough` is gone, since `raw` is the B-spline's only array field and the "coupling (bspline)" vector laws run the same path; 13 tests | | |
| `tests/test_constraints.py` — the reviewer's 10 verdicts applied (9 kept, 1 trimmed): `test_at_zero` loses its `is_constrained` line, which `test_image_and_finiteness` covers with exact-zero elements; 10 tests. Then the `protects` marker on the 2 tests that use `pytest.raises` | | |
| `tests/test_linear.py` — the reviewer's 7 verdicts applied (3 kept, 2 trimmed, 1 merged, 1 deleted): `test_identity_init` is gone, since `tests/test_bijections.py::test_vector_identity_at_init` already requires the identity at the default init; `test_validation` is gone, since both raises only report a bad argument; `test_parameter_space_guarantees` drops the singular values and determinant of `weight`, and the SVD test drops the restated product and is renamed `test_weight_singular_values_are_s`; 5 tests | | |
| `tests/test_normal_forms.py` — the reviewer's 30 verdicts applied (24 kept, 4 trimmed, 2 deleted): `test_unknown_integration_rejected` and `test_r_squared_integration_refuses_non_even_forms` are gone, since their raises only report a bad argument; the trims drop `κ = -2a` from the Hopf monodromy test, the small-r sign of `Ψ` from the closed-form limits, the constructor's unknown-name raise, and the `isinstance` and r-view checks of the even-family test, which is renamed `test_even_forms_basin_and_origin_eigenvalues`; 28 tests. Then the `protects` marker on the 2 tests that use `pytest.raises` | | |
| `tests/test_symbolic.py` — the reviewer's 13 verdicts applied (6 kept, 2 trimmed, 5 deleted): the `jit`/`vmap`/`jacfwd` test, the abstract-class and cartesian-convention tests, the FitzHugh–Nagumo symmetry test and the polynomiality test are gone; the compiled-forms test drops the `__dict__` and dataclass-field checks and is renamed `test_compiled_forms_are_shared_by_instances_and_not_leaves`; the polar-template test keeps the missing factor `r` and its control and is renamed `test_polar_template_lacking_the_factor_r_is_refused_at_class_creation`; 8 tests. Then the `protects` marker on the 2 tests that use `pytest.raises` | | |
| `tests/test_systems.py` — the reviewer's 7 verdicts applied (6 kept, 1 deleted): `test_vmap_over_initial_conditions_matches_loop` is gone, since `flow` has no transform behavior of its own; 6 tests | | |
| `tests/test_analysis.py` — the reviewer's 12 verdicts applied (10 kept, 2 deleted): `test_cycle_validation`, whose raises only report a bad argument, and `test_jax_arrays_are_accepted`, which checked only a type, are gone; 10 tests. Then the `protects` marker on the 2 tests that use `pytest.raises` | | |
| `tests/test_analysis_ode.py` — the reviewer's 39 verdicts applied (26 kept, 8 trimmed, 1 merged, 4 deleted): `test_floquet_return_map_route_on_a_moderate_cycle` is merged into `test_return_map_derivative_has_eigenvalues_zero_and_the_multiplier`, which now also checks `return_map_multiplier` against `e^{κT}`; the bad-argument tests of `multiple_shooting`, `reanchor` and `find_limit_cycle` and the phase-uniform Fourier fit are gone; the trims drop bad-argument raises, diffrax's `throw` error, and the `jit`, `vmap` and shape lines that test JAX (the Poincaré test is renamed `test_return_map_off_the_cycle_returns_in_one_period`, the Schur test `test_periodic_schur_factorization_is_exact`, the missing-crossing test `test_return_map_without_a_crossing_returns_inf`); 34 tests. Then the `protects` marker on the 5 tests that use `pytest.raises` | | |
| `tests/test_baseline.py` — the reviewer's 10 verdicts applied (4 kept, 5 trimmed, 1 deleted): `test_autoencoder_shapes_and_derived_quantities` is gone; the trims drop the `kappa` and `params()` echoes, the `omega` and `kappa` of the loss's `aux` (``total == 2·aux`` stays), the weighted second stage (the test is renamed `test_loss_detects_a_wrong_latent_frequency_in_pha_only`), and the sampler's shape, `sigma`, seeding, `params()` and negative-`gamma2` lines; 9 tests. Then `_exact_autoencoder`, `_chart` and `_exact_dynamics` are gone: the loss tests call `exact_autoencoder` of `tests/helpers.py`, the wrong-frequency model swaps its `latent_dynamics` by `eqx.tree_at`, and the chart test reads the chart and the latent flow from `exact_autoencoder(nf)`, with the same assertion; still 9 tests. Then the `protects` marker on the 2 tests that use `pytest.raises` | | |
| `tests/test_isochron.py` — the reviewer's 11 verdicts applied (6 kept, 5 trimmed): the settings test keeps the five cases whose raises protect stage 4; the phases test keeps the repeat raise and is renamed `test_phases_that_repeat_after_wrapping_are_refused`; `resample` drops the `copy.replace` check and the spacings that already fail in NumPy, keeping `inf`; the quick AUTO test drops its two provenance lines (checked by reading only, since AUTO is not built in this session); 11 tests. Then the `protects` marker on the 6 tests that use `pytest.raises` | | |
| `tests/test_bijections.py` — the slimming decided on 2026-12-05 (17 tests to 12): the template-hash test, the orientation test at init, the partition test, the coupling-count test and the two random-direction step tests are gone, and the scalar count test and the `SequentialINN` test lose their shape and member-order checks. The coupling-count test could not fail, since `CouplingFlow.template` is a static field; new `test_vector_gradient_step_decreases_loss`: on perturbed weights, every vector bijection has a finite gradient on a fit-to-target loss whose target reverses orientation, and one SGD step lowers the loss. The scalar and vector gradient laws share `_assert_gradient_step_lowers_loss` | | |
| `tests/test_models.py` — 5 tests to 3: new `test_phase_advances_at_one_over_the_period_along_the_prediction` checks ``∇Θ · v == 1/T`` against the velocity of each model's own prediction, off the cycle and on it, for the conjugacy model with a perturbed bijection and for the exact autoencoder; the shape tests and the by-construction cycle test are gone; the isochron test runs on the perturbed bijection, gains the amplitude check on the cycle and loses the `nan` phase at the equilibrium, which holds only when the bijection maps the equilibrium back to exactly 0. Then the isochron law runs on both model kinds as `test_isochron_holds_its_phase_and_coordinate`, parametrized by the model, its isochron coordinates and the coordinate's value on the cycle: the conjugacy model with the perturbed bijection at radii 0.6, 1.0 and 1.4, and the exact autoencoder at ``Y3`` = -0.2, 0 and 0.15, inside the range of the normal form's isostable. It covers `isochron` and `isochron_coordinate` of the autoencoder, which had lost their only test. The check that `equilibrium` is ``H⁻¹(0)`` moves to `test_conjugacy_equilibrium_is_the_preimage_of_the_origin`, since the autoencoder has no equilibrium; 4 tests | | |
| `tests/helpers.py` — `adam_step` is gone, since no test steps along a random direction any more; new `exact_autoencoder`, the one copy of the exact-chart autoencoder that `tests/test_baseline.py`, `tests/test_training.py` and `tests/test_models.py` use. Then `PRIVATE_IMPORTS`, the private names that a test may import with the reason of each, which `check_tests.py` parses: `_env` (no public route yet), `_stage_sequence` (the reversed stage order and its maps are computed only there), and the eight names of `plotting/phase_portrait/`, whose held redesign (roadmap T3) would make them public. Then `_env` leaves `PRIVATE_IMPORTS`, since the `auto` package exports what the tests use of it | | |
| `scripts/checks/check_tests.py` — new: the check of the `protects` marker on every test that uses `pytest.raises` and of the private imports of the tests against `PRIVATE_IMPORTS`; it prints `path:line: reason` per problem and the count. Then it also flags an import whose module path under `deep_isochron` has a component that begins with `_` and is not a key of `PRIVATE_IMPORTS`, and such a key counts as used when a module path holds it | | |
| `prek.toml` — the hook `check-tests` on the Python files under `tests/` and on the script | | |
| `pyproject.toml` — the marker `protects` in pytest's `markers` | | |
| `tests/test_auto_stages.py` — the `protects` marker on the session test | | |
| `tests/test_phase.py` — the `protects` marker on the 2 tests that use `pytest.raises` | | |
| `tests/test_registry.py` — the `protects` marker on `test_abstractvars_are_not_init_args`, and `import pytest` moved from its body to the module's imports | | |
| `src/deep_isochron/analysis/ode/auto/__init__.py` — exports `auto_dir`, `AutoNotInstalled`, `load_auto` and `pinned_commit` of `_env`, which the tests use; AUTO is still imported only when `load_auto` runs | | |
| `tests/conftest.py` — the fixture `auto` takes `load_auto` and `AutoNotInstalled` from `deep_isochron.analysis.ode.auto` instead of `_env` | | |
| `docs/reviews/2026-12-05-test-scope.md` — new: the reviewer's verdict on each of the 369 tests, Joon's replies of 2026-12-05 and what was done where that differs |  |  |
| `scripts/checks/check_docs.py` — the document type `review` with its status `concluded`. It requires no headings, since Joon left the form of a review open |  |  |
| `docs/document-conventions.md` — the section *Test reviews*, which says that the form of a review is not fixed yet, and the rows of `reviews/` in the two tables |  |  |
| `docs/reviews/2026-12-05-test-scope-second.md` — new: the second review, on the slimmed suite, with the rows whose verdict is not `keep`, what was applied, and the rows that wait for Joon |  |  |
| `src/deep_isochron/analysis/ode/floquet.py` — the property `PeriodicSchur.multipliers` removed: it had no caller in the package and no test, and `floquet` computes the multipliers itself |  |  |
