---
type: change
status: in-progress
updated: 2026-12-05
sources:
  - "[The handoff of the round](../plans/2026-12-05-test-scope.md)"
---

# `test-scope`

## Summary

The branch writes down what a test in `deep_isochron` is for, and slims the suite against that rule. Joon set the rule on 2026-12-05, after a survey of the suite at `3fc18c0` found 368 test functions in 28 files and 9,706 lines. Of those, 65 plotting tests took a fifth of the run time, and 40 tests asserted only that an exception is raised.

The work follows the committed [plan](../plans/2026-12-05-test-scope.md). The counts after the slimming are written here when the last unit has run.

## Design

No decision here meets the test for an ADR: each is a rule that a later round changes by editing one section. The plan's section 10 lists the fifteen decisions with their reasons, and this section is completed from it in the documents unit.

The plan carries six assumptions that Joon has not decided. Each is acted on as written and is marked here until he confirms it.

1. The exceptions for private imports are entries of a dictionary `PRIVATE_IMPORTS` in `tests/helpers.py`, name to reason. **[unconfirmed]**
2. The numerical files that Joon reviews before any deletion are the fifteen files of the plan's unit 6. The other thirteen files are slimmed without waiting for him. **[unconfirmed]**
3. A test that only checks a shape or that a call returns is deleted in the thirteen other files like the tests of raises, of figures and of third parties. **[unconfirmed]**
4. The verdict table is the Project document `claude/test-scope-verdicts-2026-12-05.md`, with a column for Joon's reply, and it is not committed. **[unconfirmed]**
5. The smoke test of an animation saves a GIF at the smallest frame count that the function accepts and asserts nothing about the file. **[unconfirmed]**
6. Coverage is measured with `pytest-cov` through `uv run --with pytest-cov`, so no dependency is declared and `uv.lock` does not change. **[unconfirmed]**

## Bugs fixed

None so far.

## Tests

The baseline is the plan's section 7, measured by the planning session at `3fc18c0` in a cloud session with a cold compilation cache: `uv run pytest tests -n auto -m "not slow" --hypothesis-profile=dev` gave 748 passed, 12 skipped and 1 xfailed in 627 s.

What this session ran, each on the commit named:

- **Coverage before any deletion, at `4be6f1d`.** The plan's command for unit 3 gave 748 passed, 12 skipped and 1 xfailed in 933 s, and 5,847 of 6,181 statements under `src/deep_isochron/` were executed (94.6%). The time is not comparable with the baseline, because coverage was on and a second process shared the two cores. The report is `/tmp/coverage-before.json` of the session and is not committed.
- **The test index, at `c24a391`.** `uv run python scripts/checks/list_tests.py | wc -l` prints 369: the 368 tests of `3fc18c0` and the test of the index itself. `uv run just test dev tests/test_checks.py` gave 9 passed.
- **`just check`:** clean at `c24a391`.

- **The two plotting files after unit 4, at `8737d2b`.** `uv run just test dev tests/test_plotting.py tests/test_phase_portrait.py` gave 41 passed in 23 s, against 74 passed in 168 s on the same machine and cache before the unit. The files hold 40 test functions, from 65. The plan expected about 25. The verdicts keep or trim 30 tests of numbers, and 10 smoke tests come on top: 7 of figure functions and 3 of animations.
- **The eleven other files after unit 5, at `7cc5fb5`.** `uv run just test dev` on the eleven files gave 122 passed and 2 skipped in 89 s, against 131 passed and 2 skipped in 112 s before the unit. `uv run just test ci tests/test_experiment.py` gave 22 passed in 44 s.
- **The suite at `7cc5fb5`.** The index has 337 lines, from 369, and the Python files under `tests/` have 8,832 lines, from 9,706.

The reviewer's verdicts on the 369 tests are in the Project document `claude/test-scope-verdicts-2026-12-05.md`. Of the 199 tests in the fifteen numerical files, 142 are `keep`, 31 `trim`, 2 `merge` and 24 `delete`. Of the 170 tests in the thirteen other files, 92 are `keep`, 35 `trim`, 6 `merge`, 10 `replace` and 27 `delete`.

## Open issues

- **The round is paused at the gate after unit 5.** Units 0 to 5 have landed, the last as `8737d2b` (plotting tests) and `7cc5fb5` (the eleven other files). Unit 6 waits for Joon's replies in the verdict document, and unit 7 comes after it, since it marks the raises that unit 6 leaves.
- **One verdict of unit 5 was not applied.** The reviewer gave `tests/test_registry.py::test_abstractvars_are_not_init_args` the verdict `delete`, on the ground that its constructor call raises for missing required arguments whatever the class declares. The registry holds classes whose constructors have no required argument, and for those the `TypeError` comes from the unexpected keyword alone (the orchestrator ran the test's loop on 2026-12-05 and read the messages). The test can therefore fail, so its verdict is `keep`, by the plan's rule for a `delete` whose evidence does not hold. The verdict document still shows `delete`, because Joon is filling its column and the orchestrator did not overwrite it.
- **Two trimmed plotting tests assert little.** `test_isochron_hairpins_matches_the_identity_model` keeps `match.index == 1`, and `test_isochron_match_gaps_of_the_identity_model` keeps a call without a model that nothing checks. Both follow their rows as written. The second review of unit 8 reads them again.
- **The agent types `implementer` and `test-reviewer` were not registered in the session that ran units 2 and 3.** That session attached the repository after it had started, so each subagent was a general-purpose agent on `opus`: the implementer read `.claude/agents/implementer.md` first, and each reviewer call opened with the body of `.claude/agents/test-reviewer.md`. No hook blocked a push for the implementer, and it did not push.
- **Two verdicts were changed by the orchestrator.** Two reviewer calls each pointed at a test that the other call removed: the autoencoder run of `tests/test_experiment.py`, and the check `total == 2·aux` of `tests/test_baseline.py`. Both are kept, and the verdict document names them.
- **`uv run just test-index | head -1` prints its line and then a `BrokenPipeError` traceback.** The index is larger than a pipe buffer, and `list_tests.py` does not catch the error. The reviewer reads the whole output, so nothing is wrong in use. Whether to catch the error is Joon's decision.
- **The coverage report lives outside the repository.** A later session cannot compare against it unless this one stays alive, so unit 8 may have to measure the coverage of `4be6f1d` again in a separate worktree.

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
| `docs/coding-standards.md` — the section *Tests* after *Tiers and commands*: the three conditions and what they mean here, from the plan's section 5.2. Then the row of `check_tests.py` at the end of the table of § Deterministic checks | | |
| `scripts/checks/list_tests.py` — new: prints the test index, one line per test function with its kinds, its length and the first sentence of its docstring | | |
| `justfile` — the recipe `test-index`, which runs `list_tests.py` | | |
| `.claude/agents/test-reviewer.md` — new: the reviewer agent, verbatim from the plan's section 5.3 | | |
| `tests/test_checks.py` — one test of the index on a test file written in `tmp_path`. Then the tests of `check_tests.py` on a `tests/` tree written in `tmp_path`: a clean file gives no problem, and a raise without a marker, a marker without a reason or with a blank one, a marker without a raise, an unlisted private import and a stale key each give one; the raise test of the keyword matcher carries its `protects` marker | | |
| `scripts/README.md` — a paragraph after the `checks/` table on `list_tests.py`, which is not a check. Then the row of `check_tests.py` in the `checks/` table | | |
| `docs/architecture.md` — `list_tests.py` in the `scripts/checks/` tree. Then `check_tests.py` in the `scripts/checks/` tree | | |
| `tests/test_plotting.py` — the reviewer's 52 verdicts applied (14 kept, 10 trimmed, 1 merged, 6 replaced, 21 deleted): the tests of artists, labels, `copy.replace` and bad arguments are gone; the identity case of the cell metrics is an `@example` of the linear-map law; one smoke test each for `plot_phase_field`, `plot_source_trajectories` (new), `plot_deformation`, `plot_deformation_strip`, `plot_coupling_warps`, `plot_inn_stack` and the four schematic drawers together; `animate_deformation` saves a GIF and inspects nothing; 31 tests | | |
| `tests/test_phase_portrait.py` — the reviewer's 13 verdicts applied (4 kept, 2 trimmed, 2 merged, 4 replaced, 1 deleted): the seeded phases are frame 0 of the moving-isochron test, the lap-1 mask is checked at all 40 clock phases of a lap, the two raise tests keep only the basin case each, and each animation saves a GIF at its fewest periods under `SMOKE_STYLE` (one frame per period, no pause or hold, 20 dpi); 9 tests. Then the `protects` marker on the 2 tests that use `pytest.raises` | | |
| `tests/test_training.py` — the reviewer's 22 verdicts applied (16 kept, 5 trimmed, 1 merged): the autoencoder pipeline test is gone, since `tests/test_experiment.py::test_autoencoder_run` is the quick tier's run of that model, loss and schedule; the trims drop the bad-argument raises of `Trainer.train` and `Evaluator`, the reference scalars that the evaluator reads from the same calls, the autoencoder block that `tests/test_baseline.py` repeats, a repeated validation check, and the unmasked `adamw` arm, which tested optax; the loss test is renamed `test_conjugacy_loss_exposes_its_terms_and_vanishes_on_the_exact_model`; 21 tests. Then the private `_exact_autoencoder` is gone, and the evaluation tests call `exact_autoencoder` of `tests/helpers.py`; still 21 tests. Then the `protects` marker on the 4 tests that use `pytest.raises` | | |
| `tests/test_experiment.py` — the reviewer's 15 verdicts applied (9 kept, 5 trimmed, 1 deleted): `test_resume_continues_steps_and_stream` is gone, since the warm-start test pins the step count and the loader test pins the slice; the trims drop shape-only lines, optax's state tuple, the unknown-kind and missing-template raises, the second `FileExistsError` route through `train`, and the default `t_split`; the loader test is renamed `test_loaders_split_and_resume_slice`; 14 tests. Then the `protects` marker on the 3 tests that use `pytest.raises` | | |
| `tests/test_experiment_isochrons.py` — the reviewer's 7 verdicts applied (4 kept, 2 trimmed, 1 deleted): the schema test keeps the two unknown-key cases and is renamed `test_schema_rejects_an_unknown_key`, the phases test keeps the both-set raise, and the `n_periods=0` conversion test is gone; 6 tests. Then the `protects` marker on the 3 tests that use `pytest.raises` | | |
| `tests/test_data.py` — the reviewer's 14 verdicts applied (7 kept, 6 trimmed, 1 merged): `test_to_device_yields_device_arrays` is gone and its float64 check is in `tests/test_windows.py`; the trims drop the bad-argument raises, the jaxtyping hook's raise, the `copy.replace` check, and the shape, `u0` and seed-hash lines of `test_generate_bautin`; 13 tests. Then the `protects` marker on the 5 tests that use `pytest.raises` | | |
| `tests/test_windows.py` — the reviewer's 15 verdicts applied (10 kept, 4 trimmed, 1 deleted): `test_windows_pipeline_batches` is gone, the bad-argument raises and grain's slicing are dropped (the slicing test is renamed `test_window_batches_num_steps_and_pickling`), and `test_window_batches_feed_to_device` checks that `to_device` yields float64; 14 tests. Then the `protects` marker on the 7 tests that use `pytest.raises` | | |
| `tests/test_checks.py` — `test_references_reject_an_entry_with_neither_key_nor_author` deleted, since its raise only gives a clearer message for a bad BibTeX entry; 6 tests | | |
| `tests/test_auto_env.py` — `test_missing_tree_raises_and_names_the_install_script` merged into `test_variables_then_default`, whose `auto_dir` raise now also matches ``scripts/install_auto.sh``; 3 tests. Then the `protects` marker on its test that uses `pytest.raises` | | |
| `tests/test_auto_codegen.py` — `test_write_problem_lays_down_the_files` loses the `slot("nope")` and `epss=0.0` raises, which only report bad arguments; 14 tests. Then the `protects` marker on the 2 tests that use `pytest.raises` | | |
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
| `tests/test_models.py` — 5 tests to 3: new `test_phase_advances_at_one_over_the_period_along_the_prediction` checks ``∇Θ · v == 1/T`` against the velocity of each model's own prediction, off the cycle and on it, for the conjugacy model with a perturbed bijection and for the exact autoencoder; the shape tests and the by-construction cycle test are gone; the isochron test runs on the perturbed bijection, gains the amplitude check on the cycle and loses the `nan` phase at the equilibrium, which holds only when the bijection maps the equilibrium back to exactly 0 | | |
| `tests/helpers.py` — `adam_step` is gone, since no test steps along a random direction any more; new `exact_autoencoder`, the one copy of the exact-chart autoencoder that `tests/test_baseline.py`, `tests/test_training.py` and `tests/test_models.py` use. Then `PRIVATE_IMPORTS`, the private names that a test may import with the reason of each, which `check_tests.py` parses: `_env` (no public route yet), `_stage_sequence` (the reversed stage order and its maps are computed only there), and the eight names of `plotting/phase_portrait/`, whose held redesign (roadmap T3) would make them public | | |
| `scripts/checks/check_tests.py` — new: the check of the `protects` marker on every test that uses `pytest.raises` and of the private imports of the tests against `PRIVATE_IMPORTS`; it prints `path:line: reason` per problem and the count | | |
| `prek.toml` — the hook `check-tests` on the Python files under `tests/` and on the script | | |
| `pyproject.toml` — the marker `protects` in pytest's `markers` | | |
| `tests/test_auto_stages.py` — the `protects` marker on the session test | | |
| `tests/test_phase.py` — the `protects` marker on the 2 tests that use `pytest.raises` | | |
| `tests/test_registry.py` — the `protects` marker on `test_abstractvars_are_not_init_args`, and `import pytest` moved from its body to the module's imports | | |
