---
type: review
status: concluded
updated: 2026-12-05
sources:
  - "[The change document of the branch](../changes/2026-12-05-test-scope.md)"
  - "[The first review of the round](2026-12-05-test-scope.md)"
---

# Test review of `test-scope`: the slimmed suite

## Scope

The agent `test-reviewer` read the test files that the branch had changed, at `2518a8f`, after the suite had been slimmed by the [first review](2026-12-05-test-scope.md). It ran as the registered agent, in five calls, and gave each of 288 tests one verdict. The files that the branch left alone or only marked were not read again: `tests/test_analytic.py`, `tests/test_phase.py`, `tests/test_auto_stages.py`, `tests/test_check_changes.py` and `tests/test_imports.py`.

The table lists only the tests whose verdict is not `keep`. The *Evidence* cells are the reviewer's text, and a line number in them refers to the file at `2518a8f`. The column *Applied* says what was done. The rows of the non-numerical files were applied in the same round, as Joon decided for the first review. The rows of the numerical files wait for his reply in the column *Joon*, and so do two rows where this review reverses a judgment of the first one.

## Counts

| Files | Tests | keep | trim | merge | delete |
|---|---|---|---|---|---|
| `test_plotting.py`, `test_phase_portrait.py`, `test_models.py`, `test_bijections.py`, `test_linear.py` | 60 | 51 | 6 | 0 | 3 |
| `test_training.py`, `test_experiment.py`, `test_experiment_isochrons.py`, `test_checks.py`, `test_auto_env.py` | 53 | 43 | 9 | 0 | 1 |
| `test_data.py`, `test_windows.py`, `test_auto_codegen.py`, `test_baseline.py`, `test_constraints.py`, `test_systems.py` | 66 | 57 | 6 | 0 | 3 |
| `test_normal_forms.py`, `test_symbolic.py`, `test_splines.py`, `test_analysis.py` | 59 | 48 | 7 | 3 | 1 |
| `test_analysis_ode.py`, `test_isochron.py`, `test_registry.py` | 50 | 46 | 2 | 1 | 1 |
| **Total** | 288 | 245 | 30 | 4 | 9 |

The reviewer read each `protects` reason against the source of its raise. It found the reason untrue in seven tests, all in the non-numerical files. Two reasons were reworded, and in five tests the raise only reports a bad argument, so the raise left the test.

## Verdicts

### The numerical files, which wait for Joon

| Test | Verdict | Condition | Evidence | Joon | Applied |
|---|---|---|---|---|---|
| `tests/test_normal_forms.py::test_identities_hold_inside_the_outer_cycle` | `merge` | 3 | It calls the same `_check_identities` against the same oracle (test_normal_forms.py:105). It differs only in drawing −1 < b < 0, so widen the Bautin strategy of `test_phase_and_isostable_identities` to that range, with r below the outer cycle. | | |
| `tests/test_normal_forms.py::test_normal_form_closed_forms_are_consistent` | `trim` | 2 | Three assertions compute the expected value the way the code does: lines 155-160 (κ = grad(log_growth_rate)(1), as in base.py:221), line 164 (T = 2π/\|ω\|, as in base.py:216) and lines 165-169 (μ = exp(κT), as in base.py:225). Keep lines 151-153, 161, 163 and 171-172. | | |
| `tests/test_normal_forms.py::test_even_forms_basin_and_origin_eigenvalues` | `delete` | 2 | Lines 182-189 rebuild `eigenvalues_origin` from `_log_growth_rate_sq(0)` and `_angular_rate_sq(0)` exactly as base.py:448 does, and line 179 echoes the literal `0.0` of bautin.py:96. `test_jacobian_at_the_origin` (test_normal_forms.py:210-214) already pins ρ(0) and ω(0) against autodiff of `rhs`. | | |
| `tests/test_normal_forms.py::test_bautin_basin_ends_at_the_outer_cycle` | `trim` | 2 | Line 349 compares `basin_radii()[1]` with sqrt(−1/b), the formula bautin.py:96 uses. Keep the basin and nan assertions at lines 352-356. | | |
| `tests/test_normal_forms.py::test_integration_is_a_constructor_argument` | `trim` | 3 | Lines 470-474 repeat the cartesian-against-closed-form check of test_normal_forms.py:438-440, and they would still pass if the argument were ignored, because the flow would then be the closed form itself. Keep line 467. | | |
| `tests/test_normal_forms.py::test_winfree_structure` | `trim` | 2 | Four assertions echo the source: line 538 (class membership, as declared), line 540 (max(a, 0), as winfree.py:116 computes it), line 541 (the literal `inf` of winfree.py:116) and lines 553-554 (−a and 1 + w, as winfree.py:123-124 computes them). Keep line 542 and lines 544-549 and 555-567, which include the autodiff Jacobian check at :556-558. | | |
| `tests/test_symbolic.py::test_even_family_membership_is_checked_at_class_creation` | `trim` | 3 | The reason is true (base.py:412-413, 420-429). But lines 222-225 (`r*(1-r)`) reach the same fractional-power branch as lines 218-221 (`r*(1-r**3)`), so drop lines 222-225. | | |
| `tests/test_splines.py::test_bspline_identity_join_regularity` | `merge` | 3 | It runs the same `_check_join` against the same oracle as `test_join_regularity` on one CubicBSpline (test_splines.py:139), so it becomes a pinned example of that test. | | |
| `tests/test_splines.py::test_spline_any_bin_count_round_trip` | `merge` | 3 | Same round trip, same oracle x and same `TOL["scalar_roundtrip"]` (test_splines.py:274-275) as test_bijections.py::test_scalar_round_trip (test_bijections.py:84-101). Only the drawn bin count and range differ, so draw that test's templates with `spline_templates`. | | |
| `tests/test_analysis.py::test_circle_evaluation_derivative_and_queries` | `trim` | 2 | Line 59 checks `harmonics` and `omega`, which the code computes the same way: `cos.shape[0]` at cycle.py:84 and 2π/period at cycle.py:89. Keep lines 45-58 and 61-69. | | |
| `tests/test_analysis.py::test_protophase_helpers_and_input_checks` | `trim` | Shapes and smoke | Drop the `psi.shape == ys.shape[:2]` clause at line 251, a shape check that the jaxtyping hook already makes; keep its monotonicity clause and lines 253-282. | | |
| `tests/test_analysis_ode.py::test_flow_normal_section_points_along_the_flow` | `delete` | 3 | `reanchor` builds its section with `CrossSection.normal_to_flow` (src/deep_isochron/analysis/ode/limit_cycle.py:513). The Hypothesis law asserts that normal equals f/‖f‖ (tests/test_analysis_ode.py:406-407), which implies the positive component checked at :99, and `_check_invariants` puts the origin on the section (:326), which covers :100. | | |
| `tests/test_analysis_ode.py::test_two_sided_map_visits_the_four_intersections_of_a_non_convex_cycle` | `trim` | Shapes and smoke | `it.iterates.shape[0] == len(it.taus) + 1` at tests/test_analysis_ode.py:177 only checks a shape (the length is fixed by the `np.stack(xs)` record at poincare.py:261). Drop it and keep `fp.k == 2` and the other assertions. | | |
| `tests/test_analysis_ode.py::test_reanchor_at_the_origin_returns_the_same_mesh` | `merge` | 3 | Its assertion (:414) is the law of `test_reanchor_moves_phase_zero_to_the_nearest_cycle_point` at radius 1 and the angle of `x0s[0]`. That law fixes `x0s[0]` and the period (:401-402), and `_check_invariants` fixes the rest of the mesh from them (:331-332). Keep the case as an `@example` of that law. | | |
| `tests/test_analysis_ode.py::test_limit_cycle_near_hopf_needs_the_polish` | `trim` | 3 | The raise at tests/test_analysis_ode.py:432-433 reaches the same "settle" raise (poincare.py:264, through limit_cycle.py:206) that test_fixed_point_contracts_at_the_floquet_multiplier already pins with its stage and record at :195-197. Drop lines 432-433 and the marker at :426, and keep the weak-κ polish against the closed form at :434-436. | | |
| `tests/test_baseline.py::test_loss_is_differentiable_through_the_mlps` | `delete` | 2 | test_baseline.py:174-176 assert only that the gradients are finite and nonzero, with no expected value. `test_experiment::test_autoencoder_run` covers the training smoke, and the learned ω to 5 % at test_baseline.py:238 pins the gradient on `omega`. | | |
| `tests/test_systems.py::test_flow_reports_failure_without_raising` | `delete` | 3 | `generate` forces `throw=False` (generate.py:90). test_data.py:215-223 already pins that FitzHugh–Nagumo with a tiny `max_steps` reports failure in `result` rather than raising. The tight-solver success at test_systems.py:53-54 is exercised by every other flow test. | | |
| `tests/test_linear.py::test_cayley_dim2_closed_form_matches_the_solve` | `trim` | 3 | Drop test_linear.py:104-105. Once line 103 shows q equals `solve(I+S, I-S)`, orthogonality and det > 0 follow from the math (linear.py:42). test_parameter_space_guarantees already asserts them for `cayley` output at test_linear.py:45-47. | | |

### Two rows that reverse the first review, which wait for Joon

| Test | Verdict | Condition | Evidence | Joon | Applied |
|---|---|---|---|---|---|
| `tests/test_phase_portrait.py::test_sync_labels_clear_the_foreground` | `delete` | Plotting; third party | The test inspects a drawn figure. It reads matplotlib artists through `plane.texts`, zorders, `get_window_extent` and `plane.lines` (test_phase_portrait.py:195-218), and it drives the animation through matplotlib's private `_first_draw_id` and `_func` (lines 189-190). The smoke test at line 150 already takes its place. Deleting it leaves `_TEXT_BOX_PAD`, `_MIN_LABEL_CLEARANCE_PX` and `_INNER_RADIUS` unused in PRIVATE_IMPORTS. The first review kept it: the label clearance is a number that the plotting code computes, and nothing else checks it. | | |
| `tests/test_windows.py::test_window_batches_feed_to_device` | `delete` | Third party | `to_device` is grain's `experimental.device_put` after `single_threaded` (device.py:51-57). Checking dtype and values at test_windows.py:311-314 therefore tests grain. The loader path is driven end to end by `Loaders.from_config` (experiment/data.py:194) in the `test_experiment` train tests. The first review kept it and merged the float64 check of `tests/test_data.py` into it. | | |

### The non-numerical files, applied in the round

| Test | Verdict | Condition | Evidence | Joon | Applied |
|---|---|---|---|---|---|
| `tests/test_plotting.py::test_isochron_hairpins_matches_the_identity_model` | `trim` | 3 | Drop test_plotting.py:145 and :146. Line 145 checks `model_equilibrium`, which is only `model.equilibrium()` passed through (isochrons.py:348). Line 146 checks `index`, which is the argument handed back unchanged (isochrons.py:354). Keep the matched-distance assertion at line 147. | | Applied in `2230ffe`. |
| `tests/test_plotting.py::test_schematic_couplings_move_points` | `delete` | 3 | "Neither layer is the identity" is already implied by two other tests: test_plotting.py:523 asserts that the affine layer's column spacings differ by more than 0.05, and test_plotting.py:547 asserts that the spline's largest slope exceeds 5. | | Applied in `2230ffe`. |
| `tests/test_plotting.py::test_animate_deformation_saves_a_gif` | `keep` | | It saves 3 frames from two layers (test_plotting.py:417), but `animate_deformation` also accepts a single bijection (figures.py:466), which gives 2 frames, the smallest count. | | Applied in `2230ffe`. |
| `tests/test_phase_portrait.py::test_sync_points_stay_on_their_moving_isochron` | `trim` | 2 | Drop test_phase_portrait.py:136-141. Their expected value `(PHASES + elapsed) % 1` (line 135) is the same formula the code uses for `isochron_phases` at sync.py:129. Keep lines 142-147, which check the flowed points' closed-form phase. | | Applied in `2230ffe`. |
| `tests/test_phase_portrait.py::test_field_scene_masks_match_the_closed_form` | `trim` | 2 | Drop test_phase_portrait.py:269-276. Their expected value `(abs(psi) <= tolerance) & (theta <= clock)` restates `lap_mask` at field.py:83. Keep lines 266-268, where the literal `e^n` is independent of `floquet_multiplier()` at field.py:129. | | Applied in `2230ffe`. |
| `tests/test_training.py::test_conjugacy_loss_exposes_its_terms_and_vanishes_on_the_exact_model` | `trim` | 3 | Drop lines 183-184: they pin `AbstractLoss`'s weighting, which test_abstract_loss_weights_named_terms_in_order pins, and on the identity model both sides are about zero (line 181), so the comparison cannot tell one weighting from another; keep 179-182. | | Applied in `2230ffe`. |
| `tests/test_training.py::test_schedules` | `trim` | 1 | Drop lines 196-201: `Constant.weights` and `StepSchedule.weights` only return `jnp.asarray` of their input (src/deep_isochron/training/schedules.py:56-57, 75-76); keep 203-219, where both raises protect what the marker says. | | Applied in `2230ffe`. |
| `tests/test_training.py::test_final_step_is_checkpointed_regardless_of_the_save_policy` | `trim` | 3 | Drop line 604, whose disjunction accepts either outcome, and line 615 (`state.step == 3`), which the loop-end tests already pin; keep 606 and 609-614. | | Applied in `2230ffe`. |
| `tests/test_experiment.py::test_shipped_configs_compose` | `trim` | Shapes and smoke | The assertion only says that `compose` returned (tests/test_experiment.py:109), so drop the cases that other tests already compose; keep `wandb=online`, `wandb=offline` and `optimizer=adabelief` (lines 97-98, 101), the shipped files that nothing else composes. | | Applied in `2230ffe`. |
| `tests/test_experiment.py::test_build_source_requires_the_generated_file` | `delete` | A raise is tested when it protects a result | The raise only reports a missing file: without it, `TimeSeriesDataSource.load` would fail anyway in `xr.open_dataset` (src/deep_isochron/data/dataset.py:328), and `build_source` has no generating path (src/deep_isochron/experiment/data.py:97-106), so the marker's reason is untrue. | | Applied in `2230ffe`. |
| `tests/test_experiment.py::test_loaders_split_and_resume_slice` | `trim` | 3 | Drop lines 143-144: the 9/3 split is `split_trajectories`, which tests/test_data.py::test_split_trajectories_partitions_and_is_seeded pins; keep 145-148, the resume slice and the raise. | | Applied in `2230ffe`. |
| `tests/test_experiment.py::test_models_and_trainers_build` | `trim` | Shapes and smoke | Drop the type checks at lines 159, 162, 165 and 166: a wrong model or loss would fail the two end-to-end runs; keep 160 and 170-178, which pin that `configs/optimizer/adamw.yaml` wires in `decay_mask`. | | Applied in `2230ffe`. |
| `tests/test_experiment.py::test_from_config_then_manual_training_loop_reopens_with_load_run` | `trim` | 3 | Drop the `config.yaml` check at line 244 and line 245: the smoke test pins both at tests/test_experiment.py:190 and :192; keep `start_step == 0` and lines 256-259, the notebook path's round trip. | | Applied in `2230ffe`. |
| `tests/test_experiment.py::test_run_create_refuses_an_existing_run_and_resume_is_explicit` | `trim` | A raise is tested when it protects a result | Drop lines 319-321: `tmp_path / "nowhere"` holds no run, so the call raises at `Run.open`'s missing-directory check (src/deep_isochron/experiment/run.py:172-176), which only reports a bad argument, and it never reaches the guard against resuming without a checkpoint that the marker names (run.py:145-147). | | Applied in `2230ffe`. |
| `tests/test_experiment_isochrons.py::test_reader_never_computes_and_writer_never_overwrites` | `trim` | A raise is tested when it protects a result | Drop lines 104-105: `load_isochrons` has no compute path, and without its raise `IsochronFoliation.load` would fail on the missing file anyway (src/deep_isochron/experiment/isochrons.py:241-248); keep 106-108, where the `FileExistsError` at isochrons.py:218-219 prevents an overwrite. | | Applied in `2230ffe`. |
| `tests/test_data.py::test_load_dtype_mismatch_is_loud` | `keep` | | The raise at dataset.py:330-334 protects a result, but the marker is wrong: without the raise, `load` returns the stored float32 through `from_xarray` (dataset.py:335). Nothing is "loaded as float64". | | Applied in `2230ffe`. |
| `tests/test_data.py::test_resolve_device_explicit_index_and_cpu_default` | `trim` | Third party | Drop test_data.py:266. `resolve_device(0)` is `jax.devices()[index]` (device.py:89-90), so it only tests JAX indexing. Keep :267, which pins the single-device and CPU branch. | | Applied in `2230ffe`. |
| `tests/test_windows.py::test_validation_windows_are_finite_deterministic_and_complete` | `trim` | Third party | Drop test_windows.py:121-122, which assert the batch sizes of grain's `.batch(4)`, not ours. The raise at :123-124 is right. | | Applied in `2230ffe`. |
| `tests/test_windows.py::test_mixed_windows_ratio_and_validation` | `trim` | Raise only reports a bad argument | Drop test_windows.py:170-172. Without the raise at elementwise.py:124-129, `split_idx` 2 or 10 gives the range `(0, 0)` or `(10, 10)`, which `windows` already rejects through `_check_range` (elementwise.py:93, common.py:29-33). So the marker's reason is false. Keep the range and ratio law at :167-169. | | Applied in `2230ffe`. |
| `tests/test_windows.py::test_window_batches_start_range_weight_and_mix` | `trim` | Raise only reports a bad argument | Drop test_windows.py:272-277. Without batched.py:102-106, a weight beside a `start_range` is not ignored: it is evaluated on `ts[lo:hi]` of that range (batched.py:125-128), so the marker's reason is false for the tested pair. Keep the marginal laws at :256-271. | | Applied in `2230ffe`. |
| `tests/test_windows.py::test_window_batches_num_steps_and_pickling` | `trim` | 3 | Drop test_windows.py:284-285. The ceil of `_run_epochs` (batched.py:36) is pinned against literals at :300-301 of the next test. Keep the pickling check at :286-288. | | Applied in `2230ffe`. |
| `tests/test_auto_codegen.py::test_write_problem_lays_down_the_files` | `trim` | 2 | Drop test_auto_codegen.py:231 and the `== auto_pars(ode)` clause at :230. `write_problem` builds those fields as `parameter_map(sym)` and `auto_pars(ode)` (codegen.py:372-373). Keep the literals. | | Applied in `2230ffe`. |
| `tests/test_auto_codegen.py::test_more_than_ten_parameters_is_not_supported_yet` | `keep` | | The raise protects a result, but the marker's reason is wrong: the block shifts (codegen.py:142-144), so nothing overlaps `PAR(11)`. | | Applied in `2230ffe`. |

### Notes of the reviewer on rows it kept

These are not verdicts. Each is the reviewer's remark on a `keep` row.

- `tests/test_registry.py::test_abstractvars_are_not_init_args` can fail only for the classes with no required constructor argument. Asserting `not type(f).__dataclass_fields__[name].init` would make it hold for every class.
- Two tests reach private names through attribute access, which `check_tests.py` does not see: `tests/test_auto_codegen.py:147-148` (`codegen._printer`, `codegen._wrap`) and `tests/test_windows.py:214, 237` (`WindowBatchSource._draw`).
- `tests/test_training.py::test_orbax_checkpointer_round_trip`: the reviewer could not establish that Orbax would misrank or fail without the `KeyError` at checkpoint.py:156-160, so that marker's reason is unverified.
- `tests/test_isochron.py::test_settings_refuse_bad_values`: the reviewer could not establish from the source that `n_periods=0` and `max_steps=0` continue silently and do not fail in AUTO.
- `tests/test_auto_env.py::test_the_python_layer_is_pinned_by_commit` checks only that the commit has 40 characters, although its docstring says it is the commit that `scripts/install_auto.sh` builds.
- `tests/test_experiment.py::test_validation_split_follows_the_mixed_sampler`: the expected value at line 215 repeats the code's `ts[split_idx]` and would be independent as a literal time.
- The isochron gap is computed twice in the source, at `src/deep_isochron/plotting/isochrons.py:190-195` and `:260-261`, and one test pins each copy.
