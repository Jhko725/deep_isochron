---
type: roadmap
status: current
updated: 2026-12-24
sources:
  - "joon"
  - "claude"
  - "Review notes of the five change documents merged on 2026-12-05"
---

# Roadmap

The current plan for `deep_isochron`. The plan comes first: the branches in the order
they are taken, the manuscript plan, the analysis items that are still open, and the
themes that Joon's reviews left open. Finished work is in the *Done* ledger at the
bottom, one row per item in chronological order, and the history is
`git log -p docs/roadmap.md`. The file is updated in the same commit as the work that
changes it. Decisions live in `docs/decisions/` and in the change documents under
`docs/changes/`.

Five reviewed branches reached `master` on 2026-12-05 through
[`2026-12-05-integration`](changes/2026-12-05-integration.md). The phases A to D and P of the earlier roadmap are
finished, and their items are rows of the ledger.

## The branches, in order

Joon set this order on 2026-12-05. The design review of `evaluation` was inserted on 2026-12-13, and the order after that review is provisional.

| # | Branch | What it does | State |
|---|---|---|---|
| 1 | `sandbox-sync` | The conventions of the `sandbox` repository, this rewrite of the roadmap, the basin of `BautinNormalForm` for $-1 < b < 0$, and the `just paper` recipe | merged on 2026-12-05 |
| 2 | `test-scope` | A rule for what a test is for, settled on 2026-12-05 and planned in [`plans/2026-12-05-test-scope.md`](plans/2026-12-05-test-scope.md), and the whole suite slimmed against it. The plotting rows of theme T1 below are resolved here | merged at `afa63ad` |
| 3 | `evaluation` | [Scientific evaluation](decisions/0021-scientific-evaluation.md) and the [guide](guides/evaluation.md) for monitoring and replay | landed on 2026-12-21 |
| 4 | `plotting-shared` | The plotting functions that the manuscript figures will use, one function for each job (theme T2) | reassessed after the design review |
| 5 | The manuscript plan | S1 to S7 below. S1 runs once the comparison that it needs is available | pending |

### Evaluation in three rounds

A model can miss the fold of a FitzHugh–Nagumo isochron even when it predicts
held-out observations well. We first measure the learned field independently
of the observations. We can then vary where those observations are collected
and compare the geometry that the model recovers. Each round has its own handoff.


| Round | Scope | Evidence of completion |
|---|---|---|
| `evaluation` | [Phase comparison](design/phase-comparison.md), [conjugacy comparisons](design/conjugacy-residuals.md), deformation, observation losses, checkpoint selection and offline replay | A restored run reproduces its monitor on analytic and stored numerical references. Disabling monitoring preserves updates and selected steps. |
| `observation-sampling` | [Observation measures](design/observation-measures.md), disjoint pools, nested subsets, timestamps, window starts, weights and coverage | Reproduce trajectories and windows, verify that sampling and validation classify starts alike and test explicit prediction weights. Automatic elapsed-time weights wait for irregular observations. |
| `evaluation-experiments` | [Isochron comparisons](design/isochron-comparison.md), reference refinement, configuration and ablations | The curve distances match the analytic cases, a truncated curve keeps its flag, and the four ablation setups are reproduced from configuration. |

Two items follow the `observation-sampling` round, and two planned experiments use
the three rounds:

- An experiment on the weight over the prediction horizon. It tests whether a weight
  that favors short horizons improves the learned vector field at the expense of the
  phase ([observation measures](design/observation-measures.md) §5.2).
- A method that estimates the transient boundary of each trajectory from data. The
  round stores one boundary per trajectory, and the estimator has its own survey. The
  choice between normalizing window weights over all windows or within each trajectory
  is built with it.
- The [equilibrium ablation](experiments/2026-12-15-equilibrium-ablation.md) and the
  [equilibrium sampling](experiments/2026-12-15-equilibrium-sampling.md) experiments,
  both planned.

Held, each with its reason:

- The redesign of `plotting/phase_portrait/` (theme T3) waits until an animation is
  needed again. The KSIAM talk has passed, and the manuscript figures are static.
- The second pass over docstrings and documents with the `clear-prose` skill waits
  until `plotting-shared` has merged, since that branch rewrites many of the
  docstrings. It is then limited to what `plotting-shared` did not touch.

## The manuscript plan (agreed 2026-12-03)

The manuscript shows what an invertible network learns of a planar oscillator's global
phase geometry, and where a diffeomorphism must fail. It is planned as a ladder of
systems, three studies of the method, and one benchmark shared with a published method.
Joon set the list on 2026-12-03, and the order below was agreed the same day.

**Why the plan changed.** Koyama & Kobayashi 2026 fit a normal form to oscillatory time
series through a learned map, which is this project's headline idea. Their method is
local and statistical, as the paper states:

- The latent model is the cubic Hopf form with two parameters (Eqs. 2–4).
- The map from the latent plane to the observations is a polynomial of degree 5 (Eq. 7,
  §4.1.2), and Remark 1 does not assume that it is invertible away from the cycle.
- The phase function is a second stage, a complex Gaussian process fitted to the
  smoothed states, and the sensitivity functions are finite differences of it
  (Eqs. 18–24).
- The amplitude $1 - r$ agrees with the isostable coordinate to leading order near the
  cycle (Appendix A).
- The test systems are the van der Pol oscillator with $\gamma \le 1$ and the
  three-dimensional Goodwin model. On Goodwin the phase similarity is 0.88 over all
  points and above 0.99 within 0.01 of the cycle (Table 7).
- The method handles observation noise up to $\sigma_y = 1$ and observations of
  dimension above two.

The manuscript therefore claims the global and geometric side:

1. **The whole basin against a reference.** The isochrons far from the cycle and their
   hairpins are compared with the AUTO foliations of O7, on the slow-fast system too.
2. **One invertible map.** The phase, the isostable coordinate and both response curves
   are derivatives of the same diffeomorphism.
3. **The choice of normal form.** A $C^1$ conjugacy preserves the eigenvalues at the
   equilibrium, the period and the Floquet exponent. Those are four numbers, and the
   Bautin form has four parameters where the cubic Hopf form has two. This argument was
   deduced in the planning chat of 2026-12-03 and is checked against the literature
   before the manuscript states it, starting from Kvalheim & Revzen 2021.
4. **What a diffeomorphism cannot represent.** Winfree's model at $a = 0$ and $a > 0$
   and the homoclinic basin give three kinds of phaseless set, each with a predicted
   failure.
5. **Regularity.** The same system is learned with $C^0$, $C^2$ and $C^\infty$ layers.

| # | Item | Needs | Done when |
|---|---|---|---|
| S1 | The fixed point. The shared analysis compares the learned equilibrium `ConjugateLatentDynamics.equilibrium` with the system's (`find_equilibrium`), and the eigenvalues of the latent normal form at the origin (`eigenvalues_origin`) with those of the physical Jacobian at the true equilibrium. Claim 3 rests on this metric, so it comes first | nothing new | a restored run reproduces both values as the training monitor logged them, on Winfree $a < 0$, whose equilibrium and eigenvalues are closed-form, and on FitzHugh–Nagumo against $0.1339 \pm 0.9163i$ (Langfield et al. 2014) |
| S2 | Dense sampling near the equilibrium. The experiment tests whether drawing more initial conditions near the unstable equilibrium improves the learned isochrons. One comparison replaces some uniformly drawn initial conditions with focused ones at a fixed total. A second adds focused initial conditions and is compared with adding the same number of uniform ones. Separate runs supply the model with the true equilibrium, its spectrum or both, to isolate the effect of each. The repelling slow manifold is studied separately if it needs another sampling method | the foliations of O7, measured coverage and matched training budgets | phase profiles along transects, directed curve distances and coverage, beside overlays of the hairpins. Scores for individual folds wait until the models resolve folds |
| S3 | Winfree $a = 0$ and $a > 0$, as predicted failures. At $a = 0$ the radial part of the conjugacy is $\rho(r) = C e^{-\alpha/r}$ near the origin, with $\alpha$ the latent growth rate there. It is a diffeomorphism of the punctured plane whose derivative vanishes at the origin, so a network whose inverse has Lipschitz bound $L$ is wrong inside a radius that shrinks like $\alpha / \ln L$. At $a > 0$ the circle $r = a$ would have to map to a point. Both statements were deduced on 2026-12-03 from the model in `systems/normal_forms/winfree.py` and are not cited results | data configs (`outside_basin=resample` for $a > 0$) | the phase error against the distance from the origin, the failure radius against the depth, Jacobian singular values, basin mismatch and coverage |
| S4 | O4, then the regularity study on the slow-fast system: `LinearSpline` ($C^0$), `CubicBSpline` ($C^2$) and a $C^\infty$ family. `MonotonicRQSpline` ($C^1$, the current default) joins only if the three show a difference worth resolving. The existing analytic bijections have fixed parameter counts (3, 5 and 4), so their capacity grows with depth alone. The $C^\infty$ family is settled in a design round of its own, which starts with a survey delivered to Joon. Candidates to survey, none verified yet: mixture-of-logistics CDF couplings, sums of sigmoids, mixtures of smooth bump functions, and a quintic B-spline ($C^4$) as one more step inside the spline family. That round also fixes what an equal compute budget means, the parameter count or the time per step | O4 and the PRC error of M, since regularity acts on derivatives | the PRC error and the phase error per class at an equal budget, with the finite-time residuals at and between the observation times, the angle and the log speed ratio of the vector fields, and both infinitesimal residuals where the derivatives exist |
| S5 | O5 and O6, then the van der Pol benchmark at $\gamma \le 1$ with the metrics of Koyama & Kobayashi 2026 (Eqs. 28–29), for a direct comparison on their own system | a van der Pol system declared as a `SymbolicODE`, with its configs | their Tables 2–4 beside this method's numbers |
| S6 | Observation noise. A modest robustness experiment, since the comparison invites the question. It reopens the dataset format (ADR-0008): where the noise is added and how the metadata records it | S5's metrics | the metrics of S5 at two or three noise levels |
| S7 | The homoclinic system that Joon named from Kuznetsov 2004 (Eq. 6.8; the locator is not re-checked here). It starts with a survey delivered to Joon: the basin, a reference for its isochrons, and how `in_basin` is decided without a closed form | a `SymbolicODE` system, basin handling (ADR-0013), cycle and AUTO configs | set by the survey |

Order: S1 → S2 → S3 → S4 → S5 → S6 → S7. The relative order of S6 and S7 is provisional.
Running the method of Koyama & Kobayashi 2026 on FitzHugh–Nagumo would be the strongest
baseline. Their code is available on request only, so whether to ask is Joon's decision.

## Analysis items that are still open

`deep_isochron.analysis` has two halves (ADR-0012). `analysis.ode` computes the
reference objects of a limit-cycle oscillator from its `AbstractODE`, and a trained
model is assessed against them. `analysis.data` computes from sampled trajectories the
quantities that automate training decisions. Each item starts with a literature survey
delivered to Joon, and the implementation follows in its own commit. The manuscript
plan places O4, O5 and O6 where an experiment first needs each, and D2 and D3 are taken
when a run asks for them.

| # | Item | Method candidates (surveyed before implementation) | Oracle / done when |
|---|---|---|---|
| O3 | `analysis.ode`: `asymptotic_phase(ode, cycle, x)` — the phase field on a grid | direct method: integrate $x$ for $n$ periods, read the phase of the cycle point it lands beside (Guckenheimer 1975's definition made numerical; Yawata et al. 2024, Fig. 8); error controlled by $\kappa$ and $n$; survey in [`design/phase-field.md`](design/phase-field.md) §2, ledger P1–P12 in §3.3 | normal forms' exact `phase` (Hopf, Bautin, Winfree); the learned-phase comparison plot. Route (a) *landed 2026-10-28* (branch `phase-field`, merged) for the fhn and fhn-easy fields: `asymptotic_phase`, `phase_grid`, the comparison cells of `prototype_analysis.ipynb`; the method of `phase-field.md` §3.1 remains O3 proper |
| O4 | `analysis.ode`: `phase_sensitivity(ode, cycle, θ)` — PRC/PSF $Z(\theta) = \nabla\Theta$ on $\gamma$ | adjoint equation, backward integration, normalization $Z \cdot F = \omega$ ($1/T$ in turns, ADR-0020) (Ermentrout & Kopell 1991; Brown et al. 2004, App. A; the "true PSF" of Yawata et al. 2024, Figs. 9/12/15); direct finite-perturbation cross-check | normal forms: $\nabla\Theta$ of the closed-form chart by autodiff; FHN: direct vs adjoint |
| O5 | `analysis.ode`: `isostable(ode, cycle, x)` — the amplitude coordinate $\Psi$ | direct: fit $d(t) \approx C e^{\kappa t}$ along the settling trajectory, normalized $\partial_r\Psi(1) = 1$; alternatively Laplace averages (Mauroy et al. 2013) | normal forms' exact `amplitude` |
| O6 | `analysis.ode`: `isostable_response(ode, cycle, θ)` — IRC/ARC $I(\theta) = \nabla\Psi$ on $\gamma$ | adjoint-type equation for the isostable gradient (Wilson & Moehlis 2016, Eqs. 9–14; Shirasaka et al. 2017; Wilson & Ermentrout 2018) | normal forms: $\nabla\Psi$ of the chart by autodiff |
| O7 | `analysis.ode.auto`: isochrons of a planar system by AUTO-07p continuation of the multi-segment two-point BVP (Langfield et al. 2014; the coworker's reproduction, `isochron2pbvp/`, read at commit `3af99f2`), on demand as an `IsochronFoliation` dataclass; the orbit from O1, the bundle and the η-continuation in AUTO; plan `claude/isochron-auto-plan-2026-10-22` (Project doc); derivation in [`design/isochrons.md`](design/isochrons.md); the saved foliation (`IsochronFoliation.load`) is the input of the comparison with the learned isochrons, which resamples the stored points as it needs | step 1 *done 2026-10-22* (`symbolic-systems`; review round 1 applied 2026-10-27): systems declared once in SymPy, normal forms through a polar template, JAX `rhs` derived, Fortran `RHS` + exact Jacobian generated and `INCLUDE`d into the generic BVP file (ADR-0016); step 2 *done 2026-10-28* (branch `auto-isochrons`, merged): the staged pipeline, dataclasses, netCDF persistence, `scripts/install_auto.sh` and the `auto` test job, [ADR-0017](decisions/0017-isochrons-by-auto-continuation.md) | generated Fortran equals the coworker's hand-written `RHS`; the generic file compiles with every planar system's includes; a gfortran driver's `RHS` vs `rhs`/`jacfwd`; AUTO orbit and the Hopf route vs O1; bundle vs O2's Floquet vectors and $w\cdot F$ constant; Bautin/Winfree isochrons vs closed-form `phase`; FitzHugh–Nagumo vs the coworker's isochrons and forward integration; bundle vs O4's $Z(\theta)$ when O4 exists |
| M | Extend shared phase, deformation and conjugacy analyses to curve distances and response functions. | Curve comparisons belong to `evaluation-experiments`. Retain O4 Fourier modes and normalization, O5–O6 amplitude and response work, and the S5 benchmark of Koyama & Kobayashi 2026, Eqs. 28–29. | Each added diagnostic can be repeated on a saved checkpoint with the same domain and weights. |
| D2 | Builders: `experiment.instantiate` (lists → tuples), `build_source` (file by generation hash, no generation), `build_window_source`/`build_loaders` (resume slice), `build_model` (`_target_` layers + keys + `flip`), `build_loss`/`build_schedule`/`build_optimizer`/`build_trainer`, `build_logger` | *done 2026-10-05* |
| D3 | `scripts/train.py`: Hydra run dir, `resolve_device`, x64, config/metadata/checkpoints in the run dir, final step always checkpointed, `resume=` continues the same stream, multirun group for wandb | *done 2026-10-05* |
| E8 | Keep the [evaluation guide](guides/evaluation.md) and verification rows current as later comparisons land. | Generate `docs/figures/` from `scripts/figures.py` once the plots module exists. | The figures reproduce the documented comparisons. |

One item of the experiment configuration is also open:

| # | Item | Done when |
|---|---|---|
| D5 | Notebook on `hydra.compose` + the builders (Joon, as Phase E runs start). 2026-10-07: the notebook's hand-rolled loop could not be reopened → `Run`/`setup`/explicit resume (branch `run-layout`, ADR-0011 §6 amended); the notebook moves onto `setup` | in progress |

## Open review themes

The reviews of the five merged branches left rows marked "To be discussed". They are
grouped here by theme. Each theme names the change documents whose *Review notes* hold
the rows, and the branch that takes it.

| # | Theme | What Joon asked | Rows in | Taken by |
|---|---|---|---|---|
| T1 | The scope of tests | Plotting tests check matplotlib, `copy.replace`, the bijections and `system.isochron` a second time. A test of `AffineCoupling` belongs in its own suite. Two tests of animation frames can be one shared test. Joon wants a rule, and an agent that evaluates a suite against it | [`2026-11-02-ksiam-animations`](changes/2026-11-02-ksiam-animations.md), [`2026-11-04-conjugacy-schematic`](changes/2026-11-04-conjugacy-schematic.md), [`2026-11-04-inn-schematics`](changes/2026-11-04-inn-schematics.md) | `test-scope`, done |
| T2 | One plotting function for each job | One function that draws a limit cycle, closing it only there (`cycle_curve` against `cycle.sample`). One function that draws trajectories, with line style and markers as arguments (`_curves` of `schematic.py`, `draw_trajectories`). One figure of a bijection written against `AbstractBijection`, in place of `coupling_warp.py`. One routine for panel limits. `resolve_colors` as a `match` statement | [`2026-11-04-conjugacy-schematic`](changes/2026-11-04-conjugacy-schematic.md), [`2026-11-04-inn-schematics`](changes/2026-11-04-inn-schematics.md) | `plotting-shared` |
| T3 | The design of `phase_portrait/` | Module globals become configuration, the fixed bottom margin among them. `_KickScene` and `_SyncScene` hold numerical results, so they get other names and absorb `_kick_scene` and `_sync_scene`. `PortraitStyle` is grouped into smaller dataclasses, and figure creation may become its method. The repeated box arithmetic of `labels.py` moves to `BBox`. `_square_figure` is renamed. The animation functions return the figure, and a helper saves an animation with the current codec as its default | [`2026-11-02-ksiam-animations`](changes/2026-11-02-ksiam-animations.md) | held |
| T4 | The training modules | The trainer uses separate observation losses and monitors. The placement of the epoch iterator in `data/windows/batched.py` remains open. | [Evaluation](changes/2026-12-13-evaluation.md) | evaluation separation complete, epoch iterator unassigned |
| T5 | Questions owed an answer | Whether `relaxed` in `test_kick_phase_shift_matches_relaxed_angles` is a phase difference. Why `test_animate_kick_raises` tests a phase outside $[0, 1)$. Whether the minus sign of `kick.py` needs to be configurable. Whether the equinox problem noted in `coupling_warp.py` is known and fixed upstream. Why `check_references.py` skips `plans/` | [`2026-11-02-ksiam-animations`](changes/2026-11-02-ksiam-animations.md), [`2026-11-04-inn-schematics`](changes/2026-11-04-inn-schematics.md), [`2026-11-25-conventions-sync`](changes/2026-11-25-conventions-sync.md) | answered on `sandbox-sync` (2026-12-05). The test of a kick phase outside $[0, 1)$ goes in `test-scope` |
| T6 | Handoffs carry the roadmap text | A grilling round writes the updated roadmap into its handoff, and the implementing session applies that text | [`2026-11-25-conventions-sync`](changes/2026-11-25-conventions-sync.md) | `sandbox-sync` |
| T7 | The polar template checks its own convention | "Maybe later improve the class so that the r convention is also explicitly checked at class construction as well?" Evaluating $\rho$ at 0 should do it, so that the convention no longer rests on a test of a raise | [`reviews/2026-12-05-test-scope`](reviews/2026-12-05-test-scope.md) | not assigned |

## Parked (with reason)

- Weights by elapsed time inside a window — deferred 2026-12-15. They equal the default
  weights on a regular grid, and no dataset with irregular times exists yet.
- A phase condition in the model, which rotates the latent plane so that a chosen point
  of the cycle has latent angle zero — deferred 2026-12-15 to a later experiment. The
  alignment already accepts a supplied offset.
- Further methods of matching the orientation of a learned phase — not built
  (2026-12-15). Every current model preserves orientation, and the existing search
  stays available by explicit request.
- Systems of dimension above two — deferred 2026-12-03. The manuscript is planar.
  Koyama & Kobayashi 2026 treat the three-dimensional Goodwin model, so the manuscript
  states the restriction.
- `MonotonicRQSpline` ($C^1$) in the regularity study (S4) — left out 2026-12-03 until
  the $C^0$, $C^2$ and $C^\infty$ runs show a difference that a fourth class would
  resolve.
- `analysis.Cycle` as the shared abstraction of both halves (ADR-0012 §1, E1) — kept as
  implemented, not extended (2026-10-15): abstractions are decided after the `analysis.ode`
  functions exist, from what they actually share.
- Optimistix for `radius_from_isostable` (and other hand-rolled solves) — dropped for now
  (review round 3, 2026-10-04): the bracketed Newton with its implicit-function JVP is
  tested and small; revisit if a second root solve appears or the dependency is needed
  elsewhere.
- `TimeSeriesDataSource` as an `eqx.Module` instead of a frozen dataclass — pending
  Joon's call (review round 2); no technical gain identified (it is an I/O object never
  passed through a JAX transform), uniformity is the argument for.

- Reinstating `InvertibleLinear` — resolved 2026-10-05: `BiLipschitzLinear`'s slowness was
  `expm` (ADR-0010); with Cayley transforms it is loop-free, so there is no speed case for
  the unconstrained layer. It was markedly cheaper to evaluate, and `det W` crossing zero was
  never observed in practice; the price would be one test-exception group
  (`ORIENTATION_NOT_GUARANTEED`) coming back.
- Phase-autoencoder baseline refinements — batch normalization in the MLPs, the paper's
  once-and-for-all weight switch and per-epoch `α_k` (Phase C's trainer owns schedules),
  input standardization, the FHN cycle for `OnCycleGaussian` (needs the numerical limit
  cycle of Phase E) — when the baseline is run for the paper.
- Grouping the scalar bijections (`affine.py`, `analytic.py`, `splines/`, `OffsetedBijection`)
  under one subpackage — cosmetic; when the vocabulary stops growing.

- Initialization-strategy enum on `AbstractBijection` — only if training dynamics call for it
  (identity-at-init is universal; `BiLipschitzLinear.init="rotation"` is the one opt-in).
- Merging `ScalarChain` back into `SequentialINN` — only if the overlap grows.
- `_Shifted` as a mixin rather than a base — not worth the effort now.
- `at_zero` as a declared attribute on `Constraint` — not uniform (`Widths` maps 0 to a vector;
  `Free`/`Arcsinh` to 0); `is_constrained` covers the checkable half of the contract.

## Done

| When | Branch | What | Record |
|---|---|---|---|
| 2026-09-30 | `splines-refactor` | `AbstractSpline`; `CubicBSpline` ported; `LinearSpline`; RQ-spline bug fixes; `BijectionFactory` removed; first Hypothesis suite; change-document convention | `docs/changes/2026-09-30-splines-refactor.md` |
| 2026-10-01 | `scalar-param-refactor` | `raw`/`constrain` contract (ADR-0001/0002); declared `smoothness` (ADR-0003); `AbstractVar` as static `init=False` fields (ADR-0004); constraint primitives (ADR-0005); `ScalarChain`; `CouplingFlow` with pluggable conditioner; `PolarCouplingFlow`; circular spline as exact rotation; `InvertibleLinear` rotation init; `BiLipschitzLinear._s` vector; 303-test suite; `ty` clean on the invertible package | `docs/changes/2026-10-01-scalar-param-refactor.md`, ADRs 0001–0005 |
| 2026-10-02 | `invertible-cleanup` | A1: `Shift`/`Affine` scalar templates; `AffineCoupling`/`ResidualCoupling` as `CouplingFlow` factories (the latter now identity at init) | `docs/changes/2026-10-02-invertible-cleanup.md` |
| 2026-10-02 | `invertible-cleanup` | A2–A4: `BiLipschitzLinear` identity at init (`init="rotation"` opt-in), raw leaves + `LinearParams`; `InvertibleLinear` removed — identity-at-init and orientation are universal laws, `IDENTITY_AT_INIT`/`ORIENTATION_NOT_GUARANTEED` deleted | `docs/changes/2026-10-02-invertible-cleanup.md` |
| 2026-10-02 | `invertible-cleanup` | A5–A7: `AbstractScalarBijection` implementation checklist; ADR-0006 + `docs/design/cubic-bspline.md` (corrects the inverse error-bound claim); `docs/architecture.md` | `docs/changes/2026-10-02-invertible-cleanup.md` |
| 2026-10-02 | `invertible-cleanup` | A8–A9: `systems/` on ADR-0004; all `ty: ignore`s gone (`cast`s at the optax/orbax boundaries); `training` import bug, empty-loader crash and `HopfLatentDynamics` call fixed; `matplotlib` → dev group | `docs/changes/2026-10-02-invertible-cleanup.md` |
| 2026-10-02 | `data-generation` | B1–B7: `AbstractODE.flow` + `SolverConfig`; `AbstractNormalForm` (closed-form phase, isostable, isochrons, chart); flow strategies (cartesian / polar / `r²`); Hopf/Bautin rewritten on two rates with constrained leaves; `HopfLatentDynamics` deleted; xarray/netCDF `TimeSeriesDataSource` + `DatasetMetadata`; `generate` with loud failures and `config_hash`; `split_time`/`split_trajectories`; `weighted_windows` + `mixed_split`; `scripts/generate_data.py` + configs; `test_systems.py`, `test_data.py` | `docs/changes/2026-10-02-data-generation.md`, ADR-0007/0008 |
| 2026-10-03 | `data-generation` | B8: review round 1 — `flow -> Solution`; `integration` naming; `normal_forms/` subpackage; `params()`; `GreaterThan`; tests split, Langfield et al. cited (FHN equilibrium, eigenvalues, period) | `docs/changes/2026-10-02-data-generation.md` |
| 2026-10-03 | `data-generation` | B9: whole-trajectory `TimeSeriesDataSource` (frozen dataclass); `RandomWindow`/`WeightedWindow` grain transforms, `windows`, `mixed_windows`; grouped `DatasetMetadata` (`system/sampling/grid/solve/provenance/extra`); dict batches | `docs/changes/2026-10-02-data-generation.md`, ADR-0008 |
| 2026-10-03 | `data-generation` | B10–B11: `docs/design/normal-forms.md` agreed; normal forms reimplemented against its §9 (`log_growth_rate_sq`/`angular_rate_sq` hooks, public API in `r`, `κ = ρ'(1)`, `∂ᵣΨ(1) = 1`, `eigenvalues_origin`, `to/from_phase_amplitude` with a differentiable root solve, `ClosedFormIntegration`); `test_normal_forms.py` per §10 | `docs/changes/2026-10-02-data-generation.md`, `docs/design/normal-forms.md`, ADR-0007 |
| 2026-10-03 | `data-generation` | B12: Yawata et al. phase-autoencoder baseline — `PhaseAmplitudeLatentDynamics`, `PhaseAmplitudeAutoencoder` (`phase`, `phase_sensitivity`), `PhaseAutoencoderLoss`, `OnCycleGaussian`; `LinearLatentDynamics` removed; `tests/test_baseline.py` | `docs/changes/2026-10-02-data-generation.md`, `docs/design/normal-forms.md` §5.3 |
| 2026-10-04 | `data-generation` | Review round 3: `to_polar`/`from_polar`; `_log_growth_rate_sq`/`_angular_rate_sq`; `default_integration = "closed_form"`; `tests/helpers.SOLVERS` (Tsit5); `categorical`; `AbstractPhaseAmplitudeModel` protocol implemented by both models; design-doc inline math unwrapped; OKF-style frontmatter + `docs/index.md` | `docs/changes/2026-10-02-data-generation.md` |
| 2026-10-04 | `data-generation` | Review round 4: design-document math made GitHub-safe (standalone `$$` blocks; no backslash-punctuation escapes, `*`, `\\` or emphasis-forming `_` inside inline math) with `scripts/check_md_math.py`; Done ledger chronological; ty-unreachable asserts fixed | `docs/changes/2026-10-02-data-generation.md` |
| 2026-10-04 | `trainer` | C1–C6: `Trainer`/`TrainerState` with injected `Logger`/`Checkpointer` and `DelayedLogger`; `AbstractLoss` weighted terms + building blocks; schedules (`Constant`, `StepSchedule`, `ThresholdSwitch`) in the state; `Evaluator`; `OrbaxCheckpointer` (whole state, resume); `test_training.py`; `scripts/training/` deleted | `docs/changes/2026-10-04-trainer.md`, ADR-0009 |
| 2026-10-04 | `trainer` | Review round 1: loader-side transfer (`data.to_device`), `validation_windows` + `Evaluator` over a finite dataset with streamed statistics, logger/checkpointer context managers, loss `terms`/`aux` split, typed schedule state, `circular_std` rationale, American English | `docs/changes/2026-10-04-trainer.md`, ADR-0009 |
| 2026-10-05 | `trainer` | Review round 2: `Logger`/`Checkpointer` base classes; grain single-reader rule (`single_threaded`, `to_device(dataset, device)`); lazy `_shift` (no JAX at import); `scripts/bench_dataloader.py` redesigned; C7 closed on V100 numbers (`to_device`; `mp_prefetch` rejected; no state commit) | `docs/changes/2026-10-04-trainer.md`, ADR-0009 |
| 2026-10-05 | `trainer` | C8: `BiLipschitzLinear` rotations by Cayley transform instead of `expm` — the V100 step's ≈ 1 700 per-step conditionals (device-to-host round trips) removed; `cayley`, two tests, ADR-0010 | `docs/changes/2026-10-04-trainer.md`, ADR-0010 |
| 2026-10-05 | `trainer` | C9: `WindowBatchSource` / `window_batches` / `mixed_window_batches` — batched window source for training runs (epochs of every window once, one gather per batch, finite loader); `Trainer.train(num_steps=None)`; `resolve_device`; ADR-0008 Decision 3 | `docs/changes/2026-10-04-trainer.md`, ADR-0008 |
| 2026-10-05 | `experiment-config` | D1–D4, D6–D8: `configs/train.yaml` and groups; `deep_isochron.experiment` (`instantiate`, builders, `run.train`/`load_run`/`load_model`); `scripts/train.py`; forced final checkpoint; `generation_metadata`; CI workflow; benchmark on configs; `circular_rq` test domain fixed; ADR-0011 | `docs/changes/2026-10-05-experiment-config.md`, ADR-0011 |
| 2026-10-06 | `analysis` | E1: `analysis.Cycle` (Fourier closed curve in a phase uniform in time) and `analysis.data.estimate_cycle` (tails, polar protophase, Kralemann PTP, regression period, self-consistency check); literature survey in `docs/design/analysis.md` §1; ADR-0012; `tests/test_analysis.py` | `docs/changes/2026-10-06-analysis.md`, ADR-0012 |
| 2026-10-07 | `run-layout` | `experiment.Run` (the run directory; `create` refuses an existing run, `resume` explicit with recorded config changes), `setup(cfg, run_dir) -> Experiment`, `train = setup().train()`, `load_run(template=)` for configless models, `build_evaluator`, `build_logger(wandb_run=)`, `load_or_generate_source`; ADR-0011 §6 amended | `docs/changes/2026-10-07-run-layout.md`, ADR-0011 |
| 2026-10-08 | `normal-forms-basin` | Normal forms take their data in `r` on a declared basin (`basin_radii`, `in_basin`, `nan` outside); evenness is the `AbstractEvenNormalForm` subfamily (Hopf, Bautin); `WinfreeNormalForm` (Langfield et al. 2025, §4.1, closed-form isochrons, phaseless disk; `a = 0` allowed); `generate(outside_basin=error\|resample)`; design document §3.3/§9 amended; ADR-0013 | `docs/changes/2026-10-08-normal-forms-basin.md`, ADR-0013 |
| 2026-10-15 | `ci-ty` | CI green against the latest ty: five `num_params` properties → ADR-0004 fields, template `raw` keeps the base annotation; `uvx ty@latest` in CI by choice, ty in the dev group; ADR-0004 amended | `docs/changes/2026-10-15-ci-ty.md`, ADR-0004 |
| 2026-10-18 | `analysis` | O1: `analysis.ode` — `Hyperplane`, `PoincareMap` (first-return map: `__call__`, `iterate`, `fixed_point`, `jacobian`; `direction`, `reverse_time`), `multiple_shooting` (LM, AD Jacobians, coarsening), `limit_cycle` → `LimitCycle`; `NotConvergedError`; `SolverConfig.with_adjoint`; `tests/helpers.LevelSetCycle` (Guckenheimer–Meloon orbit, Cassini oval); design document §2; ADR-0014 | `docs/changes/2026-10-06-analysis.md`, ADR-0014, `docs/design/analysis.md` §2 |
| 2026-10-20 | `analysis` | O2: `analysis.ode.floquet` — `floquet(cycle, method=)` by the seeded periodic Schur chain (`segment_jacobians`, `periodic_schur`), the explicit `monodromy` and Liouville's `divergence_integral`, `return_map_multiplier`; `LimitCycle`/`FixedPoint` promoted to `eqx.Module`s carrying `ode` and `config`, `sample(n)`/`orientation()`, `f(cycle)` signatures; stage kernels jitted; design document §3; ADR-0015 | `docs/changes/2026-10-06-analysis.md`, ADR-0015, `docs/design/analysis.md` §3 |
| 2026-10-22 | `symbolic-systems` | O7 step 1: `systems.symbolic` — `SymbolicODE`, `AbstractSymbolicODE._symbolic_template` with `rhs`/`params()` derived (sympy2jax, compiled per class in `__init_subclass__`); FHN and HH as templates; normal forms' defining data as `_symbolic_rates[_sq]` with the JAX hooks derived and `symbolic()`; `analysis.ode.auto.codegen` (`write_problem`, `Idx`, `rhs.inc`/`indices.inc`/`c.<name>`) and the generic `isochron_multiseg.f90` with named slots; `tests/test_symbolic.py`, `tests/test_auto_codegen.py` (golden file; `f2py` test when gfortran is present); ADR-0016; ADR-0007 amended | `docs/changes/2026-10-22-symbolic-systems.md`, ADR-0016, ADR-0007 |
| 2026-10-26 | `prose` | P0: ADR-0018 (map/contract docstrings, one bibliography); `docs/coding-standards.md` § Docstrings and § References; `docs/references.md` with every in-text citation normalized to `(Key, locator)` and the five per-document reference lists removed; `scripts/check_references.py` in `prek` and CI; ruff `D100`–`D103` with the frontier in `per-file-ignores` | `docs/changes/2026-10-26-prose.md`, ADR-0018 |
| 2026-10-26 | `prose` | P1: docstrings of `systems/` and `analysis/ode/auto/` revised to the map/contract split, 30 missing public docstrings written, module docstrings cut to pointers at `normal-forms.md` and ADR-0013/0016; ruff `D` on for both directories | `docs/changes/2026-10-26-prose.md` |
| 2026-10-26 | `prose` | P2: docstrings of `analysis/` revised; `floquet.py`'s 70-line and `poincare.py`'s 57-line module docstrings become maps with pointers at ADR-0014/0015 and `analysis.md` §2–3; 8 missing public docstrings written; `Hairer et al. 1993` added to the bibliography; ruff `D` on for `analysis/` | `docs/changes/2026-10-26-prose.md` |
| 2026-10-26 | `prose` | P3: docstrings of `data/`, `training/`, `experiment/` revised, 72 missing public docstrings written; the 64 inline `**Returns:**`/`**Raises:**` headers from P1–P2 put on their own line as diffrax writes them, and the form written into the standard; `CLAUDE.md` gains the review-row rule; ruff `D` on for the three packages | `docs/changes/2026-10-26-prose.md` |
| 2026-10-26 | `prose` | P4: docstrings of `model/`, `plotting/`, `utils/` revised, 120 missing public docstrings written; the 13 numbered reference entries of `model/invertible/` replaced by bibliography keys, three entries added; ruff `D` on for the three packages, `tests/**` the last exemption | `docs/changes/2026-10-26-prose.md` |
| 2026-10-27 | `prose` | P4b: the 66 inline docstring headers left after P3 fixed and `scripts/check_docstring_headers.py` added to `prek` and CI; `src/Isochron2PBVP` excluded from ruff and ty, which is what failed CI on `master` | `docs/changes/2026-10-26-prose.md` |
| 2026-10-27 | `prose` | P6: the 17 ADRs, `architecture.md`, `coding-standards.md` and four design documents revised under the prose rules with citations, equations, numbers and cross-references held fixed by a mechanical comparison; ADR-0018's drifted-forms example restored and its wrong claim about ADR-0015 corrected; P5 (`tests/`) and P7 (`normal-forms.md`) remain | `docs/changes/2026-10-26-prose.md` |
| 2026-10-27 | `prose` | P5 and P7: docstrings for every test and script (`D` on everywhere but notebooks and `src/Isochron2PBVP`); `normal-forms.md` revised with every equation and citation unchanged; the architecture map brought up to the tree; ADR-0015's Sources folded into `sources:`. Phase P complete | `docs/changes/2026-10-26-prose.md` |
| 2026-10-27 | `prose` | P8: ADR-0019 fixes the ADR format (Motivation with evidence, Forces, the current design in Decision, superseded designs in Alternatives rejected, a dated History) and `check_references.py` checks relative links; the 17 ADRs restructured, every motivation sourced, every amendment folded into the main text | `docs/changes/2026-10-26-prose.md` |
| 2026-10-27 | `prose` | P9: review closed; the dead `deep-isochron` script entry deleted; ADR-0018 and ADR-0019 verified; the index and architecture summaries of ADR-0012 and ADR-0014 brought to the current design; Open issues reduced to the bibliography's unverified DOIs and the first CI run | `docs/changes/2026-10-26-prose.md` |
| 2026-10-27 | `symbolic-systems` | O7 step 1, review round 1: normal forms write `_symbolic_template_polar` (a `SymbolicODE` in `(r, θ)`) and subclass `AbstractSymbolicODE`; θ-independence, the factor `r` and even-family membership checked at class creation; one `_compile` extension point behind the `ABCMeta` rule; `CompiledExpressions.from_expressions`; `SupportsSymbolic`, the `_symbolic_rates[_sq]` hooks and three hand-written `params()` removed; ADR-0016 and ADR-0013 rewritten | `docs/changes/2026-10-22-symbolic-systems.md`, ADR-0016, ADR-0013 |
| 2026-10-27 | `auto-isochrons` | O7 step 2, Step A: `docs/design/isochrons.md` (the published method, the coworker's run by run, ours; decisions D1–D9); the bundle integrates the adjoint equation $-A^{\mathsf T}w$ (the coworker's $+A^{\mathsf T}$ found no branch point on the normal forms); `indices.inc` one slot per line; `_wrap` cuts only at blanks; the f2py test replaced by a gfortran driver and a compile test of the generic file; gfortran in the CI `slow` job | `docs/changes/2026-10-27-auto-isochrons.md`, `docs/design/isochrons.md` |
| 2026-10-27 | `auto-isochrons` | O7 step 2, Step B: AUTO-07p's Python layer as the locked dependency group `auto` (git, commit `44cc1c4`, in `dev`); `scripts/install_auto.sh` builds the Fortran tree at the same commit; `analysis/ode/auto/_env.py` (`load_auto`, the only importer of AUTO); `tests/test_auto_env.py` with the FitzHugh–Nagumo Hopf point through AUTO; the CI `auto` job; `docs/auto.md` | `docs/changes/2026-10-27-auto-isochrons.md`, `docs/auto.md` |
| 2026-10-27 | `auto-isochrons` | O7 step 2, Steps C–D: `isochron_foliation` runs the four AUTO stages per phase in a spawn pool and returns an `IsochronFoliation` (netCDF `save`/`load`, the load checked against the cycle); `plot_isochrons`; the adjoint bundle branches at multiplier 1 on FitzHugh–Nagumo, Hopf, Bautin and Winfree; FitzHugh–Nagumo isochrons 26, 51 and 100 reproduce the coworker's within `TOL["isochron_curve"]` both ways; `src/Isochron2PBVP` deleted |
| 2026-10-28 | `auto-isochrons` | O7 step 2, Step B′ (review of Steps A–B, R1–R3): `just` as the task runner (`justfile`; `rust-just` and `prek` in the `dev` group) and CI's three jobs as recipe calls; `_env` locates AUTO only through the environment; `prek.toml` excludes the coworker's files and the golden data; `docs/auto.md` corrected (`uv sync` keeps AUTO) and extended for clusters; the README; acknowledgment of Andrus Giraldo | `docs/changes/2026-10-27-auto-isochrons.md`, `docs/auto.md`, `README.md` |
| 2026-10-28 | `auto-isochrons` | O7 step 2, Step C begins: O1's `reanchor(cycle, point)` moves the phase origin to the orbit point nearest `point` (Newton in time, then the shooting polish on the flow-normal section there); `find_limit_cycle`'s guards shared as `_check_shooting` | `docs/changes/2026-10-27-auto-isochrons.md` |
| 2026-10-28 | `auto-isochrons` | O7 step 2, Step E: the oracles of `design/isochrons.md` §8 (stages 1–3 vs O1's flow and O2's Floquet vectors on four systems; the Hopf route; Bautin and Winfree vs their closed-form phase; forward integration), [ADR-0017](decisions/0017-isochrons-by-auto-continuation.md), ruff `W605`; after Joon's cluster runs, AUTO on one thread, phase π, pool workers on the CPU; a four-phase FitzHugh–Nagumo foliation in 1208 s on one worker, 700 s on two |
| 2026-10-28 | `auto-isochrons` | O7: `scripts/compute_isochrons.py` with `configs/isochrons/{fhn,fhn-easy}` composing their data configs, `experiment.compute_isochrons` / `load_isochrons`, Hydra's submitit launcher (`slurm` group, `configs/hydra/launcher/slurm.yaml`), `Isochron.resample`; `box_scale` default 2.5; a stage-4 sweep (five periods for the reach, 30 mesh intervals per period as good as 60) |
| 2026-10-29 | `docs-layout` | P9: `docs/guides/{auto07p,isochrons,experiments}.md` (from `docs/auto.md` and the notebook block of `scripts/README.md`); `docs/document-conventions.md` holds what each document kind is for, frontmatter and status, the change-document and ADR forms, references and the Markdown rules; `design/analysis.md` split into `cycle-estimation.md`, `limit-cycle.md`, `floquet.md`, `phase-field.md`; `scripts/checks/` and `scripts/diagnostics/`; `CLAUDE.md` cut to 50 lines; `check_docstrings.py` requires a docstring on every private function under `src/` and bounds a module at 600 lines; `check_references.py` reads `README.md`; `.DS_Store` untracked and ignored |
| 2026-10-29 | `docs-layout` | Design-document format (Q1–Q8): `document-conventions.md` § Design documents names three kinds and fixes the six-section skeleton of a method document (problem, what exists, method, exact and approximated, oracles, limits); the five method documents renumbered to it, `isochrons.md` and `normal-forms.md` without their retired Decisions sections (D2–D4, D6 into ADR-0017); provenance labels `[cited]`/`[cited via X]`/`[deduced]` in one form, refused in italics by `check_references.py` |
| 2026-10-29 | `isochron2pbvp` | The coworker's AUTO-07p reproduction restored from his last commit `d3edbfe` (without the `.DS_Store` files) as `isochron2pbvp/`, a project of its own beside the package, under his conventions and with its own README, so that he can iterate on it in this repository; `prek`, ruff, `codespell` and `check_spelling.py` stop at its edge; the documents that said `src/Isochron2PBVP` was removed now name the project and keep the links pinned at `3af99f2` |
| 2026-10-29 | `merge-conflict-check` | `prek`'s `check-merge-conflict --assume-in-merge` refuses a file with a conflict marker, in or out of a merge, after `84438de` carried four into master; the rule against amending a pushed commit goes to the `code-conventions` skill |
| 2026-10-29 | `plotting` | The notebook's comparison helpers into the library (grilling round of 2026-10-29): `AbstractPhaseAmplitudeModel.latent_radius` and `isochron`, `ConjugateLatentDynamics.equilibrium`; `analysis/model.py` with `phase_origin`; `analysis.ode.find_equilibrium` (Optimistix); `Isochron.log_polar` and `hairpins`; `training.evaluation.align_phases` (item M's aligned phase error); `plotting/isochrons.py` rewritten as `plot_phase_field`, `plot_phase_comparison`, `plot_isochron_match`, `plot_isochron_hairpins` (`plot_isochrons` deleted), `colored_curve` in `style.py`; `configs/phase_field/` restored as its own group; `prototype_analysis.ipynb` on the library calls; smoke tests per figure |
| 2026-10-29 | `plotting` | Review round: `latent_radius` renamed `isochron_coordinate` (the contract docstring states the law and the two normalizations), `phase_origin` renamed `phase_offset` returning `(offset, sense)`; the container rule written down (`coding-standards.md` § Containers, ADR-0012 History): `ShootingResult`, `ShootingArgs`, `PeriodicSchur` (fields now `R, Q, signs`) are `eqx.Module`s, `FixedPointIteration`, `AutoSolution`, `AutoHandle`, `Idx`, `SymbolicODE`, `CompiledExpressions` frozen dataclasses, `PhaseAlignment.residual` NumPy, the `raw` of `ScalarChain` and `OffsetedBijection` a `None` leaf rather than static; `scripts/checks/check_containers.py` in `prek` |
| 2026-10-30 | `phase-turns` | ADR-0020: every phase a fraction of the period in $[0, 1)$, increasing with time on every system; angles only where the quantity is one, with the $2\pi$ at named seams (`to_phase_amplitude`/`from_phase_amplitude`, `limit_cycle`, `isochron`, the autoencoder's three seams, `Cycle`'s series); `wrap_phase` to $[0, 1)$ and `phase_difference` in $(-\tfrac12, \tfrac12]$ (array API, overloaded, broadcastable); `asymptotic_phase`, `phase_offset`, `phase_sense`, stage 3's $\tau_2 = (1 - \Theta)T$, `circular_std` and `align_phases` in turns; saved foliations carry `units = "turns"` and `load` refuses a file without it; the hashes repinned; `period()` positive (`floquet_multiplier` fixed for clockwise forms); `wrap_angle` deleted for lack of a caller; the CI `checks` job with JAX's compilation cache and the `ci` profile at 100 examples | `docs/changes/2026-10-30-phase-turns.md`, ADR-0020 |
| 2026-10-30 | `auto-docs` | The coworker's questions answered in `docs/guides/auto-pipeline.md`: the four generated files, the `PAR` slot table beside his numbering, the base constants file, how a run is made (the file first, keywords on top), `NTST`'s two sources, what each stage passes, a glossary of the constants with the manual's sections, inspecting a run; `EPSL`, `EPSU`, `EPSS` as `IsochronSettings` fields through `AutoTolerances` into the constants file (hashes `fhn` `1d0ffe43`, `fhn-easy` `defa5f18`; $10^{-12}$ measured at three times the steps); `scripts/diagnostics/dump_auto_problem.py`; a failed session keeps its directory, named in `IsochronFailure.workdir`; the guide's two tables derived by tests | `docs/changes/2026-10-30-auto-docs.md` |
| 2026-11-02 | `deformation-plots` | The deformation figures (grilling rounds of 2026-10-30 to 2026-11-02): `plotting/deformation/` — `Sheet` (an `eqx.Module`: mesh, sub-quad fill nodes, polylines, circles, trajectories, extra curves; `map` through any map of the plane), `stage_sheets`/`stage_maps`/`stage_labels`, `cell_jacobians`; `CellMetric` with `AREA` (log\|det J\|) and `ANISOTROPY`; `SheetStyle`; `draw_sheet`, `plot_deformation` (domain \| image), `plot_deformation_strip`, `animate_deformation` (flipbook, MP4 at 24 fps via the `video` extra); `clipped_norm`, `set_limits`, `add_colorbar` shared. The first round's shoelace area went negative on the FHN model and was replaced by the Jacobian at the cell center; `inverse=True` plays the forward sequence backward | `docs/changes/2026-10-30-deformation-plots.md` |
| 2026-11-03 | `ksiam-animations` | Two animations of a known oscillator for the KSIAM talk (grilling and review rounds of 2026-11-02 to 2026-11-03): `plotting/phase_portrait/` — `PortraitStyle`; `animate_kick` (a point on the Bautin cycle and its copies kicked ±x, Δφ = ±0.146 labeled per copy, colored by sign, pinned by an oracle against the angles twelve periods on); `animate_isochron_sync` (points seeded on two isochrons that turn with the cycle, falling onto two waveforms; φ labels placed clear of the curves); both draw under the caller's `configure_rcparams`, with equal-height panels, a boxed clock and pauses at the key instants; `ksiam_animations.ipynb` writes the GIFs, MP4s and strips. The module became a subpackage at the 600-line limit | `docs/changes/2026-11-02-ksiam-animations.md` |
| 2026-11-04 | `inn-schematics` | The two INN schematics of KSIAM slides 9a and 9b (grilling and four review rounds of 2026-11-04): `plotting/schematic_layers.py` (hand-set layers through the real classes: a `BiLipschitzLinear`, an affine coupling nonlinear in x₁, a spline coupling built from a knot layout with a band that moves with x₁ and a pinch; Bautin trajectories scaled into a box); `plotting/coupling_warp.py` (`plot_coupling_warps`, 2 × 3: warp above, image of the grid below, for none | affine | spline, every grid panel clipped to the box); `plotting/inn_stack.py` (`plot_inn_stack`: six blocks with `H`/`H⁻¹` arrows, before/after insets framed in the block color); `draw_trajectories` factored out of `draw_sheet`; `ksiam_schematics.ipynb` renders both. No ADR | `docs/changes/2026-11-04-inn-schematics.md` |
| 2026-11-25 | `conventions-sync` | The handoff of the round committed under `docs/plans/`; the branch is cut from `inn-schematics` and brings the repository up to the conventions of `UniversalForceReconstruction` at `b9e4cc3`. |
| 2026-11-25 | `conventions-sync` | The rounds check: `scripts/checks/markdown.py` and UFR's `check_changes.py`, with the `base` field for a stacked branch and the 24 earlier change documents skipped by name; `pyyaml` declared; CI fetches the full history. |
| 2026-11-25 | `conventions-sync` | The change document in review rounds; § Change documents and § Plans of `document-conventions.md`; the implementer fills rows of the open round. |
| 2026-11-25 | `conventions-sync` | `.claude/rules/` (working rules, Python, notebooks), `.claude/settings.json` and the hooks `block_history_rewrite.py` and `block_push.py`; the implementer agent starts no subagent and does not push. |
| 2026-11-25 | `conventions-sync` | `check_md_math.py` and `check_references.py` on the Markdown reader, with `docs/plans/` skipped as `docs/changes/` is; `check_docstrings.py` refuses a docstring that opens with a plan label. |
| 2026-11-25 | `conventions-sync` | Ruff's `C901` at 8: `Trainer.train`, `Evaluator.__call__`, `WindowBatchSource.__init__`, `schematic_spline_coupling`, two functions of `bench_dataloader.py`, `find_nan.main` and `check_changes.problems` split, with their output unchanged. |
| 2026-11-25 | `conventions-sync` | `check_dependencies.py` and `tests/test_imports.py`; `omegaconf`, `optimistix`, `pillow`, `scipy` and `absl-py` declared. |
| 2026-11-25 | `conventions-sync` | `check_docs.py`: closed vocabularies, required headings, the index, the ledger, the module map with the fenced tree, superseded ADRs, unconfirmed decisions. |
| 2026-11-25 | `conventions-sync` | The documents pass `check_docs.py`: statuses of 24 change documents, 11 ADRs and 3 design documents normalized, a `kind` on every design document, the index's decision table split; the check wired as a hook, and `just pending`. |
| 2026-11-25 | `conventions-sync` | `check_handoff.py`, run by hand, with `tests/test_checks.py`. |
| 2026-11-25 | `conventions-sync` | `scripts/docs/generate_references.py` and `just references`, with an explicit `key` field for software and documentation entries. |
| 2026-11-25 | `conventions-sync` | `docs/references.bib`, the 118 entries checked against CrossRef, and `docs/references.md` generated from it. |
| 2026-11-25 | `conventions-sync` | `check_references.py` resolves keys against `references.bib` and fails on a hand edit of the page. |
| 2026-11-25 | `conventions-sync` | The documents: `CLAUDE.md` on `.claude/rules/`, rounds, the lock file and history rewrites; `coding-standards.md`; `glossary.md`, `verification.md` and `findings.md`; the architecture's `scripts/` tree. |
| 2026-12-05 | `integration` | The five reviewed branches merged into one branch for `master`: `ksiam-animations`, `conjugacy-schematic`, `inn-schematics`, `conventions-sync` and `manuscript-plan`, with `resolve_colors` as the one color helper. |
| 2026-12-05 | `sandbox-sync` | The roadmap body rewritten with the plan first: the branches in order, the manuscript plan, the open analysis items and the open review themes T1 to T6. |
| 2026-12-05 | `sandbox-sync` | `BautinNormalForm.basin_radii` ends the basin at the outer repelling cycle for $-1 < b < 0$. |
| 2026-12-05 | `sandbox-sync` | `just paper` moves the manuscript submodule to the newest commit of its remote. |
| 2026-12-05 | `sandbox-sync` | Four conventions of `sandbox`: a commit is Claude's by author or trailer, paper records and experiment reports as document types, `just setup` and `findings.md` at the session start, and the roadmap text in a handoff. |
| 2026-12-05 | `sandbox-sync` | The questions of theme T5 answered: `MINUS` inlined, the equinox `__name__` problem traced to its cause (finding 2), and the kick test on `phase_difference`. |
| 2026-12-11 | `test-scope` | The rule for what a test is for: `docs/coding-standards.md` § Tests, `.claude/rules/python.md`, and the agent `test-reviewer`. |
| 2026-12-11 | `test-scope` | The suite slimmed against the rule: 305 tests in 8,326 lines, from 368 in 9,706, and the quick tier at `dev` in 345 s, where the suite of `3fc18c0` takes 576 s on the same machine (627 s in the plan's baseline). |
| 2026-12-11 | `test-scope` | `check_tests.py`: the `protects` marker on every test of a raise, and no private import outside `PRIVATE_IMPORTS`. |
| 2026-12-13 | `evaluation` | Drafted the evaluation decision and four mathematical designs for review. |
| 2026-12-21 | `evaluation` | Training and evaluation share prediction errors over the subsequent observations. Reconstruction keeps the initial observation. |
| 2026-12-21 | `evaluation` | Phase alignment, phase comparison and transects share the same phase convention and report coverage. |
| 2026-12-21 | `evaluation` | Model capabilities, deformation diagnostics and verification of the FitzHugh–Nagumo period and Floquet exponent. |
| 2026-12-21 | `evaluation` | Flow, field, transport and invariant comparisons test the learned change of coordinates. |
| 2026-12-21 | `evaluation` | Validation separates losses on observations from scientific monitors and records independent reference identities. |
| 2026-12-21 | `evaluation` | Mean and final prediction errors each select the earliest minimum by default. Resuming keeps the criteria fixed. Replay and monitor independence were checked on analytic and stored numerical references. |
| 2026-12-21 | `evaluation` | Training, plots and the evaluation guide use the shared comparisons. ADR-0021 records the decision. |
| 2026-12-24 | `evaluation` | Map arrays over shared domains and carry explicit support. |
| 2026-12-24 | `evaluation` | Score prediction horizons separately from reconstruction. |
| 2026-12-24 | `evaluation` | Separate circular alignment and signed amplitude fits. |
| 2026-12-24 | `evaluation` | Align model phases and interpolate isolated crossings in physical distance. |
| 2026-12-24 | `evaluation` | Separate signed lag prediction from field and transport residuals. |
| 2026-12-24 | `evaluation` | Separate intrinsic invariants and require signed rotation data. |
| 2026-12-24 | `evaluation` | Build and verify independent version 3 phase archives. |
| 2026-12-24 | `evaluation` | Coordinate observation losses and independent numerical monitors. |
| 2026-12-24 | `evaluation` | Forward explicit validation events and migrate diagnostic keys. |
| 2026-12-24 | `evaluation` | Guard compiled updates and retain earliest best and periodic checkpoints. |
| 2026-12-24 | `evaluation` | Integrate replay and preserve phase derivatives at rounding seams. |
| 2026-12-24 | `evaluation` | Record full evaluation checks and prepare Round 4 for review. |
| 2026-12-24 | `evaluation` | Match Round 4 to the published commits, describe each file and keep blank rows from closing the review on bundle replay. |
| 2026-12-24 | `evaluation` | Ignore rows with two empty reviewer cells in staged changes and commit history, regardless of how the commit was published. |
| 2026-12-24 | `evaluation` | Restore Round 4 rows in the order each file first appeared in the review. |
