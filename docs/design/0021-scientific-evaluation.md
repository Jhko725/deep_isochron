---
type: design
kind: note
status: draft for review
updated: 2026-12-13
sources:
  - "Evaluation design interview, Q1–Q33"
  - "ADR-0009, ADR-0011, ADR-0012 and ADR-0020"
---

# Proposed ADR-0021 — Scientific evaluation during and after training

We propose using the same analysis functions during training and after restoring a
checkpoint. For example, a researcher could reproduce the phase error logged
during training in a notebook, then refine the grid around a hairpin without
generating new training data. Only the experiment needs to know where the model
and the reference came from.

The current interfaces remain in force until implementation.

## Context

### Motivation

Our first question about the slow-fast FitzHugh–Nagumo system is how much of its
phase field we can recover from observations. An isochron connects states that
approach the same phase on the limit cycle. In the region where a reference
isochron turns back on itself, even a short stretch of the curve can tell us
whether the model has learned the bend. A held-out trajectory can miss that region
entirely. [deduced]

The distinction matters when we vary the amount of data or the size of the model.
We want to compare every run at the same physical points, including points that
none of the runs saw. We also want to know whether the model predicts new
observations well. Each run has its own held-out observations, so the two
questions call for different inputs. [deduced]

At `afa63ad`,
[experiment/data.py](../../src/deep_isochron/experiment/data.py#L250) takes the
evaluator's reference from the data configuration. To study another oscillator or
refine a reference independently, we need a way to specify the system and
evaluation points separately. [code]

The current interface also gives diagnostic values a role in training.
[evaluation.py](../../src/deep_isochron/training/evaluation.py#L404) combines
window predictions, comparisons with normal forms and deformation diagnostics in
one mapping. Before saving a checkpoint,
[trainer.py](../../src/deep_isochron/training/trainer.py#L159) checks every value
in that mapping for finiteness. An undefined diagnostic can therefore interrupt a
run even when the training loss and all parameters are finite. [code]

### Forces

In the main study, the model learns from observations alone. We can use the
equations or curves computed by the continuation software AUTO to assess a
checkpoint, provided those comparisons have no influence on which checkpoint we
choose. Experiments that supply the true repelling equilibrium (the source) or its
spectrum must identify that prior.

During training we can afford to log a few summaries at regular intervals. In a
notebook we need the underlying arrays to investigate where an error arose. We can
support both uses by leaving the choice of summary to the caller.

## Decision

### 1. Share the numerical calculation

Consider a researcher who has already computed two phase fields on the same grid.
The researcher can pass the arrays directly to `phase_errors`, even if both came
from numerical solvers. With a trained model in hand, the researcher can instead
call `compare_phase`. It evaluates the model at the reference points, applies the
supplied calibration and passes the resulting arrays to `phase_errors`.

The caller should get back a grid with the same leading spatial dimensions.
Internally, `compare_phase` can flatten the points and use `lax.map` to process
them in batches. A trajectory needs different handling because its time axis
describes the evolution of one initial state.

This division of work extends [ADR-0012](../decisions/0012-analysis-layout.md).
The source of each quantity determines where to compute it.

| Module | Responsibility |
|---|---|
| `analysis.ode` | Compute reference values from the equations. |
| `analysis.data` | Estimate quantities from observations. |
| `analysis.model` | Calibrate and inspect learned maps. |
| `analysis.comparison` | Compare values from any of these sources. |

All four modules share operations on domains and planar geometry. They export
public functions at the subpackage level so callers can use them independently of
the trainer, Hydra, checkpoint paths and plotting. Ordinary imports must work on a
CPU without AUTO.

The [container rules](../coding-standards.md) apply throughout. Results that pass
through JAX use an `eqx.Module` with dynamic array leaves, while a frozen
dataclass can hold Python and NumPy values on the host. Keep calculations in
Float64 JAX until reading or writing data, calling AUTO, plotting or logging.
Retain existing host algorithms where they simplify a data-dependent search.

### 2. Require only the quantities each analysis uses

A conjugate model exposes the physical vector field that it induces, along with
its equilibrium, spectrum, period and Floquet exponent. An autoencoder may supply
a latent period and exponent without defining a physical vector field. We can
compare the periods in both cases if we record what each period describes.

Each analysis checks for the methods it needs with `hasattr` before entering a JAX
transformation. If the caller requests an unsupported operation, the error names
the model and operation. Models omit unsupported methods because a stub that
raises `NotImplementedError` would pass the check.

Even when a model supplies a physical field, the numerical route matters.
Integrating that field independently can test a prediction obtained by integrating
the latent field in Cartesian coordinates. Preserve the normal form's integration
choices from
[ADR-0007](../decisions/0007-systems-hierarchy-and-flow-strategies.md) and record
which method the calculation actually used.

### 3. Keep the comparison reproducible

The experiment specifies the system, spatial region, times, weights and reference
independently of the training data. Callers can explicitly request defaults
derived from observations. Before comparing systems, check the dimensions,
coordinate meanings, units and time scale. A deliberate comparison across systems
records both systems and issues a warning. Incompatible coordinates require a
transformation supplied by the caller.

To refine the grid around a hairpin, first recover the [phase
alignment](phase-comparison.md) fitted for that checkpoint and calibration set.
Reuse it for fields, curves, transects and plots. Fitting a fresh offset in each
region could remove the very discrepancy we want to measure.

Keep the original points and values alongside the evidence for basin membership,
convergence and finiteness. A finite estimate alone leaves an unknown basin
membership unresolved. Report coverage alongside errors so readers can tell if an
apparent improvement came from dropping difficult points. Preserve counts and sums
of weights across batches.

Expensive references need to be reproducible across runs. Extend
[ADR-0011](../decisions/0011-experiment-layer.md) so the caller explicitly
generates a reference or loads an existing one. The cache key hashes the resolved
system, cycle origin, requested points or phases, numerical settings and algorithm
version. Store these inputs with the result and check them on load. The worker
count stays out of the key because it only controls execution. Cheap calculations
remain directly available in notebooks.

### 4. Limit what can change training

Under the proposed revision to
[ADR-0009](../decisions/0009-trainer-losses-schedules-checkpoints.md), the trainer
calls `validate(model)` on one schedule. The function takes one argument because
the experiment builder has already supplied the fixed held-out windows, losses and
optional diagnostics. A notebook author can capture the same inputs in a local
function. Both versions return separate mappings for observation losses and
monitors. Expensive analyses run offline.

The trainer checks the training loss, model parameters and designated validation
losses for nonfinite values. It rejects an empty required validation set before
training begins. An empty slice used only for monitoring can occur legitimately,
for example when no validation trajectory reaches the source neighborhood.

If a monitor returns a nonfinite value, log the failure and coverage. The value
cannot stop training, change a schedule or rank checkpoints. Computation errors
still propagate to the caller.

The trainer keeps the latest resumable state and the best step for each named
observation criterion. Each criterion specifies whether higher or lower values are
better. If two criteria select the same step, that step remains available until
every reason to keep it expires. Periodic saves are optional (`save_every=None` by
default). A researcher can restore by step, latest or criterion and records the
resolved step when publishing a comparison.

## Consequences

The first acceptance test repeats a run with monitoring disabled. Given the same
observations, seed and training settings, both runs must produce the same updates
and select the same steps. The second test restores a checkpoint and reproduces
its logged phase error. The run must therefore retain enough information to
reconstruct the calibration, weights and reduction. Try both tests with an
analytic normal form first, then with a stored numerical reference.

Each comparison has its own limits. At the source we can test the
[flow](conjugacy-residuals.md), while phase requires the punctured basin. A [curve
comparison](isochron-comparison.md) needs to show where continuation stopped, and
a trajectory average depends on the [observation
measure](observation-measures.md). The choice of a global spatial mean squared
error and the choice of training objective remain open scientific questions.

## Alternatives rejected

Organizing metric classes by how the trainer batches data would make it awkward to
compare two stored fields without a loader. Returning only a scalar would also
discard the locations of large errors, so a researcher would have to repeat the
calculation to inspect a transect.

A common model superclass with every scientific method would make unsupported
operations appear available. Similarly, one mapping for logging and selection
would give every new diagnostic a potential role in training. Explicit method
checks and separate mappings make both choices visible to the caller.

## History

- 2026-12-13 (`evaluation`) — proposed for review. After approval, move the
  accepted decision to `decisions/` and update the links and index. Amend the
  affected current records as their implementations change.
