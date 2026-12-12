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

This is a proposal. The current contracts remain in force until implementation.
The first acceptance test is to reproduce a phase monitor from a saved checkpoint
in a notebook, then change the grid without regenerating training data.

## Context

### Motivation

- A run can predict held-out windows well and miss an entire FitzHugh–Nagumo hairpin.
  We need to inspect the phase field in a fixed region even when no validation window
  visits that region. [deduced]
- At `afa63ad`, [evaluation.py](../../src/deep_isochron/training/evaluation.py#L404)
  combines window predictions, normal-form comparisons and deformation diagnostics
  in one mapping. [trainer.py](../../src/deep_isochron/training/trainer.py#L159)
  checks that mapping for nonfinite values before saving. An undefined diagnostic
  can therefore affect training. [code]
- [experiment/data.py](../../src/deep_isochron/experiment/data.py#L250) takes the
  evaluator's reference from the data config. Comparing two runs on another
  oscillator or a refined reference needs a separate choice of system and points. [code]

### Forces

The principal study learns from observations. Equations and AUTO curves can diagnose
a model without selecting it. Experiments that supply the true source or spectrum
must identify that prior. Notebook users need arrays for inspection, while a
training run needs a small number of scalars at a predictable cost.

## Decision

### 1. Share the numerical calculation

Extend [ADR-0012](../decisions/0012-analysis-layout.md) with four owners.
`analysis.ode` computes references, `analysis.data` estimates quantities from
observations, `analysis.model` calibrates and inspects learned maps, and
`analysis.comparison` compares values from any of them. Domains and planar
geometry serve all four. Keep these functions independent of trainers, Hydra,
checkpoint paths and plotting. Export public functions at subpackage level.
Ordinary imports must work on a CPU without AUTO.

Use explicit numerical inputs at the lowest level. For example, `phase_errors`
takes two arrays. The model-facing `compare_phase` evaluates the model at the
reference points, applies a supplied calibration and calls that same primitive.
It preserves leading spatial dimensions and can chunk a flattened point cloud
with `lax.map`. A trajectory has a distinct time axis. Never treat that axis
as independent initial conditions.

Follow the [container rules](../coding-standards.md). A result carried through
JAX is an `eqx.Module` with dynamic array leaves. A host record can be a frozen
dataclass of Python and NumPy values. Keep calculation in Float64 JAX up to the
IO, AUTO, plotting or logging boundary. Preserve the existing host algorithms
where a data-dependent search benefits from them.

### 2. Require only the quantities each analysis uses

Check optional methods with `hasattr` before entering a transformed kernel.
An explicitly requested missing quantity names the model and operation in an
error. Omit unsupported methods from the model. A method that only raises
`NotImplementedError` would defeat this check.

A conjugate model exposes its induced vector field, equilibrium, spectrum, period
and Floquet exponent. An autoencoder may supply a latent period and exponent
without a physical vector field. Record that distinction. Keep the normal form's
integration choices from [ADR-0007](../decisions/0007-systems-hierarchy-and-flow-strategies.md).
Record the effective method. Integrating the physical field independently tests
a different numerical route from integrating the latent field in Cartesian coordinates.

### 3. Keep the comparison reproducible

Choose the system, spatial region, times, weights and reference independently
of training. A default derived from observations must be requested explicitly.
Check dimensions, coordinate meanings, units and time scale. A deliberate
cross-system probe records both systems and warns about the mismatch. Refuse
incompatible coordinates without a supplied transformation.

Fit [phase alignment](phase-comparison.md) once per checkpoint and calibration
set. Reuse it for fields, curves, transects and plots. Keep the original points,
per-point values and available evidence of basin membership, convergence and
finiteness. Report errors and coverage separately. Preserve counts and weight
sums across batches. An unknown basin stays unknown even when an estimate is finite.

Extend [ADR-0011](../decisions/0011-experiment-layer.md) by separating explicit
reference generation from loading. Hash the resolved system, cycle origin,
requested points or phases, numerical settings and algorithm version. Store the
full identity alongside the result and check it on load. Exclude worker count.
Cache expensive results. Keep cheap calculations available directly in notebooks.

### 4. Limit what can change training

Revise [ADR-0009](../decisions/0009-trainer-losses-schedules-checkpoints.md).
The experiment builder binds deterministic held-out windows, losses and optional
probes. A notebook can bind them in a function with the same `validate(model)`
signature. Both return separate mappings of observation losses and monitors.
Evaluate them on one schedule. Keep expensive probes offline.

Check training loss, parameters and designated validation losses for nonfinite
values. Log monitor failures with coverage. A nonfinite monitor cannot stop a
run, change a schedule or rank checkpoints. An empty slice is a diagnostic
unless explicitly selected as a required loss. Reject an empty required
validation set before starting. Report actual computation errors to the caller.

Retain the latest resumable state and the best step for each named observation
criterion with an explicit direction. Preserve a step until every retention
reason expires. Save periodic intermediate states only when requested
(`save_every=None` by default). Allow restoration by step, latest or criterion.
Record the resolved step when publishing a comparison.

## Consequences

A run must carry enough information to repeat the reduction. Given identical
observations, seed and training settings, toggling a monitor must leave the
updates and selected steps unchanged. A second check reloads a step, reconstructs
the calibration and weights, and compares the result with the logged value.
Use an analytic normal form first and a stored numerical reference second.

The [conjugacy diagnostics](conjugacy-residuals.md) require separate tests of
the flow at the source and the phase on the punctured basin. The
[curve comparison](isochron-comparison.md) records truncated curves. The
[observation measure](observation-measures.md) determines what an aggregate
trajectory score means. Neither a universal spatial MSE nor a winning training
objective follows from the architecture.

## Alternatives rejected

- A metric class for each way a calculation batches data couples the mathematical
  operation to the training loop. A phase discrepancy should also work on two
  reference computations with no model or loader present.
- A single scalar result loses the location of large errors and the evidence
  needed to recompute a score on a transect.
- A shared model superclass with every scientific method makes unsupported
  quantities appear available. Let each consumer state its requirements.
- One mapping for logging and selection makes a newly added diagnostic capable
  of changing training. Separate mappings keep the choice visible at the call site.

## History

- 2026-12-13 (`evaluation`) — proposed for review. After approval, move the
  accepted decision to `decisions/` and update the links and index. Amend the
  affected current records as their implementations change.
