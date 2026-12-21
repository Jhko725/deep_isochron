---
type: design
kind: note
status: draft for review
updated: 2026-12-21
sources:
  - "Evaluation design interview, Q1–Q33"
  - "Joon's decisions of 2026-12-15 and 2026-12-21"
  - "ADR-0007, ADR-0009, ADR-0011, ADR-0012, ADR-0013 and ADR-0020"
---

# Proposed ADR-0021 — Scientific evaluation during and after training

This note answers one question: how is a learned model compared with a reference, so
that the number logged during training is the number a later analysis reproduces,
and so that no such comparison influences the training it observes?

We propose that every scientific comparison between a learned model and a reference
has one implementation in `analysis`, and that the trainer, a notebook and an offline
script all call that implementation. A comparison receives its model, its reference and
its evaluation points as arguments, so it depends on neither the training data nor the
trainer. Training itself is controlled by observations alone. Only the training loss,
the model parameters and designated losses on held-out observations can stop a run or
select a checkpoint.

Two uses follow from this design. A researcher can restore a checkpoint in a notebook
and reproduce the phase error that was logged during training, because both numbers
come from the same function with the same inputs. The researcher can then refine the
evaluation grid around one fold of an isochron without generating new training data,
because the grid belongs to the comparison and the experiment alone knows where the
model and the reference came from.

Joon approved the direction of this proposal on 2026-12-15. The document stays a
design note, and the current interfaces remain in force, until the `evaluation` round
implements it. An ADR describes the current design
([ADR-0019](../decisions/0019-adrs-describe-the-current-design.md)), so the note
moves to `decisions/` as ADR-0021 in the commit that implements it. Its sections
are therefore those of an ADR.

The claims below are our own reasoning unless a label says otherwise. **[cited]**
names a source, **[code]** marks a statement read in the tree on the date above, and
**[decided]** marks a decision of Joon's with its date.

## Context

### Motivation

- **A held-out trajectory can miss the region that decides the question.** Our first
  question about the slow-fast FitzHugh–Nagumo system is how much of its asymptotic
  phase field a model can recover from observations. An isochron is the set of states
  that approach the limit cycle with the same asymptotic phase. In this system the
  reference isochrons make sharp folds, which we call hairpins (Langfield et al. 2014).
  **[cited]** Where a reference isochron turns back on itself, even a short stretch of the
  curve shows whether the model has learned the fold, and a held-out trajectory can
  miss that stretch entirely.
- **Runs must be compared at the same physical points.** When we vary the amount of
  data or the size of the model, we want to compare every run at the same points,
  including points that no run observed. We also want to know how well each model
  predicts new observations, and each run has its own held-out observations. The two
  questions therefore need different inputs.
- **The points of an evaluation define what its error means.** A mean error over
  trajectory points emphasizes the regions where trajectories spend their time, which
  are the slow manifold and the cycle. A mean over a grid gives equal weight to
  regions that trajectories cross quickly. The table lists the populations that the
  design must serve and the role of each.

  | Evaluation points | Purpose | Role |
  |---|---|---|
  | Held-out trajectories | Prediction of new observations | Check |
  | Trajectories from a shifted distribution of initial conditions | Prediction outside the training distribution | Check |
  | A grid over a spatial region | Accuracy of the phase field as a whole | Primary |
  | Points chosen for their geometry, such as reference isochrons, transects and neighborhoods of the unstable equilibrium | Resolution of particular structures | Primary |
  | Points of the cycle with a perturbation added | Phase response, as an application | Application |
- **The evaluator takes its reference from the data configuration.** At `afa63ad`,
  [experiment/data.py](../../src/deep_isochron/experiment/data.py#L250) builds the
  evaluator's reference from the configuration that generated the training data. To
  study another oscillator, or to refine a reference independently of a run, we need
  to specify the system and the evaluation points separately from the data. **[code]**
- **A diagnostic value can stop a run.**
  [evaluation.py](../../src/deep_isochron/training/evaluation.py#L404) returns window
  predictions, comparisons with normal forms and deformation diagnostics in one
  mapping. Before it saves a checkpoint,
  [trainer.py](../../src/deep_isochron/training/trainer.py#L159) checks every value of
  that mapping for finiteness and excuses only two named keys. An undefined diagnostic
  can therefore interrupt a run in which the training loss and all parameters are
  finite. **[code]**

### Forces

In the main study the model learns from observations alone. We may use the equations,
or the isochrons that the continuation software AUTO computes from them, to assess a
checkpoint. That use is legitimate as long as those comparisons have no influence on
which checkpoint we choose. Some experiments supply the model with a known property of
the system, such as the location of the unstable equilibrium or its spectrum, and such
an experiment must record that prior knowledge.

The same care applies to the development of the method. Choosing an architecture or a
hyperparameter by its phase error against a reference brings the reference into the
design of the model, even when every checkpoint is selected from observations. That
use is reasonable in a methodological study, and the manuscript states it.

The two settings also need different outputs. During training we can afford to log a
few summaries at regular intervals. In a notebook we need the underlying arrays to find
where an error arose. One implementation serves both settings when the comparison
returns the unreduced values and the caller chooses the summary.

## Decision

The decision has four parts, and each answers one part of the question.

| part | what it settles |
|---|---|
| §1 | where a comparison is computed, and what it returns |
| §2 | what a comparison may require of a model |
| §3 | what makes a comparison reproducible |
| §4 | what may change training |

The design documents use the following terms in one sense each.

| term | meaning |
|---|---|
| comparison | a calculation that sets a learned quantity beside a reference and returns a result |
| result | the unreduced arrays of one comparison, from which its scores are derived |
| residual | a quantity in a result that vanishes for an exact model |
| primitive | the function of a comparison that takes arrays |
| convenience function | the function of a comparison that takes a model and calls the primitive |
| coverage | the weighted fraction of the evaluation points that a score describes |

The `evaluation` round implements three groups of comparisons. Each design document
derives the quantities of its group and names the result types.

| group | design document | results |
|---|---|---|
| phase | [phase comparison](phase-comparison.md) | `PhaseAlignment`, `PhaseComparison`, `PhaseTransect` |
| conjugacy | [conjugacy residuals](conjugacy-residuals.md) | `FlowComparison`, `FieldComparison`, `TransportComparison`, `InvariantComparison` |
| isochron | [isochron comparison](isochron-comparison.md) | directed curve distances by phase, named in the handoff |

The names of the result types are proposals of those documents. **[unconfirmed]**

### 1. Share the numerical calculation

Each comparison has two functions with separate names. The first is a numerical
primitive that works on arrays, and the second is a convenience function that works on
a model. For phase, a researcher who has already computed two phase fields on the same
grid passes the two arrays to `phase_errors`, even when both came from numerical
solvers. A researcher who holds a trained model calls `compare_phase` instead. That
function evaluates the model at the points of the reference, applies the supplied
alignment and passes the resulting arrays to `phase_errors`.

The array-level function also serves methods that are not models of this package.
Phases inferred by another method, or read from a file, can be compared with a
reference without wrapping that method as a model.

The convenience function preserves the shape of its input. A caller who passes a grid
gets back a grid with the same leading spatial dimensions, while `compare_phase`
flattens the points internally and uses `lax.map` to process them in batches. A
trajectory needs different handling, because its time axis describes the evolution of
one initial state and is not a spatial dimension.

A comparison returns its values at every point, and a summary is derived from them.
Batching bounds the memory of the intermediate calculation, and the complete output
is still collected, which is affordable for planar grids. A reduction that streams
over batches and keeps only running statistics is written for a particular quantity
when its memory use calls for one. A result retains its reference and its
predictions, and it does not hold the model. The caller assigns the names under which
summaries are logged, so a comparison does not know whether it serves validation,
monitoring or a figure.

This division extends [ADR-0012](../decisions/0012-analysis-layout.md). The origin of a
quantity determines the subpackage that computes it.

| Module | Responsibility |
|---|---|
| `analysis.ode` | Compute reference values from the equations. |
| `analysis.data` | Estimate quantities from observations. |
| `analysis.model` | Fit alignments to learned models and inspect learned maps. |
| `analysis.comparison` | Compare values from any of these sources. |

The four subpackages share operations on evaluation domains and on planar geometry.
Each exports its public functions at the subpackage level, so that a caller can use
them without the trainer, Hydra, checkpoint paths or plotting. An ordinary import must
work on a CPU without AUTO installed.

The dependencies run one way. `analysis` does not import the trainer, so the
calculation of the prediction error moves into `analysis`, where both the training
loss and the comparisons use it. The trainer and the experiment layer import
`analysis`, and plotting draws results that were computed before it is called.

The [container rules](../coding-standards.md) apply throughout. A result that passes
through a JAX transformation is an `eqx.Module` with dynamic array leaves, and a frozen
dataclass holds Python and NumPy values on the host. Calculations stay in Float64 JAX
until the code reads or writes data, calls AUTO, plots or logs. An existing host-side
algorithm stays where it simplifies a search that depends on the data.

### 2. Require only the quantities each analysis uses

Different model classes can supply different quantities, and an analysis requires only
the ones it uses. A conjugate model exposes the physical vector field that it induces,
together with its equilibrium, the spectrum there, its period and its Floquet exponent.
An autoencoder may supply a latent period and a latent exponent without defining a
physical vector field. We can still compare the two periods, provided that the result
records what each period describes.

The division of methods follows what each quantity is. An intrinsic quantity of the
learned system is a method of the model, such as its phase, amplitude, period,
Floquet exponent, equilibrium and induced vector field. A quantity derived from
those, such as a phase gradient or a singular value of the Jacobian, is an external
function. A comparison with a reference is always external.

A conjugate model is itself a dynamical system, and the design treats it as one. Its
induced vector field is a Jacobian-vector product of the inverse map with the latent
field, so the model can satisfy the interface of an ordinary differential equation.
The routines of `analysis.ode` then apply to it, which gives an independent numerical
check of the quantities that the normal form supplies in closed form. The basin of
such a model is the preimage of the basin of its normal form. The default
[in_basin](../../src/deep_isochron/systems/base.py#L164) of a system returns true
everywhere, which suits the rejection of initial conditions
([ADR-0013](../decisions/0013-normal-form-basins.md)) and is not a test of whether a
phase exists at a point. **[code]**

Each analysis checks for the methods it needs with `hasattr` before it enters a JAX
transformation. That check is the first version. **[decided 2026-12-15]** It avoids committing to a hierarchy
before the models have shown what they share, and a `Protocol` or a type hierarchy
can replace it later. When the caller requests an operation that the model does not support,
the error names the model and the operation. A model omits a method that it cannot
support, because a stub that raises `NotImplementedError` would pass the `hasattr`
check.

The numerical route matters even when a model supplies a physical vector field.
Integrating that field independently can test a prediction that was obtained by
integrating the latent field in Cartesian coordinates. The normal form keeps the
integration choices of
[ADR-0007](../decisions/0007-systems-hierarchy-and-flow-strategies.md), and a result
records which method the calculation used.

### 3. Keep the comparison reproducible

The experiment specifies the system, the spatial region, the times, the weights and the
reference independently of the training data. A caller can still request defaults that
are derived from observations, and that request is explicit. Compatibility is checked at three levels, with a different response at each.

| Level | Examples | Response |
|---|---|---|
| The calculation cannot be interpreted | Different state dimensions, swapped or rescaled coordinates, phase in radians where turns are expected, a method that the model lacks | Error, unless the caller supplies a transformation |
| The references of one system disagree | A cycle of one system with a phase field of another, different periods or phase origins | Error |
| The model was trained on another system than the reference describes | Different parameters or a different family of equations | Warning, with both systems recorded |

The third level is a warning because a comparison across systems can be the purpose
of an experiment. Differences between the learned and the reference dynamics, such
as a different period, equilibrium, basin or topology, are measured and never
refused. The check of the third level lives in the experiment layer, which knows how
a run was trained. A comparison function accepts a model without any training
history.

One [phase alignment](phase-comparison.md) is fitted for each checkpoint and each set
of alignment points, and every later comparison reuses it. To refine the grid around a
hairpin, the researcher first recovers that alignment and then applies it to fields,
curves, transects and plots. Fitting a fresh offset in each region could remove the
very discrepancy that we want to measure.

A result keeps the original points and values together with the evidence for basin
membership, convergence and finiteness. A finite estimate alone does not settle whether
a point belongs to the basin. A result also reports coverage beside every error, so
that a reader can tell whether an apparent improvement came from dropping difficult
points. Counts and sums of weights are accumulated across batches before any division.

Validity follows one set of conventions across all results.

| Situation | Representation |
|---|---|
| A quantity is mathematically undefined at a point | An explicit mask of the domain, where the domain is known |
| A numerical procedure failed | A convergence flag |
| A computed value is not finite | A finiteness check |
| A value is undefined | NaN |
| A spatial restriction | A separate mask that composes with the others |
| A reduction over an empty set | NaN with a count of zero |
| A prediction is missing on part of the region | Coverage, reported beside the error |

Masks keep the array shapes fixed under compilation. A large value is not an invalid
one, so a large condition number near the unstable equilibrium is kept and reported.

An expensive reference must be reproducible across runs. We propose extending
[ADR-0011](../decisions/0011-experiment-layer.md) so that the caller explicitly
generates a reference or loads an existing one. The cache key hashes the resolved
system, the origin of phase on the cycle, the requested points or phases, the numerical
settings and the version of the algorithm. These inputs are stored with the result and
checked when it is loaded. The worker count stays out of the key because it controls
execution only. Each reference has its own key, which includes the references that it
is computed from, so refining a phase field does not invalidate the stored isochrons.
The key decides which stored result is loaded. Whether two references describe the
same system is the separate check of the table above, since two results with
different keys can be compatible. A cheap calculation remains directly available in a notebook.

### 4. Limit what can change training

Under the proposed revision of
[ADR-0009](../decisions/0009-trainer-losses-schedules-checkpoints.md), the trainer
calls `validate(model)` on one schedule. The function takes one argument because the
experiment builder has already bound the fixed held-out windows, the losses and the
optional diagnostics. A notebook author can capture the same inputs in a local
function. Either version returns two separate mappings. The first holds the
observation losses, which are computed from held-out observations alone. The second
holds the monitors, which are diagnostics that are logged and have no effect on
training, such as a phase error against a reference. Expensive analyses run offline.

The design separates four kinds of computation by what each may influence.

| Computation | Purpose | Changes the parameters | Selects checkpoints | A nonfinite value stops the run |
|---|---|---|---|---|
| Training loss | Fit the model | Yes | No | Yes |
| Observation loss on held-out data | Estimate performance from observations | No | Yes | Yes |
| Monitor | Show what the model is learning | No | No | No |
| Offline evaluation | Assess the scientific result | No | No | Not applicable |

The observation loss is a function of its own and need not repeat the training loss.
The best observation loss for selecting a model with accurate isochrons is a research
question, and the separation lets an experiment change the observation loss while
the training loss stays fixed.

The trainer checks the training loss, the model parameters and the designated
observation losses for nonfinite values. It rejects an empty validation set, when one is
required, before training begins. A slice that is used for monitoring alone can be
empty legitimately, for example when no validation trajectory reaches the neighborhood
of the unstable equilibrium.

A monitor cannot influence training. When a monitor returns a nonfinite value, the
trainer logs the failure together with the coverage of the monitor. The value cannot
stop training, change a schedule or rank checkpoints. An error raised by the
computation itself still propagates to the caller.

The two kinds of failure are kept apart by where they are represented. A failure
with a scientific meaning, such as a learned cycle that does not cross the reference
section or a phase that is undefined at some points, is a field of the result. A
wrong shape, a missing reference file or an unsupported model raises an error, so
that a long run cannot finish without its diagnostics. The trainer wraps no monitor
in a general exception handler, since that would hide defects of the second kind.

The trainer keeps the latest resumable state and the best step for each named
observation criterion. Each criterion states whether a higher or a lower value is
better. When two criteria select the same step, the step remains available until every
reason to keep it has expired. Every validation event is a candidate for each
criterion. Periodic saves are optional and independent of that rule, and
`save_every=None` is the default, so a setting of `save_every` adds snapshots and
never limits which steps can be selected. A researcher can restore a run by step, by the latest state or by
criterion, and records the resolved step when publishing a comparison.

## Consequences

### Tests the decision implies

Two acceptance tests follow from the decision. The first repeats a run with monitoring
disabled. Given the same observations, seed and training settings, the two runs must
produce the same updates and select the same steps. The second restores a checkpoint
and reproduces its logged phase error, so a run must retain enough information to
reconstruct the alignment, the weights and the reduction. Both tests run first on an
analytic normal form and then on a stored numerical reference.

Five further tests follow from single rules of the decision.

- **Shape.** `compare_phase` on a grid returns the leading spatial dimensions of the
  grid, and its values agree with those of the flattened points in unequal batches
  (§1).
- **Imports.** Importing `analysis` succeeds on a CPU without AUTO, and it imports
  neither the trainer nor Hydra (§1).
- **Capabilities.** A comparison that needs a method the model lacks raises an error
  that names the model and the operation (§2).
- **Compatibility.** A cycle of one system with a phase field of another raises an
  error, and a model trained on another system than the reference gives a warning
  that records both systems (§3).
- **Monitors.** A monitor that returns a nonfinite value is logged with its
  coverage, and the run continues and selects the same steps (§4).

### Limits

Each comparison has its own limits, which the design documents state. At the unstable
equilibrium we can test the [flow](conjugacy-residuals.md), while phase is defined on
the punctured basin only. A [curve comparison](isochron-comparison.md) needs to show
where continuation stopped, and a trajectory average depends on the [observation
measure](observation-measures.md). Two scientific questions remain open, namely the
choice of a global spatial mean squared error and the choice of the training
objective.

## Alternatives rejected

Two alternatives concern the result of a comparison. Organizing metric classes by how
the trainer batches data would make it awkward to compare two stored fields without a
loader. Returning a scalar alone would discard the locations of large errors, so a
researcher would have to repeat the calculation to inspect a transect.

Two further alternatives concern what a caller can see. A common model superclass that
declares every scientific method would make unsupported operations appear available.
Similarly, one mapping for both logging and selection would give every new diagnostic
a potential role in training. Explicit method checks and separate mappings make both
choices visible to the caller.

Three further alternatives were set aside for now. A separate schedule for each
monitor would need a scheduling framework, and one shared validation period with
offline evaluation of the expensive analyses covers the present needs. Structural
protocols for the capabilities of a model can replace the `hasattr` checks once
several models share a capability. A configuration that selects individual scalar
metrics would need a registry that resolves which metrics share a computation, so
the configuration selects groups of analyses and a custom function covers the rest.

## History

- 2026-12-13 (`evaluation`) — proposed for review.
- 2026-12-15 (`evaluation`) — direction approved by Joon. The note moves to
  `decisions/` with the implementation, and the records that it affects are amended
  as their implementations change.
