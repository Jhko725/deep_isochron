---
type: experiment
status: planned
updated: 2026-12-15
sources:
  - "Evaluation design interview, Q28–Q29"
  - "design/observation-measures.md"
  - "Langfield et al. 2014"
---

# Does sampling initial conditions near the unstable equilibrium improve the isochrons?

## 1. Question

At a fixed number of observations, does moving initial conditions toward the
unstable equilibrium improve the learned equilibrium, its spectrum and the isochrons
near it?

The current dataset is undersampled near the equilibrium. A uniform draw from a box
reaches a neighborhood of radius $\epsilon$ with a probability proportional to
$\epsilon^2$, and trajectories leave a repelling neighborhood, so a large dataset
can hold almost no information about the linearization there. If focused sampling
improves the result, coverage is a limiting factor and the data design changes. If
it does not, the next candidates are a longer prediction horizon or a normalized
loss, and the result is read beside the four runs of the [equilibrium
ablation](2026-12-15-equilibrium-ablation.md).

## 2. Setup

**The comparisons.** Two benefits are separated, the benefit of placing initial
conditions near the equilibrium and the benefit of having more data. Replacing some
uniformly drawn initial conditions with focused ones keeps the total fixed. Adding
focused ones keeps all the original data, so it is compared with adding the same
number of uniform ones. The counts are illustrative.

| Comparison | Uniform | Focused | What remains fixed |
|---|---:|---:|---|
| Baseline | 1,000 | 0 | Reference acquisition |
| Replacement | 800 | 200 | Baseline count |
| Augmentation | 1,000 | 200 | Baseline observations retained |
| Augmentation control | 1,200 | 0 | Augmented count |

Every training set uses the first 800 uniform trajectories, and both focused sets
use the same additional draw. The pools are split by trajectory before any subset or
window is derived, the test set and the evaluation points stay fixed, and the
observation schedules, the update budgets and the seeds are matched.

**The focused distribution.** Focused initial conditions are drawn uniformly in the
logarithm of the radius about the equilibrium, with a uniform angle. In the linear
model of an unstable focus, $\dot r=\alpha r$ and $\dot\theta=\beta$, a trajectory
that starts at radius $r$ reaches an outer radius $R$ after

$$
t_{\rm exit}=\frac{\log(R/r)}{\alpha},\qquad
N=\frac{\vert\beta\vert}{2\pi\alpha}\log(R/r)
$$

time units and revolutions. Each equal interval of $\log r$ therefore adds the same
escape time. For the FitzHugh–Nagumo spectrum $0.1339\pm 0.9163i$ (Langfield et al.
2014) **[cited]**, each factor of ten in the radius adds about 17.2 time units and
2.51 revolutions. The draw places the initial conditions evenly across the scales of
the spiral that the isochrons form there. The linear model has limits: physical
coordinates distort the circles, and the approximation need not extend along the
slow manifold.

**What the loss can see.** More time near the equilibrium does not by itself give
the loss more evidence about it. Suppose that two smooth fields share a fixed point
and have the linearizations $A$ and $B$ there. At a displacement $v$, the leading
discrepancy after a short time $t$ is $t(A-B)v$, whose square is of order at most
$t^2\Vert v\Vert^2$. An initial condition ten times closer contributes about a
hundred times less squared error from a mismatch of the spectrum, while the phase
gradient there can be of order $1/r$. A displaced learned equilibrium adds a
constant term to the mismatch and changes this scaling, so the displacement is
measured before the dependence of the error on the radius is interpreted.

**Prior knowledge.** The true equilibrium is used to design the sampling and is not
supplied to the model, so the training stays observation-driven. The report records
that prior. Estimating the equilibrium from observations and then sampling around
the estimate is deferred.

**Measurements.** The radial coverage report of [observation
measures](../design/observation-measures.md) §7 for every dataset, the equilibrium
comparison and the spectra, the phase error on a fixed region with its coverage, and
the curve distances by phase.

**Not yet fixed.** The commit, the configurations, the radii of the focused draw,
the dataset identities, the seeds and the run identifiers are recorded here when the
runs are configured. The composable initial-condition distributions that the design
needs are built in the `observation-sampling` round.
