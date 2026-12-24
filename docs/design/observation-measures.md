---
type: design
kind: derivation
status: draft for review
updated: 2026-12-24
sources:
  - "Evaluation design interview, Q14–Q19 and Q24–Q29"
  - "Joon's decisions of 2026-12-15"
  - "ADR-0008 and design/validation-split.md"
---

# Observation measures — how each observation contributes to the loss

This document writes the training loss as one weighted sum and derives how much each
observation contributes to it. Three choices set that contribution, and each has a
section of its own: the trajectories that exist (§3), the probability with which a
window of a trajectory is drawn (§4), and the weight of each prediction inside a
window (§5). Section 2 gives the formula that composes the three, which is the one
result that needs all of them together.

The sections stay in one document until the `observation-sampling` round implements
them. At that point §3 and §6 move into
[ADR-0008](../decisions/0008-dataset-format-and-sampling.md), §4 moves into
[validation-split.md](validation-split.md), and this document keeps §2, §5 and §7.
**[decided 2026-12-15]** The experiment that uses these measures is planned in the
[equilibrium sampling](../experiments/2026-12-15-equilibrium-sampling.md) report.

The claims below are our own derivations unless a label says otherwise. **[code]**
marks a statement read in the tree on the date above, and **[decided]** marks a
decision of Joon's with its date.

---

## 1. Setting and symbols

A dataset holds trajectories, each a sequence of observations at increasing times. A
**window** is a run of $L$ consecutive observations of one trajectory. The model
receives the first observation of a window as its initial state and predicts the
other $L-1$.

| symbol | meaning | convention |
|---|---|---|
| $i$ | index of a trajectory | |
| $j$ | index of the observation at which a window starts | an admissible start leaves $L-1$ observations after it |
| $k$ | number of observations from the window start to a prediction | $k=1,\dots,L-1$, and $k=0$ is the input |
| $L$ | number of observations in a window | fixed within a run |
| $t_{i,j}$ | time of observation $j$ of trajectory $i$ | shared by all trajectories on a common grid |
| $\Delta t$ | sampling interval of a regular grid | |
| $p_i$ | probability of drawing trajectory $i$ | |
| $q_{j\vert i}$ | probability of the window start $j$, given the trajectory | $p_i q_{j\vert i}$ is the **window probability** |
| $a_{ijk}$ | weight of prediction $k$ within the window | nonnegative, summing to one over $k$ |
| $e_{ijk}$ | squared Euclidean prediction error | in physical coordinates |
| $\tau_i$ | **transient boundary** of trajectory $i$ | a window that starts before $\tau_i$ is early |
| $D$ | requested physical duration of a window | |

## 2. The loss as one weighted sum

Averaging the errors over the predictions of a window, then over the window starts
and the trajectories, gives the expected loss per window.

$$
\mathcal L=\sum_i p_i\sum_j q_{j|i}\sum_{k=1}^{L-1} a_{ijk}e_{ijk}.
$$

The loss is an average over two measures. The window probabilities define a measure
over the states from which predictions start, and the weights $a_{ijk}$ define a
measure over the prediction horizons. For one trajectory of six observations
$x_0,\dots,x_5$ and windows of four observations, the predictions form the table
below. Window sampling weights its rows, and the weights inside a window weight its
columns.

| window start | horizon $\Delta t$ | horizon $2\Delta t$ | horizon $3\Delta t$ |
|---|---|---|---|
| $x_0$ | $x_0\to x_1$ | $x_0\to x_2$ | $x_0\to x_3$ |
| $x_1$ | $x_1\to x_2$ | $x_1\to x_3$ | $x_1\to x_4$ |
| $x_2$ | $x_2\to x_3$ | $x_2\to x_4$ | $x_2\to x_5$ |

Windows overlap, so one observation is the target of several predictions. The
observation at index $m$ of trajectory $i$ receives the total weight

$$
W_{i,m}=\sum_{j+k=m}p_i\thinspace q_{j|i}\thinspace a_{ijk}
$$

over the admissible pairs of start and prediction. The same total can come from
short predictions that start nearby or from long predictions that start earlier,
which is why the two kinds of weighting can look alike. Comparing the weighted window
starts and the totals $W_{i,m}$ with the raw observation counts shows which parts of
the flow contribute to the loss (§7).

The sum starts at $k=1$, because the model receives the state at $k=0$ as its input.
Prediction losses exclude that state. Reconstruction still includes it.
**[decided 2026-12-15, interview Q19a]** The [training losses](../../src/deep_isochron/training/losses.py)
and [validation](../../src/deep_isochron/training/validation.py) slice the
supplied input before reducing prediction errors. **[code]** For errors of 0, 1 and 4, including the input gives $5/3$,
while the mean of the two prediction errors is $5/2$. A comparison with a historical
run records which denominator each number used. The autoencoder reconstruction mean includes $k=0$.

## 3. Trajectories: initial conditions and observation times

### 3.1 Radial measures for initial conditions

A uniform draw from an annulus needs a convention, because a draw can be uniform in
three senses. Two rings of equal width have different areas, so a draw that gives
them equal probability favors the inner ring per unit area. A third choice gives
equal probability to each doubling of the radius. For an annulus with inner radius
$r_0$ and outer radius $r_1$ about a declared center, draw $u$ uniformly on $[0,1)$
and an independent uniform angle.

| intended measure | radius |
|---|---|
| equal width in radius | $r_0+u(r_1-r_0)$ |
| equal planar area | $\sqrt{r_0^2+u(r_1^2-r_0^2)}$ |
| equal mass per logarithmic interval | $r_0(r_1/r_0)^u$ with $r_0>0$ |

The [existing
UniformAnnulus](../../src/deep_isochron/data/initial_conditions.py#L62) samples
uniformly in radius, which is the first rule. **[code]** The area rule accounts for
the factor $r$ of the polar area element. A dataset records the distribution and the
count of each component of a mixture, with the identifiers of the original pool and
the seeds, so that another experiment can reuse the draw.

### 3.2 Observation times

Initial conditions are drawn separately from the integration, so the observation
times can change while the initial conditions stay fixed. A dataset holds either one
time grid shared by all trajectories or one increasing array of times for each
trajectory, with the same number of observations in every trajectory. Irregular
times need no arrays of unequal length.

The sampling interval limits what can be learned about the approach to the cycle.
Near the cycle the isostable coordinate decays as $e^{\kappa t}$ with the Floquet
exponent $\kappa<0$, so the fraction that remains after one sampling interval is
$e^{-\vert\kappa\vert\Delta t}$.

| $\vert\kappa\vert\Delta t$ | amplitude remaining after one interval |
|---|---|
| 0.01 | 99.00% |
| 0.1 | 90.48% |
| 1 | 36.79% |
| 3 | 4.98% |
| 5 | 0.67% |
| 10 | 0.0045% |

When $\vert\kappa\vert\Delta t$ is large, the first observation after the initial
condition already lies close to the cycle. The initial condition still carries its
asymptotic phase, through the point of the cycle that the trajectory reaches, but
little of the transverse motion is observed. Recovery of the phase and recovery of
the amplitude can therefore need different sampling intervals. The Floquet exponent
is an average over the cycle, and on a slow-fast cycle the local contraction varies
widely around it.

The sampling interval also interacts with the period. A trajectory on the cycle that
is sampled at an interval commensurate with the period visits a finite set of
phases, however long it is observed. [Conjugacy residuals](conjugacy-residuals.md)
§6 derives the ambiguities that sampling at one interval leaves.

### 3.3 Dataset identity

The identity of a dataset includes its actual observation times. **[decided
2026-12-15]** The current [GridSpec](../../src/deep_isochron/data/dataset.py#L77)
records the two endpoints and the count. **[code]** Two grids can agree on all three
and still differ at every interior time after jitter. The identity hashes the
specification that generates the times where one exists, such as the grid parameters
and the jitter seed, and a digest of the array otherwise. A dataset that is
subsampled from another records the identity of its parent and the stride, which
keeps the nesting of the two visible.

## 4. Window probabilities

### 4.1 A nonuniform probability changes the objective

We sample transient windows more often because they carry more information about
the map away from the cycle, and we average their losses without an importance
correction. A correction would restore the uniform objective, which is the one we
mean to leave. The sampling distribution is part of the definition of the loss, and
an experiment records it. **[decided 2026-12-15, interview Q18a]**

The window probability is the first control to set. Suppose that the transient of
every trajectory lasts about $T_{\rm tr}$, the observation lasts $T_{\rm obs}$ and a
window lasts $T_w$. Under uniform sampling the share of windows that start in the
transient is about

$$
\frac{T_{\rm tr}}{T_{\rm obs}-T_w},
$$

which tends to zero as the observation grows. The loss then enforces the conjugacy
almost only on the cycle, which says little about its extension into the basin. The
weights inside a window cannot repair that, because they cannot put an initial state
away from the cycle into a window that lies on it.

### 4.2 Early and late windows

A window is **early** when it starts strictly before the transient boundary, and
**late** when it starts at or after it. The training sampler and the validation split
both use this rule. **[decided 2026-12-15]**

The sampler does not yet follow it. The [mixed
sampler](../../src/deep_isochron/data/windows/batched.py#L244) draws its early
windows from the starts for which the whole window ends before the boundary, while
the [validation split](../../src/deep_isochron/training/validation.py#L61) calls a
window early when it starts before the boundary. **[code]** With the defaults
`length: 50` and `split_idx: 50` of
[train.yaml](../../configs/train.yaml#L20), the sampler's early range is the single
start 0, and validation counts the starts 0 to 49 as early. **[code]** The windows
that the sampler leaves out start in the transient and end after it. They connect a
state away from the cycle to its destination on the cycle, which is the information
that determines the asymptotic phase.

The sampler changes to the rule above, with no option that keeps the old ranges.
Runs trained before and after the change are not comparable under mixed sampling.

### 4.3 One boundary per trajectory

The transient boundary is stored as one value $\tau_i$ per trajectory, and a common
split is the case in which all the values are equal. **[decided 2026-12-15]** The
boundary rule of §4.2 is unchanged. Estimating $\tau_i$ from data, for example from
the distance to the observed cycle, is a numerical method with its own roadmap item.

When the boundaries differ between trajectories, the normalization of the window
weights becomes a choice. Take two trajectories with 10 and 80 early windows and 90
and 20 late windows, and give an early window ten times the weight of a late one.
Normalizing over all windows together draws the second trajectory 81 percent of the
time. Normalizing within each trajectory draws each trajectory half of the time and
changes only where the windows start within it. The first emphasizes informative
observations wherever they occur, and the second preserves the distribution of
initial conditions. With a common boundary on a common grid the two coincide, so
the choice is built together with the estimator of $\tau_i$. **[decided 2026-12-15]**

## 5. Weights inside a window

### 5.1 One array of weights

The loss takes one array of weights over the predictions of a window, and the
default gives each prediction the weight $1/(L-1)$. **[decided 2026-12-15]** No
weighting scheme has a name in the code. An experiment that wants another measure
over the horizons passes its array.

The [start weights](../../src/deep_isochron/data/windows/common.py#L70) determine
which windows enter training, and the weights $a_{ijk}$ act once a window has been
sampled. **[code]** The two are the row and column weights of §2.

### 5.2 Short and long horizons constrain different properties

For a short elapsed time $t$, the finite-time residual of the conjugacy is $t$ times
the infinitesimal residual to leading order ([conjugacy
residuals](conjugacy-residuals.md) §3.2). An unweighted squared error therefore
suppresses a short horizon by the factor $t^2$, even when the vector fields disagree.

For a long elapsed time, a trajectory from a point $x$ has settled on the cycle at
the phase of $x$. If the learned cycle and period are accurate, the prediction error
is then the velocity along the cycle times the phase error at $x$, and its average
over one period is proportional to the squared phase error. A long-horizon error on
held-out trajectories is therefore a candidate for a validation criterion that uses
observations alone and follows the phase field. The argument assumes an accurate
period, an accurate cycle and settled trajectories, and those assumptions need
checking before the criterion is trusted.

A weight that decreases with the horizon, such as one proportional to $1/t_k^2$,
would shift the loss from the phase toward the vector field. An experiment on that
weight is a roadmap item after the `observation-sampling` round. **[decided
2026-12-15]**

### 5.3 Weights by elapsed time

On an irregular grid, a prediction after a long interval represents more elapsed
time than a prediction after a short one. The array that approximates a time average
by right endpoints gives each prediction the fraction of the window's duration that
has elapsed since the preceding observation.

$$
a_{ijk}=\frac{t_{i,j+k}-t_{i,j+k-1}}{t_{i,j+L-1}-t_{i,j}}.
$$

At times 0, 1 and 4, the last prediction represents three times as much elapsed time
as the first, and the errors 1 and 4 of §2 give $13/4$ where equal weights give
$5/2$. On a regular grid the two arrays are identical, so this one is not built
until a dataset with irregular times exists. **[decided 2026-12-15]**

The two arrays have different interpretations. Equal weights treat every measurement
alike, which suits independent measurement noise of equal variance. Weights by
elapsed time measure the discrepancy between two trajectories integrated over time,
whatever the density of the observations. The second is an importance correction of
the sampling in time, of the kind that §4.1 declines for the window probability, and
it partly undoes a design that places more observations on a fast transition.

### 5.4 The norm of the error

The prediction error keeps the Euclidean norm of the physical coordinates, and the
errors of the individual coordinates are retained. A normalized error would change
the objective at the same time as the sampling, and the effects of the two could not
then be told apart.

## 6. The duration of a window

### 6.1 Regular grids

When the sampling interval changes, an experiment can hold the number of
observations per window fixed or hold the physical horizon approximately fixed. The
second is the primary comparison for the slow-fast study, because the first changes
the horizon together with the sampling interval. A regular grid gives an $L$-point
window the duration $(L-1)\Delta t$. A requested duration $D>0$ is rounded to the
nearest whole number of intervals, with a half rounded upward and at least one
prediction, and one observation is added for the initial state. **[decided
2026-12-15]**

$$
L=1+\max(1,\lfloor D/\Delta t+1/2\rfloor).
$$

The experiment prints the realized duration when it is constructed and records the
requested and the realized duration in the run metadata. It sets no warning
threshold and raises no error for an inexact duration. **[decided 2026-12-15]** The
difference is at most half an interval, unless the minimum of one interval applies.
A window that exceeds the available trajectory is rejected.

Half an interval can be a large relative error on a coarse grid. A request of 5 time
units is realized as 5.1 at $\Delta t=0.3$, as 4.5 at $\Delta t=1.5$ and as 6 at
$\Delta t=2$, which are errors of 2, 10 and 20 percent. A controlled sweep of the
sampling interval therefore uses grids on which the duration is exact. One dense
dataset is generated at an interval $\Delta t_0$ for which $D/\Delta t_0$ is an
integer, and it is subsampled at strides that divide that integer. For $D=5$ and
$\Delta t_0=0.001$, the strides 1, 5, 10, 50, 100, 250, 500 and 1,000 all give a
duration of exactly 5. The dense dataset must be accurate enough for the most
demanding experiment, since subsampling cannot restore accuracy.

### 6.2 Irregular grids

On an irregular grid three properties cannot all hold: a fixed number of
observations per window, a fixed physical duration, and the use of the original
observations alone. We keep the first and the third. A fixed number of observations
keeps the array shape constant across batches while the duration varies, and the
experiment reports the distribution of the realized durations. Interpolating onto a
common grid is rejected, because it would supply values between the observations,
which is where the identifiability of the dynamics is in question. The model uses
elapsed times relative to the start of each window, and classifying that start as
early or late uses its absolute time.

## 7. Coverage

Three distributions describe a training set, and an experiment keeps them apart:
where the data are collected, where the trajectories spend their time, and where the
optimizer receives its information. Ten trajectories of 1,000 observations, 100 of
100 and 1,000 of 10 hold the same number of observations and can hold very different
information about the isochrons.

Coverage is reported for each radial interval about a declared center, usually the
unstable equilibrium. The report gives

- the number of initial conditions in the interval,
- the number of distinct trajectories that visit it,
- the number of observations in it,
- the estimated residence time, with its quadrature rule and resolution,
- the number of admissible window starts in it, and
- the window probability that those starts receive, with the totals $W_{i,m}$ of §2.

The counts are kept separately from the weights. A single trajectory can account for
most of the observations in an interval, which is why the distinct trajectories are
counted.

## 8. API implied (for the `observation-sampling` round)

The names below are proposals for that round's handoff. **[unconfirmed]**

| change | where |
|---|---|
| The early range of `mixed_ranges` becomes the starts before the boundary (§4.2) | `data/windows/batched.py` |
| The transient boundary is an array with one value per trajectory (§4.3) | `data/windows/` and the validation split |
| The prediction loss takes `weights` of shape `(L - 1,)`, default equal, and excludes the input (§2, §5.1) | `training/losses.py` |
| The dataset identity includes the time specification or a digest, and a subsample records its parent and stride (§3.3) | `data/dataset.py` |
| The annulus sampler names its radial measure (§3.1) | `data/initial_conditions.py` |
| `window_length(duration, dt)` implements §6.1, and the experiment records both durations | `experiment/` |
| `radial_coverage(...)` returns the report of §7 | `analysis/data/` (new) |

## 9. Tests the document implies

- **The prediction mean of §2.** Errors of 0, 1 and 4 give $5/2$ with the input
  excluded.
- **The elapsed-time array of §5.3.** At times 0, 1 and 4 the same errors give
  $13/4$, and on a regular grid the array equals the default.
- **The window length of §6.1.** $D=5$ gives 18, 4 and 4 observations at
  $\Delta t=0.3$, 1.5 and 2, with realized durations 5.1, 4.5 and 6.
- **The early range of §4.2.** With a length of 50 and a boundary at index 50, the
  early starts are 0 to 49, and the same windows are early in validation.
- **The radial measures of §3.1.** The empirical distribution of the radius matches
  each of the three rules.
- **The total weight of §2.** The totals $W_{i,m}$ sum to one over all observations.
- **Identity of §3.3.** Two grids with equal endpoints and count and different
  interior times have different identities, and a subsample names its parent.
