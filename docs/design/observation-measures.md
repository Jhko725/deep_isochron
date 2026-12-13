---
type: design
kind: derivation
status: draft for review
updated: 2026-12-13
sources:
  - "Evaluation design interview, Q14–Q19 and Q24–Q29"
  - "ADR-0008 and design/validation-split.md"
  - "Langfield et al. 2014"
---

# Observation measures: how each observation contributes to the loss

This document writes the training loss as a weighted sum over three choices, and
derives how much each observation contributes to it. The first choice is the
distribution of initial conditions and observation times, which determines the
trajectories. The second is the probability with which each window of a trajectory is
drawn for training. The third is the weight that each prediction receives inside a
window. Separating the three lets an experiment change one of them while the other
two stay fixed. [deduced]

The separation matters as soon as we want a model to learn a particular region.
Suppose that we want the model to learn the dynamics near the unstable equilibrium of
the FitzHugh–Nagumo system. We could draw more initial conditions near that
equilibrium, sample the existing trajectories more frequently, or train more often on
windows that begin there. All three can increase the number of nearby observations
that enter the loss, and only the first adds independent initial conditions. [deduced]

To tell such experiments apart, we count how many distinct trajectories enter a
neighborhood of the equilibrium and how long they stay, since a single trajectory can
account for most of the observations there. We then trace which observations the
model uses as initial states of a prediction, and how much weight the predictions
from each of them receive. [deduced]

The study that these measures support asks what the observations must contain for the
geometry to be recoverable, and the number of observations is only one part of the
answer. Ten trajectories of 1,000 observations, 100 of 100 and 1,000 of 10 hold the
same number of observations and can hold very different information about the
isochrons. Each experimental variable below addresses a question of its own. The
first four determine which information is available, and the last determines how the
training uses it. [deduced]

| Experimental variable | Question |
|---|---|
| Number of initial conditions | How much spatial coverage does recovery of the foliation need? |
| Distribution of initial conditions | Which regions of the plane carry the most information? |
| Sampling interval | Which time scales of the dynamics must be resolved? |
| Observation duration | How much of the transient and of the settled motion must be observed? |
| Prediction horizon | Over what time must the conjugacy be enforced? |

## 1. Initial conditions and observation times

Even a uniform draw from an annulus needs a convention, because a draw can be uniform
in three different senses. Two rings of equal width have different areas, so a draw
that gives them equal probability favors the inner ring per unit area. A third choice
gives equal probability to each doubling of the radius. For an annulus with inner
radius $r_0$ and outer radius $r_1$ about a declared center, we draw $u$ uniformly on
$[0,1)$ and choose an independent uniform angle. The rules below convert $u$ to a
radius. [deduced]

| Intended measure | Radius |
|---|---|
| Equal width in radius | $r_0+u(r_1-r_0)$ |
| Equal planar area | $\sqrt{r_0^2+u(r_1^2-r_0^2)}$ |
| Equal mass per logarithmic interval | $r_0(r_1/r_0)^u$ with $r_0>0$ |

The [existing
UniformAnnulus](../../src/deep_isochron/data/initial_conditions.py#L62) samples
uniformly in radius, which is the first rule. The area rule accounts for the factor
$r$ in the polar area element, and the logarithmic rule assigns equal probability to
intervals whose endpoints have equal ratios. A dataset records the distribution and
the counts of each component of a mixture, together with the identifiers of the
original pool and the seeds, so that another experiment can reuse the draw. [code]
[deduced]

Initial conditions are drawn separately from the integration, so that we can change
the observation times while the initial conditions stay fixed. On a slow-fast
trajectory, the sampling interval can determine whether a fast transition is observed
at all. A dataset retains either one time grid shared by all trajectories or one
increasing array of times for each trajectory, with the same number of observations in
every trajectory. Irregular times need no arrays of unequal length.
[deduced]

The sampling interval limits what can be learned about the approach to the cycle. Near
the cycle the isostable coordinate decays as $e^{\kappa t}$ with Floquet exponent
$\kappa<0$, so the fraction that remains after one sampling interval $\Delta t$ is
$e^{-|\kappa|\Delta t}$. The dimensionless product $|\kappa|\Delta t$ measures how
well the sampling resolves the contraction. [deduced]

| $\vert\kappa\vert\Delta t$ | Amplitude remaining after one interval |
|---|---|
| 0.01 | 99.00% |
| 0.1 | 90.48% |
| 1 | 36.79% |
| 3 | 4.98% |
| 5 | 0.67% |
| 10 | 0.0045% |

When $|\kappa|\Delta t$ is large, the first observation after the initial condition already
lies close to the cycle. The initial condition still carries its asymptotic phase,
through the point of the cycle that the trajectory reaches, but little of the
transverse motion is observed. Recovery of the phase and recovery of the amplitude
can therefore need different sampling intervals. The Floquet exponent is an average
over the cycle, and on a slow-fast cycle the local contraction varies widely around
it. [deduced]

The sampling interval also interacts with the period. A trajectory on the cycle that
is sampled at an interval commensurate with the period visits a finite set of phases,
however long it is observed. The [conjugacy
residuals](conjugacy-residuals.md) document shows the ambiguities that sampling at
one interval leaves. [deduced]

The identity of a dataset must include its actual observation times. The current
[GridSpec](../../src/deep_isochron/data/dataset.py#L77) records the two endpoints and
the count. Two grids can agree on all three and still differ at every interior
timestamp after jitter. We propose including the actual grid, or a reproducible
digest of it, in the dataset identity. [code] [deduced]

## 2. Window probability versus temporal weights

The probability of a window and the weights inside it are separate controls, although
both can emphasize the same observation. Consider a window that starts during a fast
transient and ends near the cycle. Sampling that window more often repeats the entire
prediction from the same initial state. Giving the first few predictions more weight
instead changes which part of the transient matters most within the window. The two
choices need not train the model on the same prediction horizons. [deduced]

Write $i$ for the trajectory, $j$ for the index at which an $L$-point window starts
and $k$ for the number of observations between that start and a prediction. The
trajectory is drawn with probability $p_i$, and an admissible window start with
conditional probability $q_{j|i}$. Within the window, nonnegative weights $a_{ijk}$
sum to one over the predictions. For squared Euclidean prediction errors $e_{ijk}$,
averaging first over the predictions, then over the window starts and the
trajectories gives the expected loss per window. [deduced]

$$
\mathcal L=\sum_i p_i\sum_j q_{j|i}\sum_{k=1}^{L-1} a_{ijk}e_{ijk}.
$$

The loss is an average over two measures. The window probabilities $p_i q_{j|i}$
define a measure over the states from which predictions start, and the weights
$a_{ijk}$ define a measure over the prediction horizons. For one trajectory of six
observations $x_0,\dots,x_5$ and windows of four observations, the predictions form
the table below. Window sampling weights its rows, and temporal weighting weights its
columns. [deduced]

| Window start | Horizon $\Delta t$ | Horizon $2\Delta t$ | Horizon $3\Delta t$ |
|---|---|---|---|
| $x_0$ | $x_0\to x_1$ | $x_0\to x_2$ | $x_0\to x_3$ |
| $x_1$ | $x_1\to x_2$ | $x_1\to x_3$ | $x_1\to x_4$ |
| $x_2$ | $x_2\to x_3$ | $x_2\to x_4$ | $x_2\to x_5$ |

A nonuniform window probability changes the objective on purpose. We sample
transient windows more often because they carry more information about the map away
from the cycle, and we average their losses without an importance correction. A
correction would restore the uniform objective, which is the one we mean to leave.
The sampling distribution is part of the scientific definition of the loss, and an
experiment records it. [deduced]

The two measures constrain different properties, which is why the window probability
comes first. Suppose that the transient of every trajectory lasts about $T_{\rm tr}$,
the observation lasts $T_{\rm obs}$ and a window lasts $T_w$. Under uniform sampling
the share of windows that start in the transient is about
$T_{\rm tr}/(T_{\rm obs}-T_w)$, which tends to zero as the observation grows. The
loss then enforces the conjugacy almost only on the cycle, which says little about
its extension into the basin. Temporal weights cannot repair that, because they
cannot put an initial state away from the cycle into a window that lies on it.
[deduced]

Short and long horizons also constrain different properties. For a short elapsed
time $t$, the finite-time residual of the conjugacy is $t$ times the infinitesimal
residual to leading order, so an unnormalized squared error suppresses a short
horizon by the factor $t^2$ even when the vector fields disagree. For a long elapsed
time, a trajectory from a point $x$ has settled on the cycle at the phase of $x$. If
the learned cycle and period are accurate, the prediction error is then the velocity
along the cycle times the phase error at $x$, and its average over one period is
proportional to the squared phase error. A long-horizon error on held-out
trajectories is therefore a candidate for a validation criterion that uses
observations alone and tracks the phase field. The argument assumes an accurate
period, an accurate cycle and settled trajectories, and those assumptions need
checking before the criterion is trusted. [deduced]

The sum starts at the first prediction, $k=1$, because the model receives the state
at $k=0$ as its input. That state is excluded from both the training loss and the
evaluation scores. The [current trajectory
reduction](../../src/deep_isochron/training/losses.py#L33) averages over every
supplied time. For errors of 0, 1 and 4, including the input gives $5/3$, while the
mean of the two prediction errors is $5/2$. A comparison with a historical run
therefore records which denominator each number used. The reconstruction error at
$k=0$ is reported as a quantity of its own, which matters for an autoencoder. [code]
[deduced]

The [start weights](../../src/deep_isochron/data/windows/common.py#L70) determine
which windows enter training, and the weights $a_{ijk}$ act once a window has been
sampled. The default gives each prediction the weight $1/(L-1)$. On an irregular grid,
a prediction after a long interval can represent more elapsed time than a prediction
after a short interval. To approximate a time average by right endpoints, each
prediction receives the fraction of the window's duration that has elapsed since the
preceding observation. With timestamps $t_{i,j}$, that weight is [code] [deduced]

$$
a_{ijk}=\frac{t_{i,j+k}-t_{i,j+k-1}}{t_{i,j+L-1}-t_{i,j}}.
$$

A small example shows the difference. At times 0, 1 and 4, the last prediction
represents three times as much elapsed time as the first, and the errors of the
previous example now give $13/4$. On a regular grid the two rules agree. The
normalization also matters. Normalizing inside each window gives every sampled window
equal influence on the final average. Pooling the durations across windows gives
longer windows more influence, so an experiment records which denominator it uses.
[deduced]

The two rules have different interpretations, and both are offered. Equal weights
treat every measurement alike, which suits independent measurement noise of equal
variance. Weights by elapsed time measure the discrepancy between two trajectories
integrated over time, whatever the density of the observations. The second rule
partly undoes a sampling design that deliberately places more observations on a fast
transition, so equal weights are the default. [deduced]

Overlapping windows explain why the two kinds of weighting can look similar. The
observation at index $m$ of a trajectory is the target of several predictions, and it
receives the total weight $\sum_{j+k=m}p_i q_{j|i} a_{ijk}$ over the admissible pairs
of start and prediction. The same total can come from short predictions that start
nearby or from long predictions that start earlier. To see which parts of the flow
contribute to the loss, we compare the weighted window starts and the weighted
targets with the raw observation counts. [deduced]

When the window weights differ between trajectories, their normalization is a
further choice. Take two trajectories with 10 and 80 transient windows and 90 and 20
settled windows, and give a transient window ten times the weight of a settled one.
Normalizing over all windows together draws the second trajectory 81 percent of the
time. Normalizing within each trajectory draws each trajectory half of the time and
changes only where the windows start within it. The first emphasizes informative
observations wherever they occur, and the second preserves the distribution of
initial conditions. [deduced]

The prediction error keeps the Euclidean norm of the physical coordinates, and the
errors of the individual coordinates are retained. A normalized error would change
the objective at the same time as the sampling, and the effects of the two could not
then be told apart. [deduced]

## 3. Time and transient boundaries

When the observation frequency changes, an experiment can hold the number of
observations per window fixed, or it can hold the physical prediction horizon
approximately fixed. The second is the primary comparison for the slow-fast study,
because the first changes the horizon together with the sampling interval. A regular
grid with spacing $\Delta t$ gives an $L$-point window the duration $(L-1)\Delta t$.
To approximate a requested duration $D>0$, we round $D/\Delta t$ to the nearest whole
number of intervals, round a half upward and keep at least one prediction. One
observation is added for the initial state. [deduced]

$$
L=1+\max(1,\lfloor D/\Delta t+1/2\rfloor).
$$

The experiment records the requested duration, the realized duration and their
difference. The difference is at most half an interval, unless the minimum of one
interval applies. A window that exceeds the available trajectory is rejected.
[deduced]

Half an interval can be a large relative error on a coarse grid. A request of 5 time
units is realized as 5.1 at $\Delta t=0.3$, as 4.5 at $\Delta t=1.5$ and as 6 at
$\Delta t=2$, which are errors of 2, 10 and 20 percent. In a study of the sampling
interval such a difference confounds the comparison. A controlled sweep therefore
uses grids on which the requested duration is exact. One dense dataset is generated
at an interval $\Delta t_0$ for which $D/\Delta t_0$ is an integer, and it is
subsampled at strides that divide that integer. For $D=5$ and $\Delta t_0=0.001$, the
strides 1, 5, 10, 50, 100, 250, 500 and 1,000 all give a duration of exactly 5. The
dense dataset must be accurate enough for the most demanding experiment, since
subsampling cannot restore accuracy. [deduced]

On an irregular grid, three properties cannot all hold, namely a fixed number of
observations per window, a fixed physical duration, and the use of the original
observations alone. We keep the first and the third. A fixed number of observations
keeps the array shape constant across batches while the duration of the window
varies, so the experiment reports the distribution of realized durations.
Interpolating onto a common grid is rejected, because it would supply values between
the observations, which is where the identifiability of the dynamics is in question.
The model uses elapsed times relative to the start of each window. Classifying that
start as early or late, however, requires its absolute time. [deduced]

Sampling and scoring use the same [validation split](validation-split.md). A window
start strictly before the threshold is early, and a start at or after it is late. A
common threshold can later give way to one threshold per trajectory without a change
to this boundary rule. The evaluation weights are stated independently of any
oversampling of early window starts in training, and an empty bin is reported with a
count of zero. [deduced]

The rule classifies a window by where it starts, and the training sampler does not
yet follow it. The [mixed
sampler](../../src/deep_isochron/data/windows/batched.py#L244) draws its early
windows from the starts for which the whole window ends before the threshold, while
the [validation
split](../../src/deep_isochron/training/evaluation.py#L155) calls a window early when
it starts before the threshold. The sampler therefore never draws a window that
starts in the transient and ends after it. Those windows connect a state away from
the cycle to its destination on the cycle, which is the information that determines
the asymptotic phase. We propose classifying by the start in both places, and keeping
the stricter rule as an option for a sensitivity study. [code] [deduced]

## 4. Learning near an unstable equilibrium

More time near an unstable focus does not by itself give a trajectory loss more
evidence about the focus. A trajectory that starts closer to the focus spends more
time near it, and can still say little about its expansion rate. A linear focus shows
how the two effects coexist. [deduced]

Uniform sampling of a box reaches the neighborhood of the equilibrium rarely. The
probability that an initial condition falls within a radius $\epsilon$ of the
equilibrium is proportional to $\epsilon^2$, and trajectories leave a repelling
neighborhood. A large dataset can therefore hold almost no information about the
linearization at the equilibrium. [deduced]

Take polar coordinates in which the radius grows as $\dot r=\alpha r$ with positive
$\alpha$ and the angle advances as $\dot\theta=\beta$. For a trajectory that starts at
radius $r$, the time to reach an outer radius $R$ and the number of revolutions before
it does so are [deduced]

$$
t_{\rm exit}=\frac{\log(R/r)}{\alpha},\qquad
N=\frac{|\beta|}{2\pi\alpha}\log(R/r).
$$

Each equal interval in logarithmic radius contributes the same escape time. For the
FitzHugh–Nagumo spectrum $0.1339\pm 0.9163i$ (Langfield et al. 2014), each factor of
ten in the radius adds about 17.2 time units and 2.51 revolutions. [cited] [deduced]
Sampling initial conditions uniformly in logarithmic radius is a way to vary the time
spent near the equilibrium in this local model. It also places the initial conditions
evenly across the scales of the spiral that the isochrons form there. The
model has limits. Physical coordinates can distort the circles, and the linear
approximation need not extend along the slow manifold. [deduced]

The prediction error depends on the radius in a different way. Suppose that two
smooth vector fields share a fixed point and have the linearizations $A$ and $B$
there. At a displacement $v$ from that point, the leading discrepancy after a short
time $t$ is $t(A-B)v$. Its square is locally of order at most $t^2\Vert v\Vert^2$. A
polar phase with a logarithmic radial term, by contrast, can have a gradient of order
$1/r$. [deduced]

An initial condition closer to the equilibrium can therefore reach a rapidly varying
part of the phase field and still contribute little squared prediction error from a
mismatch in the spectrum. An initial condition ten times closer contributes about a
hundred times less. A displaced learned equilibrium changes this scaling, because it
adds a constant term to the mismatch between the two fields. That displacement is
measured before the dependence of the error on the radius is interpreted. [deduced]

The scaling sets the order of the experiments. The first increases the density of
initial conditions near the equilibrium and checks whether the learned equilibrium
and its spectrum improve. Longer prediction horizons or a normalized loss are tried
only if they do not, and the results are read beside the four ablation runs of the
[conjugacy residuals](conjugacy-residuals.md) document. [deduced]

## 5. Controlled comparisons

Two benefits must be separated, namely the benefit of choosing initial conditions
near the unstable equilibrium and the benefit of collecting more data. Replacing some
of the uniformly drawn initial conditions with focused ones keeps the total count
fixed. Adding focused initial conditions preserves all the original data, so it needs
a second comparison in which the same number of extra initial conditions is drawn
uniformly. [deduced]

The pools are split by trajectory identity before any window or nested subset is
derived. Training and validation sets can then grow without sharing a trajectory,
while the test set and the independent evaluation points stay fixed. The order of the
two operations matters. Subsets taken as prefixes of one seeded permutation are
nested, so a smaller training set is contained in every larger one. If the subset
were drawn first and split afterward, the split would be a new permutation for each
size, and a trajectory could move between training and validation from one size to
the next. In the illustrative design below, every training set uses the first 800
uniform trajectories, and both focused sets use the same additional draw. [deduced]

| Comparison | Uniform | Focused | What remains fixed |
|---|---:|---:|---|
| Baseline | 1,000 | 0 | Reference acquisition |
| Replacement | 800 | 200 | Baseline count |
| Augmentation | 1,000 | 200 | Baseline observations retained |
| Augmentation control | 1,200 | 0 | Augmented count |

Within each comparison, the observation schedules, the optimizer update budgets and
the seeds are matched. The seeds are kept distinct by role, because they measure
different kinds of variability. One seed sets which initial conditions exist in the
pool, one sets which trajectories an experiment selects and how they are split, one
sets the order of the training windows, and one sets the initial parameters of the
model. An experiment also records whether it used the true unstable equilibrium to
choose initial conditions and whether it supplied that location to the model. The two
uses give an experiment different kinds of prior information. [deduced]

A small validation set gives a noisy criterion. Many windows cut from two
trajectories do not carry the information of many independent initial conditions, so
the validation loss of a run with few trajectories is read with that in mind.
[deduced]

Coverage is reported for each radial interval about the equilibrium. The report
gives the number of initial conditions, the number of distinct trajectories that
visit the interval, the number of observations and the estimated residence time, with
the quadrature rule and its resolution. It also compares the admissible window starts
with the probability mass that they receive under sampling. These quantities describe
three distributions that an experiment keeps apart, namely where the data are
collected, where the trajectories spend their time, and where the optimizer receives
its information. Adaptive acquisition, variable-length arrays and noisy observations
remain for later work. [deduced]

## Decisions

- Use nearest interval count with upward half ties and a minimum of one
  interval for a regular-grid duration request?
- Normalize physical-time weights per window and expose the distinction
  from a single time average across all windows?
- Classify a window as early by its start in both the training sampler and the
  validation split?
- Offer both normalizations of trajectory-dependent window weights, over all windows
  and within each trajectory?
