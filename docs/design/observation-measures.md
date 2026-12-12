---
type: design
kind: derivation
status: draft for review
updated: 2026-12-13
sources:
  - "Evaluation design interview, Q14–Q19 and Q24–Q29"
  - "ADR-0008 and design/validation-split.md"
---

# The contribution of each observation to the loss

Suppose we want the model to learn the dynamics near the repelling equilibrium of
the FitzHugh–Nagumo system. We could start more trajectories near that
equilibrium, sample the existing trajectories more frequently or train more often
on windows that begin there. All three choices can increase the number of nearby
observations that enter the loss. Only the first adds independent initial
conditions. [deduced]

To tell these experiments apart, count how many distinct trajectories enter a
neighborhood of the equilibrium (the source) and how long they stay. A single
trajectory can account for most of the observations there. We then need to trace
which observations the model uses as initial states and how much weight it gives
the subsequent predictions. [deduced]

## 1. Initial conditions and observation times

Even a uniform draw from an annulus needs a convention. Two rings of equal width
have different areas, so a draw that gives them equal probability favors the inner
ring per unit area. A third choice gives equal probability to each doubling of
radius. For an annulus with inner radius $r_0$ and outer radius $r_1$ about a
declared center, draw $u$ uniformly on $[0,1)$ and choose an independent uniform
angle. The following rules convert that draw to a radius. [deduced]

| Intended measure | Radius |
|---|---|
| Equal width in radius | $r_0+u(r_1-r_0)$ |
| Equal planar area | $\sqrt{r_0^2+u(r_1^2-r_0^2)}$ |
| Equal mass per logarithmic interval | $r_0(r_1/r_0)^u$ with $r_0>0$ |

The [existing
UniformAnnulus](../../src/deep_isochron/data/initial_conditions.py#L62) samples
uniformly in radius. The area rule accounts for the factor $r$ in the polar area
element, while the logarithmic rule assigns equal probability to intervals with
equal ratios of endpoints. Record the distribution and mixture counts along with
the original pool identifiers and seeds so another experiment can reuse the draw.
[code] [deduced]

Drawing initial states separately from integration lets us change the observation
times while keeping the starts fixed. On a slow-fast trajectory, a change in
sampling interval can determine whether we observe a fast transition at all.
Retain either a shared time grid or an increasing array for each trajectory with
the same number of observations. [deduced]

The current [GridSpec](../../src/deep_isochron/data/dataset.py#L77) records
endpoints and count. Two grids can agree on all three and still differ at every
interior timestamp after jitter. Include the actual grid or a reproducible digest
of it in the dataset identity. [code] [deduced]

## 2. Window probability versus temporal weights

Consider a window that starts during a fast transient and ends near the cycle.
Sampling that window more often repeats the entire prediction from the same
initial state. Giving the first few predictions more weight changes which part of
the transient matters most within that window. Both choices can emphasize the same
observation, but they need not train the model on the same prediction horizons.
[deduced]

Write $i$ for the trajectory, $j$ for the start of an $L$-point window and $k$ for
the lag from that start. The trajectory has probability $p_i$ and the legal start
has conditional probability $q_{j|i}$. Within the window, nonnegative weights
$a_{ijk}$ sum to one over the predicted lags. For squared Euclidean prediction
errors $e_{ijk}$, averaging first over lags, then starts and trajectories gives
the expected loss per window. [deduced]

$$
\mathcal L=\sum_i p_i\sum_j q_{j|i}\sum_{k=1}^{L-1} a_{ijk}e_{ijk}.
$$

The sum starts at the first prediction because the model receives the state at lag
zero as input. Exclude that state from both training and evaluation. The [current
trajectory reduction](../../src/deep_isochron/training/losses.py#L33) averages
every supplied time. For errors 0, 1 and 4, including the input gives $5/3$ even
though the mean of the prediction errors is $5/2$. Record the denominator when
comparing with historical runs. [code] [deduced]

The [start weights](../../src/deep_isochron/data/windows/common.py#L70) determine
which windows enter training. Once we have sampled a window, the default gives
each prediction weight $1/(L-1)$. On an irregular grid, a prediction after a long
interval can represent more elapsed time than one after a short interval. To
approximate a time average by right endpoints, give each prediction the fraction
of the window's duration since the preceding observation, using timestamps
$t_{i,j}$. [code] [deduced]

$$
a_{ijk}=\frac{t_{i,j+k}-t_{i,j+k-1}}{t_{i,j+L-1}-t_{i,j}}.
$$

At times 0, 1 and 4, the last prediction represents three times as much elapsed
time as the first. The same errors now give $13/4$. On a regular grid the two
rules agree. Normalizing inside each window gives every sampled window equal
influence on the final average. Pooling durations across windows gives longer
windows more influence, so record which denominator the experiment uses. [deduced]

Overlapping windows explain why the two kinds of weighting can look similar. A
target at observation index $m$ receives total weight $\sum_{j+k=m}p_i q_{j|i} a_{ijk}$ over admissible pairs. The same total can come from short predictions
made from nearby starts or long predictions made from earlier starts. Compare
weighted starts and weighted targets alongside raw observation counts to see which
parts of the flow contribute to the loss. [deduced]

## 3. Time and transient boundaries

When we change the observation frequency, we can hold the number of samples fixed
or hold the physical prediction horizon approximately fixed. A regular grid with
spacing $\Delta t$ gives a window of duration $(L-1)\Delta t$. To approximate a
requested duration $D>0$, round to the nearest whole interval count, round half
ties upward and keep at least one prediction. Add one sample for the initial
state. [deduced]

$$
L=1+\max(1,\lfloor D/\Delta t+1/2\rfloor).
$$

Record the requested duration, realized duration and difference. The discrepancy
is at most half a step unless the minimum of one interval applies. Reject windows
that exceed the available trajectory. [deduced]

On irregular grids, a fixed sample count keeps the array shape constant across
batches while the duration varies. Report the distribution of realized durations.
The model uses elapsed times relative to the start of each window, but classifying
that start as early or late requires its absolute time. [deduced]

Use the same [validation split](validation-split.md) for sampling and scoring. A
start strictly before the threshold is early, and a start at or after it is late.
A common threshold can later give way to one threshold per trajectory without
changing the boundary rule. State the evaluation weights independently of any
oversampling of early starts in training and report empty bins with zero count.
[deduced]

## 4. Learning near a repelling equilibrium

A trajectory started closer to a repelling focus can spend more time near it and
still give little evidence about its expansion rate in a trajectory loss. A linear
focus illustrates how these effects coexist. [deduced]

Take coordinates with radial growth $\dot r=\alpha r$ and angular speed
$\dot\theta=\beta$, where $\alpha$ is positive. Starting at radius $r$, the time
to reach an outer radius $R$ and the number of revolutions before exit are
[deduced]

$$
t_{\rm exit}=\frac{\log(R/r)}{\alpha},\qquad
N=\frac{|\beta|}{2\pi\alpha}\log(R/r).
$$

Each equal interval in logarithmic radius contributes the same escape time.
Sampling uniformly in logarithmic radius therefore gives a way to vary the time
spent near the source in this local model. Physical coordinates can distort the
circles, and the linear approximation need not extend along the slow manifold.
[deduced]

The prediction error has a different dependence on radius. Suppose two smooth
fields share a fixed point and have linearizations $A$ and $B$ there. At
displacement $v$ from that point, the leading short-time discrepancy is $t(A-B)v$.
Its square is locally of order at most $t^2\Vert v\Vert^2$, even though a polar
phase with a logarithmic radial term can have a gradient of order $1/r$. [deduced]

Closer starts can therefore probe a rapidly varying phase field while contributing
little squared prediction error from a mismatch in the spectrum. If the learned
equilibrium is displaced, a constant term enters the field mismatch. Measure that
displacement before interpreting how the error scales with radius. [deduced]

## 5. Controlled comparisons

We want to distinguish the benefit of choosing starts near the source from the
benefit of collecting more data. Replacing some uniform starts keeps the total
count fixed. Adding focused starts preserves all the original data, so it needs a
second comparison with the same number of extra uniform starts. [deduced]

Split independent pools by trajectory identity before deriving windows or nested
subsets. Training and validation can then grow without sharing trajectories, while
the test set and independent physical probes stay fixed. In the illustrative
design below, every training set uses the first 800 uniform trajectories and both
focused sets use the same additional draw. [deduced]

| Comparison | Uniform | Focused | What remains fixed |
|---|---:|---:|---|
| Baseline | 1,000 | 0 | Reference acquisition |
| Replacement | 800 | 200 | Baseline count |
| Augmentation | 1,000 | 200 | Baseline observations retained |
| Augmentation control | 1,200 | 0 | Augmented count |

Match observation schedules, optimizer update budgets and seeds within each
comparison. Record whether the experiment used the true source to choose initial
conditions and whether it supplied that location to the model. Those choices give
the experiment different kinds of prior information. [deduced]

For each radial interval, report initial counts, distinct visiting trajectories,
observation counts and estimated residence time, including the quadrature rule and
its resolution. Compare the eligible starts with the probability mass they receive
under sampling. Adaptive acquisition, variable-length arrays and noisy
observations remain for later work. [deduced]

## Decisions

- Use nearest interval count with upward half ties and a minimum of one
  interval for a regular-grid duration request?
- Normalize physical-time weights per window and expose the distinction
  from a single time average across all windows?
