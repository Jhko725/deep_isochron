---
type: design
kind: derivation
status: draft for review
updated: 2026-12-13
sources:
  - "Evaluation design interview, Q14–Q19 and Q24–Q29"
  - "ADR-0008 and design/validation-split.md"
---

# Which observations contribute to the loss?

Two experiments can share every trajectory and train on different parts of
the flow. Keep the initial draw, residence time, window distribution and
within-window weights visible separately. A useful first diagnostic counts
how many independent trajectories ever visit the neighborhood of the source.
A long residence by one trajectory may account for most observations there.
[deduced]

## 1. Initial conditions and observation times

For a uniform draw $u$ on $[0,1)$ and an independent uniform angle, choose
a radius by one of the following rules about a declared center. [deduced]

| Intended measure | Radius |
|---|---|
| Equal width in radius | $r_0+u(r_1-r_0)$ |
| Equal planar area | $\sqrt{r_0^2+u(r_1^2-r_0^2)}$ |
| Equal mass per logarithmic interval | $r_0(r_1/r_0)^u$ with $r_0>0$ |

The [existing UniformAnnulus](../../src/deep_isochron/data/initial_conditions.py#L62)
draws uniform radius. Planar area instead integrates the factor $r$ in polar
coordinates. The logarithmic rule assigns the same probability to intervals
with equal ratios of endpoints. Record the distribution, mixture counts,
original pool identifiers and seeds. [code] [deduced]

Draw initial states separately from integration. Retain timestamps shared by
all trajectories or individual increasing arrays with equal counts. Include
the actual grid or its reproducible digest in dataset identity. The current
[GridSpec](../../src/deep_isochron/data/dataset.py#L77) uses endpoints and
count. These cannot distinguish two different interior jitters. [code] [deduced]

## 2. Window probability versus temporal weights

Let $i$ identify a trajectory, $j$ a start and $k$ a lag within an $L$-point
window. Let $p_i$ be the probability of the trajectory and $q_{j|i}$ the
conditional probability of a legal start. For nonnegative normalized temporal
weights $a_{ijk}$ and squared Euclidean prediction error $e_{ijk}$ the
expected loss per window is [deduced]

$$
\mathcal L=\sum_i p_i\sum_j q_{j|i}\sum_{k=1}^{L-1} a_{ijk}e_{ijk}.
$$

Use lag zero as input. Exclude it from prediction training and reporting.
The [current trajectory reduction](../../src/deep_isochron/training/losses.py#L33)
averages all supplied times. For errors 0, 1 and 4, passing all three yields
$5/3$ while the intended score is $5/2$. Record the changed denominator when
comparing with historical runs. [code] [deduced]

The [start weights](../../src/deep_isochron/data/windows/common.py#L70)
control which windows the model sees. Within each window use equal weights
$1/(L-1)$ by default. A time average by right endpoints uses [code] [deduced]

$$
a_{ijk}=\frac{t_{i,j+k}-t_{i,j+k-1}}{t_{i,j+L-1}-t_{i,j}}.
$$

For times 0, 1 and 4 and the preceding errors, this gives $13/4$.
On a regular grid both rules agree. Averaging these normalized window scores
gives each sampled window equal weight. Pooling all durations instead would
give longer windows more influence. Declare the denominator. [deduced]

A target at observation index $m$ receives total weight
$\sum_{j+k=m}p_i q_{j|i} a_{ijk}$ over admissible pairs. Two windows can
predict the same observation from different initial states. Matching this
marginal weight need not match the distribution of prediction horizons.
Compare weighted starts and weighted targets alongside raw observation counts.
[deduced]

## 3. Time and transient boundaries

For a regular grid a window covers $(L-1)\Delta t$. A proposed nearest-grid
rule for requested duration $D>0$ is [deduced]

$$
L=1+\max(1,\lfloor D/\Delta t+1/2\rfloor).
$$

Report the request, realized duration and difference. The maximum error is
half a step unless the minimum of one interval binds. Reject a window longer
than the available trajectory. Use a fixed count on irregular grids, with
elapsed times relative to each start. Report the distribution of realized
durations. Preserve absolute times for classifying starts. [deduced]

Follow the [validation split](validation-split.md) with early starts strictly
before the threshold and late starts at or after it. The threshold may later
be indexed by trajectory. Use identical boundary semantics for sampling and
scoring. Keep evaluation weights explicit even if training oversamples early
starts. Report empty bins with zero count. [deduced]

## 4. What a source neighborhood teaches

In coordinates where a linear focus has $\dot r=\alpha r$ and
$\dot\theta=\beta$, the escape time from $r$ to $R$ and the number of
revolutions before exit are [deduced]

$$
t_{\rm exit}=\frac{\log(R/r)}{\alpha},\qquad
N=\frac{|\beta|}{2\pi\alpha}\log(R/r).
$$

Equal logarithmic intervals contribute equal escape times in this model.
The physical coordinates can distort these circles. The local linear
approximation does not describe a whole slow manifold. [deduced]

If two smooth fields agree on a fixed point and have linearizations $A$
and $B$, their short-time discrepancy at displacement $v$ starts with
$t(A-B)v$. Its square is of order at most $t^2\Vert v\Vert^2$ locally. A polar
phase with a logarithmic radial term can have gradient of order $1/r$.
Thus denser starts may add little squared-error signal about the spectrum.
A displaced equilibrium adds a constant field mismatch and changes that
argument. Check source displacement before interpreting a scaling plot.
[deduced]

## 5. Controlled comparisons

Split independent pools by trajectory identity before deriving windows or
nested subsets. Keep training and validation disjoint as both grow. Reserve
a fixed test set and independent physical probes. In the following example,
reuse the first 800 uniform trajectories in every training set and draw the
focused group once. Counts illustrate the design. [deduced]

| Comparison | Uniform | Focused | What remains fixed |
|---|---:|---:|---|
| Baseline | 1,000 | 0 | Reference acquisition |
| Replacement | 800 | 200 | Baseline count |
| Augmentation | 1,000 | 200 | Baseline observations retained |
| Augmentation control | 1,200 | 0 | Augmented count |

Match observation schedules, optimizer update budgets and seeds within each
contrast. Record any use of the true source during acquisition separately
from supplying it to the model. Report initial counts, distinct visiting
trajectories, observation counts, estimated residence time, eligible starts
and sampled mass by radius. State the residence quadrature and its resolution.
Keep adaptive acquisition, variable-length arrays and noisy data for later.
[deduced]

## Decisions

- Use nearest interval count with upward half ties and a minimum of one
  interval for a regular-grid duration request?
- Normalize physical-time weights per window and expose the distinction
  from a single time average across all windows?
