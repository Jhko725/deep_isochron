---
type: design
kind: method
status: draft for review
updated: 2026-12-13
sources:
  - "Evaluation design interview, Q13, Q26 and Q32"
  - "design/isochrons.md"
  - "Huttenlocher et al. 1993"
  - "Dubuisson & Jain 1994"
  - "Alt & Godau 1995"
---

# Comparing isochrons on a common region

## 1. The problem

Has a learned isochron reached the bend of a reference hairpin? Report where
the reference lies far from the prediction, and where the prediction adds
geometry. Preserve the two directions even when reporting a single maximum.
At first, inspect the curves and [transects](phase-comparison.md) visually.
The comparison does not require a definition of a hairpin. [deduced]

Pair a reference curve of phase $p$ with the learned curve at $(s p+b)\bmod 1$.
Use one calibration per checkpoint. Work in common physical coordinates with
a declared Euclidean scale. Record the window, units and source location of
each system. Translating the curves to make the sources coincide would hide
the displacement that S1 measures. [deduced]

## 2. What exists

| Approach | What it measures | Consequence for a fold |
|---|---|---|
| Directed Hausdorff distance (Huttenlocher et al. 1993) [cited] | Largest nearest-set separation in each direction | Sensitive to a missed tip and to a single truncated endpoint [deduced] |
| Modified Hausdorff distance (Dubuisson & Jain 1994) [cited] | Averages nearest-point discrepancies in its mean form | An unweighted point average gives dense continuation steps extra influence [deduced] |
| Continuous Fréchet distance (Alt & Godau 1995) [cited] | Matches ordered traversals. The polygonal algorithm takes time $O(mn\log(mn))$ for $m,n$ edges | Useful when traversal order matters. Matching endpoints across truncated halves needs a convention [deduced] |
| Correspondence by equal normalized arc length [deduced] | Linear scan after resampling | Cutting one end shifts every pairing, including on a shared straight segment |
| Fitting a spatial registration before comparison [deduced] | Removes some coordinate mismatch by optimizing the registration | Would absorb physical displacement. Only the phase labels should be aligned here |

The [AUTO regression test](../../tests/test_isochron.py#L249) already checks
sampled points against the other polyline and can reverse the comparison.
The [continuation method](isochrons.md) explains why the two halves can end
at different distances from the source. [code]

The proposed method combines directional maxima with arc-length-weighted
means, RMS distances and quantiles. It measures proximity to a continuous
target polyline and gives an explicit sampling bound on each maximum.
Resolve ordering ambiguities by examining transects before adopting a more
expensive correspondence method. [deduced]

## 3. The method

### 3.1. Prepare the curves

Retain original ordered points, phase, base point, signed arc length, terminal
displacements and stop reasons for the reference. Keep the original radii
for the learned curve. Use linear, logarithmic or user-supplied samples on
each valid interval and include the cycle point. Keep resampling explicit.
Split at gaps, failed points and disconnected pieces. Never join endpoints
across a gap. [deduced]

Clip segments against the declared comparison region and retain the
intersections with its boundary. Filtering vertices alone loses a segment
that crosses the region with both endpoints outside. Mark artificial ends.
For a strictly regional comparison, clip both targets and sources. A separate
question, distance from a regional subset to the full target, must say so
because it can match points outside the region. [deduced]

Record requested, failed and returned phases and both half-curve stops.
[Stage 4](../../src/deep_isochron/analysis/ode/auto/stages.py#L219) can
return `max_steps` as a stop. Flag it as incomplete. Neither an `eta`
stop nor an exit through the box guarantees complete coverage of a chosen
region. Report proximity on available traces with those flags. Never infer
a missing learned fold from an incomplete reference alone. [code] [deduced]

### 3.2. Project onto target segments

Let $P$ be the source polyline, $Q$ the target and $x$ a source vertex.
For a segment from $a$ to $b$ set $v=b-a$. For $v\ne0$ use [deduced]

$$
u=\operatorname{clip}\left(\frac{(x-a)\cdot v}{v\cdot v},0,1\right),
\qquad d(x,[a,b])=\|x-(a+uv)\|.
$$

This minimizes a convex quadratic on the unit interval. A repeated vertex
uses $a$ directly. Mask invalid pairs before the minimum and use a safe
denominator even under vectorized selection. Take the minimum over all
retained target segments. Keep the distance, segment index and interpolation
fraction to locate the nearest point. Tied nearest segments have the same
distance. A single isolated target point permits point distance only. An empty
target produces an undefined distance and explicit missing coverage. [deduced]

A direct scan costs $O(mn)$ for $m$ source points and $n$ target segments.
Chunk both axes and carry the running minimum when the full matrix would
exceed memory. Curves from a concatenated foliation must use only the segments
within the requested phase and component. [deduced]

### 3.3. Reduce each direction separately

Let $d_i=d(x_i,Q)$ and let $\ell_i$ be the length of each retained source edge.
Each end of that edge receives half its length. For total length $L>0$ the
proposed summary for powers $k=1,2$ is [deduced]

$$
M_k(P,Q)=\frac{1}{2L}\sum_i \ell_i (d_i^k + d_{i+1}^k).
$$

Report $M_1$, $\sqrt{M_2}$, weighted quantiles and the largest sampled distance.
Repeat with the curves exchanged. A zero-length source has no arc-length
average. Retain per-phase outputs before combining phases. Equal weight per
phase and equal weight per unit length answer different questions. [deduced]

## 4. Exact and approximated

Projection is exact in real arithmetic for a specified target segment.
The sampled maximum $m_P$ is a lower bound on the continuous directed
Hausdorff distance $h(P,Q)$ of the two polylines. Distance to a nonempty set
is 1-Lipschitz by the triangle inequality. Each source point lies within half
its edge length of a sampled endpoint. Therefore [deduced]

$$
m_P \le h(P,Q) \le
\max_i\left(\max(d_i,d_{i+1})+\ell_i/2\right)
\le m_P+\ell_{\max}/2.
$$

Include isolated points separately in the maxima. Take the larger lower and
upper bounds across the two directions for the symmetric distance. To narrow
the interval, sample inside long source segments without moving the polyline.
For the mean, integrating the two endpoint Lipschitz bounds gives an absolute
quadrature error at most $\sum_i\ell_i^2/(2L)$. For the second moment,
multiply that bound by twice an upper bound on the distance. Quantiles can
jump at ties. Inspect their stability under refinement. [deduced]

These bounds concern the supplied polylines. They cannot bound an unresolved
bend of the true isochron. Repeat the learned evaluation with more latent
radii, and vary AUTO collocation intervals, horizon and maximum continuation
step independently. [The continuation call](../../src/deep_isochron/analysis/ode/auto/stages.py#L301)
sets `DSMAX=10.0`. Changing the first step alone leaves that ceiling in place.
Compare in a fixed window and plot discrepancies against distance to the
physical source. [code] [deduced]

## 5. Oracles

Proposed tests for the implementation round follow. No new tolerance or passing
result is claimed. Put justified roundoff allowances in
[tests/helpers.py](../../tests/helpers.py#L40) and add the corresponding
[verification](../verification.md) rows when the tests exist. [deduced]

| Independent construction | Required result and tolerance rationale |
|---|---|
| Equal horizontal segments separated by 2 | Both means, RMS and maxima are 2. Exactly representable vertices give an exact check. |
| Unit segment against its first half | Forward maximum 0.5 and reverse maximum 0. A knot at 0.5 gives forward mean 0.125 exactly. |
| Source from $(-1,0)$ to $(1,0)$, target the two sides through $(0,1)$ | Endpoints score zero, midpoint distance is $1/\sqrt{2}$. Use a roundoff allowance for the square root. The interval must contain the continuous maximum. |
| A line clipped into two pieces around an excluded disk | A point in the gap cannot project to a fabricated connecting edge. Use a unit disk and a diameter for exact endpoints. |
| Nested polygonal approximations to circles | Compare with the difference in radii. Bound the distance error by the sum of the two sagittas $r(1-\cos(\pi/n))$ for regular polygons. |

Use the existing golden curves for regression. Two AUTO runs can share a bias.
For a separate consistency check, advance by one phase spacing in time and
compare with the next stored curve on its covered region. Report integration
and interpolation sensitivity, especially near the source. [deduced]

## 6. Limits

Nearest segments can switch between the two sides of a hairpin. Two curves
can even cover the same set in a different order. Inspect the overlays and
transect crossings. Keep adaptive subdivision, curvature, fold labels and
feature-specific scores for a later study if proximity fails to distinguish
observed structures. [deduced]

## Decisions

- Use both directed distances, the sampled maximum bounds and arc-length
  summaries as the first geometric comparison?
- Clip both curves to the same region by default and retain truncation flags
  even when the resulting distances are small?
