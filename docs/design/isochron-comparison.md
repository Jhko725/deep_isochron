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

In our preliminary FitzHugh–Nagumo plots, the learned isochrons appear to end at a
misplaced repelling equilibrium before they reach the hairpin seen in the
reference. We want to find out how far the learned curves follow the reference and
where they depart from it. For now, we can study that question with distances,
overlays and [transects](phase-comparison.md) while we work out which features of
a hairpin the models can resolve. [deduced]

Imagine that the learned curve follows the reference exactly up to the bend and
then stops. Every learned point lies on the reference, so the distance from the
learned curve to the reference is zero everywhere. Reversing the comparison
reveals the missing tip. Conversely, a learned curve can extend into a region that
the reference never visits. We keep both directions even when we quote a single
maximum. [deduced]

Before measuring distances, use the checkpoint's phase calibration to pair a
reference curve of phase $p$ with the learned curve at $(s p+b)\bmod 1$, where $s$
gives the orientation and $b$ the offset. Compare the pair in common physical
coordinates with a declared Euclidean scale. Record the window, units and location
of each source. Translating the sources into coincidence would hide the
displacement measured in the first manuscript experiment (S1). [deduced]

## 2. What exists

The choice of distance depends on whether we care about the physical points that a
curve reaches or the order in which it reaches them. For the first plots, the
location of a missed bend matters more than a correspondence between every pair of
points. We also need to know how much a single endpoint can affect the result.
[deduced]

| Approach | What it measures | Consequence for a fold |
|---|---|---|
| Directed Hausdorff distance (Huttenlocher et al. 1993) [cited] | Largest nearest-set separation in each direction | Sensitive to a missed tip and to a single truncated endpoint [deduced] |
| Modified Hausdorff distance (Dubuisson & Jain 1994) [cited] | Averages nearest-point discrepancies in its mean form | An unweighted point average gives dense continuation steps extra influence [deduced] |
| Continuous Fréchet distance (Alt & Godau 1995) [cited] | Matches ordered traversals. The polygonal algorithm takes time $O(mn\log(mn))$ for $m,n$ edges | Useful when traversal order matters. Matching endpoints across truncated halves needs a convention [deduced] |
| Correspondence by equal normalized arc length [deduced] | Linear scan after resampling | Cutting one end shifts every pairing, including on a shared straight segment |
| Fitting a spatial registration before comparison [deduced] | Removes some coordinate mismatch by optimizing the registration | Would absorb physical displacement. Only the phase labels should be aligned here |

The [AUTO regression test](../../tests/test_isochron.py#L249) already measures
distances from sampled points on one curve to the line segments of the other, in
either direction. The [continuation method](isochrons.md) explains why the two
halves of an isochron computed by AUTO can end at different distances from the
source. A large maximum near an endpoint may therefore reflect how far the
computation ran. [code] [deduced]

We propose reporting a maximum in each direction alongside the mean, root mean
square (RMS) and quantiles weighted by arc length. The maximum locates the worst
discrepancy, while the other summaries tell us how much of the curve it affects.
Measuring distance to the continuous target polyline lets us bound the effect of
sampling on each maximum. If nearby branches make the correspondence ambiguous,
inspect transects before adopting a more expensive method that accounts for order.
[deduced]

## 3. The method

### 3.1. Prepare the curves

The original samples tell us how each curve was constructed. For the reference,
retain the ordered points, phase, base point, signed arc length, terminal
displacements and reasons that continuation stopped. For the learned curve, keep
the original radii in latent space. Sample each valid interval linearly,
logarithmically or at user-supplied radii and include the cycle point. Make any
subsequent resampling explicit so we can compare it with the original trace.
[deduced]

A gap in a trace must remain a gap. Split the curve at failed points and
disconnected pieces before clipping its segments to the comparison region. A
segment can cross the whole region with both endpoints outside, so filtering
vertices alone would lose it. Keep intersections with the boundary and mark those
artificial ends. [deduced]

For a strictly regional comparison, clip both curves. Measuring from a regional
subset to the full target answers a different question because the nearest point
may lie outside the region. State explicitly when the comparison allows such
matches. [deduced]

A returned curve can still be incomplete. [Stage
4](../../src/deep_isochron/analysis/ode/auto/stages.py#L219) can stop at
`max_steps`, which we flag as incomplete. Even an `eta` stop or an exit through
the box cannot guarantee that the trace covers every part of the chosen region.
Record the requested, failed and returned phases and the stop reason for each
half. Report distances on the available traces with these flags so that a missing
part of the reference cannot by itself count as evidence of a missed fold. [code]
[deduced]

### 3.2. Project onto target segments

A point can lie exactly on a target segment and still be far from both of its
vertices. We therefore project onto the segment itself. Write $P$ for the curve
from which we measure (the source polyline), $Q$ for the target polyline and $x$
for a source vertex. For a target segment from $a$ to $b$, let $v=b-a$. When
$v\ne0$, the fraction $u$ along the segment and the distance to it are [deduced]

$$
u=\operatorname{clip}\left(\frac{(x-a)\cdot v}{v\cdot v},0,1\right),
\qquad d(x,[a,b])=\|x-(a+uv)\|.
$$

The squared distance is a convex quadratic in the fraction along the line.
Clipping its minimizer to the unit interval selects the nearer endpoint when the
projection falls outside the segment. If the vertices coincide, use $a$ directly
and keep the denominator safe even when vectorized code evaluates both branches.
[deduced]

Mask invalid pairs before taking the minimum over retained segments. Keep the
distance, segment index and interpolation fraction so a plot can show the nearest
point. Tied segments give the same distance. An isolated target point supports
only a point distance, while an empty target gives an undefined distance and
missing coverage. [deduced]

Scanning $n$ target segments for each of $m$ source points costs $O(mn)$. If the
full matrix exceeds memory, process both axes in batches and carry the smallest
distance found so far. When several curves share a concatenated array, restrict
the search to the requested phase and component. [deduced]

### 3.3. Reduce each direction separately

A continuation solver can take many small steps near a bend. Averaging over
vertices would then give the bend more influence each time we refine it. Instead,
approximate an integral along the source curve by assigning half of each edge's
length to each endpoint. [deduced]

Let $d_i=d(x_i,Q)$ be the distance from source vertex $x_i$ to the target and let
$\ell_i$ be the length of the edge to the next vertex. For total retained length
$L>0$, the first and second moments use powers $k=1,2$ in the same formula.
[deduced]

$$
M_k(P,Q)=\frac{1}{2L}\sum_i \ell_i (d_i^k + d_{i+1}^k).
$$

Report the mean $M_1$, the RMS distance $\sqrt{M_2}$, weighted quantiles and the
largest sampled distance. Then exchange the curves and repeat. If the source has
zero length, its arc-length average is undefined. Keep the results for each phase
so we can later give each phase equal weight or give longer curves proportionally
more influence. [deduced]

## 4. Exact and approximated

Projection gives the exact distance to a specified target segment in real
arithmetic. Sampling the source is where we can miss a maximum. The largest
distance at its vertices, $m_P$, gives a lower bound on the continuous directed
Hausdorff distance $h(P,Q)$ between the polylines. [deduced]

To bound the gap, consider a point inside a source edge. It lies within half the
edge length of a sampled endpoint. By the triangle inequality the distance to a
nonempty set is 1-Lipschitz, so the distance can increase by at most that amount.
Writing $\ell_{\max}$ for the longest edge gives [deduced]

$$
m_P \le h(P,Q) \le
\max_i\left(\max(d_i,d_{i+1})+\ell_i/2\right)
\le m_P+\ell_{\max}/2.
$$

Include isolated points separately in the maxima. For the symmetric distance take
the larger of the two directional lower bounds and the larger of the two upper
bounds. Sampling inside long source segments narrows the interval without changing
the polyline. [deduced]

For the mean, integrating the two endpoint Lipschitz bounds gives an absolute
quadrature error of at most $\sum_i\ell_i^2/(2L)$. For the second moment, multiply
that bound by twice an upper bound on the distance. Quantiles can jump at ties, so
check their stability as sampling gets finer. [deduced]

Refining a straight segment cannot recover a bend that the original computation
missed. To assess the curves themselves, recompute the learned curve with more
latent radii and vary the AUTO collocation intervals, horizon and maximum
continuation step independently. [The continuation
call](../../src/deep_isochron/analysis/ode/auto/stages.py#L301) sets `DSMAX=10.0`,
so changing the first step alone leaves the ceiling in place. Keep the physical
window fixed and plot discrepancies against distance to the physical source.
[code] [deduced]

## 5. Oracles

The following geometries have known distances, so they can test the proposed
comparison independently of either model or continuation solver. When implementing
the tests, justify any allowance for roundoff in
[tests/helpers.py](../../tests/helpers.py#L40) and add the corresponding
[verification](../verification.md) rows. The examples propose tests and leave the
numerical tolerances open. [deduced]

| Independent construction | Required result and tolerance rationale |
|---|---|
| Equal horizontal segments separated by 2 | Both means, RMS and maxima are 2. Exactly representable vertices give an exact check. |
| Unit segment against its first half | Forward maximum 0.5 and reverse maximum 0. A knot at 0.5 gives forward mean 0.125 exactly. |
| Source from $(-1,0)$ to $(1,0)$, target the two sides through $(0,1)$ | Endpoints score zero, midpoint distance is $1/\sqrt{2}$. Use a roundoff allowance for the square root. The interval must contain the continuous maximum. |
| A line clipped into two pieces around an excluded disk | A point in the gap cannot project to a fabricated connecting edge. Use a unit disk and a diameter for exact endpoints. |
| Nested polygonal approximations to circles | Compare with the difference in radii. Bound the distance error by the sum of the two sagittas $r(1-\cos(\pi/n))$ for regular polygons. |

The stored golden curves can detect a regression, but two AUTO runs may share a
bias. For an independent consistency check, advance points for the time
corresponding to one phase spacing. Compare the result with the next stored curve
where it has coverage. Report how sensitive the comparison is to integration and
interpolation, especially near the source. [deduced]

## 6. Limits

Near a hairpin the nearest segment can switch from one side of the bend to the
other. Two curves can even cover the same set in a different order. Inspect
overlays and transect crossings before interpreting small distances as evidence
that the model reproduced the fold. If those comparisons cannot distinguish the
structures that emerge, revisit adaptive subdivision, curvature, fold labels and
feature-specific scores. [deduced]

## Decisions

- Use both directed distances, the sampled maximum bounds and arc-length
  summaries as the first geometric comparison?
- Clip both curves to the same region by default and retain truncation flags
  even when the resulting distances are small?
