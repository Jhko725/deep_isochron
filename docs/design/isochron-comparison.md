---
type: design
kind: method
status: draft for review
updated: 2026-12-15
sources:
  - "Evaluation design interview, Q2, Q13, Q26 and Q32"
  - "Joon's decisions of 2026-12-15"
  - "design/isochrons.md"
  - "Huttenlocher et al. 1993"
  - "Dubuisson & Jain 1994"
  - "Alt & Godau 1995"
---

# Comparing isochrons on a common region

## 1. The problem

This method measures the distance between a reference isochron and the learned
isochron of the same phase, as two curves in the plane. It answers how far a learned
curve follows its reference and where the two part. In our preliminary
FitzHugh–Nagumo plots, the learned isochrons appear to end at a misplaced unstable
equilibrium before they reach the hairpin that the reference shows. For now we study
that failure with distances, overlays and [transects](phase-comparison.md), while we
work out which features of a hairpin the models can resolve. [deduced]

A distance between two curves has a direction, and the method reports both
directions. Imagine that the learned curve follows the reference exactly up to the
fold and then stops. Every learned point lies on the reference, so the distance from
the learned curve to the reference is zero everywhere, and only the reverse
comparison reveals the missing tip. Conversely, a learned curve can extend into a
region that the reference never visits. Both directions are kept even when we quote a
single maximum. [deduced]

A learned isochron can fail at a hairpin in several ways, and a distance alone does
not tell them apart. The learned curve can smooth the hairpin away, reproduce it with
too little depth, displace it, separate its two branches too widely, add folds that
the reference lacks, or reproduce its shape at the wrong phase. The method therefore
reports where along the curve each distance occurs, and it is read together with
overlays and transects. Scores for individual features wait until the models produce
folds to score. [deduced]

Three conventions are fixed before any distance is measured. The phase alignment of
the checkpoint pairs a reference curve of phase $\Theta$ with the learned curve at
$(s\Theta+b)\bmod 1$, where $s$ is the orientation and $b$ the offset. The two curves
are compared in common physical coordinates with a declared Euclidean scale. The
result records the comparison region, the units and the location of each system's
unstable equilibrium. The curves are not translated to make the two equilibria coincide, because that translation
would hide the displacement that the first manuscript experiment (S1) measures.
[deduced]

Three numerical errors can enter a reported distance, and the method keeps them
apart. The first is the accuracy of the reference curve, the second is the
discretization of the learned curve, and the third is the approximation of the
distance between the two polylines. Section 4 bounds the third and says how the first
two are assessed. [deduced]

## 2. What exists

The choice of distance depends on whether we care about the physical points that a
curve reaches or about the order in which it reaches them. For the first plots, the
location of a missed fold matters more than a correspondence between every pair of
points. We also need to know how much a single endpoint can affect the result.
[deduced]

| Approach | What it measures | Consequence for a fold |
|---|---|---|
| Directed Hausdorff distance (Huttenlocher et al. 1993) [cited] | Largest nearest-set separation in each direction | Sensitive to a missed tip and to a single truncated endpoint [deduced] |
| Modified Hausdorff distance (Dubuisson & Jain 1994) [cited] | Averages nearest-point discrepancies in its mean form | An unweighted point average gives dense continuation steps extra influence [deduced] |
| Continuous Fréchet distance (Alt & Godau 1995) [cited] | Matches ordered traversals. The polygonal algorithm takes time $O(mn\log(mn))$ for $m,n$ edges | Useful when traversal order matters. Matching endpoints across truncated halves needs a convention [deduced] |
| Correspondence by equal normalized arc length [deduced] | Linear scan after resampling | Cutting one end shifts every pairing, including on a shared straight segment |
| Fitting a spatial registration before comparison [deduced] | Removes some coordinate mismatch by optimizing the registration | Would absorb physical displacement. Only the phase convention should be aligned here |

The repository already measures point-to-segment distances. The [AUTO regression
test](../../tests/test_isochron.py#L249) measures distances from sampled points on one
curve to the line segments of the other, in either direction. The [continuation
method](isochrons.md) also explains why the two halves of an isochron computed by AUTO
can end at different distances from the unstable equilibrium. A large maximum near an
endpoint may therefore reflect how far the computation ran, and not a difference
between the curves. [code] [deduced]

The first geometric comparison reports, in each direction, a maximum together with
the mean, the root mean square (RMS) and quantiles, all weighted by arc length.
**[decided 2026-12-15]** The maximum locates the
worst discrepancy, and the other summaries show how much of the curve it affects.
Measuring the distance to the continuous target polyline, and not to its vertices,
lets us bound the effect of sampling on each maximum. If nearby branches make the
nearest point ambiguous, we inspect transects before adopting a more expensive method
that accounts for the order of traversal. [deduced]

The same comparison serves three pairs of curves. It compares a learned isochron with
its reference, a reference with a refined recomputation of itself, and a reference
advanced by the flow with the reference of the later phase. The method
takes two polylines and knows nothing about the model that produced either. [deduced]

## 3. The method

### 3.1. Prepare the curves

The original samples of each curve are retained, because they show how the curve was
constructed. For the reference, these are the ordered points, the phase, the base
point, the signed arc length, the terminal displacements and the reason that
continuation stopped on each half. For the learned curve, they include the original
radii in latent space. Any later resampling is explicit, so that we can compare it
with the original curve. [deduced]

The learned curve is the image of a latent isochron under the inverse of the learned
map, sampled at chosen latent radii. Radii that are evenly spaced in latent
coordinates are not evenly spaced along the physical curve, and the spacing is least
even where the map deforms the plane most. A fold that the model has learned can
therefore go unresolved by the evaluation. To guard against that outcome, each valid
interval of the learned curve can be sampled linearly, logarithmically or at radii
that the user supplies, with the point on the cycle included. The curve can then be
resampled by physical arc length. Adaptive subdivision is deferred. [deduced]

A gap in a curve must remain a gap. The curve is split at failed points and into its
disconnected pieces before its segments are clipped to the comparison region. A
segment can cross the whole region with both endpoints outside it, so filtering the
vertices alone would lose that segment. An isochron can also enter and leave the
region several times, so that its restriction to the region consists of several
pieces, and joining the retained vertices in order would draw edges across the
excluded parts. The intersections with the boundary of the region are kept and marked
as artificial ends. [deduced]

Both curves are clipped to the same region by default, and the truncation flags are
kept even when the resulting distances are small. **[decided 2026-12-15]** Measuring
from a clipped curve to the full target answers a different question, because the
nearest point may then lie outside the region. A result states explicitly when the
comparison allows such matches. [deduced]

Clipping has a cost near the boundary of the region. A point just inside the region
can have its true nearest point just outside, where the target was cut. The result
stores the segment and the fraction of each projection, so it flags every distance
whose nearest point is an artificial end. Such a distance is an upper bound on the
distance to the unclipped target and not a measurement of it. **[decided
2026-12-15]**

A returned curve can still be incomplete. Each half of an AUTO isochron stops for one
of three recorded reasons, which [Stage
4](../../src/deep_isochron/analysis/ode/auto/stages.py#L219) names `eta`, `box` and
`max_steps`. A half that stops at `max_steps` has exhausted its continuation steps,
and it is still returned as a computed isochron, so a foliation without a failed
phase can contain incomplete curves. We flag such a half as incomplete. Even a stop
at `eta` or an exit through the box cannot guarantee that the curve covers every part
of the chosen region. The result records the requested, failed and returned phases
and the stop reason for each half. Distances on the available curves are reported
with these flags, so that a missing part of the reference cannot by itself count as
evidence of a missed fold. [code] [deduced]

### 3.2. Project onto target segments

The distance from a point to a polyline is the distance to its nearest segment, and
not to its nearest vertex. A point can lie exactly on a target segment and still be
far from both of its vertices. We therefore project each point onto the segments
themselves. Write $P$ for the sampled curve, from whose vertices the distances are
measured, $Q$ for the target polyline and $x$ for a vertex of $P$. For a target
segment from $a$ to $b$, let $v=b-a$. When $v\ne0$, the fraction $u$ along the
segment and the distance to it are [deduced]

$$
u=\operatorname{clip}\left(\frac{(x-a)\cdot v}{v\cdot v},0,1\right),
\qquad d(x,[a,b])=\|x-(a+uv)\|.
$$

The formula follows from a one-dimensional minimization. The squared distance is a
convex quadratic in the fraction along the line through the segment. Clipping its
minimizer to the unit interval selects the nearer endpoint when the projection falls
outside the segment. If the two vertices of the segment coincide, the distance is
taken to $a$ directly. The denominator is kept safe in that case, because vectorized
code evaluates both branches. [deduced]

The distance to the polyline is the minimum over its retained segments. Invalid pairs
are masked before that minimum is taken. The result keeps the distance, the index of
the segment and the interpolation fraction, so that a plot can show the nearest point.
Tied segments give the same distance. An isolated target point supports a distance to
that point only, and an empty target gives an undefined distance and missing coverage.
[deduced]

Scanning $n$ target segments for each of $m$ points of the sampled curve costs
$O(mn)$. If the full matrix exceeds memory, both axes are processed in batches that
carry the smallest distance found so far. When several curves share a concatenated
array, the search is restricted to the requested phase and component. The
concatenated array with offsets is the form in which a foliation is already
[stored](../../src/deep_isochron/analysis/ode/auto/results.py#L278), and it lets one
batched evaluation serve curves of different lengths without padding. [code]
[deduced]

### 3.3. Reduce each direction separately

The summaries are weighted by arc length, so that the density of vertices does not
change them. A continuation solver can take many small steps near a fold, and an
average over vertices would then give the fold more influence each time we refine it.
An average over vertices would also change with the tolerances of AUTO while the
curves themselves stayed the same. The method instead approximates an integral along
the sampled curve, by assigning half of the length of each edge to each of its
endpoints. [deduced]

Let $d_i=d(x_i,Q)$ be the distance from vertex $x_i$ of the sampled curve to the
target, and let $\ell_i$ be the length of the edge from $x_i$ to the next vertex. For
a total retained length $L>0$, the first and second moments are the cases $k=1$ and
$k=2$ of the same formula. [deduced]

$$
M_k(P,Q)=\frac{1}{2L}\sum_i \ell_i (d_i^k + d_{i+1}^k).
$$

Each direction reports the mean $M_1$, the RMS distance $\sqrt{M_2}$, weighted
quantiles and the largest sampled distance. The two curves then exchange roles and the
calculation is repeated. If the sampled curve has zero length, its arc-length average
is undefined. [deduced]

The results are kept for each phase, because the way to combine the phases is a
scientific choice that remains open. Weighting by total arc length gives longer
isochrons more influence, which emphasizes the curves with long excursions and folds.
Giving each isochron equal weight treats the phases alike when they are evenly
spaced. A third option reports no single number and shows the error as a function of
phase, with its mean, median, maximum and upper quantiles. The first comparison
reports the errors by phase, and the single number for a foliation waits for
agreement on its weights. **[decided 2026-12-15]**

## 4. Exact and approximated

The projection is exact, and the sampling of $P$ is the approximation. Projection
gives the exact distance to a specified target segment in real arithmetic. A maximum
can be missed only between the vertices of the sampled curve. The largest distance at
those vertices, $m_P$, is a lower bound on the continuous directed Hausdorff distance
$h(P,Q)$ between the two polylines. [deduced]

The gap between that lower bound and the true value is bounded by the edge lengths.
A point inside an edge of the sampled curve lies within half the edge length of one
of the two endpoints. By the triangle inequality, the distance to a nonempty set is
1-Lipschitz, so the distance at that point can exceed the distance at the endpoint by
at most that amount. Writing $\ell_{\max}$ for the longest edge gives [deduced]

$$
m_P \le h(P,Q) \le
\max_i\left(\max(d_i,d_{i+1})+\ell_i/2\right)
\le m_P+\ell_{\max}/2.
$$

The same bounds extend to the remaining cases. Isolated points are included
separately in the maxima. For the symmetric distance, we take the larger of the two
directional lower bounds and the larger of the two upper bounds. Sampling inside the
long segments of $P$ narrows the interval without changing the polyline. [deduced]

The averages have corresponding bounds. For the mean, integrating the two endpoint
Lipschitz bounds gives an absolute quadrature error of at most
$\sum_i\ell_i^2/(2L)$. For the second moment, that bound is multiplied by twice an
upper bound on the distance. Quantiles can jump at ties, so their stability is checked
as the sampling gets finer. [deduced]

These bounds concern the comparison of two given polylines, and not the accuracy of
the polylines themselves. Refining a straight segment cannot recover a fold that the
original computation missed. To assess the curves, we recompute the learned curve
with more latent radii, and we vary the AUTO collocation intervals, the horizon and
the maximum continuation step independently. The physical region is kept fixed, and
the discrepancies are plotted against the distance to the physical unstable
equilibrium. [deduced]

The three AUTO settings are varied separately because an AUTO isochron has two
discretizations. The collocation mesh sets how accurately each orbit segment of the
boundary value problem is computed. Each continuation step then contributes one point
to the isochron, so the continuation steps set where the curve is sampled. A finer
mesh does not add points to the curve. [The continuation
call](../../src/deep_isochron/analysis/ode/auto/stages.py#L301) sets `DSMAX=10.0`, so
changing the first step alone leaves that ceiling on the step in place. We propose
exposing the maximum step as a setting. [code] [deduced]

The accuracy of the present reference is known away from the unstable equilibrium
and unknown close to it. [isochrons.md](isochrons.md) reports that a rerun reproduces
a stored curve to within $3.6\times 10^{-6}$, and that integrating stored points
forward gives phase errors near $1.6\times 10^{-10}$ turns away from the equilibrium.
[cited] Within $10^{-3}$ of the equilibrium the same check gives up to 0.16 turns.
[cited] That figure does not measure the error of AUTO. The phase gradient grows like
the inverse of the distance to the equilibrium. A small error of position, in the
stored point or in the integration, becomes a large error of phase there, and the
check cannot separate the two. A quantitative comparison near the equilibrium
therefore states the distance down to which the reference has been verified.
[deduced]

## 5. Oracles

The geometries below have known distances, so they test the proposed comparison
independently of any model and of the continuation solver. The table proposes tests
and leaves the numerical tolerances open. When the tests are implemented, any
allowance for roundoff is justified in
[tests/helpers.py](../../tests/helpers.py#L40), and the corresponding
[verification](../verification.md) rows are added. [deduced]

| Independent construction | Required result and tolerance rationale |
|---|---|
| Equal horizontal segments separated by 2 | Both means, RMS and maxima are 2. Exactly representable vertices give an exact check. |
| Unit segment against its first half | Forward maximum 0.5 and reverse maximum 0. A knot at 0.5 gives forward mean 0.125 exactly. |
| Sampled curve from $(-1,0)$ to $(1,0)$, target the two sides through $(0,1)$ | Endpoints score zero, midpoint distance is $1/\sqrt{2}$. Use a roundoff allowance for the square root. The interval must contain the continuous maximum. |
| A line clipped into two pieces around an excluded disk | A point in the gap cannot project to a fabricated connecting edge. Use a unit disk and a diameter for exact endpoints. |
| Nested polygonal approximations to circles | Compare with the difference in radii. Bound the distance error by the sum of the two sagittas $r(1-\cos(\pi/n))$ for regular polygons. |

The reference itself can be checked at three levels. The first is numerical
convergence, which recomputes selected curves with tighter settings and compares
them, and which we recommend for the manuscript. The second is consistency with the
flow, described next. The third is an independent method, such as a phase field
computed by forward integration, for selected regions. The stored golden curves can
detect a regression, but two AUTO runs may share a bias, which is why the second and
third levels exist. [deduced]

The consistency check uses the fact that the flow carries one isochron onto another.
For a foliation of $N$ evenly spaced phases and a cycle of period $T$, a point of the
isochron of phase $\Theta$ that is advanced for the time $kT/N$ lies on the isochron
of phase $\Theta+k/N$. The check advances the points of one stored curve for that
time and measures their distance to the stored curve of the later phase, where that
curve has coverage. The time is a fraction of a period, so the integration error
accumulates less than in a check that integrates for several periods to estimate an
asymptotic phase. The check reports how sensitive the comparison is to integration
and interpolation, especially near the unstable equilibrium. [deduced]

## 6. Limits

A small distance does not show that a model reproduced a fold. Near a hairpin, the
nearest segment can switch from one side of the fold to the other, and two curves can
even cover the same set of points in a different order. Overlays and transect
crossings are inspected before small distances are read as evidence of a reproduced
fold. If those comparisons cannot distinguish the structures that emerge, we revisit
adaptive subdivision, curvature, fold labels and scores for specific features, such
as the position of a tip, the depth of a fold and the separation of its branches.
[deduced]
