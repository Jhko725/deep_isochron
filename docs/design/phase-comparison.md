---
type: design
kind: derivation
status: draft for review
updated: 2026-12-15
sources:
  - "Evaluation design interview, Q2–Q4, Q6, Q13, Q26 and Q31"
  - "Joon's decisions of 2026-12-15"
  - "ADR-0020 and design/phase-field.md"
---

# Comparing phase fields in turns

This document defines how a learned asymptotic phase is compared with a reference
phase. The comparison has two steps. An alignment first converts the model's phase
values to the convention of the reference, and it consists of an orientation and an
offset that are fitted once for each checkpoint. A signed error is then computed at
every evaluation point, together with the coverage that says how much of the region
the error describes. [deduced]

The alignment is needed because the origin of phase is a convention. Two models can
assign different phases to every point of the same limit cycle only because they start
counting turns at different places. The alignment is fitted once and then kept fixed
away from the cycle, because a new fit in each region would hide the errors that we
want to see. Near a hairpin of a FitzHugh–Nagumo isochron, for example, a fresh offset
could remove a systematic lag that is confined to the fold. [deduced]

One offset is enough for the whole basin. Suppose that two continuous phase functions
both advance by $t/T$ along every trajectory of a cycle with period $T$. Their
difference is then constant along each trajectory. It is constant on the cycle,
because the flow carries any point of the cycle to any other, and every trajectory of
the basin approaches the cycle. By continuity the difference takes the same value
throughout the basin. The offset can therefore be fitted on the cycle alone, and no
observation away from the cycle is needed to determine it. [deduced]

## 1. Converting between reference and model phases

The alignment is used in both directions. To draw a reference isochron beside its
learned counterpart, we know the reference phase and need the model phase that selects
the corresponding learned curve. To compare two fields on a grid, we start from the
model output and convert it to the convention of the reference. [deduced]

Write $\Theta$ for the reference asymptotic phase and $\widehat\Theta_{\rm raw}$ for
the raw model output, both in turns. The offset $b$ is the raw model phase at
reference phase zero. The orientation $s$ is $+1$ when the two phases advance in the
same direction and $-1$ when they advance in opposite directions. The first
expression below gives the raw model phase $\widehat\Theta_{\rm target}$ of the
learned curve that matches the reference isochron of phase $\Theta$. The second gives
the aligned phase $\widehat\Theta$ at a point, which is the quantity compared with
$\Theta$. [deduced]

$$
\widehat\Theta_{\rm target} = (s\Theta + b) \bmod 1,
\qquad
\widehat\Theta = s(\widehat\Theta_{\rm raw}-b) \bmod 1.
$$

A rotating circle with an offset of 0.2 turns and reversed orientation gives a worked
check. With $s=-1$ and $\Theta=0.9$, the first map gives a target of 0.3 after
wrapping, and the second map sends 0.3 back to 0.9. The round trip tests the order of
the subtraction and the reversal. [deduced]

The signed error is `phase_difference(aligned, reference)`, which is positive when the
aligned phase $\widehat\Theta$ is ahead of the reference phase $\Theta$. The order of
the operations matters at a tie of half a turn, where
[numerics.py](../../src/deep_isochron/utils/numerics.py#L112) returns positive one
half. Applying the orientation after wrapping can reverse that convention. [code]
[deduced]

The alignment takes an explicit orientation, and its default is $s=+1$. **[decided
2026-12-15]** [ADR-0020](../decisions/0020-phase-in-turns.md) sets the forward advance of
phase to $1/T$ for a cycle of period $T$, whether the cycle rotates clockwise or
counterclockwise, so a model that follows the same convention has the orientation of
the reference. The sign of the Jacobian determinant of a spatial map cannot settle the
orientation of a model's phase. [deduced]

The present [alignment
routine](../../src/deep_isochron/training/evaluation.py#L85) tries both orientations.
[code] That search stays as it is and runs by explicit request only, for a model whose
convention is unknown, and no further method of matching orientations is built.
**[decided 2026-12-15]** When a model is known to reverse the phase, the caller fixes
$s=-1$ directly. [deduced]

## 2. Choosing the points that set the phase origin

The offset is fitted on a set of alignment points, and the choice of that set affects
the fit. The standard alignment is a time average over one period of the reference
cycle, whenever a reference cycle is available, and the two other alignments of the
table stay available. **[decided 2026-12-15]** On a slow-fast cycle the oscillator may spend much of
its period on a short arc, so sampling uniformly in time gives that arc more influence
than sampling uniformly in arc length. Uniform sampling in time is the invariant
measure of the flow on the cycle, and by periodicity the average does not depend on
where the integral begins. [deduced]

| Alignment | What determines the offset | Failure that the result reports |
|---|---|---|
| Reference cycle average | Sample equal increments of reference time over one period, omitting the repeated endpoint. Evaluate both phases at the same points. | Invalid points or weak circular agreement |
| Section crossing | Use the model phase where its cycle crosses the reference section in the specified direction. | No crossing, tangency or ambiguous crossing |
| Paired observations | Fit on a declared set with a reference phase attached to each observation. | A biased or sparse sample can change the fit |

The two other alignments serve particular experiments. A section crossing is the
natural choice when an experiment already defines phase zero by an event, and the
existing [section construction](../../src/deep_isochron/analysis/model.py#L40)
supplies that anchor. A fit to paired observations needs a phase estimate or another
reference, since observations alone carry no absolute phase. Its offset also changes
with the population of observations, so the same model can receive different offsets
on a grid and along an isochron. [code] [deduced]

A section alignment can be read in two ways, and the two answer different questions.
The first takes the model phase at the point where the reference cycle crosses the
section, which is the phase that the model assigns to the reference event. The second
takes the model phase where the model's own cycle crosses the section, which is what
the existing construction computes. The two agree for an exact model. The second
suits an experiment whose phase zero is an observable event, but it is sensitive to a
section that the flow crosses at a shallow angle. For a section $g(x)=0$, a
displacement $\delta x$ of the cycle moves the crossing time by about
$-\nabla g\cdot\delta x/(\nabla g\cdot F)$, which is large where $\nabla g\cdot F$ is
small. That sensitivity can matter on a slow-fast cycle. [code] [deduced]

The choice of alignment changes the error that is reported for the same model.
Suppose that the model phase along the reference cycle is
$\Theta+\delta+\varepsilon\cos(2\pi\Theta)$ for a small $\varepsilon$. The cycle
average recovers the offset $\delta$ and leaves a root mean square (RMS) error of
$|\varepsilon|/\sqrt{2}$. The model phase at the reference crossing $\Theta=0$ gives
the offset $\delta+\varepsilon$ and leaves an RMS error of
$\sqrt{3/2}\thinspace|\varepsilon|$, which is larger by a factor of $\sqrt{3}$.
Neither number is wrong. The first measures agreement after the best constant offset
is removed, and the second measures agreement relative to the event. A reported error
therefore names its alignment. [deduced]

## 3. Fitting an offset on the circle

An offset is a point on a circle, so the fit averages on the circle. A small negative
offset and a small positive offset lie close together there, even though their values
fall at opposite ends of the unit interval. To average offsets, we represent each one
by a unit complex number. The direction of the average gives the fitted offset, and
its magnitude measures how closely the individual offsets agree. [deduced]

Each candidate orientation uses the same valid alignment points, indexed by $j$, with
nonnegative weights $w_j$ and total weight $W=\sum_j w_j$. When $W>0$, the complex
average $R_s$ and the fitted offset $b_s$ for orientation $s$ are [deduced]

$$
R_s = W^{-1}\sum_j w_j \exp\left(2\pi i(\widehat\Theta_{{\rm raw},j}-s\Theta_j)\right),
\qquad b_s = \arg(R_s)/(2\pi) \bmod 1.
$$

The fitted offset, which is the circular mean, minimizes the weighted mean squared
chord length. The weighted mean squared distance between the two unit complex
representations is $2-2\operatorname{Re}(e^{-2\pi i b}R_s)$. Rotating the average onto
the positive real axis gives the minimum, $2-2|R_s|$. [deduced]

The shortest arc is a different distance, and it has a different minimizer. For
offsets of 0, 0 and 0.375 turns, the mean along the shortest arc on that interval is
0.125, while the circular mean is about 0.080. The two agree to leading order when
the discrepancies are small. A result therefore records the loss that fitted the
offset separately from the error that is reported for the field. [deduced]

A weak average makes the fit unreliable. If the complex average vanishes, every
offset gives the same chordal loss, and a tiny roundoff error could then determine the
whole alignment. The result reports the magnitude of the average, the valid weight and
any ambiguity. A fit with a weak average needs a declared tolerance or a supplied
anchor. A requested search over orientations retains the scores of both candidates
and flags a tie. The choice of its loss hardly matters, because the average for the
wrong orientation is near zero and the average for the right one is near one.
[deduced]

An anchor can also be supplied as a known offset. A later experiment may fix the
phase origin in the model itself, by rotating the latent plane so that a chosen point
of the cycle has latent angle zero. The offset is then known in advance, and the
offset that the cycle average fits becomes a measured error. That experiment is
outside the three implementation rounds. **[decided 2026-12-15]**

The alignment is a result of its own, separate from any comparison. It holds the
orientation, the offset, the fitting method, the alignment points and the magnitude of
the average. The residuals and the RMS error belong to a particular comparison,
because the same alignment is applied to many sets of points. [deduced]

## 4. Measuring error and coverage together

An error is reported with the coverage of the points that it describes. Suppose that
a model predicts the phase perfectly on half of the reference region and returns no
value on the other half. The mean squared error on the valid points is zero, and only
the prediction coverage of one half shows how little of the region that score
describes. We also need to know how much of the requested region the reference itself
covers. [deduced]

Each point falls into one of four cases, and the cases have different meanings.
[deduced]

| Reference phase | Learned phase | Interpretation |
|---|---|---|
| Defined | Defined | A quantitative comparison is possible. |
| Defined | Undefined | The model fails to represent part of the reference basin. |
| Undefined | Defined | The model assigns a phase beyond the reference basin. |
| Undefined | Undefined | Neither phase is defined. |

The second and third cases measure how well the model has learned the basin, which is
a separate question from how well it has learned the phase inside it. No penalty is
assigned to an undefined prediction, because any value chosen for a point without a
phase would be arbitrary. [deduced]

The region and its measure are fixed before models are compared. Area weights
describe a physical grid, arc length describes a transect and equal weights describe a
sample of observations. Refining a grid near a hairpin changes the measure unless the
weights compensate, so placing more evaluation points in a region must be kept apart
from giving that region more importance. The global measure for the paper remains
open. [deduced]

Write $m(A)$ for the total weight of a set $A$ of points within the region. Let $R$
be the set of points with a usable reference value and $P$ the set of points with a
usable prediction. For signed errors $e_i$ and weights $w_i$, the three quantities
below are the reference coverage, the prediction coverage conditional on the
reference, and the mean squared error on the overlap. [deduced]

$$
C_{\rm ref}=\frac{m(R)}{m(\text{region})},\qquad
C_{\rm pred}=\frac{m(R\cap P)}{m(R)},\qquad
E=\frac{\sum_{i\in R\cap P}w_i e_i^2}{m(R\cap P)}.
$$

Invalid values are excluded before the errors are multiplied by the weights. Each
score keeps its count and its denominator, including a zero denominator when the score
is undefined. A comparison across models uses one fixed region that is prescribed
independently of every model, with the failures of each model reported separately,
and it assigns no penalty to an undefined prediction. **[decided 2026-12-15]** The errors on the points where all models return a usable prediction are
a useful supplement. Scoring each model on its own valid points alone would let a
model look more accurate because the region where it fails was left out. [deduced]

The reason for a missing value affects its interpretation. A point that is known to
lie outside the basin differs from an unconverged [phase estimate](phase-field.md)
and from a nonfinite prediction. Known differences between the reference basin and
the learned basin are plotted separately, and basin membership stays unknown where the
evidence is inconclusive. Phase is undefined at the equilibrium. A large value is not
an invalid one, so an extreme error or gradient near the equilibrium is kept and
shown. [deduced]

## 5. Transects and isochrons

A transect is a line across the region along which we evaluate the phase. It shows a
fold directly, because a line across a hairpin can intersect the same isochron several
times. To locate those intersections in a sampled phase field, we must distinguish a
return to the same phase from the jump in value where one turn ends and the next
begins. [deduced]

Along a transect $x(u)$, the result keeps the parameter, the coordinates, the raw
values, the aligned phases and the validity masks. The phase is unwrapped on each
connected valid interval independently, which gives a continuous lift. The
calculation is repeated at finer spacing, because an increment of more than half a
turn between neighboring samples aliases. [deduced]

For a phase $\Theta_0$, the crossings are the positions where the lift reaches a
level $\Theta_0+k$ for some integer $k$. These positions are compared with the
intersections of the transect and the [stored polylines](isochron-comparison.md). A
jump across the phase seam alone gives no evidence of a fold, and a test for a change
of sign can miss a tangency. [deduced]

A transect turns the geometry of the foliation into quantities of one variable. Take a
learned and a reference phase along the same transect. We can compare the two lifts,
the number of crossings at a given phase, the positions of the crossings, the
separation between neighboring crossings and the local extrema of the lift. The
separation between neighboring crossings gives a natural measure of the smallest
spacing between branches that a model resolves. One transect can miss a fold or meet
it tangentially, so a family of transects is used. [deduced]

The phase error and the displacement of an isochron are different measures, linked by
the phase gradient. A phase error $\delta\Theta$ at a point displaces the level set
there by about $\delta\Theta/\Vert\nabla\Theta\Vert$ along the normal. Where the
gradient is large, a large phase error corresponds to a small displacement, and where
it is small the reverse holds. Two models can therefore be ranked differently by
phase error and by [curve distance](isochron-comparison.md). A small phase error also
does not bound the error of the phase gradient, on which the phase sensitivity
depends, so the gradient is compared separately where it matters. [deduced]

## 6. Independent checks and review

Four checks are independent of any trained model. The rotating circle of §1 checks
the direction of the alignment. Equal weight at offsets of 0 and 0.5 tests the
ambiguous case, because the average vanishes. A periodic grid on which duplicating the
endpoint biases the discrete average checks the weights. Finally, a score that is
computed in unequal batches should agree with the full calculation, because the
complex sum is accumulated before its argument is taken. [deduced]
