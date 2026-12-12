---
type: design
kind: derivation
status: draft for review
updated: 2026-12-13
sources:
  - "Evaluation design interview, Q6, Q13, Q26 and Q31"
  - "ADR-0020 and design/phase-field.md"
---

# Comparing phase fields in turns

Two models can assign different phases to every point on the same limit cycle
simply because they start counting turns at different places. Before comparing
their predictions with a reference, we need to put the phase labels on a common
scale. We then keep that calibration fixed as we move away from the cycle.
Otherwise, fitting a new offset near a FitzHugh–Nagumo hairpin could remove a
systematic lag confined to the bend. [deduced]

## 1. Converting between reference and model labels

Suppose we want to draw a reference isochron and its learned counterpart. We know
the reference label, so we need the label that will select the corresponding curve
from the model. When we compare fields on a grid, we start with the model output
and need to convert it back to the reference convention. [deduced]

Write $p$ for the reference phase and $q$ for the raw model output, both in turns.
The offset $b$ is the model phase at reference phase zero. The sign $s$ is $+1$
when the labels advance in the same direction and $-1$ when they advance in
opposite directions. The first expression gives the model label for a curve and
the second gives the aligned phase at a point. [deduced]

$$
q_{\rm target} = (s p + b) \bmod 1,
\qquad
p_{\rm aligned} = s(q-b) \bmod 1.
$$

For example, take a rotating circle with a shift of 0.2 turns and reversed labels.
With $s=-1$ and $p=0.9$, the first map gives a target of 0.3 after wrapping.
Sending that label back through the second map recovers 0.9. The round trip gives
a check on the order of subtraction and sign reversal. [deduced]

Compute the signed error as `phase_difference(p_aligned, p)`. The order matters at
a half-turn tie because
[numerics.py](../../src/deep_isochron/utils/numerics.py#L112) returns positive one
half. Applying the sign after wrapping can reverse that convention. [code]
[deduced]

[ADR-0020](../decisions/0020-phase-in-turns.md) sets the forward phase advance to
$1/T$ for a cycle of period $T$, whether it rotates clockwise or counterclockwise.
We therefore propose fixing $s=+1$ for the current models when both outputs
advance in turns. The sign of a spatial Jacobian determinant alone cannot tell us
how a model labels phase. [deduced]

The present [alignment
routine](../../src/deep_isochron/training/evaluation.py#L85) tries both signs.
Keep that search available by explicit request when the convention is unknown. If
a model is known to reverse the labels, the caller can fix the negative sign
directly. [code] [deduced]

## 2. Choosing the points that set the phase origin

On a slow-fast cycle, the oscillator may spend much of its period on a short arc.
Sampling uniformly in time gives that arc more influence than sampling uniformly
in arc length. A time average over one complete period is independent of where we
begin the integral, by periodicity. We propose using it when a reference cycle is
available. [deduced]

| Calibration | What determines the offset | Failure to report |
|---|---|---|
| Reference cycle average | Sample equal increments of reference time over one period, omitting the repeated endpoint. Evaluate both phases at the same points. | Invalid points or weak circular agreement |
| Section crossing | Use the model phase where its cycle crosses the reference section in the specified direction. | No crossing, tangency or ambiguous crossing |
| Paired observations | Fit on a declared set with a reference phase attached to each observation. | A biased or sparse sample can change the fit |

A section crossing provides a natural alternative when an experiment already
defines phase zero by a particular event. The existing [section
construction](../../src/deep_isochron/analysis/model.py#L40) supplies that anchor.
A fit to paired observations needs a phase estimate or another reference, since
the observations alone supply no absolute phase labels. [code] [deduced]

## 3. Fitting an offset on the circle

A small negative offset and a small positive offset lie close together on the
circle even when their labels fall at opposite ends of the unit interval. To
average them, represent each offset by a unit complex number. The direction of the
average gives the fitted offset, and its magnitude measures how closely the
offsets agree. [deduced]

For each candidate sign, use the same valid calibration points with nonnegative
weights $w_i$ and total weight $W=\sum_i w_i$. When $W>0$, the complex average
$R_s$ and fitted offset $b_s$ are [deduced]

$$
R_s = W^{-1}\sum_i w_i \exp(2\pi i(q_i-s p_i)),
\qquad b_s = \arg(R_s)/(2\pi) \bmod 1.
$$

The circular mean minimizes squared chord length. To see this, write the weighted
mean squared distance between the two unit complex representations as
$2-2\operatorname{Re}(e^{-2\pi i b}R_s)$. Rotating the average onto the positive
real axis gives the minimum $2-2|R_s|$. [deduced]

The shortest arc measures a different distance. For offsets 0, 0 and 0.375 turns,
the shortest-arc mean on that interval is 0.125, while the circular mean is about
0.080. Record the loss used to fit the offset separately from the error reported
for the field. [deduced]

If the complex average vanishes, every offset gives the same chordal loss. A tiny
roundoff error could then determine the entire calibration. Report the strength of
the average, the valid weight and any ambiguity. A weak average requires a
declared tolerance or a supplied anchor. When searching over signs, compare their
scores under the declared loss, retain both scores and flag ties. [deduced]

## 4. Measuring error and coverage together

Suppose the model predicts the phase perfectly on half the reference region and
returns no value on the other half. The mean squared error on valid points is
zero. Prediction coverage of one half tells us how little of the region that score
describes. We also need to know how much of the requested region the reference
itself covers. [deduced]

Fix the region and its measure before comparing models. Area weights describe a
physical grid, arc length describes a transect and equal weights describe a sample
of observations. The global measure for the paper remains open. [deduced]

Write $m(A)$ for the weight of a set $A$ within the region. Let $R$ and $P$
contain the usable reference and predicted values respectively, indexed by point.
For signed errors $e_i$ and weights $w_i$, compute reference coverage, prediction
coverage conditional on the reference, and mean squared error on their overlap.
[deduced]

$$
C_{\rm ref}=\frac{m(R)}{m(\text{region})},\qquad
C_{\rm pred}=\frac{m(R\cap P)}{m(R)},\qquad
E=\frac{\sum_{i\in R\cap P}w_i e_i^2}{m(R\cap P)}.
$$

Exclude invalid values before multiplying by weights. Keep counts and denominators
with each score, including a zero denominator when the score is undefined. For
comparisons across models, also consider reporting errors on the points where all
models return usable predictions. [deduced]

The reason for a missing value affects the interpretation. A point known to lie
outside the basin differs from an unconverged [phase estimate](phase-field.md) or
a nonfinite prediction. Plot known basin differences separately and preserve
unknown membership where the evidence is inconclusive. Phase is undefined at the
equilibrium. [deduced]

## 5. Transects and isochrons

A line across a hairpin can intersect the same isochron several times. To locate
those intersections in a sampled phase field, we need to distinguish a return to
the same phase from a jump in the labels where one turn ends and the next begins.
[deduced]

Along a section $x(u)$, keep the parameter, coordinates, raw values, aligned
phases and validity masks. Unwrap the phase on each connected valid interval
independently to obtain a continuous lift. Repeat at finer spacing because an
increment of more than half a turn can alias. [deduced]

For a phase $p_0$, find where the lift reaches any level $p_0+k$ for integer $k$.
Compare the crossing positions with intersections of the [stored
polylines](isochron-comparison.md). A jump across the phase seam alone gives no
evidence of a fold, and a sign change test can miss a tangency. [deduced]

## 6. Independent checks and review

The rotating circle above checks the direction of the calibration. Equal
mass at offsets 0 and 0.5 tests the ambiguous case because the average vanishes.
To check the weights, use a periodic grid on which duplicating the endpoint biases
the discrete average. Finally, repeat a score in unequal batches. The result
should agree with the full calculation because we accumulate the complex sum
before taking its argument. [deduced]

## Decisions

- Use the uniform reference-time average as the standard calibration for
  comparisons with a known cycle, keeping the section and paired fits available?
- Use the minimized chordal loss for an explicitly requested sign search and
  report shortest-arc errors separately?
