---
type: design
kind: derivation
status: draft for review
updated: 2026-12-21
sources:
  - "Evaluation design interview, Q2–Q4, Q6, Q13, Q26 and Q31"
  - "Joon's decisions of 2026-12-15 and 2026-12-21"
  - "ADR-0020 and design/phase-field.md"
---

# Phase comparison — conventions, derivations, and the API they imply

This document defines how a learned asymptotic phase is compared with a reference
phase. It is the reference for the phase comparisons of the `evaluation` round: §1
fixes the symbols and sign conventions, §2 to §4 derive the quantities, §5 relates
the phase error to the displacement of an isochron, §6 lists the API that they imply
and §7 the tests.

The question is whether the learned phase field agrees with the reference phase
field over a region of the basin. Two properties of a phase keep the answer from
being a subtraction at each point. The origin of phase is a convention, so two fields
can differ by a constant everywhere and still have the same isochrons. A phase is
also undefined outside the basin, and a model can return no value where the
reference has one. Each section answers one part of the question.

| section | object | part of the question |
|---|---|---|
| §2 | phase alignment | which constant converts the model's phase to the convention of the reference |
| §3 | phase comparison | how far the aligned phase is from the reference, and on how much of the region |
| §4 | phase transect | whether the model resolves the folds of the isochrons along a line |

The claims below are our own derivations unless a label says otherwise. **[cited]**
names a source, **[code]** marks a statement read in the tree on the date above, and
**[decided]** marks a decision of Joon's with its date.

Companion files: `analysis/model.py` for the alignment, `analysis/comparison/phase.py`
(new) and `tests/test_phase_comparison.py` (new). Related: [conjugacy
residuals](conjugacy-residuals.md) for the transport of the aligned phase, [isochron
comparison](isochron-comparison.md) for distances between curves, and the [phase
field](phase-field.md) for the reference.

---

## 1. Setting and symbols

The **reference phase** is the asymptotic phase of the physical system, computed
from its equations. The **raw model phase** is what a model returns at a physical
state. Both are in turns, and the reference follows
[ADR-0020](../decisions/0020-phase-in-turns.md): it advances forward at $1/T$ for a
cycle of period $T$, whether the cycle rotates clockwise or counterclockwise.

| symbol | meaning | convention |
|---|---|---|
| $\Theta$ | the reference phase | turns, in $[0,1)$ |
| $\widehat\Theta_{\rm raw}$ | the raw model phase | turns |
| $s$ | the **orientation** of the model's phase | $+1$ when the two phases advance in the same direction, $-1$ otherwise |
| $b$ | the **offset** | the raw model phase at reference phase zero, in $[0,1)$ |
| $\widehat\Theta$ | the **aligned phase** | the model phase in the convention of the reference (§2.2) |
| $\widehat\Theta_{\rm target}$ | the **target phase** | the raw model phase of the learned curve that matches the reference isochron of phase $\Theta$ (§2.2) |
| $w_j$, $W$ | the weights of the alignment points and their total | nonnegative, indexed by $j$ |
| $R_s$ | the complex average of the offsets for the orientation $s$ | its direction is the fitted offset (§2.5) |
| $\delta\Theta_i$ | the **signed phase error** at the evaluation point $i$ | aligned minus reference, in $(-1/2,1/2]$ (§3.1) |
| $w_i$, $m(A)$ | the weights of the evaluation points, and the total weight of a set $A$ of them | fixed before models are compared (§3.3) |
| $V_{\rm ref}$, $V_{\rm pred}$ | the points with a usable reference value, and with a usable prediction | |
| $C_{\rm ref}$, $C_{\rm pred}$ | the **reference coverage** and the **prediction coverage** | (§3.3) |
| $E$ | the mean squared phase error on the overlap | turns squared (§3.3) |
| $x(u)$ | a **transect**, a line across the region with the parameter $u$ | (§4) |

## 2. Phase alignment

The alignment answers which constant converts the model's phase to the convention
of the reference. It consists of an orientation and an offset, and it is fitted once
for each checkpoint and each set of alignment points. It is then kept fixed away
from the cycle, because a new fit in each region would hide the errors that we want
to see. Near a hairpin of a FitzHugh–Nagumo isochron, for example, a fresh offset
could remove a systematic lag that is confined to the fold.

### 2.1 One offset for the whole basin

One offset is enough for the whole basin. Suppose that two continuous phase
functions both advance by $t/T$ along every trajectory of a cycle with period $T$.
Their difference is then constant along each trajectory. It is constant on the
cycle, because the flow carries any point of the cycle to any other, and every
trajectory of the basin approaches the cycle. By continuity the difference takes the
same value throughout the basin. The offset can therefore be fitted on the cycle
alone, and no observation away from the cycle is needed to determine it.

### 2.2 The two conversions

The alignment is used in both directions. To draw a reference isochron beside its
learned counterpart, we know the reference phase and need the model phase that
selects the corresponding learned curve. To compare two fields on a grid, we start
from the model output and convert it to the convention of the reference. The first
expression below gives the target phase, and the second gives the aligned phase.

$$
\widehat\Theta_{\rm target} = (s\Theta + b) \bmod 1,
\qquad
\widehat\Theta = s(\widehat\Theta_{\rm raw}-b) \bmod 1.
$$

A rotating circle with an offset of 0.2 turns and reversed orientation gives a
worked check. With $s=-1$ and $\Theta=0.9$, the first map gives a target of 0.3
after wrapping, and the second map sends 0.3 back to 0.9. The round trip tests the
order of the subtraction and the reversal.

### 2.3 Orientation

The alignment takes an explicit orientation, and its default is $s=+1$. **[decided
2026-12-15]** ADR-0020 sets the forward advance of phase to $1/T$ for either
direction of rotation, so a model that follows the same convention has the
orientation of the reference. The sign of the Jacobian determinant of a spatial map
cannot settle the orientation of a model's phase.

The present [alignment
routine](../../src/deep_isochron/training/evaluation.py#L85) tries both
orientations. **[code]** That search stays as it is and runs by explicit request
only, for a model whose convention is unknown, and no further method of matching
orientations is built. **[decided 2026-12-15]** When a model is known to reverse the
phase, the caller fixes $s=-1$ directly.

### 2.4 Alignment points

The offset is fitted on a set of alignment points, and the choice of that set
affects the fit. The standard alignment is a time average over one period of the
reference cycle, whenever a reference cycle is available, and the two other
alignments of the table stay available. **[decided 2026-12-15]** On a slow-fast
cycle the oscillator may spend much of its period on a short arc, so sampling
uniformly in time gives that arc more influence than sampling uniformly in arc
length. Uniform sampling in time is the invariant measure of the flow on the cycle,
and by periodicity the average does not depend on where the integral begins.

| alignment | what determines the offset | failure that the result reports |
|---|---|---|
| reference cycle average | Sample equal increments of reference time over one period, omitting the repeated endpoint. Evaluate both phases at the same points. | invalid points or weak circular agreement |
| section crossing | Use the model phase where its cycle crosses the reference section in the specified direction. | no crossing, tangency or ambiguous crossing |
| paired observations | Fit on a declared set with a reference phase attached to each observation. | a biased or sparse sample can change the fit |

The two other alignments serve particular experiments. A section crossing is the
natural choice when an experiment already defines phase zero by an event, and the
existing [section construction](../../src/deep_isochron/analysis/model.py#L40)
supplies that anchor. **[code]** A fit to paired observations needs a phase estimate
or another reference, since observations alone carry no absolute phase. Its offset
also changes with the population of observations, so the same model can receive
different offsets on a grid and along an isochron.

A section alignment can be read in two ways, and the two answer different questions.
The first takes the model phase at the point where the reference cycle crosses the
section, which is the phase that the model assigns to the reference event. The
second takes the model phase where the model's own cycle crosses the section, which
is what the existing construction computes. **[code]** The two agree for an exact
model. The second suits an experiment whose phase zero is an observable event, but
it is sensitive to a section that the flow crosses at a shallow angle. For a section
$g(x)=0$ and the physical vector field $F$, a displacement $\delta x$ of the cycle
moves the crossing time by about $-\nabla g\cdot\delta x/(\nabla g\cdot F)$, which is
large where $\nabla g\cdot F$ is small. That sensitivity can matter on a slow-fast
cycle.

The choice of alignment changes the error that is reported for the same model.
Suppose that the raw model phase along the reference cycle is
$\Theta+b+\varepsilon\cos(2\pi\Theta)$ for a small $\varepsilon$. The cycle average
recovers the offset $b$ and leaves a root mean square (RMS) error of
$\vert\varepsilon\vert/\sqrt{2}$. The model phase at the reference crossing
$\Theta=0$ gives the offset $b+\varepsilon$ and leaves an RMS error of
$\sqrt{3/2}\thinspace\vert\varepsilon\vert$, which is larger by a factor of
$\sqrt{3}$. Neither number is wrong. The first measures agreement after the best
constant offset is removed, and the second measures agreement relative to the event.
A reported error therefore names its alignment.

### 2.5 The fit on the circle

An offset is a point on a circle, so the fit averages on the circle. A small
negative offset and a small positive offset lie close together there, even though
their values fall at opposite ends of the unit interval. To average offsets, we
represent each one by a unit complex number. The direction of the average gives the
fitted offset, and its magnitude measures how closely the individual offsets agree.

Each candidate orientation uses the same valid alignment points. When $W>0$, the
complex average $R_s$ and the fitted offset $b_s$ for the orientation $s$ are

$$
R_s = W^{-1}\sum_j w_j \exp\left(2\pi i(\widehat\Theta_{{\rm raw},j}-s\Theta_j)\right),
\qquad b_s = \arg(R_s)/(2\pi) \bmod 1.
$$

The fitted offset, which is the circular mean, minimizes the weighted mean squared
chord length. The weighted mean squared distance between the two unit complex
representations is $2-2\operatorname{Re}(e^{-2\pi i b}R_s)$. Rotating the average
onto the positive real axis gives the minimum, $2-2\vert R_s\vert$.

The shortest arc is a different distance, and it has a different minimizer. For
offsets of 0, 0 and 0.375 turns, the mean along the shortest arc on that interval is
0.125, while the circular mean is about 0.080. The two agree to leading order when
the discrepancies are small. A result therefore records the loss that fitted the
offset separately from the error that is reported for the field.

A weak average makes the fit unreliable. If the complex average vanishes, every
offset gives the same chordal loss, and a tiny roundoff error could then determine
the whole alignment. The result reports the magnitude of the average, the valid
weight and any ambiguity. A fit with a weak average needs a declared tolerance or a
supplied anchor. A requested search over orientations retains the scores of both
candidates and flags a tie. The choice of its loss hardly matters, because the
average for the wrong orientation is near zero and the average for the right one is
near one.

### 2.6 A supplied offset

An anchor can also be supplied as a known offset. A later experiment may fix the
phase origin in the model itself, by rotating the latent plane so that a chosen
point of the cycle has latent angle zero. The offset is then known in advance, and
the offset that the cycle average fits becomes a measured error. That experiment is
outside the three implementation rounds. **[decided 2026-12-15]**

### 2.7 The alignment as a result

The alignment is a result of its own, separate from any comparison. It holds the
orientation, the offset, the fitting method, the alignment points and the magnitude
of the average. The errors and their RMS belong to a particular comparison, because
the same alignment is applied to many sets of points. The present
[PhaseAlignment](../../src/deep_isochron/training/evaluation.py#L64) holds the
residual and its RMS beside the orientation and the offset, so the `evaluation`
round separates them. **[code]**

## 3. Phase comparison

The phase comparison answers how far the aligned phase is from the reference, and
on how much of the region. Its quantities are the **signed phase error** at every
evaluation point and two **coverages**, which say how much of the region the error
describes.

### 3.1 The signed error

The signed error is `phase_difference(aligned, reference)`, which is positive when
the aligned phase $\widehat\Theta$ is ahead of the reference phase $\Theta$. The
order of the operations matters at a tie of half a turn, where
[numerics.py](../../src/deep_isochron/utils/numerics.py#L112) returns positive one
half. **[code]** Applying the orientation after wrapping can reverse that
convention, so the alignment is applied first (§2.2).

### 3.2 Four cases of validity

An error is reported with the coverage of the points that it describes. Suppose
that a model predicts the phase perfectly on half of the reference region and
returns no value on the other half. The mean squared error on the valid points is
zero, and only the prediction coverage of one half shows how little of the region
that score describes. We also need to know how much of the requested region the
reference itself covers.

Each point falls into one of four cases, and the cases have different meanings.

| reference phase | learned phase | interpretation |
|---|---|---|
| defined | defined | A quantitative comparison is possible. |
| defined | undefined | The model fails to represent part of the reference basin. |
| undefined | defined | The model assigns a phase beyond the reference basin. |
| undefined | undefined | Neither phase is defined. |

The second and third cases measure how well the model has learned the basin, which
is a separate question from how well it has learned the phase inside it. No penalty
is assigned to an undefined prediction, because any value chosen for a point without
a phase would be arbitrary.

### 3.3 Region, measure and coverage

The region and its measure are fixed before models are compared. Area weights
describe a physical grid, arc length describes a transect and equal weights describe
a sample of observations. Refining a grid near a hairpin changes the measure unless
the weights compensate, so placing more evaluation points in a region must be kept
apart from giving that region more importance. The global measure for the paper
remains open.

The three quantities below are the reference coverage, the prediction coverage
conditional on the reference, and the mean squared error on the overlap.

$$
C_{\rm ref}=\frac{m(V_{\rm ref})}{m(\text{region})},\qquad
C_{\rm pred}=\frac{m(V_{\rm ref}\cap V_{\rm pred})}{m(V_{\rm ref})},\qquad
E=\frac{\sum_{i\in V_{\rm ref}\cap V_{\rm pred}}w_i\thinspace\delta\Theta_i^2}{m(V_{\rm ref}\cap V_{\rm pred})}.
$$

Invalid values are excluded before the errors are multiplied by the weights. Each
score keeps its count and its denominator, including a zero denominator when the
score is undefined. A comparison across models uses one fixed region that is
prescribed independently of every model, with the failures of each model reported
separately, and it assigns no penalty to an undefined prediction. **[decided
2026-12-15]** The errors on the points where all models return a usable prediction
are a useful supplement. Scoring each model on its own valid points alone would let
a model look more accurate because the region where it fails was left out.

### 3.4 Reasons for a missing value

The reason for a missing value affects its interpretation. A point that is known to
lie outside the basin differs from an unconverged [phase estimate](phase-field.md)
and from a nonfinite prediction. Known differences between the reference basin and
the learned basin are plotted separately, and basin membership stays unknown where
the evidence is inconclusive. Phase is undefined at the equilibrium. A large value
is not an invalid one, so an extreme error or gradient near the equilibrium is kept
and shown.

## 4. Phase transect

The phase transect answers whether the model resolves the folds of the isochrons
along a line. A transect is a line across the region along which we evaluate the
phase. It shows a fold directly, because a line across a hairpin can intersect the
same isochron several times. Its quantities are the continuous **lift** of the phase
along the line and the **crossings** of a given phase.

### 4.1 The lift

To locate the intersections in a sampled phase field, we must distinguish a return
to the same phase from the jump in value where one turn ends and the next begins.
Along a transect $x(u)$, the result keeps the parameter, the coordinates, the raw
values, the aligned phases and the validity masks. The phase is unwrapped on each
connected valid interval independently, which gives a continuous lift. The
calculation is repeated at finer spacing, because an increment of more than half a
turn between neighboring samples aliases.

### 4.2 Crossings

For a phase $\Theta_0$, the crossings are the positions where the lift reaches a
level $\Theta_0+k$ for some integer $k$. These positions are compared with the
intersections of the transect and the [stored polylines](isochron-comparison.md). A
jump across the phase seam alone gives no evidence of a fold, and a test for a
change of sign can miss a tangency.

### 4.3 Quantities of one variable

A transect turns the geometry of the foliation into quantities of one variable.
Take a learned and a reference phase along the same transect. We can compare the two
lifts, the number of crossings at a given phase, the positions of the crossings, the
separation between neighboring crossings and the local extrema of the lift. The
separation between neighboring crossings gives a natural measure of the smallest
spacing between branches that a model resolves. One transect can miss a fold or meet
it tangentially, so a family of transects is used.

## 5. Phase error and isochron displacement

The phase error and the displacement of an isochron are different measures, linked
by the phase gradient. A phase error $\delta\Theta$ at a point displaces the level
set there by about $\delta\Theta/\Vert\nabla\Theta\Vert$ along the normal. Where the
gradient is large, a large phase error corresponds to a small displacement, and
where it is small the reverse holds. Two models can therefore be ranked differently
by phase error and by [curve distance](isochron-comparison.md). A small phase error
also does not bound the error of the phase gradient, on which the phase sensitivity
depends, so the gradient is compared separately where it matters.

## 6. API implied (for the `evaluation` round)

The names below are proposals for the handoff. **[unconfirmed]** Each calculation
has an array-level primitive and a convenience function that takes a model, as the
[proposed ADR-0021](0021-scientific-evaluation.md) requires. Each result is an
`eqx.Module` that keeps the unreduced arrays and derives its scores as properties.

```python
# analysis/model.py: replaces PhaseAlignment and align_phases of training/evaluation.py

class PhaseAlignment(eqx.Module):
    orientation: Array        # s, +1 or -1
    offset: Array             # b, turns in [0, 1)
    points: Array             # (n, dim), the alignment points
    weights: Array            # (n,)
    resultant: Array          # |R_s|, the magnitude of the complex average
    valid_weight: Array       # W
    method: str               # "cycle_average", "section_crossing" or "paired"
    # methods: to_reference(raw) -> aligned phase, to_model(reference) -> target phase

def fit_phase_alignment(raw, reference, *, orientation=1, weights=None, offset=None): ...
def align_phase(model, cycle, *, method="cycle_average", orientation=1): ...

# analysis/comparison/phase.py (new)

class PhaseComparison(eqx.Module):
    points: Array             # (..., dim)
    reference: Array          # (...,)   Theta, NaN where undefined
    aligned: Array            # (...,)   the aligned phase, NaN where undefined
    reference_valid: Array    # (...,)   bool
    predicted_valid: Array    # (...,)   bool
    weights: Array            # (...,)
    # properties: error, reference_coverage, prediction_coverage, mean_squared_error

class PhaseTransect(eqx.Module):
    parameter: Array          # (n,)     u
    points: Array             # (n, dim)
    raw: Array                # (n,)
    aligned: Array            # (n,)
    valid: Array              # (n,)     bool
    # properties: lift

def phase_errors(aligned, reference, *, weights=None): ...
def compare_phase(model, points, reference, alignment, *, weights=None, batch_size=None): ...
def phase_transect(model, start, end, alignment, *, num_points): ...
def transect_crossings(transect, phase): ...
```

`fit_phase_alignment` and `phase_errors` are the primitives and take arrays, so two
phase fields from numerical solvers can be compared without a model. The value
`orientation="search"` requests the search over both orientations (§2.3), and any
other value than $+1$ or $-1$ raises an error. A supplied `offset` skips the fit
(§2.6). `transect_crossings` runs on the host and returns the crossing positions
beside the transect, because their number varies with the phase and a result keeps a
fixed shape.

## 7. Tests the document implies

Each test has an oracle that is independent of any trained model.

- **The rotating circle of §2.2.** With an offset of 0.2 turns and reversed
  orientation, the reference phase 0.9 maps to the target 0.3 and back to 0.9.
- **The perturbed cycle of §2.4.** For the raw phase
  $\Theta+b+\varepsilon\cos(2\pi\Theta)$, the cycle average recovers $b$ with an RMS
  error of $\vert\varepsilon\vert/\sqrt{2}$, and the reference crossing gives
  $b+\varepsilon$ with $\sqrt{3/2}\thinspace\vert\varepsilon\vert$.
- **The circular mean of §2.5.** Offsets of 0, 0 and 0.375 turns give a fitted
  offset of about 0.080, not the 0.125 of the shortest arc.
- **The ambiguous fit of §2.5.** Equal weight at offsets of 0 and 0.5 gives a
  vanishing average, and the result flags the ambiguity.
- **The weights of §2.4.** On a periodic grid, duplicating the endpoint biases the
  discrete average, and omitting it does not.
- **The tie of §3.1.** An aligned phase half a turn from the reference gives an
  error of positive one half.
- **The coverage of §3.2.** A prediction that is exact on half of the region and
  undefined on the other half has a zero error and a prediction coverage of one
  half.
- **The lift and the crossings of §4.** The phase $2.5u$ along a transect with
  $0\le u\le 1$ has a lift without jumps, and it crosses the phase 0.25 at
  $u=0.1$, $0.5$ and $0.9$.
- **Batching.** A score computed in unequal batches agrees with the full
  calculation, because the complex sum and the weighted sums are accumulated before
  the argument is taken or the division is made.
