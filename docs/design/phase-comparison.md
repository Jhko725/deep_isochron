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

Use the same phase origin for every probe of a checkpoint. A grid near a
hairpin can then reveal a systematic lag that a separate fit on that grid
would remove. [deduced]

## 1. Which way does the calibration act?

Let $p$ be reference phase and $q$ the raw model output, in turns.
[ADR-0020](../decisions/0020-phase-in-turns.md) fixes forward phase advance at
$1/T$ for both senses of geometric rotation. The offset $b$ is the model phase
at reference phase zero. For a sign $s$ equal to $+1$ or $-1$, the maps are [deduced]

$$
q_{\rm target} = (s p + b) \bmod 1,
\qquad
p_{\rm aligned} = s(q-b) \bmod 1.
$$

Use the first map to request an isochron from a model. Use the second to score
its field. The signed error is `phase_difference(p_aligned, p)`. In
[numerics.py](../../src/deep_isochron/utils/numerics.py#L112) a half-turn tie
returns positive one half. Applying the sign after wrapping can get that tie
wrong. [code] [deduced]

The present [alignment routine](../../src/deep_isochron/training/evaluation.py#L85)
tries both signs. The proposed default fixes $s=+1$ for the current models when
both outputs advance in turns. A clockwise physical cycle alone gives no reason
to flip this sign. A positive spatial determinant alone does not establish a
phase convention either. Allow a fixed negative sign for a known reversed
output and an explicit search when the convention is unknown. [code] [deduced]

## 2. Where to calibrate

| Calibration | What determines the offset | Failure to report |
|---|---|---|
| Reference cycle average | Sample equal increments of reference time over one period, omitting the repeated endpoint. Evaluate both phases at the same points. | Invalid points or weak circular agreement |
| Section crossing | Use the model phase where its cycle crosses the reference section in the specified direction. | No crossing, tangency or ambiguous crossing |
| Paired observations | Fit on a declared set with a reference phase attached to each observation. | A biased or sparse sample can change the fit |

The [section construction](../../src/deep_isochron/analysis/model.py#L40)
provides an existing anchor. A uniform time average is unchanged by advancing
the time origin around a periodic orbit, by periodicity of the integral.
Uniform arc length generally assigns a different weight on a slow-fast cycle.
Observation-only fitting cannot supply absolute reference labels without a
phase estimate or an additional reference. [code] [deduced]

## 3. What the circular mean minimizes

Choose nonnegative weights $w_i$ on common valid calibration points and let
$W=\sum_i w_i$. For a fixed sign and $W>0$, form [deduced]

$$
R_s = W^{-1}\sum_i w_i \exp(2\pi i(q_i-s p_i)),
\qquad b_s = \arg(R_s)/(2\pi) \bmod 1.
$$

The weighted mean squared chord between the two unit complex representations
is $2-2\operatorname{Re}(e^{-2\pi i b}R_s)$. Its minimum is $2-2|R_s|$.
Thus the circular mean solves a chordal problem. Squared shortest arcs give
a different objective. For offsets 0, 0 and 0.375 turns the shortest-arc
mean on that interval is 0.125, while the circular mean is about 0.080.
Record the fitting loss separately from the reported error. [deduced]

For a sign search, fit each candidate on the same points. Compare the declared
scores and preserve both. Flag ties. At zero resultant the angle has no unique
value. Report the strength, valid weight and ambiguity. A weak resultant
requires a declared tolerance or a supplied anchor. Do not let the angle
of a numerical zero silently set the origin. [deduced]

## 4. Where to score

Fix the region and its measure before comparing models. Examples include area
weights on a physical grid, arc length along a transect and equal weight per
observation. The choice of a global measure for the paper remains open.
For weights restricted to that region write $m(A)$ for the mass of set $A$.
Let $R$ and $P$ contain usable reference and predicted values. Report [deduced]

$$
C_{\rm ref}=\frac{m(R)}{m(\text{region})},\qquad
C_{\rm pred}=\frac{m(R\cap P)}{m(R)},\qquad
E=\frac{\sum_{i\in R\cap P}w_i e_i^2}{m(R\cap P)}.
$$

Report the counts too. A zero denominator gives an undefined score and a
zero denominator in the record. Exclude invalid values before multiplication.
If half the reference region receives perfect predictions and the other half
receives none, the valid MSE is zero and prediction coverage is one half.
A comparison across models can also show errors on their shared support. [deduced]

Distinguish a known point outside the basin, an unconverged
[phase estimate](phase-field.md) and a nonfinite prediction. Keep domain
membership unknown when it cannot be determined. Plot known basin differences
separately. The result at the equilibrium cannot define a phase. [deduced]

## 5. Transects and isochrons

For a parametrized section $x(u)$ retain its coordinates, parameter, raw values,
aligned phases and masks. Unwrap each connected valid interval independently.
An increment of more than half a turn can alias, so repeat the sampling at
finer spacing. A crossing of the phase seam alone says nothing about a fold.
For a level $p_0$, locate crossings of the continuous lift with all relevant
levels $p_0+k$ for integer $k$. Compare their positions to intersections with
the [stored polylines](isochron-comparison.md). A tangency can escape a sign
change test. [deduced]

## 6. Independent checks and review

Use a rotating circle with a prescribed shift of 0.2 turns. For $s=-1$ and
$p=0.9$ the target is 0.3 and the aligned phase is 0.9. Equal mass at offsets
0 and 0.5 gives zero resultant. Duplicating the end of a periodic grid biases
its discrete average. Repeat one score in unequal chunks to test accumulation
of the complex sum before taking its argument. These are proposed oracles. [deduced]

## Decisions

- Use the uniform reference-time average as the standard calibration for
  comparisons with a known cycle, keeping the section and paired fits available?
- Use the minimized chordal loss for an explicitly requested sign search and
  report shortest-arc errors separately?
