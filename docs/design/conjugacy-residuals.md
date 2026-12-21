---
type: design
kind: derivation
status: draft for review
updated: 2026-12-21
sources:
  - "Evaluation design interview, Q20–Q24, Q27–Q28 and Q32"
  - "Joon's decisions of 2026-12-15 and 2026-12-21"
  - "design/normal-forms.md and ADR-0020"
---

# Conjugacy residuals — conventions, derivations, and the API they imply

This document defines the comparisons that test whether a model has learned a smooth
conjugacy between the physical system and the latent normal form, and it derives the
relations between their residuals. It is the reference for the conjugacy comparisons
of the `evaluation` round: §1 fixes the symbols and sign conventions, §2 to §5 derive
the quantities, §6 states what they establish on sampled data, §7 lists the API that
they imply and §8 the tests.

A smooth conjugacy is a diffeomorphism $H$ that satisfies the conjugacy equation
$H(X_t(x))=Y_t(H(x))$ for every state $x$ and every elapsed time $t$, where $X_t$ and
$Y_t$ are the flows of the two systems (§1). A conjugate model is invertible by
construction, because its map is a
[bijection](../../src/deep_isochron/model/conjugacy.py#L33). **[code]** What remains
to test is the equation. A **residual** is a quantity that vanishes where the
equation holds, and a **comparison** is the calculation that sets two objects side by
side and returns their residuals. Each comparison tests the equation in one form.

| section | comparison | form of the conjugacy equation |
|---|---|---|
| §2 | flow | integrated over an elapsed time |
| §3 | field | differentiated at $t=0$ |
| §4 | transport | projected onto the phase and the amplitude |
| §5 | invariant | its consequences at the unstable equilibrium and on the cycle |

A residual is nonzero when the map sends an orbit to the wrong orbit, and also when
it sends the orbit to the right one at the wrong speed. §3.3 separates the two
errors. A model can predict every sampled point of a trajectory and still violate
the equation between observations (§6). All the comparisons use the physical
equations, so they assess a model and never train it.

The claims below are our own derivations unless a label says otherwise. **[cited]**
names a source, **[code]** marks a statement read in the tree on the date above, and
**[decided]** marks a decision of Joon's with its date. The experiments that use
these residuals are planned in the [equilibrium
ablation](../experiments/2026-12-15-equilibrium-ablation.md) report.

Companion files: `analysis/comparison/conjugacy.py` (new) and
`tests/test_conjugacy_residuals.py` (new). Related: [phase
comparison](phase-comparison.md) for the alignment of the learned phase, and
[normal forms](normal-forms.md) for the latent system.

---

## 1. Setting and symbols

The **physical system** is the planar ODE that produced the observations, and the
**latent system** is the normal form of the model. The **learned map** $H$ sends
physical states to latent coordinates. A conjugate model predicts by mapping a state
into latent coordinates, advancing it there and mapping it back.

| symbol | meaning | convention |
|---|---|---|
| $x$, $y$ | a physical state and a latent state | $y=H(x)$ |
| $F$, $G$ | the physical and the latent vector field | $G$ is the normal form of [normal-forms.md](normal-forms.md) |
| $X_t$, $Y_t$ | the flows of $F$ and $G$ over the elapsed time $t$ | $t$ is in physical time units, and a comparison accepts any array of times **[decided 2026-12-15]** |
| $\widehat X_t$ | the **learned physical flow** | $\widehat X_t=H^{-1}\circ Y_t\circ H$ |
| $\widehat F$ | the **learned physical field** | $\widehat F(x)=D(H^{-1})_{H(x)}G(H(x))$, the generator of $\widehat X_t$ |
| $R_t$ | the **finite-time residual** in latent coordinates | physical route minus latent route (§2) |
| $e_t$ | the **prediction error** in physical coordinates | prediction minus reference (§2) |
| $r_x$, $r_z$ | the **infinitesimal residuals** in physical and latent coordinates | $r_x$ is reference minus prediction (§3) |
| $\sigma_{\min}$, $\sigma_{\max}$ | the smallest and largest singular value of $DH_x$ | |
| $\widehat\Theta$ | the learned asymptotic phase after alignment | turns, advancing forward ([ADR-0020](../decisions/0020-phase-in-turns.md)) |
| $\widehat\Psi$ | the learned isostable coordinate | defined up to a scale (§4.3) |
| $\widehat T$, $\widehat\kappa$ | the period and the signed Floquet exponent of the model | $T$, $\kappa$ without a hat are the true values |
| $v_\Theta$, $v_\Psi$ | the **phase velocity** and the **amplitude rate** under the true field | $v_\Theta=D\widehat\Theta F$, $v_\Psi=D\widehat\Psi F$ |
| $r_\Theta$, $r_\Psi$ | the **transport residuals** | against the model's own rates (§4) |
| $c$, $\widehat c$ | the true and the learned unstable equilibrium | $\widehat c=H^{-1}(0)$ |
| $\alpha\pm i\beta$ | the spectrum of $DF$ at $c$ | $\alpha>0$ |
| $a$, $b$, $\omega_0$, $\omega_1$ | the Bautin parameters | spectrum $a\pm i\omega_0$ at the origin, Floquet exponent $-2a(1+b)$ |
| $\Delta t$, $T_w$ | the sampling interval and the window duration of the training data | |

A map $H$ can relate the two systems in three ways, which differ in the regularity of
$H$ and in the treatment of time.

| relation | condition | regularity of $H$ |
|---|---|---|
| orbital equivalence | $H$ maps orbits to orbits, and time along the image may advance at a different rate | homeomorphism |
| topological conjugacy | $H(X_t(x))=Y_t(H(x))$ for every admissible $t$ | homeomorphism |
| smooth conjugacy | the same equation | diffeomorphism |

The regularity of the map and the conjugacy equation are independent requirements. A
$C^0$ spline can satisfy the equation exactly, and a smooth map can reproduce the
orbits while getting their timing wrong. The comparisons below test the equation,
and they state where they need derivatives. Regularity enters in two places: §3.4
treats a map that is not smooth, and §5 compares the invariants that a conjugacy
preserves only when it is differentiable.

## 2. Flow comparison

The flow comparison tests the conjugacy equation as it is written, over a finite
elapsed time. It needs no derivative of the map, and its two quantities are the
**finite-time residual** and the **prediction error**.

### 2.1 The two routes

A conjugacy makes two routes from a physical state end at the same
latent point. The first advances the physical system and then applies $H$. The
second applies $H$ and then advances the latent system for the same time. The
finite-time residual is the difference of the two endpoints, and the prediction
error is the same comparison in physical coordinates.

$$
R_t(x)=H(X_t(x))-Y_t(H(x)),\qquad
e_t(x)=\widehat X_t(x)-X_t(x).
$$

Both vanish for every $t$ exactly when $H$ is a conjugacy on the
domain. A result keeps both, because a map that compresses one direction strongly
can make a large $e_t$ correspond to a small $R_t$.

### 2.2 Elapsed times and initial states

The elapsed times fall into four regimes relative to the training data.

| regime | elapsed times |
|---|---|
| below one sampling interval | $0<t<\Delta t$ |
| on the training grid | $t=k\Delta t\le T_w$ |
| between grid times | $t\ne k\Delta t$, $t\le T_w$ |
| beyond the training window | $t>T_w$ |

The errors are plotted against $t$ and, for a common sampling interval, against
$t/\Delta t$. A model that has learned the sampled dynamics in preference to the
flow may show minima of the error at the multiples of $\Delta t$ (§6.1). Whether the
current models do is an open question that this plot answers. A caller who wants
times in units of the period multiplies by the period, and no separate interface
exists for that. **[decided 2026-12-15]**

The initial states come from three populations, and the calculation is the same for
all of them.

| initial states | reference | use |
|---|---|---|
| observed states along trajectories, each predicted over one window | the observations | the default in validation |
| initial conditions of independent test trajectories, predicted over the whole observation | the observations | the default offline |
| prescribed spatial points | a flow computed from the equations | offline, to locate where the prediction first fails |

All three belong to the first implementation round. **[decided 2026-12-15]**

### 2.3 The period in a long prediction

A long prediction mixes an error of the period with every other error. Suppose that
a model has the exact cycle and the exact phase field, and the period
$\widehat T=T(1+\epsilon)$. After a time $t$ its phase differs from the true phase
by about $-\epsilon t/T$ turns. A period error of 0.1 percent accumulates to 0.1
turns after 100 periods, although the isochrons are exact.

The prediction error is therefore read together with the error of the period and the
[phase error](phase-comparison.md). An optional offline diagnostic compares the two
flows at equal fractions of their periods, which removes a constant error of the
period:

$$
e_t^{\rm frac}(x)=\widehat X_{t\widehat T/T}(x)-X_t(x).
$$

It is labeled separately and is never reported as prediction accuracy. **[decided
2026-12-15]**

### 2.4 Numerical conventions

A query that begins at a positive elapsed time needs care.
[ConjugateLatentDynamics](../../src/deep_isochron/model/conjugacy.py#L77) starts the
latent trajectory at the first timestamp, so such a query would assign the initial
state to the wrong time. **[code]** The calculation prepends time zero, excludes it
from the scores and restores the requested order. Negative elapsed times are solved
separately, where the backward flow exists.

The learned flow can be computed by three routes, which agree for an exact smooth
conjugacy up to numerical error.

| route | calculation | role |
|---|---|---|
| closed form | advance the latent state in phase and amplitude, then apply $H^{-1}$ | default |
| latent integration | integrate $G$ numerically, then apply $H^{-1}$ | consistency check |
| physical integration | integrate $\widehat F$ directly | consistency check |

The disagreement between the routes grows where the map is poorly conditioned. A
result records the route that produced it.

## 3. Field comparison

The field comparison tests the conjugacy equation in its differentiated form, which
sets the two vector fields side by side at a point. It locates an error at a state,
where the flow comparison accumulates the error along a trajectory. Its quantities
are the two **infinitesimal residuals**.

### 3.1 Definition

Differentiating the two routes of §2.1 at $t=0$ compares the vector fields. It needs
a patch on which $H$ is differentiable and $DH$ is nonsingular. Subtracting the
velocities in each coordinate system gives the two residuals.

$$
r_x(x)=F(x)-\widehat F(x),\qquad r_z(x)=DH_x F(x)-G(H(x)).
$$

Both directional derivatives are Jacobian-vector products, of $H$ for $r_z$ and of
$H^{-1}$ for $\widehat F$, so neither needs a full Jacobian.

### 3.2 Relation between the two

The chain rule gives $r_z=DH_x\thinspace r_x$, so the singular values of the Jacobian
bound how much the choice of coordinates changes the norm of the residual.

$$
\sigma_{\min}(DH_x)\Vert r_x\Vert\le\Vert r_z\Vert
\le\sigma_{\max}(DH_x)\Vert r_x\Vert.
$$

A model can reach a small $r_z$ by compressing the directions in which it
approximates the physical field poorly, and an accurate physical field can show a
large $r_z$ where the map stretches. Both residuals are therefore computed beside the
singular values. The four residuals of §2 and §3 are

| | physical coordinates | latent coordinates |
|---|---|---|
| finite time | $e_t=\widehat X_t(x)-X_t(x)$ | $R_t=H(X_t(x))-Y_t(H(x))$ |
| infinitesimal | $r_x=F(x)-\widehat F(x)$ | $r_z=DH_x F(x)-G(H(x))$ |

The infinitesimal residuals are the limits of the finite-time ones. For $t>0$,

$$
R_t/t\to r_z,\qquad e_t/t\to -r_x\qquad\text{as } t\to 0 .
$$

The signs differ because $e_t$ is prediction minus reference and $r_x$ is reference
minus prediction. Both limits are checked over several elapsed times, because
cancellation dominates the smallest finite differences. The quotient
$\Vert R_t\Vert/t$ stays meaningful at a finite $t$ for a map that is not smooth.

### 3.3 Direction and speed

Two further quantities separate an error of direction from an error of speed. The
first is the unsigned angle between $F$ and $\widehat F$ where both are nonzero. The
second is the log speed ratio.

$$
\log\left(\Vert\widehat F\Vert/\Vert F\Vert\right)
$$

If $\widehat F=\eta(x)F$ for a positive function $\eta$, the angle vanishes and the
log speed ratio is $\log\eta$. Such a pair of fields has the same oriented orbits and
different phase fields, which is the case of an orbital equivalence. Both fields use
the same coordinate scaling, and a result reports any cutoff for speeds near zero.
The absolute error can be dominated by the fast motion of a slow-fast system. The
relative error is undefined at an equilibrium, where the absolute error remains
informative.

### 3.4 Maps that are not smooth

At a spline knot, automatic differentiation may return the derivative of one branch
even when the classical derivative does not exist. Such an estimate is flagged, and
the finite-time residuals are retained, since they describe the trajectories through
the knot. A small residual almost everywhere can also hide a jump of the derivative
at the knots, so the spline study may measure those jumps directly.

## 4. Transport comparison

The transport comparison tests the conjugacy equation after projection onto the
phase and the amplitude. In these two coordinates a conjugate flow advances the
phase at a constant rate and multiplies the amplitude by an exponential factor, so
each projection has a scalar **transport residual**.

### 4.1 Phase velocity and the phase residual

The learned phase can be tested locally, without a reference isochron. Under the
true field the aligned phase advances at the phase velocity
$v_\Theta=D\widehat\Theta F$, in turns per unit time. The phase transport residual subtracts the model's own
rate. **[decided 2026-12-15]**

$$
r_\Theta=v_\Theta-1/\widehat T.
$$

The residual against the true rate differs from it by a constant, the frequency
error:

$$
v_\Theta-1/T=r_\Theta+\left(1/\widehat T-1/T\right).
$$

Neither version removes the error of the period. Suppose that the learned phase is
continuous on the true cycle and advances by one turn around it. Integrating
$v_\Theta$ over one true period then gives exactly one turn, so the time average of
$v_\Theta$ over the true cycle is $1/T$. The residual against the true rate has zero
mean on the cycle, and $r_\Theta$ has the mean $1/T-1/\widehat T$. A result stores
$v_\Theta$ itself, so either residual is one subtraction, and it reports the error of
the period separately.

The residual is evaluated against the true field. Against its own field $\widehat F$
a conjugate model satisfies $D\widehat\Theta\widehat F=1/\widehat T$ by construction.

To avoid differentiating across the phase seam, the calculation uses a local lift.
Alternatively it sets $z=\exp(2\pi i\widehat\Theta)$ and computes
$\operatorname{Im}(\bar z\thinspace Dz F)/(2\pi)$ away from singularities. If the raw
phase advances at a signed rate, the orientation of the alignment is applied to that
rate as well.

### 4.2 The projection identity

For a conjugate model, $r_\Theta$ is a projection of the physical residual, which is
the reason it is the default. The learned phase is the latent phase composed with
$H$, and the latent phase advances at $1/\widehat T$ along $G$. Since
$DH_x F=G(H(x))+r_z$ and $r_z=DH_x\thinspace r_x$, the chain rule gives

$$
r_\Theta=D\widehat\Theta\thinspace r_x,\qquad
\vert r_\Theta\vert\le\Vert D\widehat\Theta\Vert\thinspace\Vert r_x\Vert .
$$

A small error of the vector field therefore produces a large phase residual where
the phase gradient is large, and those are the regions where the isochrons fold. The
identity has an integral form. Along a physical trajectory, on a continuous lift of
the phase,

$$
\widehat\Theta(X_t(x))-\widehat\Theta(x)-t/\widehat T
=\int_0^t D\widehat\Theta\thinspace r_x\thinspace(X_s(x))\thinspace ds .
$$

A local residual of the conjugacy thus accounts for a drift of the phase over a
finite time.

### 4.3 Amplitude

The amplitude residual has the same form, with the amplitude rate
$v_\Psi=D\widehat\Psi F$ and the model's own exponent.

$$
r_\Psi=v_\Psi-\widehat\kappa\widehat\Psi,\qquad
r_\Psi=D\widehat\Psi\thinspace r_x\ \text{for a conjugate model}.
$$

Here the choice of rate matters more than for the phase. The residual against the
true exponent differs from $r_\Psi$ by $(\widehat\kappa-\kappa)\widehat\Psi$, which
grows with the amplitude and is not a constant. A result stores $v_\Psi$ and
$\widehat\Psi$, and it reports the error of the exponent separately. For an
autoencoder, the latent exponent describes the amplitude law that the model assumes,
since its decoded trajectories need not satisfy the flow property.

The amplitude is defined up to a scale, because multiplying an amplitude
eigenfunction by a nonzero constant preserves its evolution law. An added constant
does not preserve it. A correlation coefficient is unchanged by both operations, so
it would score $3\Psi+5$ as a perfect amplitude, and a fit of the scale alone
replaces it. For paired model values $p_i$ and reference values $q_i$ with weights
$w_i$, the least-squares scale through the origin is

$$
\frac{\sum_i w_i p_i q_i}{\sum_i w_i p_i^2}.
$$

The fit requires a positive denominator and a nonzero scale. A result reports the
sign and the scale, because rescaling the amplitude also rescales $r_\Psi$. The
magnitudes of two amplitude residuals are compared under a declared normalization
only.

## 5. Invariant comparison

The invariant comparison tests consequences of the conjugacy equation that involve
no state away from the equilibrium and the cycle: the spectrum at the unstable
equilibrium, and the period and the Floquet exponent of the cycle. Any conjugacy
preserves the period. A conjugacy that is only continuous need not preserve the
spectrum or the Floquet exponent, so these two are the tests of differentiability
in this document.

### 5.1 Similar Jacobians

A differentiable conjugacy with a differentiable inverse preserves
the spectrum at an equilibrium. At a fixed point the derivative of the conjugacy
intertwines the linearized flows, and differentiating that relation in time gives

$$
DH_x\thinspace DF_x=DG_{H(x)}\thinspace DH_x .
$$

The two Jacobians are similar and have the same spectrum. Over one period the same
argument makes the derivatives of the two return maps similar, so the Floquet
exponents agree. Agreement of these local invariants is necessary for a smooth
conjugacy, and the global geometry can still differ when they agree.

### 5.2 The winding of the isochrons

The spectrum sets how the isochrons wind into the equilibrium. In the linear model
of an unstable focus, with radial growth rate $\alpha$ and angular rate $\beta$, a
phase that advances at the angular rate $\omega=2\pi/T$ of the cycle is, in radians
and up to a constant,

$$
\theta+\frac{\omega-\beta}{\alpha}\log r .
$$

Its level sets are logarithmic spirals, and the coefficient
$(\omega-\beta)/\alpha$ is the angle through which an isochron turns per unit of
$\log r$. A model with the right equilibrium and the wrong spectrum winds its
isochrons at the wrong rate.

### 5.3 The Bautin parameters

The [Bautin](../../src/deep_isochron/systems/normal_forms/bautin.py#L99) normal form
has the eigenvalues $a\pm i\omega_0$ at zero and the Floquet exponent $-2a(1+b)$ on
its cycle. **[code]** For a physical focus with the spectrum $\alpha\pm i\beta$, the
Floquet exponent $\kappa$ and the period $T$, the parameters that carry the same
invariants are

$$
a=\alpha,\qquad b=-\frac{\kappa}{2\alpha}-1,\qquad
\vert\omega_0\vert=\vert\beta\vert,\qquad \vert\omega_1\vert=\frac{2\pi}{T}.
$$

The signs of the two rotation rates follow from the oriented dynamics. A basin equal
to the punctured plane requires $b\ge 0$, because an outer cycle changes the basin
for $-1<b<0$.

The [phase shift](../../src/deep_isochron/systems/normal_forms/bautin.py#L115) of
the normal form is $c_{\rm w}\ln r$ near the origin, with the **winding coefficient**
$c_{\rm w}=(\omega_1-\omega_0)/a$. **[code]** It is the latent counterpart of the
coefficient of §5.2, and it is zero whenever $\omega_0=\omega_1$. A latent normal
form with the wrong $c_{\rm w}$ has isochrons of the wrong shape before the map
deforms them. The coefficient is a function of three logged parameters, so it is not
logged during training. It appears in the offline equilibrium comparison beside its
target. **[decided 2026-12-15]**

The Floquet exponent alone does not determine the parameters. Every pair $(a,b)$ on
the curve $b=-\kappa/(2a)-1$ has the same Floquet exponent and a different
instability $a$. Data that constrain the attraction to the cycle well and the
neighborhood of the equilibrium poorly can leave the loss nearly flat along that
curve. The spectrum at the equilibrium is compared as well as the Floquet exponent
for that reason.

### 5.4 The flow at the origin

The domain of the phase and the domain of the flow differ. The [closed-form
route](../../src/deep_isochron/systems/normal_forms/integration.py#L154) uses [phase
and amplitude](../../src/deep_isochron/systems/normal_forms/base.py#L239), which are
undefined at the origin. **[code]** The Bautin flow itself fixes zero and has the
derivative

$$
DY_t(0)=e^{at}\operatorname{Rot}(\omega_0 t)
$$

there, where $\operatorname{Rot}$ is the planar rotation matrix. An implementation
that returns a constant zero at the origin gives the right value and loses the
derivative. The value and the derivative are checked independently, and a result
records the solver route, the accuracy of the inverse and finiteness.

### 5.5 Comparing the equilibria and the cycles

The learned foliation is organized around the learned equilibrium, so an error of
its location affects every isochron that approaches it. The comparison reports four
quantities.

| quantity | meaning |
|---|---|
| $\Vert\widehat c-c\Vert$ | the displacement of the learned equilibrium |
| $\Vert F(\widehat c)\Vert$ | the true field at the learned equilibrium |
| $\Vert\widehat F(c)\Vert$ | the learned field at the true equilibrium |
| $\Vert H(c)\Vert$ | the distance of the true equilibrium from the latent origin |

The spectral comparison uses each system's own equilibrium, because a Jacobian
evaluated elsewhere describes a point that moves. The two spectra are compared as
unordered pairs unless the orientation is declared, since a change of coordinates
that reverses orientation reverses the apparent direction of rotation.

The period and the Floquet exponent are likewise computed on each system's own
cycle, and the result holds both pairs beside the two spectra. The true values come
from [find_limit_cycle](../../src/deep_isochron/analysis/ode/limit_cycle.py#L303)
and the [Floquet routine](../../src/deep_isochron/analysis/ode/floquet.py#L364), and
the model's values from its [normal
form](../../src/deep_isochron/systems/normal_forms/base.py#L218). **[code]**

An experiment can also fix the learned equilibrium at the known point by
construction. The [equilibrium
ablation](../experiments/2026-12-15-equilibrium-ablation.md) report gives that
construction, since it changes the model and is not a comparison.

## 6. Limits of sampled observations

A comparison is evaluated at finitely many states and times, and a training set
holds observations at one sampling interval. This section states what a vanishing
residual at those times leaves undetermined. It is the reason that §2.2 includes
elapsed times between the grid times and that §3 tests the equation at a point.

### 6.1 A distortion that is invisible at the observation times

A smooth change of coordinates can hide a timing error at every observation.
Consider a circle that rotates by $1/n$ turns per sample for a positive integer $n$,
and a distortion of the phase $u$ that repeats in each sampling interval. For
$0<\vert\epsilon\vert<1$, one such distortion is

$$
h(u)=u+\frac{\epsilon}{2\pi n}\sin(2\pi n u).
$$

Its derivative stays positive, so the map preserves orientation. Because
$h(u+1/n)=h(u)+1/n$, the finite-time residual is zero at every whole number of
sampling intervals. At a quarter of a sampling interval from $u=0$ the residual is
$\epsilon/(2\pi n)$, and the infinitesimal residual at unit speed is
$\epsilon\cos(2\pi n u)$. A model of this kind has zero prediction error at the
observation times, the correct period and a smooth invertible map, together with a
wrong phase field. Agreement at finitely many times cannot prove an exact conjugacy.

### 6.2 The frequency

Sampling at one interval leaves a second ambiguity. Two rotations with the angular
frequencies $\omega$ and $\omega+2\pi k/\Delta t$, for any integer $k$, give the same
sampled dynamics on the circle. The learned period is compared with the true period
independently of the prediction error at the observation times.

### 6.3 Two sampling intervals

Two intervals remove both ambiguities in the exact case. If an exact conjugacy holds
at two intervals whose ratio is irrational, it holds at every integer combination of
them, and these combinations are dense in the real line. By continuity it then holds
at all times. An approximate fit on finite data carries no such guarantee.

## 7. API implied (for the `evaluation` round)

The names below are proposals for the handoff. **[unconfirmed]** Each comparison has
an array-level primitive and a convenience function that takes a model, as the
[proposed ADR-0021](0021-scientific-evaluation.md) requires. Each result is an
`eqx.Module` that keeps the unreduced arrays and derives its residuals as
properties.

```python
# analysis/comparison/conjugacy.py (new)

class FlowComparison(eqx.Module):
    initial: Array            # (..., dim)
    times: Array              # (time,), elapsed, time zero excluded
    reference: Array          # (..., time, dim)   X_t(x)
    predicted: Array          # (..., time, dim)   learned flow of x
    latent_reference: Array   # (..., time, dim)   H(X_t(x))
    latent_predicted: Array   # (..., time, dim)   Y_t(H(x))
    route: str                # "closed_form", "latent" or "physical"
    # properties: error (e_t), latent_residual (R_t)

class FieldComparison(eqx.Module):
    points: Array             # (..., dim)
    field: Array              # F(x)
    learned_field: Array      # the learned physical field at x
    pushed_field: Array       # DH F(x)
    latent_field: Array       # G(H(x))
    # properties: residual (r_x), latent_residual (r_z), angle, log_speed_ratio

class TransportComparison(eqx.Module):
    points: Array
    phase_velocity: Array     # v_Theta, turns per unit time
    amplitude_rate: Array     # v_Psi
    amplitude: Array          # learned amplitude at the points
    period: Array             # of the model
    floquet_exponent: Array   # of the model, signed
    # properties: phase_residual (r_Theta), amplitude_residual (r_Psi)

class InvariantComparison(eqx.Module):
    equilibrium: Array                # c
    learned_equilibrium: Array        # the learned equilibrium
    field_at_learned: Array           # F at the learned equilibrium
    learned_field_at_reference: Array # the learned physical field at c
    latent_of_reference: Array        # H(c)
    eigenvalues: Array                # of DF at c
    learned_eigenvalues: Array        # of the normal form at its origin
    period: Array                     # T, of the reference cycle
    learned_period: Array             # of the model
    floquet_exponent: Array           # kappa, of the reference cycle, signed
    learned_floquet_exponent: Array   # of the model, signed
    # properties: displacement, winding (both systems)

def compare_flow(model, initial, times, reference, *, route="closed_form"): ...
def compare_fields(model, system, points, *, batch_size=None): ...
def compare_transport(model, system, points, alignment, *, batch_size=None): ...
def compare_invariants(model, system, cycle): ...
```

The primitives underneath take the arrays directly, so an analytic change of
coordinates can be tested without a model. `compare_flow` takes the reference
states as an argument, so the same function serves observed trajectories and a flow
computed from the equations (§2.2). `compare_invariants` takes the reference
`LimitCycle`, from which it computes the period and the Floquet exponent (§5.5). A
comparison that needs a capability the model
lacks, such as an inverse map for `compare_fields`, raises an error that names the
model and the capability.

## 8. Tests the document implies

Each test has an oracle that is independent of any trained model.

- **The sampled rotation of §6.1.** The finite-time residual is zero at the whole
  sampling intervals and $\epsilon/(2\pi n)$ at a quarter interval from $u=0$, and the
  infinitesimal residual is $\epsilon\cos(2\pi n u)$.
- **An affine conjugacy.** Take $H(x)=Ax+d$ with an invertible diagonal $A$ and
  $G(y)=AF(A^{-1}(y-d))$. Adding a constant $v$ to $G$ gives $r_z=-v$ and
  $r_x=-A^{-1}v$. Unequal scales in $A$ expose swapped coordinates or the wrong
  Jacobian.
- **The identity conjugacy.** A model that is the normal form itself has zero
  residuals of every kind.
- **The relation of §3.2.** $r_z=DH_x\thinspace r_x$ by automatic differentiation at
  random points.
- **The limits of §3.2.** $R_t/t$ approaches $r_z$ and $e_t/t$ approaches $-r_x$ over a
  decreasing sequence of elapsed times.
- **The projection identity of §4.2.** $r_\Theta=D\widehat\Theta\thinspace r_x$ for a
  conjugate model with a perturbed latent field.
- **The cycle mean of §4.1.** The time average of $v_\Theta$ over the cycle of a
  normal form is $1/T$.
- **The origin of §5.4.** The flow fixes zero, and its derivative there is
  $e^{at}\operatorname{Rot}(\omega_0 t)$.
- **Time handling of §2.4.** A query at positive times gives the same values as the
  same times within a query that starts at zero, in the requested order.
- **Batching.** A comparison computed in unequal batches agrees with the full
  calculation.
- **The FitzHugh–Nagumo invariants.** `find_limit_cycle` and the Floquet routine
  reproduce the period and the Floquet exponent that the [equilibrium
  ablation](../experiments/2026-12-15-equilibrium-ablation.md) report uses, with a
  row in [verification.md](../verification.md).
