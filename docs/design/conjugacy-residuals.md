---
type: design
kind: derivation
status: draft for review
updated: 2026-12-13
sources:
  - "Evaluation design interview, Q20–Q24 and Q27–Q28"
  - "design/normal-forms.md and ADR-0020"
---

# Does the learned map preserve time?

A model can predict every sampled point on a trajectory and still move at the
wrong speed between observations. The distinction matters for the spline
experiments. When two models differ in smoothness, we want to know whether they
trace the same orbits, whether they traverse them at the right speed and where the
evidence depends on the sampling interval. [deduced]

We propose comparing the learned dynamics with the physical equations at the same
points used for the phase and deformation plots. Start by advancing both systems
for a specified time. Where the learned map is differentiable, we can also compare
their instantaneous velocities. Both comparisons use equations for evaluation
while the main training experiment uses observations alone. [deduced]

## 1. Finite-time comparisons

Starting at a physical state $x$, we can advance the physical system and then map
the result into latent coordinates. Alternatively, we can map the initial state
first and advance the latent system for the same time. A time-preserving conjugacy
requires the two routes to reach the same point. [deduced]

Let $H$ map physical states to latent coordinates. Write $F$ and $G$ for the
physical and latent vector fields and $X_t,Y_t$ for their respective flows over
time $t$. The difference between the endpoints in latent coordinates must vanish.
[deduced]

$$
R_t(x)=H(X_t(x))-Y_t(H(x))=0
$$

A homeomorphism that satisfies this equation for every admissible time on the
common domain gives a topological conjugacy. A diffeomorphism gives a smooth
change of coordinates. An orbital equivalence allows time along the second orbit
to increase at a different rate that can depend on the starting point. A $C^0$
spline can preserve time exactly, so continuity alone cannot settle which relation
the model has learned. [deduced]

Mapping the latent endpoint back gives the physical prediction error
$H^{-1}(Y_t(H(x)))-X_t(x)$. A map that strongly compresses one direction can make
a large physical error look small in latent coordinates. Keep the signed errors in
both coordinates and the elapsed times so we can compare training lags,
intermediate lags and times beyond the training window. Plot against physical time
and, for a common sampling interval, against $t/\Delta t$. [deduced]

[ConjugateLatentDynamics](../../src/deep_isochron/model/conjugacy.py#L77) starts
the latent trajectory at the first timestamp. A query that begins at a positive
lag would therefore assign the initial state to the wrong time. Prepend zero,
exclude it from the scores and restore the requested order. Solve separately for
negative lags where the backward flow exists. [code] [deduced]

### A counterexample for sampled observations

Even a smooth change of coordinates can hide a timing error at every observation.
Consider a circle rotating by $1/q$ turns per sample for a positive integer $q$.
We can distort the phase $u$ in exactly the same way inside each sampling
interval. For $0<|\epsilon|<1$, one such distortion is [deduced]

$$
h(u)=u+\frac{\epsilon}{2\pi q}\sin(2\pi q u).
$$

The derivative stays positive, so the map preserves orientation. Because
$h(u+1/q)=h(u)+1/q$, it also gives zero defect at every integer stride. Between
observations the distortion becomes visible. At $u=0$ the quarter-stride defect is
$\epsilon/(2\pi q)$, and the infinitesimal defect at unit speed is
$\epsilon\cos(2\pi q u)$. The rotation gives an analytic test for both probes.
Agreement at finitely many times cannot prove exact conjugacy. [deduced]

## 2. Two derivatives of the same comparison

The rotation example suggests looking at the initial rate at which the two
endpoints separate. On a differentiable patch with nonsingular $DH$, differentiate
the two routes at time zero. Mapping the latent velocity back gives the predicted
physical field $\widehat F$. Subtracting velocities in each coordinate system
gives the physical residual $r_x$ and latent residual $r_z$. Both directional
derivatives can be computed with Jacobian-vector products. [deduced]

$$
\widehat F(x)=D(H^{-1})_{H(x)}G(H(x)),\qquad
r_x=F(x)-\widehat F(x),\qquad r_z=DH_x F(x)-G(H(x)).
$$

The chain rule gives $r_z=DH_x r_x$. The smallest and largest singular values of
the map's Jacobian therefore bound how much the choice of coordinates can change
the residual norm. [deduced]

$$
\sigma_{\min}(DH_x)\|r_x\|\le\|r_z\|
\le\sigma_{\max}(DH_x)\|r_x\|.
$$

The physical residual subtracts the prediction from the reference, so it equals
the negative initial derivative of the physical prediction error. For $t>0$,
$R_t/t$ tends to $r_z$ as the lag tends to zero. Check both signs over several
lags because cancellation can dominate the smallest finite differences. [deduced]

At a spline knot, automatic differentiation may return the derivative of one
branch even when the classical derivative fails to exist. Flag such estimates and
retain the finite-time scores, which still describe the trajectories through the
knot. [deduced]

To distinguish a change in direction from a change in speed, compare the unsigned
angle between nonzero fields and the log speed ratio $\log(\Vert\widehat F\Vert/\Vert F\Vert)$. If $\widehat F=c(x)F$ for positive $c$, the angle vanishes
while the ratio on the log scale is $\log c$. Use the same coordinate scaling for
both fields and report any cutoff for near-zero speeds. At equilibria the absolute
errors remain informative even though the ratios are undefined. [deduced]

## 3. Phase and amplitude transport

We can test the learned phase and amplitude locally even where we have no
reference isochron. Along the physical field, the [aligned
phase](phase-comparison.md) $\widehat\Theta$ should advance by one turn per
learned period $\widehat T$. We use $\Psi$ for the isostable coordinate.
Its learned counterpart $\widehat\Psi$
should grow or decay at the signed Floquet exponent $\widehat\kappa$. Subtracting
these expected rates from the directional derivatives gives the transport
residuals. [deduced]

$$
r_\Theta=D\widehat\Theta F-1/\widehat T,\qquad
r_\Psi=D\widehat\Psi F-\widehat\kappa\widehat\Psi .
$$

These residuals test whether the coordinates evolve according to the model's own
rates. Compare the period and signed Floquet exponent separately with their true
values. Substituting the true rates in the residuals would combine the error in
each rate with the error in its coordinate. For an autoencoder the latent exponent
describes its assumed amplitude law, since the decoded trajectories need not
satisfy the flow property. [deduced]

The phase equation assumes forward advance after alignment. If the raw phase
advances at a signed rate, apply the calibration sign to that rate as well. To
avoid differentiating across the phase seam, use a local lift or set $z=\exp(2\pi i\widehat\Theta)$ and compute $\operatorname{Im}(\bar z\thinspace Dz F)/(2\pi)$
away from singularities. [deduced]

Multiplying an amplitude eigenfunction by a nonzero constant preserves its
evolution law. For paired model values $a_i$ and reference values $b_i$, a
least-squares fit through the origin gives the scale $\sum w_i a_i b_i/\sum w_i a_i^2$ with weights $w_i$. A change of coordinates requires a positive denominator
and a nonzero scale. Report the sign and scale because rescaling the amplitude
also rescales its transport residual. Compare residual magnitudes only under a
declared normalization. [deduced]

## 4. The source and the cycle

A misplaced repelling equilibrium (the source) and an incorrect expansion rate
near it can both affect the learned curves. We can test these possibilities
separately because a differentiable time-preserving conjugacy with differentiable
inverse must preserve the spectrum at the source. [deduced]

At a fixed point the derivative of the conjugacy intertwines the linearized flows.
Differentiating that relation in time gives $DH_x DF_x=DG_{H(x)}DH_x$, so the
Jacobians are similar and have the same spectrum. Over one period the same
argument makes the return derivatives similar. Agreement of these local invariants
is necessary, but the global geometry can still differ. [deduced]

The [Bautin](../../src/deep_isochron/systems/normal_forms/bautin.py#L99)
parameters let us impose these invariants in a controlled experiment. The
eigenvalues at zero are $a\pm i\omega_0$ and the cycle exponent is $-2a(1+b)$. For
a physical focus with unstable spectrum $\alpha\pm i\beta$, cycle exponent
$\kappa$ and period $T$, set $a=\alpha$, $b=-\kappa/(2\alpha)-1$,
$|\omega_0|=|\beta|$ and $|\omega_1|=2\pi/T$. Determine rotation signs from the
oriented dynamics. A target basin equal to the punctured plane requires checking
$b\ge 0$ because an outer cycle changes the basin for $-1<b<0$. [code] [deduced]

The origin needs its own numerical test. The [closed-form
route](../../src/deep_isochron/systems/normal_forms/integration.py#L154) uses
[phase and amplitude](../../src/deep_isochron/systems/normal_forms/base.py#L239),
which are undefined there. The Bautin flow itself fixes zero and has derivative
$DY_t(0)=e^{at}\operatorname{Rot}(\omega_0 t)$. Returning a constant zero at the
origin can give the right value and lose the derivative. Check them independently
and record the solver route, inverse accuracy and finiteness. [code] [deduced]

## 5. Isolating failure modes

First measure the displacement between the two sources. Evaluate each field at the
other system's source and measure how far the true source maps from latent zero.
For the spectral comparison, use each system's own source because a Jacobian
evaluated elsewhere may describe a point that moves. Compare the period and
exponent on each system's own cycle as well. [deduced]

To investigate a missing hairpin, train once with both the source and the four
Bautin parameters free. Then fix the source alone, the parameters alone and
finally both together. Only the unrestricted run uses observations alone. The
three remaining runs use known properties of the physical system to isolate which
constraints change the learned geometry. [deduced]

To fix a physical source $c$ while learning a bijection $h$, subtract the image of
the source from every output. The resulting map is $H(x)=h(x)-h(c)$ with inverse
$H^{-1}(y)=h^{-1}(y+h(c))$. Hold $c$ fixed and differentiate both evaluations of
$h$ with respect to its parameters. [deduced]

At identity initialization the full map becomes $H(x)=x-c$. Keep the translation
in the model's coordinate convention so that the trainable layer retains its
identity law under [ADR-0002](../decisions/0002-identity-at-zero.md). Every
forward, inverse and diagnostic calculation must use the same translated map.
[deduced]

## 6. Independent checks

An affine change of coordinates gives a test with a known residual in each system.
Take $H(x)=Ax+c$ with invertible diagonal $A$ and $G(y)=AF(A^{-1}(y-c))$. Adding a
constant perturbation $v$ to $G$ gives $r_z=-v$ and $r_x=-A^{-1}v$. Unequal scales
in $A$ expose swapped coordinates or the wrong Jacobian. This proposed test
complements the sampled rotation and the derivative check at the source. [deduced]

## Decisions

- Keep the fixed translation in the conjugacy model, leaving identity at
  initialization intact for every registered trainable bijection?
- Report transport residuals against model-implied rates alongside the
  separate errors of those rates?
