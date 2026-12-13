---
type: design
kind: derivation
status: draft for review
updated: 2026-12-13
sources:
  - "Evaluation design interview, Q20–Q24, Q27–Q28 and Q32"
  - "design/normal-forms.md and ADR-0020"
  - "Langfield et al. 2014"
---

# Conjugacy residuals: does the learned map preserve time?

This document defines the residuals that measure how well a learned map $H$ conjugates
the physical system to the latent normal form. A finite-time residual compares the two
flows after a given elapsed time, and an infinitesimal residual compares the two
vector fields at a point. Each residual has a form in latent coordinates and a form in
physical coordinates. Further residuals test the learned phase and amplitude, and a
set of controlled experiments isolates the role of the unstable equilibrium. [deduced]

These residuals are needed because a model can predict every sampled point of a
trajectory and still move at the wrong speed between observations. The difference
matters for the spline experiments. When two models differ in smoothness, we want to
know whether they trace the same orbits, whether they traverse those orbits at the
right speed, and where the evidence depends on the sampling interval. [deduced]

We propose evaluating the residuals at the same points as the phase and deformation
plots. All of them use the physical equations, so they assess a model and never train
it. The main training experiment uses observations alone. [deduced]

Each diagnostic of this document answers one question about the learned dynamics.
[deduced]

| Diagnostic | Question |
|---|---|
| Finite-time residual at the observation times | Has the model learned the sampled dynamics? |
| Finite-time residual between observation times | Has it recovered the evolution between observations? |
| Infinitesimal residual in latent coordinates | Does the learned map intertwine the two vector fields? |
| Infinitesimal residual in physical coordinates | Has it recovered the physical vector field? |
| Angle between the vector fields | Has it recovered the local geometry of the orbits? |
| Log speed ratio | Has it recovered the local parametrization by time? |
| Phase transport residual | Does the learned phase advance uniformly under the true flow? |
| Amplitude transport residual | Does the learned amplitude evolve exponentially under the true flow? |
| Jacobian singular values | What deformation does the approximation require? |

## 1. Finite-time comparisons

A time-preserving conjugacy makes two routes from a physical state $x$ end at the same
latent point. The first route advances the physical system and then maps the result
into latent coordinates. The second maps the initial state first and then advances
the latent system for the same time. [deduced]

Let $H$ map physical states to latent coordinates. Write $F$ and $G$ for the physical
and latent vector fields, and $X_t$ and $Y_t$ for their flows over an elapsed time
$t$. The finite-time residual $R_t$ is the difference between the two endpoints in
latent coordinates, and it vanishes for a time-preserving conjugacy. [deduced]

$$
R_t(x)=H(X_t(x))-Y_t(H(x))=0
$$

The regularity of $H$ and the treatment of time separate three relations between the
systems. A homeomorphism that satisfies the equation for every admissible time on the
common domain is a topological conjugacy, and a diffeomorphism that does so is a
smooth conjugacy. An orbital equivalence is weaker. It maps orbits to orbits and
allows time along the second orbit to advance at a different rate, which can depend on
the starting point. A $C^0$ spline can preserve time exactly, so continuity alone
cannot settle which relation a model has learned. The smoothness of the map and the
preservation of time are independent properties, and the spline experiments assess
them separately. [deduced]

The same comparison in physical coordinates is the prediction error. Mapping the
latent endpoint back gives the learned physical flow $H^{-1}\circ Y_t\circ H$ and the
error $H^{-1}(Y_t(H(x)))-X_t(x)$. Both forms are kept, because a map that strongly
compresses one direction can make a large physical error look small in latent
coordinates. The result holds the signed errors in both coordinates and the elapsed
times. [deduced]

The elapsed times fall into four regimes, which we compare. Take a model trained at
sampling interval $\Delta t$ on windows of duration $T_w$. The regimes are the times
below one sampling interval, the multiples of $\Delta t$ up to $T_w$, the times
between those multiples, and the times beyond $T_w$. The errors are plotted against
physical time and, for a common sampling interval, against $t/\Delta t$. The
comparison itself accepts any array of physical times. A caller who wants times in
units of the period multiplies by the period, and no separate interface exists for
that. If a model
has learned the sampled dynamics in preference to the flow, the error against time
may show minima at the multiples of $\Delta t$. Whether it does is an open question
that this plot answers. [deduced]

The initial states of a finite-time comparison can come from three populations, and
the calculation is the same for all of them. The first is the set of initial
conditions of independent test trajectories, predicted over the whole observation
interval. The second is the set of observed states along trajectories, each predicted
over one window, which is what validation uses. The third is a prescribed set of
spatial points with a reference flow computed from the equations, which shows where in
the plane the prediction first fails. Validation uses the second by default. Offline
evaluation uses the first by default and supports the other two. The spatial
comparison belongs to the first implementation round, as Joon decided in the design
interview (Q20a). [deduced]

A long prediction mixes an error in the period with every other error. Suppose that a
model has the exact cycle and the exact phase field, and a period
$\widehat T=T(1+\epsilon)$. After a time $t$ its phase differs from the true phase by
about $-\epsilon t/T$ turns. A period error of 0.1 percent accumulates to
0.1 turns after 100 periods, although the isochrons are exact. To separate the
causes, the ordinary prediction error is read together with the error of the period
and with the [phase error](phase-comparison.md). A further diagnostic compares the two
flows at equal fractions of their periods, $H^{-1}(Y_{t\widehat T/T}(H(x)))-X_t(x)$,
which removes a constant error in the period. That quantity is an optional offline
diagnostic. It is labeled separately and is never reported as prediction accuracy.
[deduced]

A query that begins at a positive elapsed time needs care.
[ConjugateLatentDynamics](../../src/deep_isochron/model/conjugacy.py#L77) starts the
latent trajectory at the first timestamp, so such a query would assign the initial
state to the wrong time. The calculation therefore prepends time zero, excludes it
from the scores and restores the requested order. Negative elapsed times are solved
separately, where the backward flow exists. [code] [deduced]

The learned flow can be computed by three numerical routes, which agree for an exact
smooth conjugacy up to numerical error. The first advances the latent state in closed
form and maps it back. The second integrates the latent vector field numerically and
maps the result back. The third integrates the induced physical field $\widehat F$ of
§2 directly. The closed form is the default. The other two are consistency checks, since their
disagreement grows where the map is poorly conditioned. A result
records the route that produced it. [deduced]

### A counterexample for sampled observations

Even a smooth change of coordinates can hide a timing error at every observation.
Consider a circle that rotates by $1/q$ turns per sample for a positive integer $q$,
and a distortion of the phase $u$ that repeats exactly in each sampling interval. For
$0<|\epsilon|<1$, one such distortion is [deduced]

$$
h(u)=u+\frac{\epsilon}{2\pi q}\sin(2\pi q u).
$$

The distortion is invisible at the observation times and visible between them. Its
derivative stays positive, so the map preserves orientation. Because
$h(u+1/q)=h(u)+1/q$, the finite-time residual is zero at every whole number of
sampling intervals. At a quarter of a sampling interval from $u=0$, the residual is
$\epsilon/(2\pi q)$, and the infinitesimal residual at unit speed is
$\epsilon\cos(2\pi q u)$. The rotation is therefore an analytic test for both
residuals. It also shows that agreement at finitely many times cannot prove an exact
conjugacy. A model of this kind would have zero prediction error at the observation
times, the correct period and a smooth invertible map, together with a wrong phase
field. [deduced]

Sampling at one interval leaves a second ambiguity, in the frequency itself. Two
rotations with angular frequencies $\omega$ and $\omega+2\pi k/\Delta t$, for any
integer $k$, give the same sampled dynamics on the circle. The learned period is
compared with the true period independently of the prediction error at the
observation times. [deduced]

Two sampling intervals remove both ambiguities in the exact case. If an exact
conjugacy holds at two intervals whose ratio is irrational, it holds at every integer
combination of them, and these combinations are dense in the real line. By continuity
the conjugacy then holds at all times. An approximate fit on finite data carries no
such guarantee. The argument still motivates a control experiment that compares
uniform sampling, sampling at two intervals and jittered sampling at an equal number
of observations. The [dataset](observation-measures.md) stores the times of each
trajectory so that such an experiment needs no change of format. [deduced]

## 2. Two derivatives of the same comparison

The rotation example suggests looking at the initial rate at which the two endpoints
separate. On a patch where $H$ is differentiable and $DH$ is nonsingular, we
differentiate the two routes at time zero. Mapping the latent velocity back to
physical coordinates gives the predicted physical field $\widehat F$. Subtracting the
velocities in each coordinate system gives the physical residual $r_x$ and the latent
residual $r_z$. Both directional derivatives can be computed with Jacobian-vector
products, without forming a Jacobian. [deduced]

$$
\widehat F(x)=D(H^{-1})_{H(x)}G(H(x)),\qquad
r_x=F(x)-\widehat F(x),\qquad r_z=DH_x F(x)-G(H(x)).
$$

The two residuals are related by the Jacobian of the map, since the chain rule gives
$r_z=DH_x r_x$. The smallest and largest singular values of that Jacobian therefore
bound how much the choice of coordinates can change the norm of the residual.
[deduced]

$$
\sigma_{\min}(DH_x)\|r_x\|\le\|r_z\|
\le\sigma_{\max}(DH_x)\|r_x\|.
$$

The bound explains why both residuals are computed beside the singular values. A
model can reach a small latent residual by compressing exactly the directions in
which it approximates the physical field poorly, and an accurate physical field can
show a large latent residual where the map stretches. The table collects the four
residuals of §1 and §2. [deduced]

| | Physical coordinates | Latent coordinates |
|---|---|---|
| Finite time | $H^{-1}(Y_t(H(x)))-X_t(x)$ | $R_t(x)=H(X_t(x))-Y_t(H(x))$ |
| Infinitesimal | $r_x=F(x)-\widehat F(x)$ | $r_z=DH_x F(x)-G(H(x))$ |

The infinitesimal residuals are the limits of the finite-time comparisons. The
physical residual subtracts the prediction from the reference, so it equals the
negative initial derivative of the physical prediction error. For $t>0$, $R_t/t$
tends to $r_z$ as the elapsed time tends to zero. Both signs are checked over several
elapsed times, because cancellation can dominate the smallest finite differences. The
quotient $\Vert R_t\Vert/t$ stays meaningful at a finite time for a map that is not
smooth. [deduced]

A spline knot needs a flag. There, automatic differentiation may return the derivative
of one branch even when the classical derivative does not exist. Such an estimate is
flagged, and the finite-time scores are retained, since they still describe the
trajectories through the knot. A small residual almost everywhere can also hide a
jump of the derivative at the knots, so the spline study may measure those jumps
directly. [deduced]

Two further quantities separate an error in direction from an error in speed. The
first is the unsigned angle between the two fields where both are nonzero, and the
second is the log speed ratio $\log(\Vert\widehat F\Vert/\Vert F\Vert)$. If
$\widehat F=c(x)F$ for a positive function $c$, the angle vanishes and the log speed
ratio is $\log c$. Such a pair of fields has the same oriented orbits and different
phase fields, which is the case of an orbital equivalence. Both fields use the same
coordinate scaling, and the result reports any cutoff for speeds near zero. The
absolute error can be dominated by the fast motion of a slow-fast system, and the
relative error is undefined at an equilibrium, where the absolute error remains
informative. [deduced]

## 3. Phase and amplitude transport

The learned phase and amplitude can be tested locally, even where we have no
reference isochron. Along the physical field, the [aligned phase](phase-comparison.md)
$\widehat\Theta$ should advance by one turn per learned period $\widehat T$. We write
$\Psi$ for the isostable coordinate. Its learned counterpart $\widehat\Psi$ should
grow or decay at the signed learned Floquet exponent $\widehat\kappa$. Subtracting
these expected rates from the directional derivatives along $F$ gives the transport
residuals. [deduced]

$$
r_\Theta=D\widehat\Theta F-1/\widehat T,\qquad
r_\Psi=D\widehat\Psi F-\widehat\kappa\widehat\Psi .
$$

The transport residuals test whether the learned coordinates evolve at the model's own
rates. They are evaluated against the true field $F$. Against its own field $\widehat F$,
a conjugate model satisfies both equations by construction. The period and the signed Floquet
exponent are compared with their true values separately. Substituting the true rates
into the residuals would combine the error in each rate with the error in its
coordinate. For an autoencoder, the latent exponent describes the amplitude law that
the model assumes, since the decoded trajectories need not satisfy the flow property.
[deduced]

For a conjugate model, each transport residual is a projection of the physical
residual. The learned phase is the latent phase composed with $H$, and the latent
phase advances at $1/\widehat T$ along $G$. Since $DH_x F=G(H(x))+r_z$ and
$r_z=DH_x r_x$, the chain rule gives [deduced]

$$
r_\Theta=D\widehat\Theta\thinspace r_x,\qquad
r_\Psi=D\widehat\Psi\thinspace r_x,\qquad
|r_\Theta|\le\Vert D\widehat\Theta\Vert\thinspace\Vert r_x\Vert .
$$

A small error of the vector field can therefore produce a large phase transport
residual where the phase gradient is large, and those are the regions where the
isochrons fold. The identity also has an integral form. Along a physical
trajectory, on a continuous lift of the phase, the accumulated drift
$\widehat\Theta(X_t(x))-\widehat\Theta(x)-t/\widehat T$ equals the integral of
$D\widehat\Theta\thinspace r_x$ along the trajectory from time 0 to $t$. A local
residual of the conjugacy thus accounts for a drift of the phase over a finite time.
[deduced]

The phase equation assumes that the aligned phase advances forward. If the raw phase
advances at a signed rate, the orientation of the alignment is applied to that rate as
well. To avoid differentiating across the phase seam, the calculation uses a local
lift. Alternatively it sets $z=\exp(2\pi i\widehat\Theta)$ and computes
$\operatorname{Im}(\bar z\thinspace Dz F)/(2\pi)$ away from singularities. [deduced]

The amplitude is defined up to a scale, because multiplying an amplitude
eigenfunction by a nonzero constant preserves its evolution law. An added constant
does not preserve it. A correlation coefficient is unchanged by both operations, so
it would score $3\Psi+5$ as a perfect amplitude, and we replace it with a fit of the
scale alone. For paired model values $a_i$ and reference values $b_i$ with weights
$w_i$, a least-squares fit through the origin gives the scale
$\sum w_i a_i b_i/\sum w_i a_i^2$. A change of coordinates requires a positive
denominator and a nonzero scale. The result reports the sign and the scale, because
rescaling the amplitude also rescales its transport residual. The magnitudes of two
amplitude residuals are compared under a declared normalization only. [deduced]

## 4. The unstable equilibrium and the cycle

Two errors at the unstable equilibrium can both distort the learned curves, namely a
misplaced equilibrium and an incorrect expansion rate near it. The location matters
because the learned foliation is organized around the learned equilibrium, which is
the point that $H$ maps to the latent origin. An error in that location affects every
isochron that approaches it. We can test the two errors separately, because a
differentiable time-preserving conjugacy with a differentiable inverse must preserve
the spectrum at the equilibrium. [deduced]

At a fixed point, the derivative of the conjugacy intertwines the linearized flows.
Differentiating that relation in time gives $DH_x DF_x=DG_{H(x)}DH_x$, so the two
Jacobians are similar and have the same spectrum. Over one period the same argument
makes the derivatives of the two return maps similar. Agreement of these local
invariants is necessary for a smooth conjugacy, and the global geometry can still
differ when they agree. [deduced]

The spectrum sets how the isochrons wind into the equilibrium. In the linear model of
an unstable focus, with radial growth rate $\alpha$ and angular rate $\beta$, a phase
that advances at the angular rate $\omega=2\pi/T$ of the cycle has the form
$\theta+\frac{\omega-\beta}{\alpha}\log r$ up to a constant, in radians. Its level
sets are logarithmic spirals, and the coefficient $(\omega-\beta)/\alpha$ is the
angle through which an isochron turns per unit of $\log r$. A model with the right
equilibrium and the wrong spectrum therefore winds its isochrons at the wrong rate.
[deduced]

The [Bautin](../../src/deep_isochron/systems/normal_forms/bautin.py#L99) parameters
let us impose these invariants in a controlled experiment. The eigenvalues at zero are
$a\pm i\omega_0$ and the Floquet exponent of the cycle is $-2a(1+b)$. For a physical
focus with unstable spectrum $\alpha\pm i\beta$, Floquet exponent $\kappa$ and period
$T$, we set $a=\alpha$, $b=-\kappa/(2\alpha)-1$, $|\omega_0|=|\beta|$ and
$|\omega_1|=2\pi/T$. The signs of the two rotation rates follow from the oriented
dynamics. A target basin equal to the punctured plane requires checking $b\ge 0$,
because an outer cycle changes the basin for $-1<b<0$. [code] [deduced]

For the default FitzHugh–Nagumo system these targets are admissible. The unstable
spectrum is $0.1339\pm 0.9163i$ (Langfield et al. 2014). [cited] Integrating the
default system for this document gives $T\approx 11.228$ and $\kappa\approx -2.414$,
and hence $b\approx 8.02$, which is positive. These two values are not yet rows of
the [verification](../verification.md) table. [deduced]

The Bautin winding coefficient is a derived diagnostic worth logging. The [phase
shift](../../src/deep_isochron/systems/normal_forms/bautin.py#L115) of the normal form
is $c_{\rm w}\ln r$ near the origin, with $c_{\rm w}=(\omega_1-\omega_0)/a$, so
$c_{\rm w}$ is the winding coefficient of the latent isochrons. Its magnitude for the FitzHugh–Nagumo targets
above is about 2.66, and it is zero whenever $\omega_0=\omega_1$. A latent normal
form with the wrong $c_{\rm w}$ has isochrons of the wrong shape before the bijection deforms
them at all. [code] [deduced]

The Floquet exponent alone does not determine the Bautin parameters. Every pair
$(a,b)$ on the curve $b=-\kappa/(2a)-1$ has the same Floquet exponent and a different
instability $a$ at the equilibrium. For $\kappa=-2.414$, the pairs $(1, 0.21)$,
$(0.5, 1.41)$, $(0.25, 3.83)$ and $(0.134, 8.01)$ all lie on that curve. Data that
constrain the attraction to the cycle well and the neighborhood of the equilibrium
poorly can leave the loss nearly flat along it. The spectrum at the equilibrium is
compared as well as the Floquet exponent for that reason. [deduced]

The origin of the normal form needs its own numerical test. The [closed-form
route](../../src/deep_isochron/systems/normal_forms/integration.py#L154) uses [phase
and amplitude](../../src/deep_isochron/systems/normal_forms/base.py#L239), which are
undefined there. The Bautin flow itself fixes zero and has the derivative
$DY_t(0)=e^{at}\operatorname{Rot}(\omega_0 t)$ there, where $\operatorname{Rot}$ is
the planar rotation matrix. An implementation that returns a constant zero at the
origin gives the right value and loses the derivative. The value and the derivative
are checked independently, and the result records the solver route, the accuracy of
the inverse and finiteness. The case shows that the domain of the phase and the
domain of the flow differ, so a point without a phase can still have a valid flow.
[code] [deduced]

## 5. Isolating failure modes

The first measurement is the displacement between the true unstable equilibrium $c$
and the learned one, $\widehat c=H^{-1}(0)$. Three related quantities accompany the
distance $\Vert\widehat c-c\Vert$. They are the true field at the learned
equilibrium, $\Vert F(\widehat c)\Vert$, the learned field at the true equilibrium,
$\Vert\widehat F(c)\Vert$, and the distance of the true equilibrium from the latent
origin, $\Vert H(c)\Vert$. The spectral comparison uses each system's own
equilibrium, because a Jacobian evaluated elsewhere describes a point that moves. The
two spectra are compared as unordered pairs unless the orientation is declared, since
a change of coordinates that reverses orientation reverses the apparent direction of
rotation. The period and the Floquet exponent are likewise compared on each system's
own cycle. [deduced]

Four training runs investigate a missing hairpin. The first leaves both the
equilibrium and the four Bautin parameters free. The second fixes the equilibrium
alone, the third fixes the parameters alone and the fourth fixes both. Only the first
run uses observations alone. The other three use known properties of the physical
system, to isolate which constraints change the learned geometry. [deduced]

Each outcome narrows the cause. If fixing the equilibrium improves the learned
isochrons, locating the equilibrium from data is a limiting step. If fixing the
parameters improves them, identifying the normal form is a limiting step. If only the
fourth run improves them, the two identification problems are coupled. If the fourth
run still fails, the cause lies in the bijection, the optimization, the spatial
coverage of the data or the existence of the smooth conjugacy itself. [deduced]

The equilibrium is fixed by a translation of the learned bijection. To fix a physical
equilibrium $c$ while learning a bijection $h$, the model subtracts the image of the
equilibrium from every output. The resulting map is $H(x)=h(x)-h(c)$ with inverse
$H^{-1}(y)=h^{-1}(y+h(c))$. The point $c$ is held fixed, and both evaluations of $h$
are differentiated with respect to its parameters. The translation acts in latent
coordinates, so the map keeps the invertibility, the orientation, the smoothness and
the spatial Jacobian of $h$. [deduced]

At identity initialization the full map becomes $H(x)=x-c$, which is a translation
and not the identity. We propose keeping the translation in the model's coordinate
convention, so that the trainable layer retains its identity law under
[ADR-0002](../decisions/0002-identity-at-zero.md). Every forward, inverse and
diagnostic calculation must then use the same translated map. [deduced]

## 6. Independent checks

An affine change of coordinates gives a test with a known residual in each coordinate
system. Take $H(x)=Ax+c$ with an invertible diagonal matrix $A$, and
$G(y)=AF(A^{-1}(y-c))$. Adding a constant perturbation $v$ to $G$ gives $r_z=-v$ and
$r_x=-A^{-1}v$. Unequal scales in $A$ expose swapped coordinates or the wrong
Jacobian. This proposed test complements the sampled rotation of §1 and the derivative
check at the origin of §4. [deduced]

## Decisions

- Keep the fixed translation in the conjugacy model, leaving identity at
  initialization intact for every registered trainable bijection?
- Report transport residuals against model-implied rates alongside the
  separate errors of those rates?
- Log the Bautin winding coefficient $(\omega_1-\omega_0)/a$ as a derived quantity?
