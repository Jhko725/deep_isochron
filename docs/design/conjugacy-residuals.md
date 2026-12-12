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

Evaluate a learned change of coordinates against the physical equations at the
same points used for the phase and deformation plots. Report errors in both
coordinate systems. A small error in a strongly compressed direction can be
large in physical units. [deduced]

## 1. Finite-time comparisons

Write $F$ for the physical field, $G$ for the latent field, $H$ for the map
from observations to latent coordinates and $X_t,Y_t$ for the respective
flows. Reserve $\Psi$ for the isostable coordinate. On a region where both
flows exist, a homeomorphism gives a topological conjugacy if [deduced]

$$
R_t(x)=H(X_t(x))-Y_t(H(x))=0
$$

for every admissible time. A diffeomorphism gives a smooth change of coordinates.
An orbital equivalence permits replacing the second time by an increasing
function of time depending on the starting point. Continuity alone neither
forces nor rules out time preservation. A $C^0$ spline can give an exact
time-preserving conjugacy. [deduced]

The physical prediction error is $H^{-1}(Y_t(H(x)))-X_t(x)$. Retain both signed
coordinate errors and the elapsed times. Compare training lags, intermediate
lags and times beyond the training window. Plot against physical time and
against $t/\Delta t$ when a common sampling interval exists.
[ConjugateLatentDynamics](../../src/deep_isochron/model/conjugacy.py#L77)
starts the latent trajectory at the first timestamp. Prepend zero for a
positive lag query, remove it from the scores and restore the requested order.
Handle negative lags in a separate solve where the backward flow exists. [code] [deduced]

### A counterexample for sampled observations

In turns, take a rotation advancing $1/q$ per sample, for positive integer $q$.
For $0<|\epsilon|<1$ let [deduced]

$$
h(u)=u+\frac{\epsilon}{2\pi q}\sin(2\pi q u).
$$

Its derivative is positive and $h(u+1/q)=h(u)+1/q$. The sampled defect is
zero at every integer stride. The infinitesimal defect at unit speed is
$\epsilon\cos(2\pi q u)$. At $u=0$ the quarter-stride defect is
$\epsilon/(2\pi q)$. Use this as an analytic check of the time probes.
No finite collection of successful probes proves exact conjugacy. [deduced]

## 2. Two derivatives of the same comparison

On a differentiable patch with nonsingular $DH$, differentiate at time zero.
Use Jacobian-vector products for the two directional derivatives. [deduced]

$$
\widehat F(x)=D(H^{-1})_{H(x)}G(H(x)),\qquad
r_x=F(x)-\widehat F(x),\qquad r_z=DH_x F(x)-G(H(x)).
$$

The chain rule gives $r_z=DH_x r_x$ and [deduced]

$$
\sigma_{\min}(DH_x)\|r_x\|\le\|r_z\|
\le\sigma_{\max}(DH_x)\|r_x\|.
$$

The physical residual uses reference minus prediction, so it equals the
negative initial derivative of the physical prediction error. For $t>0$,
$R_t/t$ tends to $r_z$. A finite-difference check should sweep several lags
to reveal cancellation. At knots where a classical derivative fails, retain
finite-time scores and flag derivative estimates. A branch selected by autodiff
cannot establish differentiability. [deduced]

For nonzero speeds record the unsigned angle between the fields and
$\log(\Vert\widehat F\Vert/\Vert F\Vert)$. Report a declared near-zero cutoff if used.
If $\widehat F=c(x)F$ for positive $c$, the angle vanishes and the log speed
ratio is $\log c$. Report absolute errors at equilibria even when ratios
are undefined. Use the same coordinate scaling for both fields. [deduced]

## 3. Phase and amplitude transport

Test the learned coordinates along the reference vector field. For the
[aligned phase](phase-comparison.md) in turns and a nonzero multiplicative
rescaling of amplitude, the model-implied rates give [deduced]

$$
r_\Theta=D\widehat\Theta F-1/\widehat T,\qquad
r_\Psi=D\widehat\Psi F-\widehat\kappa\widehat\Psi .
$$

This assumes the aligned coordinate advances forward. For a raw coordinate
with signed advance, transform its signed rate by the calibration sign as
well. Separately compare periods and signed Floquet exponents to the true
values. Using the true rates in these residuals answers a different question.
Use a local lift of phase or, with $z=\exp(2\pi i\widehat\Theta)$, compute
$\operatorname{Im}(\bar z\thinspace Dz F)/(2\pi)$ away from singularities. [deduced]

An amplitude scale fitted to paired values $a_i$ (model) and $b_i$ (reference)
by least squares is $\sum w_i a_i b_i/\sum w_i a_i^2$. Use no intercept.
Require positive denominator and a nonzero fitted scale for a change of
coordinates. Report sign and scale. A rescaling also rescales the transport
residual, so compare its magnitude only under a declared normalization.
For an autoencoder the latent exponent describes its assumed amplitude law.
A decoded trajectory need not have the flow property. [deduced]

## 4. The source and the cycle

A time-preserving differentiable conjugacy with differentiable inverse
intertwines the linearized flows at a fixed point. Differentiation in time
there gives $DH_x DF_x=DG_{H(x)}DH_x$. The two Jacobians have the same
spectrum. The same argument over one period makes the return derivatives
similar. Matching invariants is necessary and cannot establish the global
geometry. [deduced]

For [Bautin](../../src/deep_isochron/systems/normal_forms/bautin.py#L99),
the eigenvalues at zero are $a\pm i\omega_0$ and the cycle exponent is
$-2a(1+b)$. For an unstable focus with spectrum $\alpha\pm i\beta$,
set $a=\alpha$, $b=-\kappa/(2\alpha)-1$, $|\omega_0|=|\beta|$ and
$|\omega_1|=2\pi/T$. Determine rotation signs from the oriented dynamics.
Check $b\ge 0$ if the target basin is the punctured plane. For $-1<b<0$
the outer cycle changes that basin. [code] [deduced]

The [closed-form route](../../src/deep_isochron/systems/normal_forms/integration.py#L154)
uses [phase and amplitude](../../src/deep_isochron/systems/normal_forms/base.py#L239)
which are undefined at the origin. Yet the Bautin flow fixes zero and
$DY_t(0)=e^{at}\operatorname{Rot}(\omega_0 t)$. A constant-zero special
case alone may lose this derivative. Check the value and the derivative
independently. Record the solver route, inverse accuracy and finiteness. [code] [deduced]

## 5. Isolating failure modes

Report displacement of the learned source, each field at the other source,
the latent distance of the true source from zero, the spectrum at each
system's own source and the period and exponent at each cycle. A Jacobian
evaluated at the wrong point need not describe a fixed point. [deduced]

Cross two interventions, fixing the source and fixing the four Bautin
parameters. The unrestricted case uses observations only. The other three
runs use oracle information. With physical source $c$ and learned bijection
$h$, use $H(x)=h(x)-h(c)$ and $H^{-1}(y)=h^{-1}(y+h(c))$. Freeze $c$
while differentiating both evaluations of $h$ with respect to its parameters.
At identity initialization this gives $H(x)=x-c$. Keep the translation in the
model's coordinate convention so the trainable layer retains its identity
law under [ADR-0002](../decisions/0002-identity-at-zero.md). Use the same
map in every forward, inverse and diagnostic path. [deduced]

## 6. Independent checks

Take $H(x)=Ax+c$ with invertible diagonal $A$ and $G(y)=AF(A^{-1}(y-c))$.
A constant perturbation $v$ added to $G$ yields $r_z=-v$ and $r_x=-A^{-1}v$.
Choose unequal scales in $A$ to expose swapped coordinates or the wrong
Jacobian. Combine this test with the sampled rotation and the source
derivative above. No implementation results are claimed here. [deduced]

## Decisions

- Keep the fixed translation in the conjugacy model, leaving identity at
  initialization intact for every registered trainable bijection?
- Report transport residuals against model-implied rates alongside the
  separate errors of those rates?
