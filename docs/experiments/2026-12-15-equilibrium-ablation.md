---
type: experiment
status: planned
updated: 2026-12-21
sources:
  - "Evaluation design interview, Q27–Q28"
  - "design/conjugacy-residuals.md"
  - "Langfield et al. 2014"
---

# Does supplying the equilibrium or the normal-form parameters recover the hairpins?

## 1. Question

Which missing piece of knowledge keeps the learned FitzHugh–Nagumo isochrons from
reaching the hairpins: the location of the unstable equilibrium, the parameters of
the latent normal form, or neither?

The preliminary models misplace the unstable equilibrium, and their isochrons end
there before the hairpins of the reference. Three causes are possible and they call
for different work. The model may fail to locate the equilibrium from data. It may
fail to identify the expansion and rotation rates there. Or the bijection, the
optimization or the data may be the limit even when both are known.

Four runs separate the causes, and each outcome changes what we do next.

| Outcome | Reading | What changes |
|---|---|---|
| Fixing the equilibrium improves the isochrons | Locating the equilibrium from data is a limiting step | Work on estimating the equilibrium from observations |
| Fixing the parameters improves them | Identifying the normal form is a limiting step | Work on the parameterization and its identifiability |
| Only fixing both improves them | The two identification problems are coupled | Treat them together |
| Fixing both still fails | The cause lies in the bijection, the optimization, the spatial coverage of the data or the existence of the smooth conjugacy | Turn to the [equilibrium sampling](2026-12-15-equilibrium-sampling.md) experiment and to the architecture |

## 2. Setup

The runs differ only in which quantities the model learns. Data, training budget and
seeds are matched across them.

| Run | Equilibrium location | Bautin parameters |
|---|---|---|
| Baseline | Learned | Learned |
| Anchored | Known | Learned |
| Fixed dynamics | Learned | Matched to the reference invariants |
| Coordinate learning | Known | Matched to the reference invariants |

Only the baseline uses observations alone. The other three supply known properties
of the physical system to the model, and their results are reported separately from
the observation-only results.

**Fixing the equilibrium.** The model fixes the learned equilibrium at the known
point $c$ by composing a fixed translation with a trainable map that fixes the
origin:

$$
H(x)=g(x-c),\qquad g(y)=h(y)-h(0),
$$

for a trainable bijection $h$. Then $H(c)=0$ for every value of the parameters, and
the map keeps the invertibility, the orientation, the smoothness and the Jacobian of
$h$. The factorization follows the rule for bijections. Every trainable bijection is
the identity at zero raw parameters
([ADR-0002](../decisions/0002-identity-at-zero.md)), and a bijection without
trainable parameters is exempt from that rule. **[decided 2026-12-15]** Here $g$ is
the identity at zero raw parameters, and the translation has no parameters. The
existing [OffsetedBijection](../../src/deep_isochron/model/invertible/polar.py#L16)
is the scalar case of $g$. **[code]** The translation is the first member of the
model's bijection, so every diagnostic that uses the bijection sees it. The wrapper
is built in the `evaluation-experiments` round.

**Fixing the parameters.** The Bautin parameters are set from the invariants of the
physical system by the relations of [conjugacy
residuals](../design/conjugacy-residuals.md) §5.3 and are frozen through the existing
filter of trainable parameters. The target values for the default system
($a=0.7$, $b=0.8$, $c=3$, $z=-0.4$ in
[fitzhugh_nagumo.py](../../src/deep_isochron/systems/fitzhugh_nagumo.py#L32)) are
below. **[code]**

| Quantity | Value | Source |
|---|---|---|
| Spectrum at the unstable equilibrium | $0.1339\pm 0.9163i$ | Langfield et al. 2014 **[cited]** |
| Period $T$ | about 11.228 | computed on 2026-12-13 with a standalone integration, not yet verified in the repository |
| Floquet exponent $\kappa$ | about $-2.414$ | the same computation, not yet verified |
| Bautin $a$ | 0.1339 | the spectrum |
| Bautin $b=-\kappa/(2a)-1$ | about 8.02 | from the two unverified values. It is positive, so the basin is the punctured plane |
| $\vert\omega_0\vert$, $\vert\omega_1\vert$ | 0.9163, about 0.5596 | the spectrum and $2\pi/T$ |
| Winding coefficient $\vert c_{\rm w}\vert$ | about 2.66 | from the values above |

The period and the Floquet exponent get a test and a row in
[verification.md](../verification.md) in the `evaluation` round, and this table is
updated from the verified values before any run. These invariants alone do not
guarantee a global smooth conjugacy.

**Measurements.** Every run reports the invariant comparison, which holds the
equilibria, the spectra, the period and the Floquet exponent ([conjugacy
residuals](../design/conjugacy-residuals.md) §5.5), the phase error on a fixed
region with its coverage ([phase comparison](../design/phase-comparison.md)), and
the curve distances by phase with overlays and transects ([isochron
comparison](../design/isochron-comparison.md)).

**Not yet fixed.** The commit, the configurations, the dataset, the seeds and the
run identifiers are recorded here when the runs are configured.
