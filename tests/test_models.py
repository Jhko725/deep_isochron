"""``AbstractPhaseAmplitudeModel``: both approaches, the invertible conjugacy
``ConjugateLatentDynamics`` and the phase autoencoder ``PhaseAmplitudeAutoencoder``,
satisfy one contract (``model/base.py``), so training and evaluation see them alike.

The phase normalization is checked on both, against each model's own prediction: along
it the phase advances at ``1/T`` (turns, ADR-0020). The conjugacy model runs on a
perturbed bijection, so that ``H`` is not the identity, and the autoencoder on the exact
chart of a normal form, since a random encoder and decoder do not agree with each other.
The consistency laws ``Θ(isochron(θ, r)) == θ`` and ``amplitude == 0`` on the cycle hold
*by construction* for the conjugacy model and only *after training* for the autoencoder,
so they are asserted for the former only; with the identity bijection the conjugacy
model's contract is the normal form's closed forms exactly (design document §5.2).
"""

import jax
import jax.numpy as jnp
import pytest
from deep_isochron.model import AbstractPhaseAmplitudeModel, ConjugateLatentDynamics
from deep_isochron.model.invertible import BiLipschitzLinear
from deep_isochron.systems import BautinNormalForm
from deep_isochron.utils.numerics import phase_difference
from jaxtyping import Array, Float

from tests.helpers import assert_close, exact_autoencoder, TOL
from tests.strategies import perturb


NF = BautinNormalForm(1.0, 0.5, 2.0, 0.7)


def _conjugacy(key: jax.Array) -> ConjugateLatentDynamics:
    """The conjugacy model of `NF` through a `BiLipschitzLinear`, which is the identity
    at init."""
    return ConjugateLatentDynamics(
        NF, BiLipschitzLinear(dim=2, max_lipschitz=2.0, key=key)
    )


def _perturbed_conjugacy() -> ConjugateLatentDynamics:
    """The conjugacy model of `NF` through a perturbed `BiLipschitzLinear`, which maps
    ``(0.4, -1.1)`` to about ``(1.57, 0.89)``."""
    bijection = BiLipschitzLinear(dim=2, max_lipschitz=2.0, key=jax.random.key(0))
    return ConjugateLatentDynamics(NF, perturb(bijection, jax.random.key(1)))


def _velocity(
    model: AbstractPhaseAmplitudeModel, x: Float[Array, " 2"]
) -> Float[Array, " 2"]:
    """The time derivative at ``t = 0`` of the model's prediction from `x`."""
    return jax.jacfwd(lambda t: model(jnp.stack((jnp.asarray(0.0), t)), x)[0][1])(
        jnp.asarray(0.0)
    )


@pytest.mark.parametrize(
    "build",
    [_perturbed_conjugacy, lambda: exact_autoencoder(NF)],
    ids=["conjugacy", "exact_ae"],
)
def test_phase_advances_at_one_over_the_period_along_the_prediction(build):
    """``∇Θ(x) · v(x) == 1/T``, with ``v`` the velocity of the model's own prediction
    and ``T`` the period of `NF`: at a point off the cycle through `phase_gradient`, and
    at a cycle point through `phase_sensitivity`. Both sides are closed forms, so the
    tolerance is ``TOL["closed_form"]``."""
    model = build()
    rate = 1 / NF.period()
    x = jnp.array([0.4, -1.1])
    assert_close(
        model.phase_gradient(x) @ _velocity(model, x), rate, rtol=TOL["closed_form"]
    )
    theta = jnp.asarray(0.35)
    c = model.cycle_point(theta)
    assert_close(
        model.phase_sensitivity(theta) @ _velocity(model, c),
        rate,
        rtol=TOL["closed_form"],
    )


def test_conjugacy_isochron_is_the_normal_forms_through_the_bijection():
    """``Θ(isochron(θ, r)) == θ`` and ``isochron_coordinate(isochron(θ, r)) == r`` for
    the conjugacy model, by construction through any bijection, here a perturbed one;
    ``isochron(θ, 1)`` is `cycle_point`, where the amplitude is 0; `equilibrium` is
    ``H⁻¹(0)``. Phases are compared through `phase_difference`, so the wrap at 0
    cannot fail the test."""
    model = _perturbed_conjugacy()
    theta = jnp.asarray(0.35)
    r = jnp.array([0.6, 1.0, 1.4])
    points = model.isochron(theta, r)
    phases = jax.vmap(model.phase)(points)
    assert_close(
        phase_difference(phases, jnp.full(3, theta)),
        jnp.zeros(3),
        atol=TOL["identity"],
    )
    assert_close(jax.vmap(model.isochron_coordinate)(points), r, rtol=TOL["identity"])
    assert_close(points[1], model.cycle_point(theta), rtol=TOL["identity"])
    assert_close(
        model.amplitude(model.cycle_point(theta)), 0.0, atol=TOL["vector_roundtrip"]
    )
    q = model.equilibrium()
    assert_close(model.bijection(q), jnp.zeros(2), atol=TOL["identity"])


def test_conjugacy_with_identity_bijection_is_the_normal_form():
    """With ``H = id`` (``BiLipschitzLinear`` is the identity at init) the contract is
    the normal form's: ``Θ = Θ_NF``, ``Ψ = Ψ_NF``, the cycle is the unit circle, and the
    prediction is the normal form's (closed-form) flow."""
    model = _conjugacy(jax.random.key(1))
    x = jnp.array([1.3, 0.2])
    assert_close(model.phase(x), NF.phase(x), rtol=TOL["identity"])
    assert_close(model.amplitude(x), NF.amplitude(x), rtol=TOL["identity"])
    phi = jnp.asarray(0.7)
    angle = 2 * jnp.pi * phi  # NF is counterclockwise (ω₁ = 2 > 0)
    assert_close(
        model.cycle_point(phi), jnp.array([jnp.cos(angle), jnp.sin(angle)]), rtol=1e-12
    )
    ts = jnp.linspace(0.0, 2.0, 5)
    xt, yt = model(ts, x)
    assert_close(xt, NF.flow(ts, x).ys, rtol=TOL["identity"])
    assert_close(yt, xt, rtol=TOL["identity"])
