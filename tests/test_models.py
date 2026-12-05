"""``AbstractPhaseAmplitudeModel``: both approaches, the invertible conjugacy
``ConjugateLatentDynamics`` and the phase autoencoder ``PhaseAmplitudeAutoencoder``,
satisfy one contract (``model/base.py``), so training and evaluation see them alike.

The phase normalization and the isochron law are checked on both. Along the model's own
prediction the phase advances at ``1/T`` (turns, ADR-0020); the isochron of a phase
keeps that phase and the isochron coordinate it was sampled at, and meets the cycle at
the coordinate's cycle value. The conjugacy model runs on a perturbed bijection, so
that ``H`` is not the identity, and the autoencoder on the exact chart of a normal form,
since a random encoder and decoder do not agree with each other and the isochron law
holds for an autoencoder only once its decoder inverts its encoder. With the identity
bijection the conjugacy model's contract is the normal form's closed forms exactly
(design document §5.2).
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


@pytest.mark.parametrize(
    ("build", "r", "r_cycle"),
    [
        (_perturbed_conjugacy, (0.6, 1.0, 1.4), 1.0),
        (lambda: exact_autoencoder(NF), (-0.2, 0.0, 0.15), 0.0),
    ],
    ids=["conjugacy", "exact_ae"],
)
def test_isochron_holds_its_phase_and_coordinate(build, r, r_cycle):
    """The isochron law of the contract (``model/base.py``) on both model kinds:
    ``Θ(isochron(θ, r)) == θ``, ``isochron_coordinate(isochron(θ, r)) == r``, and
    ``isochron(θ, r₀)`` is `cycle_point`, where the amplitude is 0. The coordinate ``r``
    is each model's own: the normal form's radius for the conjugacy model, through a
    perturbed bijection, with ``r₀ = 1``; the deviation variable ``Y3`` for the exact
    autoencoder, with ``r₀ = 0`` and values inside the range of `NF`'s isostable,
    which is bounded above by about 0.289. Phases are compared through
    `phase_difference`, so the wrap at 0 cannot fail the test.

    The phase and the coordinate use ``TOL["scalar_roundtrip"]``, since on the
    autoencoder they pass through the normal form's Newton inverse of its isostable;
    the cycle point is the same latent decoded twice, so ``TOL["identity"]``."""
    model = build()
    theta = jnp.asarray(0.35)
    r = jnp.asarray(r)
    points = model.isochron(theta, r)
    phases = jax.vmap(model.phase)(points)
    assert_close(
        phase_difference(phases, jnp.full(3, theta)),
        jnp.zeros(3),
        atol=TOL["scalar_roundtrip"],
    )
    assert_close(
        jax.vmap(model.isochron_coordinate)(points),
        r,
        rtol=TOL["scalar_roundtrip"],
        atol=TOL["scalar_roundtrip"],
    )
    cycle_point = model.cycle_point(theta)
    assert_close(
        model.isochron(theta, jnp.array([r_cycle]))[0],
        cycle_point,
        rtol=TOL["identity"],
    )
    assert_close(model.amplitude(cycle_point), 0.0, atol=TOL["vector_roundtrip"])


def test_conjugacy_equilibrium_is_the_preimage_of_the_origin():
    """`equilibrium` of the conjugacy model is ``H⁻¹(0)``, here through a perturbed
    bijection. The autoencoder has no equilibrium, so this law is the conjugacy
    model's alone."""
    model = _perturbed_conjugacy()
    assert_close(
        model.bijection(model.equilibrium()), jnp.zeros(2), atol=TOL["identity"]
    )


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
