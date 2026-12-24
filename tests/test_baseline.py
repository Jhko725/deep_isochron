"""The phase-autoencoder baseline of Yawata et al. (Chaos 34, 063111, 2024), roadmap
B12, ``docs/design/normal-forms.md`` §5.3.

The exact phase–amplitude chart of a normal form, ``(cos 2πΘ, sin 2πΘ, Ψ)`` with the
phase ``Θ`` in turns, is a perfect encoder for the latent flow with ``omega = |ω₁|``,
``kappa = κ`` — that is the correspondence of §5.3 — so most laws here are checked
against it exactly. The one training test (marked ``slow``) learns the chart of a Hopf
form from near-cycle data and compares the learned phase with ``to_phase_amplitude``
up to a constant; ``Ψ`` (up to
scale) and ``κ`` are reported, not asserted, since the paper itself finds the decay
variable "closely related, though not equivalent" to the isostable coordinate.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import pytest
from deep_isochron.data import generate, OnCycleGaussian, validation_windows, windows
from deep_isochron.model import (
    PhaseAmplitudeAutoencoder,
    PhaseAmplitudeLatentDynamics,
)
from deep_isochron.model.autoencoder import normalize_phase_plane
from deep_isochron.systems import BautinNormalForm, HopfNormalForm
from deep_isochron.training import (
    ListLogger,
    PhaseAutoencoderLoss,
    ThresholdSwitch,
    Trainer,
    Validation,
)
from deep_isochron.training.losses import (
    YAWATA_STAGE_1,
    YAWATA_STAGE_2,
    YAWATA_SWITCH_AT,
)
from hypothesis import given, settings, strategies as st

from tests.helpers import assert_close, exact_autoencoder, TOL


normal_forms = st.one_of(
    st.builds(
        HopfNormalForm,
        a=st.floats(0.3, 2.0),
        w=st.floats(0.5, 3.0),
        w0=st.floats(-1, 1),
    ),
    st.builds(
        BautinNormalForm,
        a=st.floats(0.3, 2.0),
        b=st.floats(0.0, 1.0),
        w=st.floats(0.5, 3.0),
        w0=st.floats(-1, 1),
    ),
)


# --------------------------------------------------------------- latent dynamics ---
@given(
    omega=st.floats(-3, 3),
    kappa=st.floats(-3, -0.1),
    y0=st.tuples(st.floats(-2, 2), st.floats(-2, 2), st.floats(-1, 1)).filter(
        lambda y: y[0] ** 2 + y[1] ** 2 > 0.01
    ),
)
def test_latent_flow_is_rotation_and_decay(omega, kappa, y0):
    """Eqs. 12–14: the radius in the (Y1, Y2) plane is preserved, the angle advances
    by ω t, Y3 decays as e^{κt}; and the flow is a semigroup in t."""
    dyn = PhaseAmplitudeLatentDynamics(omega, kappa)
    y0 = jnp.asarray(y0)
    ts = jnp.array([0.0, 0.3, 1.1])
    ys = dyn(ts, y0)
    assert_close(ys[0], y0, rtol=TOL["closed_form"], atol=TOL["closed_form"])
    radius = jnp.sqrt(ys[:, 0] ** 2 + ys[:, 1] ** 2)
    assert_close(radius, jnp.full_like(radius, radius[0]), rtol=TOL["closed_form"])
    angle = jnp.arctan2(ys[:, 1], ys[:, 0]) - jnp.arctan2(y0[1], y0[0])
    gap = jnp.arctan2(jnp.sin(angle - omega * ts), jnp.cos(angle - omega * ts))
    assert_close(gap, jnp.zeros_like(gap), atol=TOL["scalar_roundtrip"])
    assert_close(ys[:, 2], y0[2] * jnp.exp(kappa * ts), rtol=TOL["closed_form"])
    # semigroup: evolving from the state at t = 0.3 reproduces the state at t = 1.1
    again = dyn(jnp.array([0.3, 1.1]), ys[1])
    assert_close(again[-1], ys[-1], rtol=TOL["scalar_roundtrip"], atol=1e-12)


@pytest.mark.protects("kappa = 0 would leave the amplitude silently never decaying")
def test_latent_dynamics_requires_a_stable_cycle():
    """``kappa = 0`` raises `ValueError`."""
    with pytest.raises(ValueError):
        PhaseAmplitudeLatentDynamics(1.0, 0.0)


@given(nf=normal_forms, r=st.floats(0.5, 1.8), theta=st.floats(-3.1, 3.1))
@settings(max_examples=20)
def test_exact_chart_conjugates_the_normal_form_to_the_latent_flow(nf, r, theta):
    """§5.3: with ``omega = |ω₁|``, ``kappa = κ`` the latent flow applied to the chart
    of ``u₀`` equals the chart of the flow of ``u₀`` — the latent space *is*
    ``(Θ, Ψ)``."""
    u0 = jnp.array([r * jnp.cos(theta), r * jnp.sin(theta)])
    ts = jnp.linspace(0.0, 1.5, 7)
    ys = nf.flow(ts, u0, integration="closed_form").ys
    model = exact_autoencoder(nf)
    chart = model.encoder
    assert_close(
        jax.vmap(chart)(ys),
        model.latent_dynamics(ts, chart(u0)),
        rtol=TOL["scalar_roundtrip"],
        atol=TOL["scalar_roundtrip"],
    )


# ------------------------------------------------------------------ autoencoder ---
@given(y=st.tuples(st.floats(-3, 3), st.floats(-3, 3), st.floats(-3, 3)))
def test_encoder_normalization(y):
    """Eqs. 15–16: ``(Y1, Y2)`` on the unit circle, ``Y3`` untouched."""
    y = jnp.asarray(y)
    if y[0] ** 2 + y[1] ** 2 < 1e-6:
        return
    z = normalize_phase_plane(y)
    assert_close(z[0] ** 2 + z[1] ** 2, 1.0, rtol=TOL["closed_form"])
    assert z[2] == y[2]
    gap = jnp.arctan2(z[1], z[0]) - jnp.arctan2(y[1], y[0])
    assert_close(jnp.arctan2(jnp.sin(gap), jnp.cos(gap)), 0.0, atol=1e-12)  # mod 2π


# ------------------------------------------------------------------------- loss ---
def _window_batch(nf, n=16, length=6, seed=0):
    sampler = OnCycleGaussian.from_normal_form(nf, 200, 0.3)
    u0 = sampler(jax.random.key(seed), n)
    ts = jnp.linspace(0.0, 1.0, length)
    ys = eqx.filter_vmap(lambda u: nf.flow(ts, u, integration="closed_form").ys)(u0)
    return {"t": jnp.broadcast_to(ts, (n, length)), "u": ys}


def test_loss_vanishes_on_the_exact_chart():
    """With the exact chart and the exact (ω₁, κ), reconstruction, phase and deviation
    losses are zero; only the center-of-mass term is left, and it is reported in
    ``[0, 1]``."""
    nf = HopfNormalForm(1.0, 2.0, 0.5)
    model = exact_autoencoder(nf)
    batch = _window_batch(nf)
    total, aux = PhaseAutoencoderLoss()(model, batch)
    for name in ("recon", "pha", "amp"):
        assert_close(aux[name], 0.0, atol=TOL["vector_roundtrip"])
    assert 0.0 <= aux["aux"] <= 1.0
    assert_close(total, 2.0 * aux["aux"], rtol=TOL["closed_form"], atol=1e-10)


def test_loss_detects_a_wrong_latent_frequency_in_pha_only():
    """A wrong ω shows up in ``pha`` only, since the decay is still right."""
    nf = HopfNormalForm(1.0, 2.0, 0.5)
    batch = _window_batch(nf)
    wrong = eqx.tree_at(
        lambda m: m.latent_dynamics,
        exact_autoencoder(nf),
        PhaseAmplitudeLatentDynamics(
            float(nf.omega()) + 0.5, float(nf.floquet_exponent())
        ),
    )
    _, aux = PhaseAutoencoderLoss()(wrong, batch)
    assert aux["pha"] > 1e-2 and aux["amp"] < TOL["vector_roundtrip"]


# --------------------------------------------------------------------- sampler ---
@pytest.mark.protects("a one-point cycle would give sigma = 0 and no noise at all")
def test_on_cycle_gaussian_sampler():
    """Eqs. 27–28: cycle point + γ₂ σ ⊙ ξ; γ₂ = 0 gives points of the cycle, the
    radial spread is about γ₂ σ, and a single cycle point raises `ValueError`."""
    nf = BautinNormalForm(1.0, 0.5, 2.0, 1.0)
    on_cycle = OnCycleGaussian.from_normal_form(nf, 100, gamma2=0.0)
    u = on_cycle(jax.random.key(0), 50)
    assert_close(jnp.linalg.norm(u, axis=-1), jnp.ones(50), rtol=TOL["closed_form"])

    noisy = OnCycleGaussian.from_normal_form(nf, 100, gamma2=0.5)
    u1 = noisy(jax.random.key(3), 2000)
    radial = jnp.linalg.norm(u1, axis=-1) - 1.0
    # σ ≈ 1/√2 per coordinate on the unit circle, so the radial spread is ≈ γ₂ σ
    assert 0.25 < float(jnp.std(radial)) < 0.45

    with pytest.raises(ValueError):
        OnCycleGaussian(jnp.zeros((1, 2)))


# -------------------------------------------------------------------- training ---
@pytest.mark.slow
def test_phase_autoencoder_learns_the_hopf_phase():
    """End to end on the paper's recipe (N_s ICs on the cycle + 0.5 σ noise, 3 periods,
    K = 20) through the trainer with Yawata's weight switch and held-out evaluation:
    the learned Θ matches the exact asymptotic phase up to a constant (and an
    orientation) on the validation states, and ω to 5 %. Ψ (up to scale) and κ are
    reported only (``pytest -s``)."""
    nf = HopfNormalForm(1.0, 2.0, 1.0)
    period = float(nf.period())
    length = 21
    source = generate(
        nf,
        OnCycleGaussian.from_normal_form(nf, 1000, 0.5),
        jnp.arange(0.0, 3 * period, period / 40),
        256,
        seed=0,
    )
    train_src, val_src = source.split_trajectories(0.125, seed=0)
    held = validation_windows(val_src, length).batch(128)
    evaluator = Validation(held)
    trainer = Trainer(
        optax.adam(1e-3),
        PhaseAutoencoderLoss(),
        ThresholdSwitch(YAWATA_STAGE_1, YAWATA_STAGE_2, YAWATA_SWITCH_AT),
    )
    log = ListLogger()
    state = trainer.train(
        PhaseAmplitudeAutoencoder(
            2, PhaseAmplitudeLatentDynamics(1.0, -0.5), key=jax.random.key(0)
        ),
        windows(train_src, length, seed=0).batch(128),
        num_steps=1500,
        key=jax.random.key(1),
        logger=log,
        evaluate=evaluator,
        eval_every=500,
    )
    from deep_isochron.analysis.calibration import amplitude_scale
    from deep_isochron.training.monitors import circular_std

    points = jnp.concatenate([jnp.asarray(b["u"]).reshape(-1, 2) for b in held])
    chart = jax.vmap(nf.to_phase_amplitude)(points)
    raw = jax.vmap(state.model.phase)(points)
    spread = min(circular_std(sign * raw - chart[:, 0]) for sign in (1, -1))
    scale = amplitude_scale(jax.vmap(state.model.amplitude)(points), chart[:, 1])
    assert spread < 0.25
    assert state.model.period() == pytest.approx(period, rel=0.05)
    print(
        f"B12 Hopf spread {spread:.3f} turns, scale {scale:.2f}, "
        f"period {state.model.period():.3f}, "
        f"exponent {state.model.floquet_exponent():.3f} "
        f"(exact {float(nf.floquet_exponent()):.3f}); switched = "
        f"{bool(state.schedule_state)}"
    )


def test_reconstruction_gradient_and_zero_lag():
    """A biased decoder changes every reconstruction including the supplied start."""
    from deep_isochron.analysis.conjugacy import predict_flow

    nf = HopfNormalForm(1.0, 2.0, 0.5)
    exact = exact_autoencoder(nf)
    batch = _window_batch(nf, n=3, length=4)

    def biased(b):
        return eqx.tree_at(lambda m: m.decoder, exact, lambda z: exact.decode(z) + b)

    def reconstruction(b):
        return PhaseAutoencoderLoss().terms(biased(b), batch)[0]["recon"]

    bias = jnp.array([0.25, -0.5])
    value, gradient = jax.value_and_grad(reconstruction)(bias)
    assert_close(value, jnp.dot(bias, bias), atol=TOL["vector_roundtrip"])
    assert_close(gradient, 2 * bias, atol=TOL["vector_roundtrip"])
    initial = batch["u"][:, 0]
    pred = predict_flow(biased(bias), initial, jnp.zeros(1))
    assert_close(pred.physical[:, 0], initial + bias, atol=TOL["vector_roundtrip"])
