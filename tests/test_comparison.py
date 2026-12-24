"""Independent checks of evaluation on arrays and spatial domains."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from deep_isochron.analysis.calibration import (
    fit_phase_alignment,
    search_phase_orientation,
)
from deep_isochron.analysis.conjugacy import (
    compare_fields,
    FieldComparison,
    phase_velocity,
    predict_flow,
)
from deep_isochron.analysis.model import phase_field
from deep_isochron.analysis.transect import phase_crossings, PhaseTransect
from deep_isochron.model import ConjugateLatentDynamics
from deep_isochron.model.invertible import BiLipschitzLinear
from deep_isochron.systems import HopfNormalForm
from deep_isochron.utils.batching import batch_map
from deep_isochron.utils.masked import MaskedArray, unwrap
from deep_isochron.utils.numerics import phase_difference, squared_distance


def test_prediction_targets() -> None:
    """Only reconstruction sees a change at the supplied initial time."""
    x = jnp.array([[0.0], [1.0], [2.0]])
    for y in (x, x.at[0].set(3.0)):
        score = squared_distance(y[1:], jnp.zeros_like(y[1:]))
        assert score.mean() == 2.5 and score[-1] == 4

    def reconstruction(z):
        return squared_distance(z, jnp.zeros_like(z)).mean()

    np.testing.assert_allclose(reconstruction(y), 14 / 3)
    np.testing.assert_allclose(jax.grad(reconstruction)(y), 2 * y / 3)


def test_domain_reduction() -> None:
    """Unequal batches preserve the measure, even with missing values."""
    x = jnp.arange(12.0).reshape(2, 3, 2)
    y = batch_map(lambda p: p[0], x, ndim=2, batch_size=4)
    np.testing.assert_array_equal(y, x[..., 0])
    y = y.at[0, 0].set(jnp.nan)
    score = MaskedArray(y, jnp.ones_like(y, bool)).mask_nonfinite()
    assert score.mean() == 6 and score.mass() == 5
    for mask, n in [(False, 0), (True, 5)]:
        empty = score.restrict(jnp.full(y.shape, mask))
        assert (
            empty.mass() == n
            and empty.mass(jnp.zeros_like(y)) == 0
            and jnp.isnan(empty.mean(jnp.zeros_like(y)))
        )


def test_orientation_and_coverage() -> None:
    """An orientation reversal changes the sign before the shortest arc."""
    p = jnp.arange(16.0) / 16
    fit, _, _ = search_phase_orientation(0.2 - p, p)
    np.testing.assert_allclose(fit.to_model(jnp.asarray(0.9)), 0.3)
    np.testing.assert_allclose(fit.to_reference(jnp.asarray(0.3)), 0.9)
    assert phase_difference(jnp.asarray(0.0), jnp.asarray(0.5)) == 0.5


def test_offset_identifiability() -> None:
    """Cancellation, weak agreement and no mass have distinct evidence."""
    q = jnp.array([0.0, 0.5])
    p = jnp.zeros_like(q)
    fit, r = fit_phase_alignment(q, p)
    assert r <= 1e-12 and jnp.isnan(fit.offset)
    np.testing.assert_allclose(2 * (1 - r), 2.0)
    weak, r = fit_phase_alignment(q, p, weights=jnp.array([1.0, 1.0001]))
    assert 1e-12 < r < 1e-3 and jnp.isfinite(weak.to_reference(q)).all()
    assert jnp.isnan(fit_phase_alignment(q, p, weights=p)[1])
    assert search_phase_orientation(p, p)[2]
    z, _ = fit_phase_alignment(jnp.array([0.0, 0.0, 0.375]), jnp.zeros(3))
    assert 0.079 < z.offset < 0.081


class LinearPhase:
    """A phase-only model with two and a half turns per unit distance."""

    def phase(self, x):
        """The wrapped linear lift."""
        return 2.5 * x[0] % 1


def test_transect_and_batches() -> None:
    """One calibration survives uneven chunks and the lift resets across holes."""
    p = jnp.arange(32.0) / 32
    fit, _ = fit_phase_alignment(p + 0.2 + 0.05 * jnp.cos(2 * jnp.pi * p), p)
    np.testing.assert_allclose(fit.offset, 0.2)
    x = p.reshape(4, 8, 1)
    for size in (None, 7):
        raw = phase_field(LinearPhase(), x, batch_size=size)
        error = phase_difference(fit.to_reference(raw.values), 2.5 * x[..., 0])
        np.testing.assert_allclose(jnp.mean(error**2), 0.04)
    u = jnp.linspace(0.0, 1.0, 21)
    points = u[:, None]
    raw = phase_field(LinearPhase(), points)
    t = PhaseTransect(u, points, raw)
    hits = phase_crossings(t, 0.25)
    np.testing.assert_allclose(hits.values[hits.valid], [0.1, 0.5, 0.9])
    gap = PhaseTransect(u, points, raw.restrict(raw.valid.at[10].set(False)))
    hits = phase_crossings(gap, 0.25)
    np.testing.assert_allclose(hits.values[hits.valid], [0.1, 0.9])
    assert unwrap(gap.phase).values[11] == raw.values[11]


def test_isolated_hits() -> None:
    """Keep both endpoints and a tangent, excluding both edges of a plateau."""
    x = jnp.array([0.0, 0.25, 0.0, 0.25, 0.0, 0.0, 0.25, 0.0])
    s = 2.0 * jnp.arange(x.size)
    hits = phase_crossings(
        PhaseTransect(s, s[:, None], MaskedArray(x, jnp.ones_like(x, bool))), 0.0
    )
    np.testing.assert_array_equal(hits.values[hits.valid], [0.0, 4.0, 14.0])


def test_deformation() -> None:
    """Signed determinant and singular values expose orientation and stretch."""
    from deep_isochron.analysis import deformation

    class Linear:
        """Unequal signed scales."""

        def bijection(self, x):
            """A reflection and a stretch."""
            return x * jnp.array([-2.0, 3.0])

    result = deformation(Linear(), jnp.array([[1.0, 1.0]]))
    np.testing.assert_allclose(result.singular_values, [[3.0, 2.0]])
    np.testing.assert_allclose(result.determinant, [-6.0])
    np.testing.assert_allclose(result.condition, [1.5])
    np.testing.assert_allclose(result.latent_radius, [np.sqrt(13.0)])


def test_hopf_routes() -> None:
    """Positive and backward queries recover the unit circle and origin variation."""
    nf = HopfNormalForm(a=1.0, w=2.0)
    model = ConjugateLatentDynamics(
        nf, BiLipschitzLinear(dim=2, max_lipschitz=2.0, key=jax.random.key(0))
    )
    t = jnp.array([0.2, 0.0, -0.1, 0.2])
    x = jnp.array([[1.0, 0.0], [0.0, 0.0]])
    ref = jnp.stack(
        (jnp.stack((jnp.cos(2 * t), jnp.sin(2 * t)), axis=-1), jnp.zeros((4, 2)))
    )
    for route, method in (
        ("latent", "closed_form"),
        ("latent", "cartesian"),
        ("physical", None),
    ):
        result = predict_flow(model, x, t, route=route, method=method)
        assert result.success.all()
        np.testing.assert_allclose(result.physical, ref, atol=1e-6)
        np.testing.assert_allclose(result.latent, ref, atol=1e-6)
    jac = jax.jacfwd(lambda y: nf.flow_to(0.2, y))(x[1])
    np.testing.assert_allclose(jac[:, 0], jnp.exp(0.2) * ref[0, 0])
    field = compare_fields(model, nf, x)
    np.testing.assert_allclose(field.residual, 0.0, atol=1e-12)
    assert jnp.isnan(field.angle[1])
    velocity = jax.vmap(lambda u, f: phase_velocity(model.phase, u, f))(x, field.field)
    assert jnp.isnan(velocity[1])
    np.testing.assert_allclose(velocity[0], 1 / jnp.pi)
    np.testing.assert_allclose(velocity[0] - 1 / model.period(), 0.0, atol=1e-12)
    a, da = jax.jvp(model.amplitude, (x[0],), (field.field[0],))
    np.testing.assert_allclose(da - model.floquet_exponent() * a, 0.0, atol=1e-12)


def test_affine_field_and_small_time() -> None:
    """An added latent drift has opposite signs in prediction and field error."""

    x = jnp.array([1.0, 2.0])
    a = jnp.diag(jnp.array([2.0, 3.0]))
    v = jnp.array([0.4, -0.6])
    f = jnp.array([1.0, 1.0])
    g = a @ f + v
    field = FieldComparison(x, f, jnp.linalg.solve(a, g), a @ f, g)
    np.testing.assert_allclose(field.residual, [-0.2, 0.2])
    np.testing.assert_allclose(field.latent_residual, -v)
    np.testing.assert_allclose(field.latent_residual, a @ field.residual)
    t = jnp.array([0.01, 0.001])
    z = a @ x + 1.0
    ref = x + t[:, None] * f
    pred = z + t[:, None] * g
    latent = ref @ a + 1.0 - pred
    physical = (pred - 1.0) @ jnp.linalg.inv(a) - ref
    np.testing.assert_allclose(latent / t[:, None], jnp.tile(-v, (2, 1)))
    np.testing.assert_allclose(physical / t[:, None], jnp.tile(-field.residual, (2, 1)))


def test_sampled_rotation() -> None:
    """Integer samples miss a distortion that changes the derivative."""

    t = jnp.array([0.25, 1.0, 2.0])
    eps = 0.1

    def h(x):
        """Lift of a degree-one circle map."""
        return x + eps * jnp.sin(2 * jnp.pi * x) / (2 * jnp.pi)

    np.testing.assert_allclose(h(t) - t, [eps / (2 * jnp.pi), 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(jax.grad(h)(0.0) - 1.0, eps)


def test_signed_amplitude_scale() -> None:
    """A sign reversal is allowed, but adding an intercept leaves residuals."""
    from deep_isochron.analysis.calibration import amplitude_scale

    x = jnp.array([-1.0, 0.0, 1.0, 2.0])
    q = (-3 * x + 5).at[3].set(jnp.nan)
    scale = amplitude_scale(x, q)
    assert scale == -3.0
    np.testing.assert_allclose((scale * x - q)[:3], -5.0)
    assert jnp.isnan(amplitude_scale(x, x * 0))


def test_perturbed_cycle_calibration() -> None:
    """The biased crossing and the period average have different RMS errors."""
    p = jnp.arange(64.0) / 64
    epsilon = 0.05
    raw = p + 0.2 + epsilon * jnp.cos(2 * jnp.pi * p)
    average, _ = fit_phase_alignment(raw, p)
    crossing, _ = fit_phase_alignment(raw[:1], p[:1])
    for fit, expected in [(average, 0.5), (crossing, 1.5)]:
        score = phase_difference(fit.to_reference(raw), p)
        np.testing.assert_allclose(jnp.mean(score**2), expected * epsilon**2)
    duplicated, _ = fit_phase_alignment(jnp.append(raw, raw[0]), jnp.append(p, p[0]))
    assert average.offset < duplicated.offset < crossing.offset


def test_transport_projection_and_cycle_mean() -> None:
    """A frequency perturbation projects to a constant phase-transport residual."""
    nf = HopfNormalForm(a=1.0, w=2.0)
    model = ConjugateLatentDynamics(
        HopfNormalForm(a=1.0, w=3.0),
        BiLipschitzLinear(dim=2, max_lipschitz=2.0, key=jax.random.key(0)),
    )
    p = jnp.arange(16.0) / 16.0
    x = nf.limit_cycle(p)
    fit, _ = fit_phase_alignment(p, p)
    field = compare_fields(model, nf, x, batch_size=5)
    velocity = fit.orientation * jax.vmap(
        lambda u, f: phase_velocity(model.phase, u, f)
    )(x, field.field)
    gradient = jax.vmap(jax.grad(model.phase))(x)
    projected = jnp.sum(gradient * field.residual, axis=-1)
    np.testing.assert_allclose(velocity - 1 / model.period(), projected)
    np.testing.assert_allclose(velocity.mean(), 1 / jnp.pi)

    times = jnp.array([0.01, 0.001, 0.0001])
    data = nf.limit_cycle(times / jnp.pi)
    flow = predict_flow(model, x[0], times)
    e = (flow.physical - data) / times[:, None] + field.residual[0]
    r = (jax.vmap(model.bijection)(data) - flow.latent) / times[
        :, None
    ] - field.latent_residual[0]
    for defect in (e, r):
        assert jnp.all(jnp.diff(jnp.linalg.norm(defect, axis=1)) < 0)
        assert jnp.linalg.norm(defect[-1]) < 0.001


def test_optional_flow_under_jit() -> None:
    """Physical prediction at dynamic lags works with no coordinate map."""

    class Drift:
        """A constant velocity."""

        def __call__(self, t, x):
            """Integrate from the supplied initial time."""
            return x + (t - t[0])[:, None], None

    @jax.jit
    def compare(t):
        """Reference points are stationary."""
        return predict_flow(Drift(), jnp.zeros(1), t)

    result = compare(jnp.array([0.2, -0.1]))
    assert result.latent is None
    np.testing.assert_allclose(result.physical[:, 0], [0.2, -0.1])


@pytest.mark.protects("a permissive sampling default does not establish a phase domain")
def test_phase_only_capabilities():
    """An unknown basin stays unknown and latent comparison needs a map."""
    from deep_isochron.systems import AbstractODE

    class PhaseOnly(AbstractODE):
        """A phase without a known domain."""

        dim: int = 2

        def rhs(self, t, u, args=None):
            """A uniform translation."""
            return jnp.ones_like(u)

        def phase(self, x):
            """Use the first coordinate as the clock."""
            return x[0]

    points = jnp.array([[0.25, 0.0], [0.5, 0.0]])
    labels = points[:, 0]
    model = PhaseOnly()
    fit, _ = fit_phase_alignment(labels, labels)
    result = phase_field(model, points)
    assert result.valid.all()
    np.testing.assert_array_equal(fit.to_reference(result.values), labels)
    with pytest.raises(TypeError, match="PhaseOnly.*latent conjugacy.*bijection"):
        predict_flow(model, points[0], jnp.array([0.1, 0.2]), route="latent")


def test_signed_rotations() -> None:
    """Equal unordered spectra allow two distinct shifts in either chart."""
    from deep_isochron.analysis.invariants import winding

    for sign in (1.0, -1.0):
        assert winding(1.0, 2 * sign, 3 * sign) == 1
        assert winding(1.0, -2 * sign, 3 * sign) == 5
    assert jnp.isnan(winding(1.0, jnp.nan, 3.0))


def test_phase_rate_seam() -> None:
    """Both model charts advance at the analytical rate across the wrap seam."""
    from tests.helpers import exact_autoencoder, TOL

    nf = HopfNormalForm(a=1.0, w=2.0)
    model = ConjugateLatentDynamics(
        nf, BiLipschitzLinear(dim=2, max_lipschitz=2.0, key=jax.random.key(0))
    )
    angles = jnp.array([0.0, -1e-16, 1e-16, -1e-8, 1e-8, 1.0])
    points = jnp.stack((jnp.cos(angles), jnp.sin(angles)), axis=-1)
    for chart in (model, exact_autoencoder(nf)):
        velocities = jax.vmap(lambda x: phase_velocity(chart.phase, x, nf.rhs(0.0, x)))(
            points
        )

        def circular(x):
            z, dz = jax.jvp(
                lambda y: jnp.exp(2j * jnp.pi * chart.phase(y)), (x,), (nf.rhs(0.0, x),)
            )
            return jnp.imag(jnp.conj(z) * dz) / (2 * jnp.pi)

        lifted = jax.vmap(circular)(points)
        np.testing.assert_allclose(lifted, 1 / jnp.pi, atol=TOL["scalar_roundtrip"])
        np.testing.assert_allclose(velocities, 1 / jnp.pi, atol=TOL["scalar_roundtrip"])
