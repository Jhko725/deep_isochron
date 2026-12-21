"""Independent checks of evaluation on arrays and spatial domains."""

import jax.numpy as jnp
import numpy as np
from deep_isochron.analysis import fit_phase_alignment
from deep_isochron.analysis.comparison import (
    compare_phase,
    phase_errors,
    phase_transect,
    prediction_errors,
    transect_crossings,
)
from deep_isochron.analysis.domains import map_points, reduce_region
from deep_isochron.training.losses import trajectory_mse


def test_prediction_targets() -> None:
    """Only reconstruction sees a change at the supplied initial time."""
    x = jnp.array([[0.0], [1.0], [2.0]])
    for y in (x, x.at[0].set(3.0)):
        score = prediction_errors(y, jnp.zeros_like(y), window=True)
        assert score.mean == 2.5 and score.final == 4
        assert prediction_errors(y[1:], jnp.zeros_like(y[1:])).mean == 2.5
    np.testing.assert_allclose(trajectory_mse(y, jnp.zeros_like(y)), 14 / 3)


def test_domain_reduction() -> None:
    """Unequal batches preserve the measure, even with missing values."""
    x = jnp.arange(12.0).reshape(2, 3, 2)
    y = map_points(lambda p: p[0], x, 4)
    np.testing.assert_array_equal(y, x[..., 0])
    y = y.at[0, 0].set(jnp.nan)
    score = reduce_region(y[0], True) + reduce_region(y[1], True)
    assert score.mean == 6 and score.count == 5
    for mask, n in [(False, 0), (True, 5)]:
        empty = reduce_region(y, mask, jnp.zeros_like(y))
        assert empty.count == n and empty.weight == 0 and jnp.isnan(empty.mean)


def test_orientation_and_coverage() -> None:
    """An orientation reversal changes the sign before the shortest arc."""
    p = jnp.arange(16.0) / 16
    fit = fit_phase_alignment(0.2 - p, p, orientation="search")
    np.testing.assert_allclose(fit.to_model(jnp.asarray(0.9)), 0.3)
    np.testing.assert_allclose(fit.to_reference(jnp.asarray(0.3)), 0.9)
    score = phase_errors(jnp.array([0.0, jnp.nan, 1.0]), jnp.array([0.0, 0.0, jnp.nan]))
    assert score.prediction_coverage == 0.5 and score.reference_coverage == 2 / 3
    assert score.mean_squared_error == 0
    assert phase_errors(jnp.array([0.0]), jnp.array([0.5])).error[0] == 0.5


def test_offset_identifiability() -> None:
    """Cancellation, weak agreement and no mass have distinct evidence."""
    q = jnp.array([0.0, 0.5])
    p = jnp.zeros_like(q)
    fit = fit_phase_alignment(q, p)
    assert fit.ambiguous and jnp.isnan(fit.offset)
    np.testing.assert_allclose(fit.loss, 2.0)
    weak = fit_phase_alignment(q, p, weights=jnp.array([1.0, 1.0001]))
    assert weak.weak and jnp.isfinite(weak.to_reference(q)).all()
    assert jnp.isnan(fit_phase_alignment(q, p, weights=p).loss)
    assert fit_phase_alignment(q, p, offset=0.1).offset == 0.1
    z = fit_phase_alignment(jnp.array([0.0, 0.0, 0.375]), jnp.zeros(3))
    assert 0.079 < z.offset < 0.081


class LinearPhase:
    """A phase-only model with two and a half turns per unit distance."""

    def phase(self, x):
        """The wrapped linear lift."""
        return 2.5 * x[0] % 1


def test_transect_and_batches() -> None:
    """One calibration survives uneven chunks and the lift resets across holes."""
    p = jnp.arange(32.0) / 32
    fit = fit_phase_alignment(p + 0.2 + 0.05 * jnp.cos(2 * jnp.pi * p), p)
    np.testing.assert_allclose(fit.offset, 0.2)
    x = p.reshape(4, 8, 1)
    for size in (None, 7):
        score = compare_phase(LinearPhase(), x, 2.5 * x[..., 0], fit, batch_size=size)
        np.testing.assert_allclose(score.mean_squared_error, 0.04)
    zero = fit_phase_alignment(p, p)
    t = phase_transect(LinearPhase(), jnp.zeros(1), jnp.ones(1), zero, num_points=21)
    np.testing.assert_allclose(transect_crossings(t, 0.25), [0.1, 0.5, 0.9])
    gap = type(t)(t.parameter, t.points, t.raw, t.aligned, t.valid.at[10].set(False))
    np.testing.assert_allclose(transect_crossings(gap, 0.25), [0.1, 0.9])
    assert gap.lift[11] == gap.aligned[11]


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
