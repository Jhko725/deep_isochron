"""Independent checks of evaluation on arrays and spatial domains."""

import jax.numpy as jnp
import numpy as np
from deep_isochron.analysis.comparison import prediction_errors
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
