"""Numerical contracts for masked pointwise evaluation."""

import jax
import jax.numpy as jnp
import numpy as np
from deep_isochron.utils.batching import batch_map
from deep_isochron.utils.masked import masked_map, MaskedArray, unwrap
from deep_isochron.utils.numerics import angle_between


def test_joint_fill() -> None:
    """Neither argument may reach division outside the common domain."""

    def loss(x):
        return masked_map(
            jnp.divide,
            MaskedArray(x, jnp.array([False, True])),
            MaskedArray(jnp.zeros(2), jnp.array([True, False])),
            fillers=(0, 1),
        ).sum()

    np.testing.assert_array_equal(jax.jit(jax.grad(loss))(jnp.ones(2)), [0, 0])


def test_signed() -> None:
    """Mask whole rows, preserving explicit zero-weight NaNs."""
    a = MaskedArray(
        jnp.array([[1.0, 2.0], [2.0, 4.0], [jnp.nan, 5.0]]), jnp.ones(3, bool)
    )
    w = jnp.array([1.0, -1.0, 0.0])
    assert jnp.isnan(a.sum(w)[0])
    b = a.mask_nonfinite()
    assert jnp.isnan(b.mean(w)).all() and b.mass() == 2
    np.testing.assert_array_equal(b.sum(w), [-1, -2])


def test_tree() -> None:
    """Uneven chunks restore both domain axes ahead of a matrix."""
    x = jnp.arange(6).reshape(2, 3)
    z = batch_map(
        lambda t: (t[0], jnp.outer(t[1], t[1])), (x, x[..., None]), ndim=2, batch_size=4
    )
    assert z[0].dtype == x.dtype
    np.testing.assert_array_equal(z[1][..., 0, 0], x * x)


def test_lift_and_angle() -> None:
    """Half turns lift positively and zero vectors have no direction."""
    x = jnp.array([0.75, 0.25, 0.0, 0.125])
    np.testing.assert_array_equal(
        unwrap(MaskedArray(x, x != 0)).filled(), [0.75, 1.25, 0.0, 0.125]
    )
    np.testing.assert_allclose(angle_between(jnp.eye(2), -jnp.eye(2)), jnp.pi)
    assert jnp.isnan(angle_between(x, x * 0))
