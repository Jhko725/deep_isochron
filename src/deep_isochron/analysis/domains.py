"""Spatial batching and reductions with explicit support."""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PyTree


def map_points(
    function: Callable, points: Array, batch_size: int | None = None
) -> PyTree:
    """Map over independent points, retaining every output axis after the grid."""
    points = jnp.asarray(points, dtype=jnp.float64)
    flat = points.reshape((-1, points.shape[-1]))
    if batch_size is None:
        values = jax.vmap(function)(flat)
    else:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        values = jax.lax.map(function, flat, batch_size=batch_size)
    return jax.tree.map(lambda x: x.reshape(points.shape[:-1] + x.shape[1:]), values)


def spatial_weights(shape: tuple[int, ...], weights: Array | None) -> Array:
    """Broadcast a finite nonnegative measure to the domain."""
    w = jnp.broadcast_to(
        jnp.asarray(1.0 if weights is None else weights, jnp.float64), shape
    )
    return eqx.error_if(
        w, jnp.any((w < 0) | ~jnp.isfinite(w)), "Invalid spatial weights"
    )


class Reduction(eqx.Module):
    """Additive statistics on a masked domain."""

    total: Array
    weight: Array
    count: Array

    @property
    def mean(self) -> Array:
        """Weighted mean, undefined at zero mass."""
        return self.total / jnp.where(self.weight > 0, self.weight, jnp.nan)

    def __add__(self, other: "Reduction") -> "Reduction":
        return jax.tree.map(jnp.add, self, other)


def reduce_region(
    values: Array, valid: Array | bool, weights: Array | None = None
) -> Reduction:
    """Exclude missing values before multiplication and keep zero-weight points."""
    w = spatial_weights(values.shape, weights)
    use = jnp.broadcast_to(valid, values.shape) & jnp.isfinite(values)
    return Reduction(
        jnp.sum(jnp.where(use, values, 0.0) * w),
        jnp.sum(jnp.where(use, w, 0.0)),
        jnp.sum(use),
    )
