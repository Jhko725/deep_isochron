"""Pointwise evaluation on a common domain."""

from collections.abc import Callable
from math import prod

import jax
from jaxtyping import PyTree


def batch_map(
    function: Callable[..., PyTree],
    xs: PyTree,
    *,
    ndim: int,
    batch_size: int | None = None,
) -> PyTree:
    """Map a unary function over the first ndim axes of every array leaf.

    Restore those axes before each output's own axes. A positive batch_size
    bounds the number of points vectorized together. Both sizes are static.
    """
    leaves = jax.tree.leaves(xs)
    if not leaves or ndim < 0 or any(x.ndim < ndim for x in leaves):
        raise ValueError("Expected array leaves with enough domain axes")
    domain = leaves[0].shape[:ndim]
    if any(x.shape[:ndim] != domain for x in leaves):
        raise ValueError("Mismatched domains")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("Expected a positive integer batch_size")
    flat = jax.tree.map(lambda x: x.reshape((prod(domain),) + x.shape[ndim:]), xs)
    out = (
        jax.vmap(function)(flat)
        if batch_size is None or not prod(domain)
        else jax.lax.map(function, flat, batch_size=batch_size)
    )
    return jax.tree.map(lambda x: x.reshape(domain + x.shape[1:]), out)
