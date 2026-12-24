"""Values with explicit pointwise support, independent of finiteness."""

from collections.abc import Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Bool

from .batching import batch_map
from .numerics import phase_difference


class MaskedArray(eqx.Module):
    """Each True entry of valid selects one complete scalar or tensor in values."""

    values: Array
    valid: Bool[Array, "*domain"]

    def __check_init__(self) -> None:
        if (
            self.valid.dtype != jnp.bool_
            or self.values.shape[: self.valid.ndim] != self.valid.shape
        ):
            raise ValueError("Expected a boolean mask matching the leading axes")

    def _expand(self, x: Array) -> Array:
        """Broadcast domain data over trailing components."""
        return x.reshape(self.valid.shape + (1,) * (self.values.ndim - self.valid.ndim))

    def filled(self, fill: ArrayLike = 0) -> Array:
        """Replace each excluded point with a broadcastable filler."""
        return jnp.where(self._expand(self.valid), self.values, fill)

    def restrict(self, valid: Bool[Array, "*domain"]) -> "MaskedArray":
        """Intersect supports without changing raw readings."""
        if valid.shape != self.valid.shape:
            raise ValueError("Mismatched domains")
        return MaskedArray(self.values, self.valid & valid)

    def mask_nonfinite(self) -> "MaskedArray":
        """Exclude the whole point if any component is nonfinite."""
        return self.restrict(
            jnp.all(
                jnp.isfinite(self.values),
                axis=tuple(range(self.valid.ndim, self.values.ndim)),
            )
        )

    def _weights(self, weights: Array) -> Array:
        """Check a possibly signed domain measure."""
        w = jnp.broadcast_to(weights, self.valid.shape)
        return eqx.error_if(w, ~jnp.isfinite(w).all(), "Expected finite weights")

    def mass(self, weights: Array | None = None) -> Array:
        """Count selected points or sum their weights."""
        return (
            self.valid.sum()
            if weights is None
            else jnp.where(self.valid, self._weights(weights), 0).sum()
        )

    def sum(self, weights: Array | None = None) -> Array:
        """Reduce domain axes only. Included NaNs propagate even at zero weight."""
        v = self.filled()
        if weights is not None:
            v = v * self._expand(self._weights(weights))
        return v.sum(axis=tuple(range(self.valid.ndim)))

    def mean(self, weights: Array | None = None) -> Array:
        """Weighted average, undefined at zero signed mass."""
        m = self.mass(weights)
        return self.sum(weights) / jnp.where(m != 0, m, jnp.nan)


def masked_map(
    function: Callable[..., Array],
    *args: MaskedArray,
    fillers: Sequence[ArrayLike] | None = None,
    batch_size: int | None = None,
) -> MaskedArray:
    """Fill all arguments outside their intersection before mapping.

    Supply a safe filler for each input where zero would be singular.
    """
    valid = args[0].valid
    for arg in args[1:]:
        if arg.valid.shape != valid.shape:
            raise ValueError("Mismatched domains")
        valid = valid & arg.valid
    if fillers is None:
        fillers = (0,) * len(args)
    xs = tuple(a.restrict(valid).filled(f) for a, f in zip(args, fillers, strict=True))
    return MaskedArray(
        batch_map(lambda x: function(*x), xs, ndim=valid.ndim, batch_size=batch_size),
        valid,
    )


def unwrap(phase: MaskedArray) -> MaskedArray:
    """Lift turns assuming true increments smaller than half a turn.

    Unlike jnp.unwrap, restart after gaps and resolve either half-turn tie
    positively. Exclude nonfinite observations explicitly before lifting.
    """
    x = phase.filled()
    if x.ndim != 1 or phase.valid.ndim != 1:
        raise ValueError("Expected a one-dimensional phase series")

    def step(prev, data):
        """Continue from the previous sample or start a new interval."""
        a, b, connected = data
        value = jnp.where(connected, prev + phase_difference(b, a), b)
        return value, value

    _, lift = jax.lax.scan(
        step,
        jnp.zeros((), x.dtype),
        (
            jnp.roll(x, 1),
            x,
            phase.valid & jnp.roll(phase.valid, 1) & (jnp.arange(x.size) > 0),
        ),
    )
    return MaskedArray(lift, phase.valid)


def spatial_weights(shape: tuple[int, ...], weights: Array | None) -> Array:
    """Broadcast a finite nonnegative measure to the domain."""
    w = jnp.broadcast_to(
        jnp.asarray(1.0 if weights is None else weights, jnp.float64), shape
    )
    return eqx.error_if(
        w, jnp.any((w < 0) | ~jnp.isfinite(w)), "Invalid spatial weights"
    )
