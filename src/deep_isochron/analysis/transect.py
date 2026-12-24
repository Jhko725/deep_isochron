"""Level crossings along a sampled physical path."""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from ..utils.masked import MaskedArray, unwrap


class PhaseTransect(eqx.Module):
    """Physical distances, coordinates and scalar phase in the caller's convention."""

    arclength: Float[Array, " n"]
    points: Float[Array, "n dim"]
    phase: MaskedArray

    def __check_init__(self) -> None:
        if (
            self.arclength.shape != self.points.shape[:1]
            or self.phase.valid.shape != self.arclength.shape
            or self.phase.values.ndim != 1
        ):
            raise ValueError("Expected one scalar phase per sample")


def phase_crossings(transect: PhaseTransect, target: float | Array) -> MaskedArray:
    """One slot per sample, for an isolated hit or a crossing to its right.

    Interpolate integer translates on each connected lift. A segment shorter
    than half a turn cannot contain two levels. Plateaus contribute no hits.
    """
    if not transect.arclength.size:
        return MaskedArray(transect.arclength, transect.phase.valid)
    p = unwrap(transect.phase.mask_nonfinite())
    s = transect.arclength
    y = p.filled() - target
    exact = p.valid & (y == jnp.rint(y))
    adjacent = exact[1:] & exact[:-1]
    isolated = exact & ~jnp.pad(adjacent, (1, 0)) & ~jnp.pad(adjacent, (0, 1))
    a, b = y[:-1], y[1:]
    level = jnp.floor(jnp.minimum(a, b)) + 1
    inside = (level < jnp.maximum(a, b)) & p.valid[1:] & p.valid[:-1]
    fraction = (level - a) / jnp.where(inside, b - a, 1.0)
    values = s[:-1] + fraction * jnp.diff(s)
    return MaskedArray(
        jnp.where(isolated, s, jnp.pad(values, (0, 1))),
        isolated | jnp.pad(inside, (0, 1)),
    )
