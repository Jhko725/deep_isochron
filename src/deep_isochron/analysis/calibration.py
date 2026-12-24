"""Circular phase alignment in turns and amplitude scaling on paired observations."""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from ..utils.masked import spatial_weights
from ..utils.numerics import wrap_phase


class PhaseAlignment(eqx.Module):
    """Relative orientation (+1 or −1) and raw model offset in turns."""

    orientation: Array | int
    offset: Array | float

    def to_model(self, reference: Array) -> Array:
        """Convert reference labels to raw model turns."""
        return wrap_phase(self.orientation * reference + self.offset)

    def to_reference(self, raw: Array) -> Array:
        """Convert raw model turns to reference labels."""
        return wrap_phase(self.orientation * (raw - self.offset))


def _paired(p: Array, q: Array, weights: Array | None) -> tuple[Array, Array, Array]:
    """Exclude both readings when either is missing."""
    if p.shape != q.shape:
        raise ValueError("Expected paired readings")
    w = spatial_weights(p.shape, weights)
    valid = jnp.isfinite(p) & jnp.isfinite(q)
    return jnp.where(valid, p, 0.0), jnp.where(valid, q, 0.0), jnp.where(valid, w, 0.0)


def fit_phase_alignment(
    raw: Float[Array, "*domain"],
    reference: Float[Array, "*domain"],
    *,
    orientation: int = 1,
    weights: Array | None = None,
    tolerance: float = 1e-12,
) -> tuple[PhaseAlignment, Float[Array, ""]]:
    """Fit the weighted circular mean offset and return its resultant.

    Empty support gives two NaNs. Cancellation leaves the resultant available.
    Orientation and tolerance are static.
    """
    if orientation not in (1, -1) or not 0 <= tolerance <= 1:
        raise ValueError("Invalid orientation or tolerance")
    p, q, w = _paired(raw, reference, weights)
    mass = w.sum()
    z = jnp.sum(w * jnp.exp(2j * jnp.pi * (p - orientation * q))) / jnp.where(
        mass > 0, mass, jnp.nan
    )
    r = jnp.minimum(jnp.abs(z), 1.0)
    b = jnp.where(r > tolerance, wrap_phase(jnp.angle(z) / (2 * jnp.pi)), jnp.nan)
    return PhaseAlignment(jnp.asarray(float(orientation)), b), r


def search_phase_orientation(
    raw: Float[Array, "*domain"],
    reference: Float[Array, "*domain"],
    *,
    weights: Array | None = None,
    tolerance: float = 1e-12,
) -> tuple[PhaseAlignment, Float[Array, "2"], Bool[Array, ""]]:
    """Return the fit, chordal losses in (+1, −1) order and tie flag.

    Within tolerance choose +1. No support gives undefined losses.
    """
    a, r = fit_phase_alignment(raw, reference, weights=weights, tolerance=tolerance)
    b, s = fit_phase_alignment(
        raw, reference, orientation=-1, weights=weights, tolerance=tolerance
    )
    losses = 2 * (1 - jnp.stack((r, s)))
    tie = jnp.abs(losses[0] - losses[1]) <= tolerance
    reverse = (s > r) & ~tie
    return (
        PhaseAlignment(
            jnp.where(reverse, -1.0, 1.0), jnp.where(reverse, b.offset, a.offset)
        ),
        losses,
        tie,
    )


def amplitude_scale(
    predicted: Float[Array, "*domain"],
    reference: Float[Array, "*domain"],
    *,
    weights: Array | None = None,
) -> Float[Array, ""]:
    """Fit a signed slope through zero. An unidentifiable or zero slope gives NaN."""
    p, q, w = _paired(predicted, reference, weights)
    cross = (w * p * q).sum()
    square = (w * p * p).sum()
    return cross / jnp.where((square > 0) & (cross != 0), square, jnp.nan)
