"""Amplitude comparison up to a nonzero scale through the origin."""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from ..domains import spatial_weights


class AmplitudeComparison(eqx.Module):
    """Paired amplitudes and the measure used to determine their relative scale."""

    predicted: Array
    reference: Array
    weights: Array
    valid: Array
    scale: Array

    @property
    def residual(self) -> Array:
        """Scaled prediction minus reference on the paired support."""
        return jnp.where(
            self.valid, self.scale * self.predicted - self.reference, jnp.nan
        )


def amplitude_scale(cross: Array, square: Array) -> Array:
    """Least-squares coefficient when the minimizer is identifiable and nonzero."""
    return jnp.where((square > 0) & (cross != 0), cross / square, jnp.nan)


def compare_amplitude(
    predicted: Array,
    reference: Array,
    *,
    weights: Array | None = None,
    region: Array | None = None,
) -> AmplitudeComparison:
    """Fit on exactly the selected paired points without subtracting a mean."""
    w = spatial_weights(reference.shape, weights)
    valid = jnp.isfinite(predicted) & jnp.isfinite(reference)
    if region is not None:
        valid = valid & region
    p = jnp.where(valid, predicted, 0.0)
    q = jnp.where(valid, reference, 0.0)
    return AmplitudeComparison(
        predicted,
        reference,
        w,
        valid,
        amplitude_scale(jnp.sum(w * p * q), jnp.sum(w * p * p)),
    )
