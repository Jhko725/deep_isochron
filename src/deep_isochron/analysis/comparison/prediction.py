"""Prediction errors in physical or latent coordinates."""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float


class PredictionErrors(eqx.Module):
    """Signed errors at requested lags, without the supplied initial state."""

    error: Float[Array, "*batch time dim"]

    @property
    def squared(self) -> Array:
        """Squared Euclidean distance at every horizon."""
        return jnp.sum(self.error**2, axis=-1)

    @property
    def mean(self) -> Array:
        """Average over all windows and horizons."""
        return jnp.mean(self.squared)

    @property
    def final(self) -> Array:
        """Average at the last prediction only."""
        return jnp.mean(self.squared[..., -1])


def prediction_errors(
    predicted: Array, reference: Array, *, window: bool = False
) -> PredictionErrors:
    """Score requested lags directly. A full window includes the initial observation."""
    if predicted.shape != reference.shape or predicted.shape[-2] <= int(window):
        raise ValueError("Expected paired trajectories with at least one prediction")
    start = int(window)
    return PredictionErrors(predicted[..., start:, :] - reference[..., start:, :])
