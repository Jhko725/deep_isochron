"""The metrics read from the model alone: ``NormalFormPhysics`` and
``AutoencoderPhysics``, each an ``AbstractModelMetric`` that reports the period and the
contraction rate of the model's latent dynamics.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
from jaxtyping import Array, Float

from ...model.autoencoder import PhaseAmplitudeAutoencoder
from ...model.base import AbstractPhaseAmplitudeModel
from ...model.conjugacy import ConjugateLatentDynamics
from ...model.latent_dynamics import PhaseAmplitudeLatentDynamics
from .base import AbstractModelMetric


class NormalFormPhysics(AbstractModelMetric):
    """``period`` and ``kappa`` of a `ConjugateLatentDynamics` from its normal form's
    closed forms, with the normal form's parameters as ``nf/<name>``."""

    def __call__(
        self, model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """The period, the Floquet exponent and the parameters of the normal form.

        **Raises:**

        `TypeError` when `model` is not a `ConjugateLatentDynamics`."""
        if not isinstance(model, ConjugateLatentDynamics):
            raise TypeError(
                "NormalFormPhysics needs a ConjugateLatentDynamics, "
                f"got {type(model).__name__}."
            )
        nf = model.latent_dynamics
        out = {"period": nf.period(), "kappa": nf.floquet_exponent()}
        for name, value in nf.params().items():
            out[f"nf/{name}"] = jnp.asarray(value)
        return out


class AutoencoderPhysics(AbstractModelMetric):
    """``period`` ``2π/|ω|`` and ``kappa`` ``κ`` of a `PhaseAmplitudeAutoencoder`
    whose latent dynamics is a `PhaseAmplitudeLatentDynamics`."""

    def __call__(
        self, model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """The period and the contraction rate of the latent dynamics.

        **Raises:**

        `TypeError` when `model` is not such an autoencoder."""
        if not (
            isinstance(model, PhaseAmplitudeAutoencoder)
            and isinstance(model.latent_dynamics, PhaseAmplitudeLatentDynamics)
        ):
            raise TypeError(
                "AutoencoderPhysics needs a PhaseAmplitudeAutoencoder with "
                f"PhaseAmplitudeLatentDynamics, got {type(model).__name__}."
            )
        dyn = model.latent_dynamics
        return {"period": 2 * math.pi / jnp.abs(dyn.omega), "kappa": dyn.kappa}
