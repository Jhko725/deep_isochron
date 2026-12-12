"""The phase alignment and the circular standard deviation of phases in turns.

``align_phases`` is the explicit form of the phase comparison: the orientation, the
offset and the residual field, shared by the metrics and the plots. ``circular_std`` and
``circular_std_from_resultant`` give the spread of phase differences that
``PhaseAmplitudeAgreement`` reports.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from ...utils.numerics import phase_difference, wrap_phase


@dataclass(frozen=True)
class PhaseAlignment:
    r"""How a model's phase maps onto a reference phase, ``model ≈ sense · reference +
    offset``, and the residual after the alignment.

    **Attributes:**

    - `sense`: ``+1`` or ``−1``, the orientation of the model's phase.
    - `offset`: The model's phase at reference phase 0, in turns, in $[0, 1)$.
    - `residual`: The signed shortest arc `phase_difference(model − sense · reference,
        offset)` in $(-\tfrac12, \tfrac12]$ turns, the shape of the inputs; ``nan``
        where either input is.
    - `rms`: The root mean square of `residual` over the finite entries: the aligned
        phase error in turns.
    """

    sense: float
    offset: float
    residual: Float[np.ndarray, "..."]
    rms: float


def align_phases(
    model_phase: Float[Array, "..."],
    reference: Float[Array, "..."],
    offset: float | None = None,
) -> PhaseAlignment:
    """Align a model's phases with reference phases at the same points.

    The orientation is the one with the smaller residual, and the offset is the
    circular mean, in turns, of ``model − sense · reference`` unless `offset` is given,
    as from ``analysis.phase_offset``, in which case only the sense is chosen (roadmap
    item M: the aligned phase-field error, shared by the metric and the plot).

    **Arguments:**

    - `model_phase`, `reference`: Phases in turns at the same points, any common
        shape; ``nan`` marks a point outside the basin and is ignored.
    - `offset`: The model's phase at reference phase 0, in turns, when known.

    **Returns:**

    The `PhaseAlignment`.
    """
    best: PhaseAlignment | None = None
    for sense in (1.0, -1.0):
        shift = model_phase - sense * reference
        theta0 = (
            jnp.angle(jnp.nanmean(jnp.exp(2j * jnp.pi * shift))) / (2 * jnp.pi)
            if offset is None
            else offset
        )
        residual = phase_difference(shift, theta0)
        rms = jnp.sqrt(jnp.nanmean(residual**2))
        if best is None or float(rms) < best.rms:
            best = PhaseAlignment(
                sense, float(wrap_phase(theta0)), np.asarray(residual), float(rms)
            )
    assert best is not None
    return best


def circular_std(phases: Float[Array, " n"]) -> Float[Array, ""]:
    """The circular standard deviation, in turns, of `phases` given in turns: the
    ``sqrt(-2 ln R̄)`` of the angle ``2πΔ``, divided by ``2π``, with
    ``R̄ = |mean exp(2πiΔ)|`` the mean resultant length; `PhaseAmplitudeAgreement`
    says why this is the right spread of phase differences."""
    resultant = jnp.abs(jnp.mean(jnp.exp(2j * jnp.pi * phases)))
    return circular_std_from_resultant(resultant) / (2 * jnp.pi)


def circular_std_from_resultant(r: Array) -> Array:
    """``sqrt(-2 ln r)`` for a mean resultant length `r`, clipped to ``(0, 1]``."""
    return jnp.sqrt(-2.0 * jnp.log(jnp.clip(r, 1e-300, 1.0)))
