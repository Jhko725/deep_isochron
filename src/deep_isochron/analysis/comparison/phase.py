"""Pointwise phase errors and lifts in a single calibrated convention."""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from ...systems import AbstractODE
from ...utils.numerics import phase_difference
from ..domains import map_points, reduce_region, Reduction, spatial_weights
from ..model import PhaseAlignment, require


class PhaseComparison(eqx.Module):
    """Keep raw phase and domain evidence independent of calibration success."""

    points: Array | None
    reference: Array
    aligned: Array
    raw: Array | None
    region: Array
    weights: Array
    reference_membership: Array | None
    predicted_membership: Array | None
    converged: Array | None

    @property
    def reference_valid(self) -> Array:
        """Finite, converged reference points in the region."""
        mask = self.region & jnp.isfinite(self.reference)
        if self.reference_membership is not None:
            mask = mask & self.reference_membership
        return mask if self.converged is None else mask & self.converged

    @property
    def predicted_valid(self) -> Array:
        """Points with usable aligned predictions."""
        mask = self.region & jnp.isfinite(self.aligned)
        return (
            mask
            if self.predicted_membership is None
            else mask & self.predicted_membership
        )

    @property
    def error(self) -> Array:
        """Shortest signed error, including a positive half-turn tie."""
        use = self.reference_valid & self.predicted_valid
        delta = phase_difference(
            jnp.where(use, self.aligned, 0.0), jnp.where(use, self.reference, 0.0)
        )
        return jnp.where(use, delta, jnp.nan)

    @property
    def reference_support(self) -> Reduction:
        """Reference mass divided by the region mass."""
        return reduce_region(
            self.reference_valid.astype(float), self.region, self.weights
        )

    @property
    def prediction_support(self) -> Reduction:
        """Overlap mass divided by the reference mass."""
        return reduce_region(
            self.predicted_valid.astype(float), self.reference_valid, self.weights
        )

    @property
    def reference_coverage(self) -> Array:
        """Fraction of region mass covered by the reference."""
        return self.reference_support.mean

    @property
    def prediction_coverage(self) -> Array:
        """Prediction coverage conditional on usable reference."""
        return self.prediction_support.mean

    @property
    def score(self) -> Reduction:
        """Squared error sum, weight and count on the overlap."""
        return reduce_region(
            self.error**2, self.reference_valid & self.predicted_valid, self.weights
        )

    @property
    def mean_squared_error(self) -> Array:
        """Mean squared shortest arc in turns squared."""
        return self.score.mean


def phase_errors(
    aligned: Array,
    reference: Array,
    *,
    weights: Array | None = None,
    region: Array | None = None,
    points: Array | None = None,
    raw: Array | None = None,
    reference_membership: Array | None = None,
    predicted_membership: Array | None = None,
    converged: Array | None = None,
) -> PhaseComparison:
    """Compare already aligned arrays with a fixed measure."""
    if points is not None and points.shape[:-1] != reference.shape:
        raise ValueError("Physical points must match the phase grid")
    if aligned.shape != reference.shape:
        raise ValueError("Phase arrays must have matching shapes")
    mask = jnp.broadcast_to(True if region is None else region, reference.shape)
    return PhaseComparison(
        points,
        reference,
        aligned,
        raw,
        mask,
        spatial_weights(reference.shape, weights),
        reference_membership,
        predicted_membership,
        converged,
    )


def compare_phase(
    model,
    points: Array,
    reference: Array,
    alignment: PhaseAlignment,
    *,
    weights: Array | None = None,
    region: Array | None = None,
    batch_size: int | None = None,
    reference_membership: Array | None = None,
    converged: Array | None = None,
) -> PhaseComparison:
    """Apply the same calibration to every point regardless of batch size."""
    require(model, "compare_phase", "phase")
    raw = map_points(model.phase, points, batch_size)
    basin = (
        map_points(model.in_basin, points, batch_size)
        if getattr(type(model), "in_basin", None) not in (None, AbstractODE.in_basin)
        else None
    )
    return phase_errors(
        alignment.to_reference(raw),
        reference,
        weights=weights,
        region=region,
        points=points,
        raw=raw,
        reference_membership=reference_membership,
        predicted_membership=basin,
        converged=converged,
    )
