"""Scientific monitors with fixed inputs and external batch state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from ..analysis.calibration import fit_phase_alignment, search_phase_orientation
from ..analysis.model import phase_field
from ..model.autoencoder import PhaseAmplitudeAutoencoder
from ..model.base import AbstractPhaseAmplitudeModel
from ..model.conjugacy import ConjugateLatentDynamics
from ..model.invertible import AbstractBijection, SequentialINN
from ..model.latent_dynamics import PhaseAmplitudeLatentDynamics
from ..utils.masked import masked_map, MaskedArray
from ..utils.numerics import phase_difference
from .losses import Batch


def bounding_box_grid(
    bounds: Float[Array, "2 dim"], num: int = 32, margin: float = 0.05
) -> Float[Array, "m dim"]:
    """A regular grid over the axis-aligned box ``bounds = (lo, hi)``, shape
    ``(m, dim)``: `num` points per axis for planar data and 8 beyond, widened by
    `margin` of each side's extent."""
    lo, hi = bounds[0], bounds[1]
    pad = margin * (hi - lo)
    lo, hi = lo - pad, hi + pad
    dim = bounds.shape[1]
    per_axis = num if dim <= 2 else 8
    axes = [jnp.linspace(lo[i], hi[i], per_axis) for i in range(dim)]
    return jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, dim)


def circular_std(phases: Float[Array, " n"]) -> Float[Array, ""]:
    """The circular standard deviation, in turns, of `phases` given in turns: the
    ``sqrt(-2 ln R̄)`` of the angle ``2πΔ``, divided by ``2π``, with
    ``R̄ = |mean exp(2πiΔ)|`` the mean resultant length."""
    resultant = jnp.abs(jnp.mean(jnp.exp(2j * jnp.pi * phases)))
    return circular_std_from_resultant(resultant) / (2 * jnp.pi)


def circular_std_from_resultant(r: Array) -> Array:
    """``sqrt(-2 ln r)`` for a mean resultant length `r`, clipped to ``(0, 1]``."""
    return jnp.sqrt(-2.0 * jnp.log(jnp.clip(r, 1e-300, 1.0)))


class LatentExtent(eqx.Module):
    """Extrema and counts for amplitudes and optional conjugacy radii."""

    n: Array
    nonfinite: Array
    amp_min: Array
    amp_max: Array
    r_min: Array | None = None
    r_max: Array | None = None
    nonfinite_image: Array | None = None


@eqx.filter_jit
def latent_extent(
    model: AbstractPhaseAmplitudeModel, points: Float[Array, "n dim"]
) -> LatentExtent:
    """Measure finite extrema and separately count nonfinite images."""

    def stats(v: Array) -> tuple[Array, Array, Array]:
        """Ignore invalid readings only in extrema."""
        valid = jnp.isfinite(v)
        return (
            jnp.min(jnp.where(valid, v, jnp.inf)),
            jnp.max(jnp.where(valid, v, -jnp.inf)),
            jnp.sum(~valid),
        )

    lo, hi, bad = stats(jax.vmap(model.amplitude)(points))
    n = jnp.asarray(points.shape[0])
    if isinstance(model, ConjugateLatentDynamics):
        return LatentExtent(
            n,
            bad,
            lo,
            hi,
            *stats(jnp.linalg.norm(jax.vmap(model.bijection)(points), axis=-1)),
        )
    return LatentExtent(n, bad, lo, hi)


@dataclass(frozen=True)
class LatentMonitor:
    """Accumulate image and amplitude statistics over held-out observations."""

    def init(self) -> None:
        """No extrema have been observed."""
        return None

    def update(
        self,
        state: LatentExtent | None,
        model: AbstractPhaseAmplitudeModel,
        batch: Batch,
    ) -> LatentExtent:
        """Merge counts and extrema across uneven windows."""
        u = jnp.asarray(batch["u"])
        part = latent_extent(model, u.reshape(-1, u.shape[-1]))
        if state is None:
            return part
        return LatentExtent(
            state.n + part.n,
            state.nonfinite + part.nonfinite,
            jnp.minimum(state.amp_min, part.amp_min),
            jnp.maximum(state.amp_max, part.amp_max),
            jax.tree.map(jnp.minimum, state.r_min, part.r_min),
            jax.tree.map(jnp.maximum, state.r_max, part.r_max),
            jax.tree.map(jnp.add, state.nonfinite_image, part.nonfinite_image),
        )

    def compute(self, state: LatentExtent) -> dict[str, Array]:
        """Report nonfinite fractions. Empty finite ranges have NaN endpoints."""
        ok = state.nonfinite < state.n
        out = {
            "latent/nonfinite": state.nonfinite / state.n,
            "latent/amp_min": jnp.where(ok, state.amp_min, jnp.nan),
            "latent/amp_max": jnp.where(ok, state.amp_max, jnp.nan),
        }
        if state.nonfinite_image is not None:
            assert state.r_min is not None and state.r_max is not None
            ok = state.nonfinite_image < state.n
            out.update(
                {
                    "latent/nonfinite_image": state.nonfinite_image / state.n,
                    "latent/r_min": jnp.where(ok, state.r_min, jnp.nan),
                    "latent/r_max": jnp.where(ok, state.r_max, jnp.nan),
                }
            )
        return out


class ConditioningMonitor(eqx.Module):
    """Sample the fixed physical grid, optionally following every layer."""

    grid: Float[Array, "m dim"]
    per_layer: bool = False

    def __call__(self, model: AbstractPhaseAmplitudeModel) -> dict[str, Array]:
        """Report conditioning only for invertible models."""
        if not isinstance(model, ConjugateLatentDynamics):
            return {}
        return bijection_grid_metrics(model.bijection, self.grid, self.per_layer)


@eqx.filter_jit
def bijection_grid_metrics(
    bijection: AbstractBijection, grid: Float[Array, "m dim"], per_layer: bool = False
) -> dict[str, Float[Array, ""]]:
    """The maximum round-trip error ``H⁻¹(H(x)) − x`` and the minimum and maximum
    Jacobian singular value of `bijection` on `grid`, as ``bijection/roundtrip_max``,
    ``bijection/sv_min`` and ``bijection/sv_max``. Optional layer metrics
    use each layer’s own inputs, for example ``bijection/layer_0/sv_min``."""

    def layer_metrics(f, x):
        svs = jnp.linalg.svd(jax.vmap(f.jacobian)(x), compute_uv=False)
        return jnp.min(svs), jnp.max(svs)

    out: dict[str, Float[Array, ""]] = {}
    y = jax.vmap(bijection)(grid)
    out["bijection/roundtrip_max"] = jnp.max(
        jnp.abs(jax.vmap(bijection.inverse)(y) - grid)
    )
    out["bijection/sv_min"], out["bijection/sv_max"] = layer_metrics(bijection, grid)
    if per_layer and isinstance(bijection, SequentialINN):
        x = grid
        for i, layer in enumerate(bijection.transforms):
            out[f"bijection/layer_{i}/sv_min"], out[f"bijection/layer_{i}/sv_max"] = (
                layer_metrics(layer, x)
            )
            x = jax.vmap(layer)(x)
    return out


def learned_physics(model: AbstractPhaseAmplitudeModel) -> dict[str, Array]:
    """Period and Floquet exponent of `model`: the normal form's closed forms for the
    conjugacy model, with its parameters as ``nf/<name>``; ``2π/|ω|`` and ``κ`` of
    ``PhaseAmplitudeLatentDynamics`` for the autoencoder; empty otherwise."""
    out: dict[str, Array] = {}
    if isinstance(model, ConjugateLatentDynamics):
        for name, value in model.latent_dynamics.params().items():
            out[f"nf/{name}"] = jnp.asarray(value)
    if isinstance(model, PhaseAmplitudeAutoencoder) and not isinstance(
        model.latent_dynamics, PhaseAmplitudeLatentDynamics
    ):
        return out
    if hasattr(model, "period") and callable(model.period):
        out["model/period"] = cast(Array, model.period())
    if hasattr(model, "floquet_exponent") and callable(model.floquet_exponent):
        out["model/floquet_exponent"] = cast(Array, model.floquet_exponent())
    return out


class PhaseMonitor(eqx.Module):
    """Calibrate once per model, preserving overlap even for a failed fit.

    points and cycle_points are physical. reference and cycle_phases use
    increasing turns. Region and weights define the external spatial measure.
    """

    points: Array
    reference: MaskedArray
    cycle_points: Array
    cycle_phases: Array
    region: Array
    weights: Array
    orientation: int | str = eqx.field(static=True)
    tolerance: float = eqx.field(static=True, default=1e-12)
    weak_threshold: float = eqx.field(static=True, default=1e-3)

    def __check_init__(self) -> None:
        if (
            self.orientation not in (1, -1, "search")
            or not 0 <= self.tolerance <= self.weak_threshold <= 1
        ):
            raise ValueError("Invalid phase calibration settings")

    @eqx.filter_jit
    def __call__(self, model) -> dict[str, Array]:
        """Report arc MSE, conditional coverage and evidence on each domain."""
        raw = phase_field(model, jnp.asarray(self.cycle_points)).filled(jnp.nan)
        labels = jnp.asarray(self.cycle_phases)
        tolerance = self.tolerance
        if self.orientation == "search":
            fit, losses, tie = search_phase_orientation(
                raw, labels, tolerance=tolerance
            )
            resultant = 1 - jnp.min(losses) / 2
        else:
            fit, resultant = fit_phase_alignment(
                raw, labels, orientation=int(self.orientation), tolerance=tolerance
            )
            tie = jnp.asarray(False)
        mass = jnp.sum(jnp.isfinite(raw) & jnp.isfinite(labels))
        weights = self.weights
        region = self.region
        ref = self.reference.restrict(region).mask_nonfinite()
        pred = phase_field(model, jnp.asarray(self.points)).mask_nonfinite()
        error = masked_map(
            lambda p, q: phase_difference(fit.to_reference(p), q) ** 2, pred, ref
        )
        total = jnp.sum(jnp.where(region, weights, 0.0))
        usable = ref.mass(weights)
        overlap = error.mass(weights)
        metrics = {
            "phase/mse": error.mean(weights),
            "phase/prediction_coverage": overlap
            / jnp.where(usable > 0, usable, jnp.nan),
            "phase/reference_coverage": usable / jnp.where(total > 0, total, jnp.nan),
            "phase/overlap_count": error.mass(),
            "phase/overlap_mass": overlap,
            "phase/resultant": resultant,
            "phase/loss": 2 * (1 - resultant),
            "phase/ambiguous": tie | ~jnp.isfinite(fit.offset),
            "phase/weak": (resultant > tolerance) & (resultant < self.weak_threshold),
            "phase/offset": jnp.asarray(fit.offset),
            "phase/orientation": jnp.asarray(fit.orientation),
            "phase/calibration_mass": mass,
            "phase/calibration_coverage": mass / labels.size,
            "phase/indeterminate": ~jnp.isfinite(fit.offset),
            "phase/reference_count": ref.mass(),
            "phase/reference_mass": usable,
            "phase/region_count": region.sum(),
            "phase/region_mass": total,
        }

        if self.orientation == "search":
            metrics.update(
                {
                    "phase/tie": tie,
                    "phase/loss_positive": losses[0],
                    "phase/loss_negative": losses[1],
                }
            )
        return metrics
