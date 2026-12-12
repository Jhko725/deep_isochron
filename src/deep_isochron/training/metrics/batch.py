"""The metrics accumulated over the validation batches: ``PredictionError``,
``LatentExtent``, ``PhaseAmplitudeAgreement`` and ``BijectionGrid``, each with the
functions that it wraps (``prediction_sums``, ``latent_extent``, ``bounding_box_grid``
and ``_bijection_grid_metrics``). ``prediction_errors`` is the per-batch error of a
model, with no caller yet.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Inexact

from ...model.base import AbstractPhaseAmplitudeModel
from ...model.conjugacy import ConjugateLatentDynamics
from ...model.invertible import AbstractBijection, SequentialINN
from ...systems.normal_forms import AbstractNormalForm
from ..losses import Batch, final_mse, trajectory_mse
from .base import AbstractBatchMetric
from .phases import circular_std_from_resultant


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


@eqx.filter_jit
def prediction_errors(model, batch: Batch) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """The trajectory MSE and the final error of `model` on one `batch`."""
    t, x = jnp.asarray(batch["t"]), jnp.asarray(batch["u"])
    x_pred, _ = eqx.filter_vmap(model)(t, x[:, 0])
    return trajectory_mse(x_pred, x), final_mse(x_pred, x)


@eqx.filter_jit
def prediction_sums(
    model, batch: Batch, t_split: Float[Array, ""]
) -> dict[str, Float[Array, ""]]:
    """The sufficient statistics of one `batch` for the prediction metrics: the sums
    over windows of the per-window trajectory MSE and final error, the window count,
    and the same sums restricted to the windows that start before `t_split`, the
    transient bucket (``docs/design/validation-split.md``). `PredictionError` sums them
    over batches."""
    t, x = jnp.asarray(batch["t"]), jnp.asarray(batch["u"])
    x_pred, _ = eqx.filter_vmap(model)(t, x[:, 0])
    per_window = eqx.filter_vmap(trajectory_mse)(x_pred, x)
    per_window_final = eqx.filter_vmap(final_mse)(x_pred, x)
    early = t[:, 0] < t_split
    return {
        "n": jnp.asarray(x.shape[0], dtype=per_window.dtype),
        "mse": jnp.sum(per_window),
        "final": jnp.sum(per_window_final),
        "n_early": jnp.sum(early).astype(per_window.dtype),
        "mse_early": jnp.sum(jnp.where(early, per_window, 0.0)),
    }


@eqx.filter_jit
def latent_extent(
    model: AbstractPhaseAmplitudeModel, points: Float[Array, "n dim"]
) -> dict[str, Array]:
    """Where `model` sends `points`: the extremes of the amplitude ``A(x)`` and, for a
    conjugacy model, of the latent radius ``|H(x)|``, with the counts of points whose
    amplitude or image is not finite. `LatentExtent` combines them across batches.

    This is the detector for a learned map that flings points toward the latent
    origin, where ``r_min → 0`` and ``amp_min → −∞`` and the normal form's closed
    forms overflow, or far outside the cycle, where ``r_max`` is large, ``Ψ``
    saturates and the chart's inverse loses its conditioning.
    """
    amp = jax.vmap(model.amplitude)(points)
    finite = jnp.isfinite(amp)
    safe = jnp.where(finite, amp, 0.0)
    out = {
        "n": jnp.asarray(points.shape[0], dtype=amp.dtype),
        "nonfinite": jnp.sum(~finite).astype(amp.dtype),
        "amp_min": jnp.min(jnp.where(finite, safe, jnp.inf)),
        "amp_max": jnp.max(jnp.where(finite, safe, -jnp.inf)),
    }
    if isinstance(model, ConjugateLatentDynamics):
        y = jax.vmap(model.bijection)(points)
        r = jnp.linalg.norm(y, axis=-1)
        r_finite = jnp.isfinite(r)
        out["r_min"] = jnp.min(jnp.where(r_finite, r, jnp.inf))
        out["r_max"] = jnp.max(jnp.where(r_finite, r, -jnp.inf))
        out["nonfinite_image"] = jnp.sum(~r_finite).astype(amp.dtype)
    return out


class PredictionError(AbstractBatchMetric):
    """The mean trajectory error ``val/mse`` and final error ``val/final_mse`` over
    the validation windows. With a split, also the error over the windows that start
    before `t_split` (``val/mse_early``) and after it (``val/mse_late``), with their
    counts ``val/n_early`` and ``val/n_late`` (``docs/design/validation-split.md``).

    **Attributes:**

    - `t_split`: The start time that separates the transient windows from the rest;
        ``None`` for no split.
    """

    t_split: float | None

    @property
    def nan_keys(self) -> frozenset[str]:
        """The two bucket means, ``nan`` when their bucket is empty."""
        if self.t_split is None:
            return frozenset()
        return frozenset({"val/mse_early", "val/mse_late"})

    def init(self) -> dict[str, Float[Array, ""]]:
        """Zero sums of `prediction_sums`."""
        return {k: jnp.zeros(()) for k in ("n", "mse", "final", "n_early", "mse_early")}

    def update(
        self,
        acc: dict[str, Float[Array, ""]],
        model: AbstractPhaseAmplitudeModel,
        batch: Batch,
    ) -> dict[str, Float[Array, ""]]:
        """`acc` plus the `prediction_sums` of `batch`."""
        t_split = jnp.asarray(-jnp.inf if self.t_split is None else self.t_split)
        part = prediction_sums(model, batch, t_split)
        return {k: acc[k] + part[k] for k in acc}

    def result(
        self, acc: dict[str, Float[Array, ""]], model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """The means over windows and, when `t_split` is set, the mean error of each
        bucket and its window count. An empty bucket is reported as ``nan`` rather
        than hidden or faked."""
        out = {
            "val/mse": acc["mse"] / acc["n"],
            "val/final_mse": acc["final"] / acc["n"],
        }
        if self.t_split is not None:
            n_early, n_late = acc["n_early"], acc["n"] - acc["n_early"]
            out["val/mse_early"] = jnp.where(
                n_early > 0, acc["mse_early"] / jnp.maximum(n_early, 1), jnp.nan
            )
            out["val/mse_late"] = jnp.where(
                n_late > 0,
                (acc["mse"] - acc["mse_early"]) / jnp.maximum(n_late, 1),
                jnp.nan,
            )
            out["val/n_early"], out["val/n_late"] = n_early, n_late
        return out


class LatentExtent(AbstractBatchMetric):
    """The ``latent/`` metrics: where the model sends the validation samples
    (`latent_extent`). The accumulator is ``None`` before the first batch, because the
    keys depend on the model, so a jitted `update` compiles for the first batch and
    once more for the rest."""

    def init(self) -> None:
        """``None``: no batch yet."""
        return None

    def update(
        self,
        acc: dict[str, Float[Array, ""]] | None,
        model: AbstractPhaseAmplitudeModel,
        batch: Batch,
    ) -> dict[str, Float[Array, ""]]:
        """`acc` combined with the `latent_extent` of the samples of `batch`: minima,
        maxima and sums by key suffix."""
        u = jnp.asarray(batch["u"])
        part = latent_extent(model, u.reshape(-1, u.shape[-1]))
        if acc is None:
            return dict(part)
        out = {}
        for k, v in part.items():
            if k.endswith("_min"):
                out[k] = jnp.minimum(acc[k], v)
            elif k.endswith("_max"):
                out[k] = jnp.maximum(acc[k], v)
            else:
                out[k] = acc[k] + v
        return out

    def result(
        self, acc: dict[str, Float[Array, ""]], model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """The fraction of non-finite latents, the amplitude and radius bounds that
        `acc` holds, and the fraction of non-finite images when it counts them."""
        out = {"latent/nonfinite": acc["nonfinite"] / acc["n"]}
        for k in ("amp_min", "amp_max", "r_min", "r_max"):
            if k in acc:
                out[f"latent/{k}"] = acc[k]
        if "nonfinite_image" in acc:
            out["latent/nonfinite_image"] = acc["nonfinite_image"] / acc["n"]
        return out


class PhaseAmplitudeAgreement(AbstractBatchMetric):
    """``phase/circ_std`` and ``amplitude/corr``: the agreement of the model's phase
    and amplitude with those of `reference` on the validation samples.

    The phase is compared by the circular standard deviation rather than an MSE of the
    phase difference, because the learned phase is determined only up to a constant
    (design document §5.4), so the difference ``Δ = Θ_model − Θ_ref`` has an unknown
    mean, and ``Δ`` lives on the circle, so a model right to 0.002 turns can show
    ``|Δ| ≈ 1`` near the seam at 0 and 1. The circular standard deviation
    ``sqrt(−2 ln R̄) / 2π`` with ``R̄ = |mean exp(2πiΔ)|`` (Mardia & Jupp 1999; SciPy's
    ``circstd``) is invariant to the offset and to wrapping, and for small spread
    equals the ordinary standard deviation of ``Δ`` after removing its mean: the RMS
    phase error in turns. Both orientations are compared and the better kept, because
    the model may learn either way round while the reference has one (ADR-0020).
    The amplitude is learned up to scale, so ``|corr(A_model, Ψ_ref)|`` is its
    scale-free comparison.

    **Attributes:**

    - `reference`: The normal form the data were generated from.
    """

    reference: AbstractNormalForm

    def init(self) -> dict[str, Inexact[Array, ""]]:
        """Zero sums of `update`; the two resultants are complex."""
        out = {k: jnp.zeros(()) for k in ("n", "a", "p", "aa", "pp", "ap")}
        zero = jnp.zeros(())
        out |= {k: jax.lax.complex(zero, zero) for k in ("z_plus", "z_minus")}
        return out

    def update(
        self,
        acc: dict[str, Inexact[Array, ""]],
        model: AbstractPhaseAmplitudeModel,
        batch: Batch,
    ) -> dict[str, Inexact[Array, ""]]:
        """`acc` plus the sufficient statistics of the samples of `batch`:
        ``Σ exp(2πi(±Θ_model − Θ_ref))`` for both orientations, and the moments of
        ``(A_model, Ψ_ref)``."""
        u = jnp.asarray(batch["u"])
        points = u.reshape(-1, u.shape[-1])
        theta = jax.vmap(model.phase)(points)
        amp = jax.vmap(model.amplitude)(points)
        exact = jax.vmap(self.reference.to_phase_amplitude)(points)
        psi = exact[:, 1]
        part = {
            "n": jnp.asarray(points.shape[0], dtype=theta.dtype),
            "z_plus": jnp.sum(jnp.exp(2j * jnp.pi * (theta - exact[:, 0]))),
            "z_minus": jnp.sum(jnp.exp(2j * jnp.pi * (-theta - exact[:, 0]))),
            "a": jnp.sum(amp),
            "p": jnp.sum(psi),
            "aa": jnp.sum(amp * amp),
            "pp": jnp.sum(psi * psi),
            "ap": jnp.sum(amp * psi),
        }
        return {k: acc[k] + part[k] for k in acc}

    def result(
        self, acc: dict[str, Inexact[Array, ""]], model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """The circular standard deviation, in turns, and the absolute correlation."""
        n = acc["n"]
        spread = jnp.minimum(
            circular_std_from_resultant(jnp.abs(acc["z_plus"]) / n),
            circular_std_from_resultant(jnp.abs(acc["z_minus"]) / n),
        ) / (2 * jnp.pi)
        cov = acc["ap"] / n - (acc["a"] / n) * (acc["p"] / n)
        var_a = acc["aa"] / n - (acc["a"] / n) ** 2
        var_p = acc["pp"] / n - (acc["p"] / n) ** 2
        corr = cov / jnp.sqrt(jnp.maximum(var_a * var_p, 1e-300))
        return {"phase/circ_std": spread, "amplitude/corr": jnp.abs(corr)}


@eqx.filter_jit
def _bijection_grid_metrics(
    bijection: AbstractBijection, grid: Float[Array, "m dim"]
) -> dict[str, Float[Array, ""]]:
    """The maximum round-trip error ``H⁻¹(H(x)) − x`` and the minimum and maximum
    Jacobian singular value of `bijection` on `grid`, as ``roundtrip/max``,
    ``jac/sv_min`` and ``jac/sv_max``; per layer too for a ``SequentialINN``, as
    ``jac/sv_min/<i>``, with the Jacobian of layer ``i`` at that layer's input."""

    def layer_metrics(f, x):
        svs = jnp.linalg.svd(jax.vmap(f.jacobian)(x), compute_uv=False)
        return jnp.min(svs), jnp.max(svs)

    out: dict[str, Float[Array, ""]] = {}
    y = jax.vmap(bijection)(grid)
    out["roundtrip/max"] = jnp.max(jnp.abs(jax.vmap(bijection.inverse)(y) - grid))
    out["jac/sv_min"], out["jac/sv_max"] = layer_metrics(bijection, grid)
    if isinstance(bijection, SequentialINN):
        x = grid
        for i, layer in enumerate(bijection.transforms):
            out[f"jac/sv_min/{i}"], out[f"jac/sv_max/{i}"] = layer_metrics(layer, x)
            x = jax.vmap(layer)(x)
    return out


class BijectionGrid(AbstractBatchMetric):
    """The round-trip error and the Jacobian singular values of the model's bijection
    (`_bijection_grid_metrics`) on a regular grid over the bounding box of the
    validation samples (`bounding_box_grid`), for a `ConjugateLatentDynamics`.

    The accumulator, the box ``(lo, hi)``, is ``None`` before the first batch, because
    its shape depends on the data, so a jitted `update` compiles twice.

    **Attributes:**

    - `grid_points`: Points per axis of the grid for planar data.
    """

    grid_points: int

    def init(self) -> None:
        """``None``: no batch yet."""
        return None

    def update(
        self,
        acc: Float[Array, "2 dim"] | None,
        model: AbstractPhaseAmplitudeModel,
        batch: Batch,
    ) -> Float[Array, "2 dim"]:
        """`acc` widened to the per-coordinate minimum and maximum of the samples of
        `batch`."""
        u = jnp.asarray(batch["u"])
        u = u.reshape(-1, u.shape[-1])
        lo, hi = jnp.min(u, axis=0), jnp.max(u, axis=0)
        if acc is not None:
            lo, hi = jnp.minimum(acc[0], lo), jnp.maximum(acc[1], hi)
        return jnp.stack((lo, hi))

    def result(
        self, acc: Float[Array, "2 dim"], model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """`_bijection_grid_metrics` of ``model.bijection`` on the grid over `acc`.

        **Raises:**

        `TypeError` when `model` is not a `ConjugateLatentDynamics`."""
        if not isinstance(model, ConjugateLatentDynamics):
            raise TypeError(
                "BijectionGrid needs a ConjugateLatentDynamics, "
                f"got {type(model).__name__}."
            )
        grid = bounding_box_grid(acc, self.grid_points)
        return _bijection_grid_metrics(model.bijection, grid)
