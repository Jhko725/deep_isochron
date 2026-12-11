"""The validation metrics: their contract, the metric families as classes, and the
pure functions they call (roadmap C3, ADR-0009).

An ``AbstractMetric`` is either an ``AbstractBatchMetric``, accumulated over the
validation batches by ``init``, ``update`` and ``result``, or an
``AbstractModelMetric``, read from the model alone; each declares the keys that are
``nan`` by design as ``nan_keys``.

The functions compute the prediction errors, the learned physics, the latent extent,
the bijection diagnostics and the agreement of the learned phase and amplitude with a
reference normal form, each from a model and a batch or from the sums that such
functions return. ``align_phases`` is the explicit form of the phase comparison: the
orientation, the offset and the residual field, shared with the plots. ``Evaluator`` in
``evaluation.py`` runs them over the validation data.
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Inexact, PyTree

from ..model.autoencoder import PhaseAmplitudeAutoencoder
from ..model.base import AbstractPhaseAmplitudeModel
from ..model.conjugacy import ConjugateLatentDynamics
from ..model.invertible import AbstractBijection, SequentialINN
from ..model.latent_dynamics import PhaseAmplitudeLatentDynamics
from ..systems.normal_forms import AbstractNormalForm
from ..utils.numerics import phase_difference, wrap_phase
from .losses import Batch, final_mse, trajectory_mse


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
    ``R̄ = |mean exp(2πiΔ)|`` the mean resultant length; `phase_amplitude_agreement`
    says why this is the right spread of phase differences."""
    resultant = jnp.abs(jnp.mean(jnp.exp(2j * jnp.pi * phases)))
    return circular_std_from_resultant(resultant) / (2 * jnp.pi)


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
    transient bucket (``docs/design/validation-split.md``). `Evaluator` sums them over
    batches."""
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
    amplitude or image is not finite. `Evaluator` combines them across batches.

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


def _combine_extent(acc: dict[str, Array] | None, part: dict[str, Array]):
    """`acc` combined with `part`: minima, maxima and sums by key suffix."""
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


@eqx.filter_jit
def phase_amplitude_sums(
    model: AbstractPhaseAmplitudeModel,
    reference: AbstractNormalForm,
    points: Float[Array, "n dim"],
) -> dict[str, Array]:
    """The sufficient statistics of one batch of `points` for the phase and amplitude
    agreement of `model` with `reference`: ``Σ exp(2πi(±Θ_model − Θ_ref))`` for both
    orientations and the moments of ``(A_model, Ψ_ref)``. `Evaluator` sums them over
    batches."""
    theta = jax.vmap(model.phase)(points)
    amp = jax.vmap(model.amplitude)(points)
    exact = jax.vmap(reference.to_phase_amplitude)(points)
    psi = exact[:, 1]
    return {
        "n": jnp.asarray(points.shape[0], dtype=theta.dtype),
        "z_plus": jnp.sum(jnp.exp(2j * jnp.pi * (theta - exact[:, 0]))),
        "z_minus": jnp.sum(jnp.exp(2j * jnp.pi * (-theta - exact[:, 0]))),
        "a": jnp.sum(amp),
        "p": jnp.sum(psi),
        "aa": jnp.sum(amp * amp),
        "pp": jnp.sum(psi * psi),
        "ap": jnp.sum(amp * psi),
    }


def phase_amplitude_agreement(sums: dict[str, Array]) -> tuple[Array, Array]:
    """``(circ_std, |corr|)`` from the summed `phase_amplitude_sums`, with ``circ_std``
    in turns.

    The circular standard deviation rather than an MSE of the phase difference,
    because the learned phase is determined only up to a constant (design document
    §5.4), so the difference ``Δ = Θ_model − Θ_ref`` has an unknown mean, and ``Δ``
    lives on the circle, so a model right to 0.002 turns can show ``|Δ| ≈ 1`` near
    the seam at 0 and 1. The circular standard deviation ``sqrt(−2 ln R̄) / 2π`` with
    ``R̄ = |mean exp(2πiΔ)|`` (Mardia & Jupp 1999; SciPy's ``circstd``) is invariant to
    the offset and to wrapping, and for small spread equals the ordinary standard
    deviation of ``Δ`` after removing its mean: the RMS phase error in turns. Both
    orientations are compared and the better kept, because the model may learn either
    way round while the reference has one (ADR-0020).
    The amplitude is learned up to scale, so ``|corr(A_model, Ψ_ref)|`` is its
    scale-free comparison.
    """
    n = sums["n"]
    spread = jnp.minimum(
        circular_std_from_resultant(jnp.abs(sums["z_plus"]) / n),
        circular_std_from_resultant(jnp.abs(sums["z_minus"]) / n),
    ) / (2 * jnp.pi)
    cov = sums["ap"] / n - (sums["a"] / n) * (sums["p"] / n)
    var_a = sums["aa"] / n - (sums["a"] / n) ** 2
    var_p = sums["pp"] / n - (sums["p"] / n) ** 2
    corr = cov / jnp.sqrt(jnp.maximum(var_a * var_p, 1e-300))
    return spread, jnp.abs(corr)


def circular_std_from_resultant(r: Array) -> Array:
    """``sqrt(-2 ln r)`` for a mean resultant length `r`, clipped to ``(0, 1]``."""
    return jnp.sqrt(-2.0 * jnp.log(jnp.clip(r, 1e-300, 1.0)))


@eqx.filter_jit
def bijection_grid_metrics(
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


def learned_physics(model: AbstractPhaseAmplitudeModel) -> dict[str, Array]:
    """``period`` and ``kappa`` of `model`: the normal form's closed forms for the
    conjugacy model, with its parameters as ``nf/<name>``; ``2π/|ω|`` and ``κ`` of
    ``PhaseAmplitudeLatentDynamics`` for the autoencoder; empty otherwise."""
    out: dict[str, Array] = {}
    if isinstance(model, ConjugateLatentDynamics):
        nf = model.latent_dynamics
        out["period"] = nf.period()
        out["kappa"] = nf.floquet_exponent()
        for name, value in nf.params().items():
            out[f"nf/{name}"] = jnp.asarray(value)
    elif isinstance(model, PhaseAmplitudeAutoencoder) and isinstance(
        model.latent_dynamics, PhaseAmplitudeLatentDynamics
    ):
        dyn = model.latent_dynamics
        out["period"] = 2 * math.pi / jnp.abs(dyn.omega)
        out["kappa"] = dyn.kappa
    return out


def _split_metrics(pred: dict[str, Array]) -> dict[str, Array]:
    """The metrics of the split at ``t_split`` from the prediction sums `pred`: the
    mean error of each bucket and its window count. An empty bucket is reported as
    ``nan`` rather than hidden or faked."""
    n_early, n_late = pred["n_early"], pred["n"] - pred["n_early"]
    return {
        "val/mse_early": jnp.where(
            n_early > 0, pred["mse_early"] / jnp.maximum(n_early, 1), jnp.nan
        ),
        "val/mse_late": jnp.where(
            n_late > 0,
            (pred["mse"] - pred["mse_early"]) / jnp.maximum(n_late, 1),
            jnp.nan,
        ),
        "val/n_early": n_early,
        "val/n_late": n_late,
    }


def _latent_metrics(extent: dict[str, Array]) -> dict[str, Array]:
    """The ``latent/`` metrics from the combined latent extent `extent`: the fraction
    of non-finite latents, the amplitude and radius bounds that `extent` holds, and
    the fraction of non-finite images when it counts them."""
    out = {"latent/nonfinite": extent["nonfinite"] / extent["n"]}
    for k in ("amp_min", "amp_max", "r_min", "r_max"):
        if k in extent:
            out[f"latent/{k}"] = extent[k]
    if "nonfinite_image" in extent:
        out["latent/nonfinite_image"] = extent["nonfinite_image"] / extent["n"]
    return out


# ------------------------------------------------------------------------ contract --
class AbstractMetric(eqx.Module):
    """One family of validation metrics. A subclass is one of the two kinds below:
    an `AbstractBatchMetric`, accumulated over the validation batches, or an
    `AbstractModelMetric`, read from the model alone."""

    @property
    def nan_keys(self) -> frozenset[str]:
        """The keys of this metric that are ``nan`` by design, so that a run must not
        stop on them. Empty unless a subclass says otherwise."""
        return frozenset()


class AbstractBatchMetric(AbstractMetric):
    """A metric accumulated over the validation batches: `init` gives the empty
    accumulator, `update` adds one batch to it, and `result` reads the metrics from the
    accumulator of a whole pass. The result does not depend on how the windows are
    split into batches."""

    @abc.abstractmethod
    def init(self) -> PyTree:
        """The empty accumulator, before any batch."""

    @abc.abstractmethod
    def update(
        self, acc: PyTree, model: AbstractPhaseAmplitudeModel, batch: Batch
    ) -> PyTree:
        """The accumulator `acc` with one `batch` of windows of `model` added. A
        naturally jit-compatible function: the caller jits the bound method."""

    @abc.abstractmethod
    def result(
        self, acc: PyTree, model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """The metrics of `model` from the accumulator `acc` of a whole pass."""


class AbstractModelMetric(AbstractMetric):
    """A metric read from the model alone."""

    @abc.abstractmethod
    def __call__(
        self, model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """The metrics of `model`."""


# --------------------------------------------------------------- batch metrics --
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
        """The means over windows, and the split metrics when `t_split` is set."""
        out = {
            "val/mse": acc["mse"] / acc["n"],
            "val/final_mse": acc["final"] / acc["n"],
        }
        if self.t_split is not None:
            out.update(_split_metrics(acc))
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
        """`acc` combined with the `latent_extent` of the samples of `batch`."""
        u = jnp.asarray(batch["u"])
        return _combine_extent(acc, latent_extent(model, u.reshape(-1, u.shape[-1])))

    def result(
        self, acc: dict[str, Float[Array, ""]], model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """The ``latent/`` metrics of the combined extent."""
        return _latent_metrics(acc)


class PhaseAmplitudeAgreement(AbstractBatchMetric):
    """``phase/circ_std`` and ``amplitude/corr``: the agreement of the model's phase
    and amplitude with those of `reference` on the validation samples
    (`phase_amplitude_agreement`).

    **Attributes:**

    - `reference`: The normal form the data were generated from.
    """

    reference: AbstractNormalForm

    def init(self) -> dict[str, Inexact[Array, ""]]:
        """Zero sums of `phase_amplitude_sums`; the two resultants are complex."""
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
        """`acc` plus the `phase_amplitude_sums` of the samples of `batch`."""
        u = jnp.asarray(batch["u"])
        part = phase_amplitude_sums(model, self.reference, u.reshape(-1, u.shape[-1]))
        return {k: acc[k] + part[k] for k in acc}

    def result(
        self, acc: dict[str, Inexact[Array, ""]], model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """The circular standard deviation and the absolute correlation."""
        circ_std, corr = phase_amplitude_agreement(acc)
        return {"phase/circ_std": circ_std, "amplitude/corr": corr}


class BijectionGrid(AbstractBatchMetric):
    """The round-trip error and the Jacobian singular values of the model's bijection
    (`bijection_grid_metrics`) on a regular grid over the bounding box of the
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
        """`acc` widened to the per-coordinate minimum and maximum of `batch`."""
        u = jnp.asarray(batch["u"])
        lo, hi = jnp.min(u, axis=(0, 1)), jnp.max(u, axis=(0, 1))
        if acc is not None:
            lo, hi = jnp.minimum(acc[0], lo), jnp.maximum(acc[1], hi)
        return jnp.stack((lo, hi))

    def result(
        self, acc: Float[Array, "2 dim"], model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """`bijection_grid_metrics` of ``model.bijection`` on the grid over `acc`.

        **Raises:**

        `TypeError` when `model` is not a `ConjugateLatentDynamics`."""
        if not isinstance(model, ConjugateLatentDynamics):
            raise TypeError(
                "BijectionGrid needs a ConjugateLatentDynamics, "
                f"got {type(model).__name__}."
            )
        grid = bounding_box_grid(acc, self.grid_points)
        return bijection_grid_metrics(model.bijection, grid)


# --------------------------------------------------------------- model metrics --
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
