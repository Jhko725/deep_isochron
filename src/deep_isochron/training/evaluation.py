"""Held-out evaluation against the model contract (roadmap C3, ADR-0009).

``Evaluator`` is a callable ``model -> {name: float}`` for
``Trainer.train(evaluate=…)``. It works on any ``AbstractPhaseAmplitudeModel``, runs the
metric functions of ``metrics.py`` over one pass of the validation batches and reports
their five groups: the prediction metrics, the learned physics, the latent extent, the
bijection diagnostics for the conjugacy model, and the agreement with a reference normal
form when the data were generated from one. ``collect_batches`` takes the first batches
of a loader as host arrays.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import grain
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from ..data.device import single_threaded
from ..model.base import AbstractPhaseAmplitudeModel
from ..model.conjugacy import ConjugateLatentDynamics
from ..systems.normal_forms import AbstractNormalForm
from .losses import Batch
from .metrics import (
    _combine_extent,
    _latent_metrics,
    _split_metrics,
    bijection_grid_metrics,
    bounding_box_grid,
    latent_extent,
    learned_physics,
    phase_amplitude_agreement,
    phase_amplitude_sums,
    prediction_sums,
)


@dataclass
class Evaluator:
    """The validation metrics of a model over a finite, re-iterable collection of
    batches, iterated to exhaustion on every call so that each evaluation sees the
    same windows and the metric is comparable across steps (ADR-0009).

    **Attributes:**

    - `val_data`: The batches: a ``validation_windows(...).batch(B)`` dataset, the
        intended source, or a list from `collect_batches`.
    - `reference`: The normal form the data were generated from, when there is one;
        the ground truth for phase and amplitude.
    - `grid_points`: Points per axis of the bounding-box grid for the bijection
        diagnostics; the grid is taken from the data on the first pass.
    - `t_split`: Splits the prediction error by window start: windows starting before
        it, the transient, give ``val/mse_early``, the rest ``val/mse_late``, and
        ``val/mse`` stays the overall mean. ``None`` for no split
        (``docs/design/validation-split.md``).
    """

    val_data: Iterable[dict[str, Array | np.ndarray]]
    reference: AbstractNormalForm | None = None
    grid_points: int = 32
    t_split: float | None = None
    _grid: Array | None = field(default=None, init=False, repr=False)

    def _batches(self) -> Iterable[dict[str, Array | np.ndarray]]:
        """One pass over the validation data; a grain dataset is read with a single
        thread so that evaluation does not start 16 reader threads next to JAX."""
        if isinstance(self.val_data, grain.MapDataset | grain.IterDataset):
            return single_threaded(self.val_data)
        return self.val_data

    @property
    def grid(self) -> Float[Array, "m dim"]:
        """The bounding-box grid, built from the data on first use."""
        if self._grid is None:
            self._grid = bounding_box_grid(self._bounds(), self.grid_points)
        return self._grid

    def _bounds(self) -> Float[Array, "2 dim"]:
        """The per-coordinate minimum and maximum over the validation data.

        **Raises:**

        `ValueError` when the data are empty."""
        lo = hi = None
        for batch in self._batches():
            u = np.asarray(batch["u"]).reshape(-1, np.shape(batch["u"])[-1])
            lo = u.min(0) if lo is None else np.minimum(lo, u.min(0))
            hi = u.max(0) if hi is None else np.maximum(hi, u.max(0))
        if lo is None:
            raise ValueError("val_data is empty.")
        return jnp.stack((jnp.asarray(lo), jnp.asarray(hi)))

    def __call__(self, model: AbstractPhaseAmplitudeModel) -> dict[str, float]:
        """The metrics of `model` over one pass of the validation data, as floats;
        an empty bucket of the split is reported as ``nan`` rather than hidden.

        **Raises:**

        `ValueError` when the data are empty."""
        t_split = jnp.asarray(-jnp.inf if self.t_split is None else self.t_split)
        pred: dict[str, Array] | None = None
        sums: dict[str, Array] | None = None
        extent: dict[str, Array] | None = None
        for batch in self._batches():
            part_p = prediction_sums(model, batch, t_split)
            pred = part_p if pred is None else {k: pred[k] + part_p[k] for k in part_p}
            u = jnp.asarray(batch["u"])
            extent = _combine_extent(
                extent, latent_extent(model, u.reshape(-1, u.shape[-1]))
            )
            if self.reference is not None:
                part = phase_amplitude_sums(
                    model, self.reference, u.reshape(-1, u.shape[-1])
                )
                sums = part if sums is None else {k: sums[k] + part[k] for k in part}
        if pred is None:
            raise ValueError("val_data is empty.")
        n = pred["n"]
        out: dict[str, Array] = {
            "val/mse": pred["mse"] / n,
            "val/final_mse": pred["final"] / n,
        }
        if self.t_split is not None:
            out.update(_split_metrics(pred))
        out.update(learned_physics(model))
        assert extent is not None
        out.update(_latent_metrics(extent))
        if isinstance(model, ConjugateLatentDynamics):
            out.update(bijection_grid_metrics(model.bijection, self.grid))
        if sums is not None:
            out["phase/circ_std"], out["amplitude/corr"] = phase_amplitude_agreement(
                sums
            )
        return {k: float(v) for k, v in out.items()}


def collect_batches(loader: Iterable[Batch], num: int) -> list[dict[str, np.ndarray]]:
    """The first `num` batches of `loader`, as NumPy arrays on the host."""
    out: list[dict[str, np.ndarray]] = []
    for batch in loader:
        out.append({k: np.asarray(v) for k, v in batch.items()})
        if len(out) == num:
            break
    return out
