"""Held-out observation losses and optional monitors."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import equinox as eqx
import grain
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from ..data.device import single_threaded
from ..model.base import AbstractPhaseAmplitudeModel
from ..utils.numerics import squared_distance
from .losses import Batch


@eqx.filter_jit
def prediction_sums(
    model, batch: Batch, t_split: Float[Array, ""]
) -> dict[str, Float[Array, ""]]:
    """The sufficient statistics of one `batch` for the prediction metrics: the sums
    over windows of the per-window trajectory MSE and final error, the window count,
    and the same sums restricted to the windows that start before `t_split`, the
    transient bucket (``docs/design/validation-split.md``). `Validation` sums them over
    batches."""
    t, x = jnp.asarray(batch["t"]), jnp.asarray(batch["u"])
    x_pred, _ = eqx.filter_vmap(model)(t, x[:, 0])
    if x.shape[1] < 2:
        raise ValueError("Expected at least one prediction")
    squared = squared_distance(x_pred[:, 1:], x[:, 1:])
    per_window = jnp.mean(squared, axis=-1)
    per_window_final = squared[:, -1]
    early = t[:, 0] < t_split
    return {
        "n": jnp.asarray(x.shape[0], dtype=per_window.dtype),
        "mse": jnp.sum(per_window),
        "final": jnp.sum(per_window_final),
        "n_early": jnp.sum(early).astype(per_window.dtype),
        "mse_early": jnp.sum(jnp.where(early, per_window, 0.0)),
    }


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


@runtime_checkable
class Monitor(Protocol):
    """Read scalar evidence from one fixed model."""

    def __call__(self, model: AbstractPhaseAmplitudeModel, /) -> dict[str, Array]:
        """Evaluate with precomputed independent inputs."""
        ...


@runtime_checkable
class BatchMonitor(Protocol):
    """Accumulate evidence externally over a single traversal."""

    def init(self) -> Any:
        """Create independent state for one evaluation."""
        ...

    def update(
        self, state: Any, model: AbstractPhaseAmplitudeModel, batch: Batch
    ) -> Any:
        """Consume one batch and return the new state."""
        ...

    def compute(self, state: Any) -> dict[str, Array]:
        """Reduce the completed state to scalar evidence."""
        ...


@dataclass(frozen=True)
class PredictionEvaluator:
    """Aggregate by actual window count, splitting by absolute window start."""

    t_split: float | None = None

    def init(self) -> dict[str, Array]:
        """Start with no windows."""
        return {}

    def update(
        self, state: dict[str, Array], model: AbstractPhaseAmplitudeModel, batch: Batch
    ) -> dict[str, Array]:
        """Predict once for both the full and split statistics."""
        part = prediction_sums(
            model,
            batch,
            jnp.asarray(-jnp.inf if self.t_split is None else self.t_split),
        )
        return {k: state.get(k, 0) + v for k, v in part.items()}

    def compute(
        self, state: dict[str, Array]
    ) -> tuple[dict[str, Array], dict[str, Array]]:
        """Return required losses separately from optional bucket diagnostics."""
        if not state or state["n"] == 0:
            raise ValueError("val_data is empty.")
        return {
            "val/mse": state["mse"] / state["n"],
            "val/final_mse": state["final"] / state["n"],
        }, {} if self.t_split is None else _split_metrics(state)


@dataclass(frozen=True)
class Validation:
    """Coordinate prediction and independent monitors in one pass per call."""

    val_data: Iterable[Batch]
    prediction: PredictionEvaluator = PredictionEvaluator()
    monitors: tuple[Monitor, ...] = ()
    batch_monitors: tuple[BatchMonitor, ...] = ()

    def __call__(
        self, model: AbstractPhaseAmplitudeModel
    ) -> tuple[dict[str, Array], dict[str, Array]]:
        """Reject duplicate keys even when the two values agree."""
        pred = self.prediction.init()
        states = [m.init() for m in self.batch_monitors]
        batches = (
            single_threaded(self.val_data)
            if isinstance(self.val_data, grain.MapDataset | grain.IterDataset)
            else self.val_data
        )
        for batch in batches:
            pred = self.prediction.update(pred, model, batch)
            states = [
                m.update(state, model, batch)
                for m, state in zip(self.batch_monitors, states, strict=True)
            ]
        losses, extra = self.prediction.compute(pred)
        out = {}
        for metrics in (
            extra,
            *(
                m.compute(state)
                for m, state in zip(self.batch_monitors, states, strict=True)
            ),
            *(m(model) for m in self.monitors),
        ):
            collision = (losses.keys() | out.keys()) & metrics.keys()
            if collision:
                raise ValueError(f"Duplicate monitor keys {collision}")
            out.update(metrics)
        return losses, out


def collect_batches(loader: Iterable[Batch], num: int) -> list[dict[str, np.ndarray]]:
    """The first `num` batches of `loader`, as NumPy arrays on the host."""
    out: list[dict[str, np.ndarray]] = []
    for batch in loader:
        out.append({k: np.asarray(v) for k, v in batch.items()})
        if len(out) == num:
            break
    return out
