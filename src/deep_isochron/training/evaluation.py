"""Held-out evaluation against the model contract (roadmap C3, ADR-0009).

``Evaluator`` is a callable ``model -> {name: float}`` for
``Trainer.train(evaluate=…)``. It runs a list of metrics of ``metrics.py`` over one
pass of the validation batches and names none of them: the experiment layer composes
the list. ``collect_batches`` takes the first batches of a loader as host arrays.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import equinox as eqx
import grain
import numpy as np
from jaxtyping import PyTree

from ..data.device import single_threaded
from ..model.base import AbstractPhaseAmplitudeModel
from .losses import Batch
from .metrics import AbstractBatchMetric, AbstractMetric, AbstractModelMetric


@dataclass(frozen=True)
class Evaluator:
    """The validation metrics of a model over a finite, re-iterable collection of
    batches, iterated to exhaustion on every call so that each evaluation sees the
    same windows and the metric is comparable across steps (ADR-0009).

    The batch metrics are updated in one pass over the data, each through its jitted
    bound ``update``, which the `Evaluator` builds once so that later calls reuse the
    compiled programs; the model metrics are called on the model.

    **Attributes:**

    - `val_data`: The batches: a ``validation_windows(...).batch(B)`` dataset, the
        intended source, or a list from `collect_batches`.
    - `metrics`: The metrics to report; no two may report the same key.
    """

    val_data: Iterable[dict[str, np.ndarray]]
    metrics: Sequence[AbstractMetric]
    _batch_metrics: tuple[AbstractBatchMetric, ...] = field(init=False, repr=False)
    _model_metrics: tuple[AbstractModelMetric, ...] = field(init=False, repr=False)
    _updates: tuple[Callable[..., PyTree], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Sort the metrics into their two kinds and jit each batch metric's update.

        **Raises:**

        `TypeError` for a metric of neither kind."""
        batch: list[AbstractBatchMetric] = []
        model: list[AbstractModelMetric] = []
        for metric in self.metrics:
            match metric:
                case AbstractBatchMetric():
                    batch.append(metric)
                case AbstractModelMetric():
                    model.append(metric)
                case _:
                    raise TypeError(
                        f"{type(metric).__name__} is neither an AbstractBatchMetric "
                        "nor an AbstractModelMetric."
                    )
        object.__setattr__(self, "_batch_metrics", tuple(batch))
        object.__setattr__(self, "_model_metrics", tuple(model))
        updates = tuple(eqx.filter_jit(m.update) for m in batch)
        object.__setattr__(self, "_updates", updates)

    @property
    def nan_keys(self) -> frozenset[str]:
        """The keys that are ``nan`` by design: the union over the metrics."""
        return frozenset().union(*(m.nan_keys for m in self.metrics))

    def _batches(self) -> Iterable[dict[str, np.ndarray]]:
        """One pass over the validation data; a grain dataset is read with a single
        thread so that evaluation does not start 16 reader threads next to JAX."""
        if isinstance(self.val_data, grain.MapDataset | grain.IterDataset):
            return single_threaded(self.val_data)
        return self.val_data

    def __call__(self, model: AbstractPhaseAmplitudeModel) -> dict[str, float]:
        """The metrics of `model` over one pass of the validation data, as floats.

        **Raises:**

        `ValueError` when the data are empty, or when two metrics report the same
        key."""
        accs = [m.init() for m in self._batch_metrics]
        empty = True
        for batch in self._batches():
            empty = False
            accs = [
                update(acc, model, batch) for update, acc in zip(self._updates, accs)
            ]
        if empty:
            raise ValueError("val_data is empty.")
        parts = [
            (m, m.result(acc, model)) for m, acc in zip(self._batch_metrics, accs)
        ] + [(m, m(model)) for m in self._model_metrics]
        out: dict[str, float] = {}
        owner: dict[str, AbstractMetric] = {}
        for metric, part in parts:
            for k, v in part.items():
                if k in owner:
                    raise ValueError(
                        f"{type(owner[k]).__name__} and {type(metric).__name__} both "
                        f"report {k!r}."
                    )
                owner[k] = metric
                out[k] = float(v)
        return out


def collect_batches(loader: Iterable[Batch], num: int) -> list[dict[str, np.ndarray]]:
    """The first `num` batches of `loader`, as NumPy arrays on the host."""
    out: list[dict[str, np.ndarray]] = []
    for batch in loader:
        out.append({k: np.asarray(v) for k, v in batch.items()})
        if len(out) == num:
            break
    return out
