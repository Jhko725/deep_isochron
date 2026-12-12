"""The contract of the validation metrics: ``AbstractMetric`` and its two kinds.

An ``AbstractBatchMetric`` is accumulated over the validation batches by ``init``,
``update`` and ``result``, and an ``AbstractModelMetric`` is read from the model alone.
Each declares the keys that are ``nan`` by design as ``nan_keys``.
"""

from __future__ import annotations

import abc

import equinox as eqx
from jaxtyping import Array, Float, PyTree

from ...model.base import AbstractPhaseAmplitudeModel
from ..losses import Batch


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
