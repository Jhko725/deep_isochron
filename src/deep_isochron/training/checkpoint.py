"""Durable best steps, periodic checkpoints and latest resumable state."""

import abc
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast, Literal, NamedTuple, Protocol, runtime_checkable, TypeVar

import equinox as eqx
import jax
from orbax.checkpoint import v1 as ocp


S = TypeVar("S", bound=eqx.Module)


class Checkpointer(abc.ABC):
    """The base class: a subclass implements `save`.

    `save` is offered a state at every evaluation step; the checkpointer's save policy
    decides whether to write it, and the return value says whether it did. Every
    checkpointer is a context manager whose exit calls `close`, a no-op unless
    overridden, also when the loop raised.
    """

    save_every: int | None = None

    @abc.abstractmethod
    def save(
        self,
        step: int,
        state: Any,
        metrics: Mapping[str, float],
        *,
        force: bool = False,
    ) -> bool:
        """Offer `state` at `step` with its validation `metrics`.

        `force` writes this call's checkpoint whatever the policy says. It is per
        call, not a mode: ``Trainer.train`` passes it exactly once, for the run's
        final step, so that a run always ends with its last state on disk, whatever
        ``save_every`` is.

        **Returns:**

        Whether a checkpoint was written."""

    def close(self) -> None:
        """Release whatever the checkpointer holds; a no-op by default."""
        pass

    def __enter__(self):  # beartype rejects typing.Self outside @beartype classes
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class NullCheckpointer(Checkpointer):
    """A checkpointer that never writes, for tests and notebooks."""

    def save(
        self,
        step: int,
        state: Any,
        metrics: Mapping[str, float],
        *,
        force: bool = False,
    ) -> bool:
        """Write nothing."""
        return False


class Criterion(NamedTuple):
    """One observation key and the direction of strict improvement.

    Tuple contract — Checkpoint selection callers unpack (metric, direction)
    in this order.
    """

    metric: str
    direction: Literal["min", "max"]


def check_interval(interval: int | None, name: str = "save_every") -> None:
    """None disables periodic saves. A positive step interval enables them."""
    if interval is not None and (type(interval) is not int or interval < 1):
        raise ValueError(f"{name} must be positive")


DEFAULT_CRITERIA: dict[str, tuple[str, str]] = {
    "mean": ("val/mse", "min"),
    "final": ("val/final_mse", "min"),
}


@runtime_checkable
class CheckpointRecord(Protocol):
    """Common view of Orbax v1 metadata and manager CheckpointInfo callbacks."""

    @property
    def step(self) -> int:
        """Completed update count."""
        ...

    @property
    def metrics(self) -> object:
        """JSON metrics or None."""
        ...


class CheckpointRetention:
    """Implement the Orbax PreservationPolicy protocol.

    Each named criterion selects the earliest strictly best observation step.
    Orbax asks for one boolean per checkpoint, in input order. Keep every
    periodic checkpoint and the latest resumable state as well.
    """

    criteria: dict[str, Criterion]

    def __init__(self, criteria: Mapping[str, Sequence[str]]) -> None:
        self.criteria = {}
        for name, pair in criteria.items():
            if (
                not name.strip()
                or not isinstance(pair, (tuple, list))
                or len(pair) != 2
            ):
                raise ValueError(f"Invalid criterion {name}")
            metric, direction = pair
            if not metric.strip() or direction not in ("min", "max"):
                raise ValueError(f"Invalid criterion {name}")
            self.criteria[name] = Criterion(metric, direction)

    def best_steps(
        self,
        checkpoints: Sequence[CheckpointRecord],
    ) -> dict[str, int]:
        """Resolve ties by step even if checkpoints arrive out of order."""
        best_steps = {}
        for name, (key, direction) in self.criteria.items():
            sign = 1 if direction == "min" else -1
            candidates = [
                (sign * float(c.metrics[key]), c.step)
                for c in checkpoints
                if isinstance(c.metrics, dict)
                and isinstance(c.metrics.get(key), (int, float))
            ]
            if candidates:
                best_steps[name] = min(candidates)[1]
        return best_steps

    def should_preserve(
        self,
        checkpoints: Sequence[CheckpointRecord],
        *,
        context: object,
    ) -> list[bool]:
        """Orbax calls this after each save, including on resumed runs."""
        keep = set(self.best_steps(checkpoints).values())
        if checkpoints:
            keep.add(max(c.step for c in checkpoints))
        return [
            c.step in keep
            or (
                isinstance(c.metrics, dict)
                and bool(c.metrics.get("_periodic") or c.metrics.get("_snapshot"))
            )
            for c in checkpoints
        ]


class OrbaxCheckpointer(Checkpointer):
    """Persist resumable states with named criteria and periodic saves."""

    directory: Path
    save_every: int | None
    policy: CheckpointRetention
    _ckptr: ocp.training.Checkpointer

    def __init__(
        self,
        directory: str | Path,
        *,
        save_every: int | None = None,
        criteria: Mapping[str, Sequence[str]] | None = None,
        custom_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        check_interval(save_every)
        self.directory = Path(directory).resolve()
        self.save_every = save_every
        self.policy = CheckpointRetention(
            DEFAULT_CRITERIA if criteria is None else criteria
        )
        metadata = dict(custom_metadata or {})
        metadata["_criteria"] = {k: list(v) for k, v in self.policy.criteria.items()}
        self._ckptr = ocp.training.Checkpointer(
            str(self.directory),
            preservation_policy=self.policy,
            custom_metadata=metadata,
        )

        stored = self.custom_metadata.get("_criteria")
        if stored is not None:
            if criteria is not None and stored != metadata["_criteria"]:
                self.close()
                raise ValueError("Changed criteria require a separate run")
            self.policy.criteria = CheckpointRetention(stored).criteria

    @property
    def best_steps(self) -> dict[str, int]:
        """Resolve retained steps directly from durable scores."""
        self._ckptr.wait()
        return self.policy.best_steps(self._ckptr.checkpoints)

    def save(
        self,
        step: int,
        state: Any,
        metrics: Mapping[str, float],
        *,
        force: bool = False,
    ) -> bool:
        """Save fresh validation scores or a periodic state without scores."""
        periodic = self.save_every is not None and step % self.save_every == 0
        if not (metrics or periodic or force):
            return False
        if metrics:
            for key, _ in self.policy.criteria.values():
                if key not in metrics:
                    raise KeyError(f"Missing observation loss {key}")
        if not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError("Nonfinite observation loss")
        payload: dict[str, Any] = {**dict(metrics), "_periodic": int(periodic)}
        self._ckptr.save_async(
            step, eqx.filter(state, eqx.is_array), metrics=payload, force=True
        )
        self._ckptr.wait()
        return True

    def restore(
        self, template: S, step: int | None = None, *, best: str | None = None
    ) -> S:
        """Load the latest state, a retained step or a named observation winner."""
        if best is not None:
            if step is not None:
                raise ValueError("Select either step or best")
            step = self.best_steps[best]
        arrays, static = eqx.partition(template, eqx.is_array)
        abstract = jax.tree.map(
            lambda a: jax.ShapeDtypeStruct(
                a.shape, a.dtype, sharding=getattr(a, "sharding", None)
            ),
            arrays,
        )
        loaded = self._ckptr.load(step, abstract)
        return eqx.combine(loaded, static)

    @property
    def steps(self) -> list[int]:
        """The saved steps, ascending, after pending writes complete."""
        self._ckptr.wait()
        return sorted(c.step for c in self._ckptr.checkpoints)

    @property
    def latest_step(self) -> int | None:
        """The most recent saved step, or ``None`` when the directory holds none."""
        self._ckptr.wait()
        latest = self._ckptr.latest
        return None if latest is None else int(latest.step)

    @property
    def custom_metadata(self) -> dict[str, Any]:
        """The ``custom_metadata`` the directory was created with, ``{}`` if none: the
        run's resolved config, for ``experiment.load_run``."""
        raw = self._ckptr.root_metadata().custom_metadata
        meta = cast(Mapping[str, Any] | None, raw)
        return dict(meta) if meta else {}

    def close(self) -> None:
        """Finish pending writes and close the Orbax checkpointer."""
        self._ckptr.close()
