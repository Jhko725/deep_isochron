"""Durable observation winners, snapshots and latest resumable state."""

import abc
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast, TypeVar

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


DEFAULT_CRITERIA = {"mean": ("val/mse", "min"), "final": ("val/final_mse", "min")}


class Retention:
    """Preserve the union of latest, snapshots and strict observation winners."""

    def __init__(self, criteria: Mapping[str, tuple[str, str]]) -> None:
        self.criteria = dict(criteria)
        for name, (key, direction) in criteria.items():
            if not name or not key or direction not in ("min", "max"):
                raise ValueError(f"Invalid criterion {name}: {key} {direction}")

    def winners(self, checkpoints) -> dict[str, int]:
        """Break ties by increasing step even after reopening the directory."""
        winners = {}
        for name, (key, direction) in self.criteria.items():
            sign = 1 if direction == "min" else -1
            candidates = [
                (sign * c.metrics[key], c.step)
                for c in checkpoints
                if c.metrics and key in c.metrics
            ]
            if candidates:
                winners[name] = min(candidates)[1]
        return winners

    def should_preserve(self, checkpoints, *, context) -> list[bool]:
        """Orbax calls this after each save, including on resumed runs."""
        keep = set(self.winners(checkpoints).values())
        if checkpoints:
            keep.add(max(c.step for c in checkpoints))
        return [
            c.step in keep or bool((c.metrics or {}).get("_snapshot"))
            for c in checkpoints
        ]


class OrbaxCheckpointer(Checkpointer):
    """Persist resumable states with named criteria and independent snapshots."""

    def __init__(
        self,
        directory: str | Path,
        *,
        save_every: int | None = None,
        criteria: Mapping[str, tuple[str, str]] | None = None,
        custom_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if save_every is not None and save_every < 1:
            raise ValueError("save_every must be positive")
        self.directory = Path(directory).resolve()
        self.save_every = save_every
        self.policy = Retention(DEFAULT_CRITERIA if criteria is None else criteria)
        metadata = dict(custom_metadata or {})
        metadata["_criteria"] = {k: list(v) for k, v in self.policy.criteria.items()}
        self._ckptr = ocp.training.Checkpointer(
            str(self.directory),
            preservation_policy=cast(
                ocp.training.preservation_policies.PreservationPolicy, self.policy
            ),
            custom_metadata=metadata,
        )

        stored = self.custom_metadata.get("_criteria")
        if stored is not None:
            if criteria is not None and stored != metadata["_criteria"]:
                self.close()
                raise ValueError("Changed criteria require a separate run")
            self.policy.criteria = {k: (v[0], v[1]) for k, v in stored.items()}

    @property
    def winners(self) -> dict[str, int]:
        """Resolve retained steps directly from durable scores."""
        self._ckptr.wait()
        return self.policy.winners(self._ckptr.checkpoints)

    def save(
        self,
        step: int,
        state: Any,
        metrics: Mapping[str, float],
        *,
        force: bool = False,
    ) -> bool:
        """Write every validation event, and snapshots without any stale scores."""
        periodic = self.save_every is not None and step % self.save_every == 0
        if not (metrics or periodic or force):
            return False
        if metrics:
            for key, _ in self.policy.criteria.values():
                if key not in metrics:
                    raise KeyError(f"Missing observation loss {key}")
        if not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError("Nonfinite observation loss")
        payload: dict[str, Any] = {**dict(metrics), "_snapshot": int(periodic)}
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
            step = self.winners[best]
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
