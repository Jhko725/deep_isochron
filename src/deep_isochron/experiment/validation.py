"""Bind a fixed scientific monitor to a validation schedule."""

import json
import warnings
from pathlib import Path

import grain
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..data.device import single_threaded
from ..training import Logger
from ..training.monitors import (
    bounding_box_grid,
    ConditioningMonitor,
    LatentMonitor,
    learned_physics,
    PhaseMonitor,
)
from ..training.validation import Monitor, PredictionEvaluator, Validation
from ..utils.masked import spatial_weights
from .references import (
    _digest,
    build_reference,
    load_reference,
    PhaseReference,
    reference_inputs,
)


def build_phase_monitor(reference: PhaseReference, settings: dict) -> PhaseMonitor:
    """Transfer numerical reference inputs once per experiment."""
    reference.check()
    shape = reference.phase.shape
    return PhaseMonitor(
        jnp.asarray(reference.points),
        reference.field,
        jnp.asarray(reference.cycle_points),
        jnp.asarray(reference.cycle_phases),
        jnp.broadcast_to(jnp.asarray(settings["region"], bool), shape),
        spatial_weights(shape, jnp.asarray(settings["weights"])),
        settings["orientation"],
        settings["tolerance"],
        settings["weak_threshold"],
    )


def prepare_reference(
    cfg: DictConfig, archive: Path | None = None
) -> PhaseReference | None:
    """Resolve an opt-in monitor before the run creates or rewrites any metadata."""
    v = cfg.validation.monitors.phase
    if not v.enabled:
        return None
    system = OmegaConf.to_container(cfg.data.system, resolve=True)
    assert isinstance(system, dict)
    if bool(v.path) == bool(v.build):
        raise ValueError("Choose a reference path or explicit build")
    recipe = reference_inputs(cfg.reference) if v.build else None
    identity = _digest(recipe) if recipe is not None else Path(v.path).stem
    local = archive / f"{identity}.npz" if archive is not None else None
    if local is not None and local.exists():
        ref = load_reference(local, expected=recipe)
    elif v.path:
        ref = load_reference(Path(v.path))
    else:
        ref = build_reference(cfg.reference)
    if ref.inputs["system"] != system:
        warnings.warn("Reference system differs from the training system", stacklevel=2)
    return ref


def build_validation(
    cfg: DictConfig,
    *,
    windows,
    references: PhaseReference | None = None,
    t_split: float | None = None,
) -> Validation:
    """Bind held-out windows independently of the scientific reference."""
    if hasattr(windows, "__len__") and len(windows) == 0:
        raise ValueError("Empty held-out observation windows")
    options = cfg.monitors
    monitors: list[Monitor] = [learned_physics] if options.physics else []
    conditioning = options.conditioning
    if conditioning.enabled:
        bounds = (
            jnp.asarray(conditioning.bounds)
            if conditioning.bounds is not None
            else _bounds(windows)
        )
        monitors.append(
            ConditioningMonitor(
                bounding_box_grid(bounds, conditioning.size), conditioning.per_layer
            )
        )
    if options.phase.enabled:
        if references is None:
            raise ValueError("Missing requested phase reference")
        settings = OmegaConf.to_container(options.phase, resolve=True)
        assert isinstance(settings, dict)
        monitors.append(build_phase_monitor(references, settings))
    return Validation(
        windows,
        PredictionEvaluator(t_split),
        tuple(monitors),
        (LatentMonitor(),) if options.latent else (),
    )


def _bounds(windows):
    """Prepare the conditioning grid from a re-iterable held-out source."""
    if isinstance(windows, grain.MapDataset | grain.IterDataset):
        windows = single_threaded(windows)
    elif iter(windows) is windows:
        raise ValueError("Supply explicit bounds for a one-shot iterator")
    lo = hi = None
    for batch in windows:
        u = np.asarray(batch["u"]).reshape(-1, batch["u"].shape[-1])
        lo = u.min(0) if lo is None else np.minimum(lo, u.min(0))
        hi = u.max(0) if hi is None else np.maximum(hi, u.max(0))
    if lo is None:
        raise ValueError("Empty validation data")
    return jnp.stack((jnp.asarray(lo), jnp.asarray(hi)))


class EvaluationLog(Logger):
    """Record the resolved comparison settings and scores at each validation."""

    def __init__(self, directory: Path, metadata: dict) -> None:
        self.path = directory / "evaluation.jsonl"
        self.settings = metadata["config"]["validation"]
        self.reference = metadata.get("reference")

    def log(self, metrics, step: int) -> None:
        """Keep replay evidence independent of logger thinning."""
        if "val/mse" in metrics:
            event = dict(
                step=step,
                validation=self.settings,
                reference=self.reference,
                metrics={k: float(v) for k, v in metrics.items()},
            )
            with self.path.open("a") as stream:
                stream.write(json.dumps(event) + "\n")
