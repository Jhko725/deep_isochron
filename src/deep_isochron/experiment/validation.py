"""Bind a fixed scientific monitor to a validation schedule."""

import json
import warnings
from pathlib import Path

import jax.numpy as jnp
from omegaconf import DictConfig, OmegaConf

from ..analysis.calibration import fit_phase_alignment, search_phase_orientation
from ..analysis.model import phase_field
from ..training import Logger
from ..training.validation import Validation
from ..utils.masked import masked_map, MaskedArray, spatial_weights
from ..utils.numerics import phase_difference
from .references import (
    _digest,
    build_reference,
    load_reference,
    PhaseReference,
    reference_inputs,
)


def phase_monitor(model, reference: PhaseReference, settings: dict) -> dict:
    """Fit on the orbit once and report error and both coverage fractions."""
    raw = phase_field(model, jnp.asarray(reference.cycle_points)).filled(jnp.nan)
    labels = jnp.asarray(reference.cycle_phases)
    tolerance = settings["tolerance"]
    if settings["orientation"] == "search":
        fit, losses, tie = search_phase_orientation(raw, labels, tolerance=tolerance)
        resultant = 1 - jnp.min(losses) / 2
    else:
        fit, resultant = fit_phase_alignment(
            raw, labels, orientation=settings["orientation"], tolerance=tolerance
        )
        tie = False
    mass = jnp.sum(jnp.isfinite(raw) & jnp.isfinite(labels))
    q = jnp.asarray(reference.phase)
    weights = spatial_weights(q.shape, jnp.asarray(settings["weights"]))
    region = jnp.broadcast_to(jnp.asarray(settings["region"], bool), q.shape)
    ref = MaskedArray(q, region).mask_nonfinite()
    for support in (reference.in_basin, reference.converged):
        if support is not None:
            ref = ref.restrict(jnp.asarray(support))
    pred = phase_field(model, jnp.asarray(reference.points)).mask_nonfinite()
    error = masked_map(
        lambda p, q: phase_difference(fit.to_reference(p), q) ** 2, pred, ref
    )
    total = jnp.sum(jnp.where(region, weights, 0.0))
    usable = ref.mass(weights)
    overlap = error.mass(weights)
    return {
        "phase/mse": error.mean(weights),
        "phase/coverage": overlap / jnp.where(usable > 0, usable, jnp.nan),
        "phase/reference_coverage": usable / jnp.where(total > 0, total, jnp.nan),
        "phase/count": error.mass(),
        "phase/weight": overlap,
        "phase/resultant": resultant,
        "phase/loss": 2 * (1 - resultant),
        "phase/ambiguous": tie | ~jnp.isfinite(fit.offset),
        "phase/weak": (resultant > tolerance)
        & (resultant < settings["weak_threshold"]),
        "phase/offset": fit.offset,
        "phase/orientation": fit.orientation,
        "phase/calibration_mass": mass,
        "phase/calibration_coverage": mass / labels.size,
        "phase/indeterminate": resultant <= tolerance,
        "phase/reference_count": ref.mass(),
        "phase/reference_weight": usable,
        "phase/region_count": region.sum(),
        "phase/region_weight": total,
    }


def prepare_reference(
    cfg: DictConfig, archive: Path | None = None
) -> PhaseReference | None:
    """Resolve an opt-in monitor before the run creates or rewrites any metadata."""
    v = cfg.validation.phase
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
    settings = OmegaConf.to_container(cfg.phase, resolve=True)
    assert isinstance(settings, dict)
    if hasattr(windows, "__len__") and len(windows) == 0:
        raise ValueError("Empty held-out observation windows")
    if references is not None:
        references.check()
    if cfg.phase.enabled and references is None:
        raise ValueError("Missing requested phase reference")

    def monitor(model):
        """Recompute the alignment for this model only."""
        return (
            phase_monitor(model, references, settings) if references is not None else {}
        )

    return Validation(
        windows,
        t_split=t_split,
        conditioning=cfg.conditioning,
        monitor=monitor if cfg.phase.enabled else None,
    )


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
