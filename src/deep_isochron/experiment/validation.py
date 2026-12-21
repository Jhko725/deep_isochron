"""Bind a fixed scientific monitor to a validation schedule."""

import json
import warnings
from pathlib import Path

import jax.numpy as jnp
from omegaconf import DictConfig, OmegaConf

from ..analysis import fit_phase_alignment
from ..analysis.comparison import compare_phase
from ..analysis.domains import map_points
from ..training import Logger
from ..training.validation import Validation
from .references import (
    compute_reference,
    load_reference,
    PhaseReference,
)


def phase_monitor(model, reference: PhaseReference, settings: dict) -> dict:
    """Fit on the orbit once and report error and both coverage fractions."""
    fit = fit_phase_alignment(
        map_points(model.phase, reference.calibration),
        reference.labels,
        points=reference.calibration,
        orientation=settings["orientation"],
        method="cycle_average",
        tolerance=settings["tolerance"],
        weak_threshold=settings["weak_threshold"],
    )
    field = compare_phase(
        model,
        reference.points,
        reference.phase,
        fit,
        weights=jnp.asarray(settings["weights"]),
        region=jnp.asarray(settings["region"], dtype=bool),
        reference_membership=reference.membership,
        converged=reference.converged,
    )
    return {
        "phase/mse": field.mean_squared_error,
        "phase/coverage": field.prediction_coverage,
        "phase/reference_coverage": field.reference_coverage,
        "phase/count": field.score.count,
        "phase/weight": field.score.weight,
        "phase/resultant": fit.resultant,
        "phase/loss": fit.loss,
        "phase/ambiguous": fit.ambiguous,
        "phase/weak": fit.weak,
        "phase/offset": fit.offset,
        "phase/orientation": fit.orientation,
        "phase/calibration_mass": fit.valid_weight,
        "phase/calibration_coverage": fit.coverage,
        "phase/indeterminate": fit.indeterminate,
        "phase/reference_count": field.prediction_support.count,
        "phase/reference_weight": field.prediction_support.weight,
        "phase/region_count": field.reference_support.count,
        "phase/region_weight": field.reference_support.weight,
    }


def prepare_reference(cfg: DictConfig) -> PhaseReference | None:
    """Resolve an opt-in monitor before the run creates or rewrites any metadata."""
    v = cfg.validation.phase
    if not v.enabled:
        return None
    system = OmegaConf.to_container(cfg.data.system, resolve=True)
    assert isinstance(system, dict)
    if v.path:
        ref = load_reference(Path(v.path))
    else:
        axis = jnp.linspace(v.lower, v.upper, v.size)
        points = jnp.stack(jnp.meshgrid(axis, axis), axis=-1)
        ref = compute_reference(system, points, samples=v.samples)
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
