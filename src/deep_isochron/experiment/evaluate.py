"""Evaluating a saved run: ``evaluate_run`` restores a run's state at a step and
evaluates its model with ``evaluation_metrics``, on the run's own validation windows or,
with overrides, on other windows or data, and writes the numbers into the run directory.
``scripts/evaluate.py`` is its command.

The model always comes from the run's stored config, through ``load_run``; the
overrides change only what the evaluation reads, so that the numbers are those of the
saved model. The validation data are built as training builds them, by ``build_source``
and ``Loaders.from_config``, so that without overrides the numbers equal the validation
metrics that training logged at the same step.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from ..training import Evaluator
from ..utils.provenance import git_state
from .data import build_source, evaluation_metrics, Loaders
from .run import configure_jax, load_run, Run


EVALUATION_DIR = "evaluations"
VALIDATION = "validation"


def _with_overrides(cfg: DictConfig, overrides: Sequence[str]) -> DictConfig:
    """`cfg` with the dot-notation `overrides` merged in by OmegaConf.

    **Raises:**

    `omegaconf.errors.ConfigKeyError` for an override whose key `cfg` does not have."""
    base = cfg.copy()
    OmegaConf.set_struct(base, True)
    merged = OmegaConf.merge(base, OmegaConf.from_dotlist(list(overrides)))
    assert isinstance(merged, DictConfig)
    return merged


def evaluate_run(
    run_dir: str | Path,
    step: int | None = None,
    *,
    overrides: Sequence[str] = (),
    name: str = VALIDATION,
) -> dict[str, float]:
    """Evaluate the model of a saved run at `step` with `evaluation_metrics` and write
    the result to ``<run_dir>/evaluations/<name>/step_<n>.json``.

    The state is restored by `load_run`, so the model is the one the run's stored
    config describes. The `overrides` apply to a copy of that config, and only what
    the evaluation reads from it follows them: the dataset (``data``), the windows
    (``windows``) and the validation split and settings (``validation``). An override
    of a key that only builds the model, such as ``model.*``, ``seed`` or ``x64``,
    changes nothing in the result. The validation data are built as training builds
    them, by `build_source` and `Loaders.from_config`, so that without overrides the
    metrics equal those that training logged at the same step.

    The file holds the metrics, the step, the overrides, the name and the git state
    (``sha``, ``dirty``) of the evaluating code. A ``nan`` or infinite metric is written
    as ``null``, so that the file is strict JSON. Writing a result that already exists
    overwrites it: the same run, step, overrides and name give the same numbers.

    **Arguments:**

    - `run_dir`: The run directory.
    - `step`: The checkpointed step; the latest when ``None``.
    - `overrides`: Dot-notation overrides of the run's stored config, such as
        ``"windows.length=20"`` or ``"data.out_dir=other-data"``. A whole config group
        cannot be swapped.
    - `name`: The name the result is filed under. With overrides it must not be
        ``"validation"``, the name of the run's own validation result.

    **Returns:**

    The metrics, with ``nan`` where a metric is ``nan``.

    **Raises:**

    `ValueError` when `overrides` is not empty and `name` is ``"validation"``;
    `omegaconf.errors.ConfigKeyError` for an override whose key the stored config does
    not have; `FileNotFoundError` from `Run.open` and `build_source`.
    """
    if overrides and name == VALIDATION:
        raise ValueError(
            f"an evaluation with overrides {list(overrides)} needs its own name; "
            f"{VALIDATION!r} is the run's own validation result."
        )
    run = Run.open(run_dir)
    cfg = _with_overrides(run.cfg, overrides)
    stored, state = load_run(run.dir, step)
    assert stored is not None
    device = configure_jax(stored)
    source = build_source(cfg.data)
    loaders = Loaders.from_config(cfg, source, device)
    evaluator = Evaluator(loaders.val, evaluation_metrics(cfg, source, state.model))
    metrics = evaluator(state.model)

    n = int(state.step)
    sha, dirty = git_state()
    record = {
        "step": n,
        "name": name,
        "overrides": list(overrides),
        "git": {"sha": sha, "dirty": dirty},
        "metrics": {k: v if math.isfinite(v) else None for k, v in metrics.items()},
    }
    path = evaluation_file(run.dir, name, n)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return metrics


def evaluation_file(run_dir: str | Path, name: str, step: int) -> Path:
    """Where `evaluate_run` writes the result `name` at `step` of the run in
    `run_dir`: ``<run_dir>/evaluations/<name>/step_<step>.json``."""
    return Path(run_dir) / EVALUATION_DIR / name / f"step_{step}.json"
