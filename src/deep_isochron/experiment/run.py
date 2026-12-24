"""A training run: its directory (``Run``), its objects (``Experiment``) and reopening
it (``load_run``, ``load_model``).

``Run`` is the run directory as an object, ``config.yaml``, ``metadata.json`` and
``checkpoints/`` under one path, and the only place that layout is spelled out.
``Run.from_config`` refuses a directory that already holds a run; continuing one is
the explicit ``resume=True``. ``Run.open`` reads one back, and ``run.checkpointer()``
is an ``OrbaxCheckpointer`` in the right place carrying the run's metadata, so a
checkpoint written through it can always be reopened. ``Experiment.from_config``
builds everything the config describes before the loop, the device, dataset,
trainer, state, loaders and evaluator; ``Experiment.train`` is the default loop, and a
notebook can instead call ``trainer.train`` itself. ``train(cfg, run_dir)`` is what
``scripts/train.py`` calls under Hydra. ``load_run`` rebuilds the state template from
the stored config and restores a checkpoint, or restores into a template the caller
built, for a model that never had a config.

A resume continues the same data stream and selection history. Initialization
from a different experiment is deferred. The order of operations matters
for JAX: ``configure_jax`` sets ``x64`` and the default device before the first array
exists. ADR-0011 §6 has the decisions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import jax
from omegaconf import DictConfig, OmegaConf

from ..data import resolve_device, TimeSeriesDataSource
from ..model import AbstractPhaseAmplitudeModel
from ..training import (
    Checkpointer,
    Logger,
    MultiLogger,
    OrbaxCheckpointer,
    Trainer,
    TrainerState,
    Validation,
)
from ..training.checkpoint import check_interval, CheckpointRetention, Criterion
from ..training.loggers import EvaluationLogger
from ..utils.provenance import git_state
from .data import build_source, Loaders, validation_t_split
from .logging import build_logger
from .model import build_model
from .references import save_reference
from .training import build_trainer, resolved
from .validation import build_validation, prepare_reference


def configure_jax(cfg: DictConfig) -> jax.Device:
    """Set ``jax_enable_x64`` and the default device from `cfg`, before anything is
    built, and return the device."""
    jax.config.update("jax_enable_x64", bool(cfg.x64))
    device = resolve_device(cfg.device)
    jax.config.update("jax_default_device", device)
    return device


# ------------------------------------------------------------------ the directory --
def _criteria(cfg: DictConfig) -> dict[str, Criterion]:
    """Resolve retention independently for each observation loss."""
    return {
        name: Criterion(item.loss, item.direction)
        for name, item in cfg.checkpoint.criteria.items()
        if item.enabled
    }


def _validate_policy(cfg: DictConfig) -> None:
    """Validate names and directions before any run files change."""
    check_interval(cfg.checkpoint.save_every)
    for name, criterion in CheckpointRetention(_criteria(cfg)).criteria.items():
        if criterion.metric not in ("val/mse", "val/final_mse"):
            raise ValueError(f"Invalid observation criterion {name}")


def _check_resume(changes: dict, cfg: DictConfig, step: int) -> None:
    """Only run duration, reporting and scientific monitors may change."""
    allowed = {
        "num_steps",
        "log_every",
        "checkpoint.save_every",
        "validation.conditioning",
        "resume",
    }
    for key in changes:
        if key not in allowed and not key.startswith(
            ("validation.monitors.", "reference.", "wandb.")
        ):
            raise ValueError(f"{key} requires a separate run")
    if cfg.num_steps <= step or cfg.num_steps < changes.get("num_steps", [0])[0]:
        raise ValueError("Extend num_steps beyond the last checkpoint")


@dataclass(frozen=True)
class Run:
    """A run directory.

    **Attributes:**

    - `dir`: The path. Under it, ``config.yaml`` is the resolved config,
        ``metadata.json`` the dataset hash, git state, batches per epoch and resume
        record, and ``checkpoints/`` the Orbax directory with the same metadata as
        its ``custom_metadata``.
    - `cfg`: The config.
    - `metadata`: The metadata.
    """

    dir: Path
    cfg: DictConfig
    metadata: dict[str, Any]

    CONFIG_FILE: ClassVar[str] = "config.yaml"
    METADATA_FILE: ClassVar[str] = "metadata.json"
    CHECKPOINT_DIR: ClassVar[str] = "checkpoints"

    @property
    def checkpoint_dir(self) -> Path:
        """``dir/checkpoints``."""
        return self.dir / self.CHECKPOINT_DIR

    @staticmethod
    def exists(run_dir: str | Path) -> bool:
        """Whether `run_dir` already holds a run, a config or checkpoints. A directory
        that merely exists is not a run; Hydra creates it, with ``.hydra/``, before
        ``train`` is called."""
        d = Path(run_dir)
        return (d / Run.CONFIG_FILE).exists() or (d / Run.CHECKPOINT_DIR).exists()

    @classmethod
    def from_config(
        cls,
        cfg: DictConfig,
        run_dir: str | Path,
        metadata: dict[str, Any],
        *,
        resume: bool = False,
    ) -> Run:
        """Start a run in `run_dir`, or with `resume` continue the run there with
        `cfg`, which may differ from the stored config: the differences go into
        ``metadata["resumed"]["config_changes"]`` and ``config.yaml`` is rewritten.
        The config and the metadata are written either way.

        **Raises:**

        `FileExistsError` when `run_dir` already holds a run and `resume` is off;
        `FileNotFoundError` when it holds no checkpoint to resume from."""
        if resume:
            run = cls._resume(cfg, run_dir, metadata)
            run._write()
            return run
        d = Path(run_dir)
        if cls.exists(d):
            raise FileExistsError(
                f"{d} already holds a run. Continue it with resume=True "
                "(Run.from_config / Experiment.from_config), or choose another "
                "directory."
            )
        d.mkdir(parents=True, exist_ok=True)
        run = cls(d, cfg, dict(metadata))
        run._write()
        return run

    @classmethod
    def _resume(
        cls, cfg: DictConfig, run_dir: str | Path, metadata: dict[str, Any]
    ) -> Run:
        """The run in `run_dir` continued with `cfg`, with the resume record and its
        history appended to the metadata."""
        previous = cls.open(run_dir)
        step = previous.latest_step()
        if step is None:
            raise FileNotFoundError(f"no checkpoint to resume under {previous.dir}")
        changes = _config_changes(resolved(previous.cfg), resolved(cfg))
        _check_resume(changes, cfg, step)
        if previous.metadata.get("dataset") != metadata.get("dataset"):
            raise ValueError("Changed dataset requires a separate run")
        meta = {
            **dict(metadata),
            "resumed": {
                "from_step": step,
                "config_changes": changes,
                "history": [*previous.metadata.get("resumed", {}).get("history", [])]
                + [
                    {
                        "from_step": step,
                        "config_changes": changes,
                        "config": resolved(previous.cfg),
                        "reference": previous.metadata.get("reference"),
                    }
                ],
            },
        }
        return cls(previous.dir, cfg, meta)

    @classmethod
    def open(cls, run_dir: str | Path) -> Run:
        """Read a run back: the config from ``config.yaml``, the latest truth since a
        resume may have changed it, with the checkpoints' ``custom_metadata`` as the
        fallback.

        **Raises:**

        `FileNotFoundError` when `run_dir` holds no run, or checkpoints without any
        config."""
        d = Path(run_dir)
        if not cls.exists(d):
            raise FileNotFoundError(
                f"no run under {d} (no {cls.CONFIG_FILE} or {cls.CHECKPOINT_DIR}/). "
                "For a bare OrbaxCheckpointer directory: load_run(..., template=...)."
            )
        metadata: dict[str, Any] = {}
        if (d / cls.METADATA_FILE).exists():
            metadata = json.loads((d / cls.METADATA_FILE).read_text())
        if (d / cls.CONFIG_FILE).exists():
            cfg = OmegaConf.load(d / cls.CONFIG_FILE)
        else:
            ckpt = OrbaxCheckpointer(d / cls.CHECKPOINT_DIR)
            try:
                stored = ckpt.custom_metadata
            finally:
                ckpt.close()
            if stored.get("config") is None:
                raise FileNotFoundError(
                    f"{d} has checkpoints but no config (neither {cls.CONFIG_FILE} nor "
                    "checkpoint metadata); use load_run(..., template=...)."
                )
            cfg = OmegaConf.create(stored["config"])
            metadata = metadata or stored
        assert isinstance(cfg, DictConfig)
        return cls(d, cfg, metadata)

    def _write(self) -> None:
        """Write ``config.yaml`` and ``metadata.json``."""
        (self.dir / self.CONFIG_FILE).write_text(
            OmegaConf.to_yaml(self.cfg, resolve=True)
        )
        (self.dir / self.METADATA_FILE).write_text(
            json.dumps(self.metadata, indent=2, default=str)
        )

    def checkpointer(self, *, save_every: int | None = None) -> OrbaxCheckpointer:
        """Use fixed criteria with an optional periodic interval."""
        return OrbaxCheckpointer(
            self.checkpoint_dir,
            criteria=_criteria(self.cfg),
            save_every=self.cfg.checkpoint.save_every
            if save_every is None
            else save_every,
            custom_metadata=self.metadata,
        )

    def latest_step(self) -> int | None:
        """The most recent checkpointed step, or ``None`` if there is none yet."""
        if not self.checkpoint_dir.exists():
            return None
        ckpt = OrbaxCheckpointer(self.checkpoint_dir)
        try:
            return ckpt.latest_step
        finally:
            ckpt.close()

    def restore(
        self,
        template: TrainerState,
        step: int | None = None,
        *,
        best: str | None = None,
    ) -> TrainerState:
        """The checkpointed state at `step`, the latest when ``None``, in the
        structure of `template`."""
        ckpt = self.checkpointer()
        try:
            return ckpt.restore(template, step, best=best)
        finally:
            ckpt.close()


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """`d` with nested keys joined by dots."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _config_changes(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """``{dotted.key: [old, new]}`` for every leaf that differs between `old` and
    `new`, with a missing leaf as ``None``."""
    a, b = _flatten(old), _flatten(new)
    keys = sorted(set(a) | set(b))
    return {k: [a.get(k), b.get(k)] for k in keys if a.get(k) != b.get(k)}


def _template(cfg: DictConfig, trainer: Trainer) -> TrainerState:
    """A fresh state for the model of `cfg`, the template a checkpoint is restored
    into."""
    return trainer.init(
        build_model(cfg.model, jax.random.key(cfg.seed)),
        key=jax.random.key(cfg.seed + 1),
    )


# ------------------------------------------------------------------- the objects ---
@dataclass(frozen=True)
class Experiment:
    """Everything `from_config` built. `train` is the default loop; a notebook may
    call ``trainer.train`` itself with ``run.checkpointer()`` and any logger.

    **Attributes:**

    - `run`: The run directory.
    - `device`: The device.
    - `source`: The dataset.
    - `trainer`: The trainer.
    - `state`: The initial or restored state.
    - `start_step`: Its step.
    - `loaders`: The loaders, sliced at `start_step`.
    - `validate`: The observation losses and monitors.
    """

    run: Run
    device: jax.Device
    source: TimeSeriesDataSource
    trainer: Trainer
    state: TrainerState
    start_step: int
    loaders: Loaders
    validate: Validation

    @property
    def cfg(self) -> DictConfig:
        """The run's config."""
        return self.run.cfg

    def train(
        self,
        logger: Logger | None = None,
        *,
        checkpointer: Checkpointer | None = None,
        group: str | None = None,
        wandb_run: Any = None,
    ) -> TrainerState:
        """Run ``cfg.num_steps − start_step`` steps.

        **Arguments:**

        - `logger`: The logger; the config's, from `build_logger`, when ``None``.
        - `checkpointer`: The checkpointer; ``run.checkpointer()`` when ``None``.
        - `group`, `wandb_run`: Passed to `build_logger`.

        **Returns:**

        The final state. A wandb run that `build_logger` created is finished afterwards.
        """
        cfg = self.cfg
        owned_wandb = None
        if logger is None:
            logger, owned_wandb = build_logger(
                cfg,
                self.run.dir,
                self.run.metadata["config"],
                self.loaders.batches_per_epoch,
                group=group,
                wandb_run=wandb_run,
            )
        if checkpointer is None:
            checkpointer = self.run.checkpointer()
        try:
            return self.trainer.train(
                self.state,
                self.loaders.train,
                # the loader covers whole epochs (>= num_steps batches); run num_steps
                num_steps=cfg.num_steps - self.start_step,
                logger=MultiLogger(
                    logger, EvaluationLogger(self.run.dir, self.run.metadata)
                ),
                required_losses=("val/mse", "val/final_mse"),
                checkpointer=checkpointer,
                evaluate=self.validate,
                eval_every=cfg.eval_every,
            )
        finally:
            if owned_wandb is not None and owned_wandb is not wandb_run:
                owned_wandb.finish()

    @classmethod
    def from_config(
        cls, cfg: DictConfig, run_dir: str | Path, *, resume: bool = False
    ) -> Experiment:
        """Build a run's objects from its config, creating the run directory, or with
        `resume` continuing the run already there from its latest checkpoint;
        ``cfg.resume`` also continues the named directory from its
        latest checkpoint instead.

        **Raises:**

        `ValueError` for `resume` together with ``cfg.resume``;
        `FileExistsError` and `FileNotFoundError` as `Run.from_config`.
        """
        run_dir = Path(run_dir)
        device = configure_jax(cfg)
        config = resolved(cfg)
        _validate_policy(cfg)
        source = build_source(cfg.data)
        trainer = build_trainer(cfg)

        assert source.metadata is not None
        metadata: dict[str, Any] = {
            "config": config,
            "dataset": {
                "config_hash": source.metadata.config_hash,
                "trajectories": source.num_trajectories,
            },
            "x64": bool(cfg.x64),
            "prediction": {
                "route": "model",
                "method": cfg.model.latent_dynamics.get("integration", "closed_form")
                if cfg.model.kind == "conjugacy"
                else "model",
            },
            "git": dict(zip(("sha", "dirty"), git_state())),
        }

        if resume and cfg.resume:
            raise ValueError("Specify resume=True or cfg.resume, not both")
        continuing = resume or bool(cfg.resume)
        directory = Path(cfg.resume or run_dir)
        reference = prepare_reference(
            cfg, directory / "references" if continuing else None
        )
        run = (
            Run._resume(cfg, directory, metadata)
            if continuing
            else Run.from_config(cfg, directory, metadata)
        )
        state = _template(cfg, trainer)
        if continuing:
            state = run.restore(state)
        start_step = int(state.step)

        loaders = Loaders.from_config(cfg, source, device, start_step=start_step)
        run.metadata["batches_per_epoch"] = loaders.batches_per_epoch

        evaluator = build_validation(
            cfg.validation,
            windows=loaders.val,
            references=reference,
            t_split=validation_t_split(cfg, source),
        )
        if reference is not None:
            save_reference(reference, run.dir / "references")
            run.metadata["reference"] = reference.identity
        run._write()
        print(
            f"run {run.dir}: {cfg.num_steps} steps from step {start_step}; "
            f"{loaders.num_windows} windows per epoch in {loaders.batches_per_epoch} "
            f"batches of {cfg.windows.batch} × {cfg.windows.length} "
            f"(≈ {cfg.num_steps / loaders.batches_per_epoch:.2f} epochs); "
            f"{source.num_trajectories} trajectories, "
            f"{loaders.val_source.num_trajectories} held out; "
            f"device {device.platform}:{device.id}"
        )
        return cls(
            run=run,
            device=device,
            source=source,
            trainer=trainer,
            state=state,
            start_step=start_step,
            loaders=loaders,
            validate=evaluator,
        )


def train(
    cfg: DictConfig,
    run_dir: str | Path,
    *,
    group: str | None = None,
    resume: bool = False,
) -> TrainerState:
    """The whole run from a config, as ``scripts/train.py`` does it:
    ``Experiment.from_config(cfg, run_dir, resume=resume).train(group=group)``."""
    return Experiment.from_config(cfg, run_dir, resume=resume).train(group=group)


# ------------------------------------------------------------------- reopening -----
def load_run(
    run_dir: str | Path,
    step: int | None = None,
    *,
    template: TrainerState | None = None,
    best: str | None = None,
) -> tuple[DictConfig | None, TrainerState]:
    """``(cfg, state)`` of a run directory at `step`, the latest when ``None``.

    Without `template` the state template is rebuilt from the run's config with the
    same builders, and `configure_jax` is applied. With `template`, a ``TrainerState``
    the caller built for a model that never had a config, the config is reported only
    when found, else ``None``, and `run_dir` may be a bare ``OrbaxCheckpointer``
    directory without the ``checkpoints/`` layout.
    """
    run_dir = Path(run_dir)
    if template is None:
        run = Run.open(run_dir)
        configure_jax(run.cfg)
        return run.cfg, run.restore(
            _template(run.cfg, build_trainer(run.cfg)), step, best=best
        )
    cfg = None
    ckpt_dir = run_dir / Run.CHECKPOINT_DIR
    if Run.exists(run_dir):
        try:
            cfg = Run.open(run_dir).cfg
        except FileNotFoundError:
            cfg = None
    if not ckpt_dir.exists():
        ckpt_dir = run_dir  # a bare OrbaxCheckpointer directory
    ckpt = OrbaxCheckpointer(ckpt_dir)
    try:
        return cfg, ckpt.restore(template, step, best=best)
    finally:
        ckpt.close()


def load_model(
    run_dir: str | Path,
    step: int | None = None,
    *,
    template: TrainerState | None = None,
    best: str | None = None,
) -> AbstractPhaseAmplitudeModel:
    """The trained model of a run directory at `step`, the latest when ``None``; the
    arguments are those of `load_run`."""
    _, state = load_run(run_dir, step, template=template, best=best)
    return state.model
