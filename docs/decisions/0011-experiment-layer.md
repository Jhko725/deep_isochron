---
type: decision
id: ADR-0011
status: amended
updated: 2026-12-24
verified_by: pending (Joon; decisions taken in discussion 2026-10-05)
---

# ADR-0011 — The experiment layer: YAML configs, builders, Hydra-owned runs

## Context

### Motivation

- The project had no layer that turns a description of an experiment into a run.
  Phases A–C produced a trainer with injected side effects
  ([ADR-0009](0009-trainer-losses-schedules-checkpoints.md)), a finite batched data
  loader ([ADR-0008](0008-dataset-format-and-sampling.md) Decision 3) and a device
  policy (`resolve_device`). Missing were configuration, construction of the objects,
  the entry point, resuming, reopening a run for analysis, and CI
  ([`2026-10-05-experiment-config.md`](../changes/2026-10-05-experiment-config.md),
  Summary).
- The notebook carried its own ad-hoc construction code: it built everything from
  scratch, with manually provided arguments and no config machinery (Joon, review of
  2026-10-27; the change document records that it persisted, Open issues, D5).
- The notebook could not produce a reopenable run. Its hand-rolled `trainer.train` used
  a bare `OrbaxCheckpointer`, which stored no config, in a directory without the run
  layout, and `load_run` expected that layout because `run.py` hard-coded it
  ([`2026-10-07-run-layout.md`](../changes/2026-10-07-run-layout.md), Summary;
  `prototype.ipynb` at `af183a6`). This point motivated Decision 6 as it now stands.

### Forces

[`scripts/generate_data.py`](../../scripts/generate_data.py) had already set a
configuration style, Hydra YAML with `_target_` entries. Generation has to be explicit
(Joon). CI and tests must not need wandb. The packages `model`, `training` and `data`
must not know configs, so the parsing of configs has to live in a layer of its own.

## Decision

### 1. YAML config groups with `_target_` leaves; a structured-config schema where a group has one

[`configs/train.yaml`](../../configs/train.yaml) composes the groups `data/` (the
generation configs, unchanged), `model/`, `loss/`, `schedule/`, `optimizer/`, `wandb/`,
plus top-level fields (`seed`, `device`, `x64`, `num_steps`, `windows`, `validation`,
`eval_every`, `log_every`, `checkpoint`, `resume`). Leaf objects, such as a normal form,
a spline or an optimizer, are `_target_` mappings instantiated as written.

A group whose config is consumed as a whole has a schema: a dataclass beside its
consumer in `experiment/`, registered in Hydra's `ConfigStore` at import of the package
(`experiment._register_schemas`), and named first in the YAML's `defaults` so that Hydra
validates the file and every override against it at composition: an unknown key, a
wrong type or a missing required field fails there, not in the code that reads the
config. `OmegaConf.to_object` turns the composed config into the dataclass, whose
methods derive what is a function of the fields alone (a file path, a result digest); the
functions that do work stay free functions of the config (Decision 2). A `_target_`
leaf inside a schema is typed `Any` and instantiated as before. The isochron group
(`IsochronConfig`, with `CycleConfig` for the shared `cycle/` group and the library's
own `IsochronSettings` as the `settings` node) is the first; the training groups keep
their YAML-only form until a schema pays for them.

- *Rejected at first* (2026-10-05): structured configs everywhere, the roadmap's
  original D1, for the cost of a parallel schema for every class. The isochron config
  reopened it on 2026-10-29: its settings already were a dataclass, its `cycle` block
  was about to be duplicated by a second analysis, and a key the code ignored had
  crept in unnoticed.
- A frozen dataclass makes a read-only node that a YAML cannot fill in; the registered
  schema clears the flag on `settings`, and the frozen `IsochronSettings` is built,
  and validated by its `__post_init__`, when the config is converted.
- **Lists become tuples.** Hydra's `instantiate` can only produce lists, while the
  code types fixed-size parameters as tuples and the test suite's beartype hook
  enforces that.
  [`experiment.instantiate`](../../src/deep_isochron/experiment/instantiate.py) is a
  30-line replacement: same `_target_` convention, nested targets, keyword overrides for
  what a config cannot express (per-layer PRNG keys, the alternating `flip`), and YAML
  lists as tuples. Spline constructors additionally accept any two-element sequence for
  `xy_range`.

### 2. Builders are pure functions of the config, in `deep_isochron.experiment`

**Scope rule** (review round 1): the package only parses configs and instantiates
objects. Anything with logic of its own lives in the module it belongs to:
`MultiLogger`/`EpochLogger` in `training.loggers`, `git_state` in `provenance` (shared
with `data.generate`), the window source in `data.windows`. `compose(*overrides)` is the
one convenience the package adds for notebooks and tests, the config exactly as
[`scripts/train.py`](../../scripts/train.py) composes it.

`build_source(cfg.data)`, `Loaders.from_config(cfg, source, device, start_step)`,
`build_model(cfg.model, key)`, `build_trainer(cfg)` (loss, schedule, optimizer),
`build_logger(cfg, …)`. `Experiment.from_config` calls them in turn (Decision 6), and
`scripts/train.py` is a ten-line Hydra `main` around `train(cfg, run_dir)`. Tests call
`train` directly on tiny configs; notebooks compose the same configs with
`hydra.compose` and call the same builders (D5), so there is one construction path.

- The "coupling registry" of the original D2 is Hydra's `_target_`: a model config names
  its layer classes; `build_inn` only adds keys and `flip`.

### 3. The `data` group *is* the generation config; training never generates

`build_source` recomputes the generation metadata from the config
(`generation_metadata`, factored out of `generate`) and loads
`<out_dir>/<name>-<config_hash>.nc`. A missing file is a `FileNotFoundError` naming the
`scripts/generate_data.py` command. The hash is computed under x64 regardless of the
run's `x64` setting, because datasets are float64 and the hash covers the system's
parameters as the arrays hold them.

- *Rejected*: generating on a miss. "Any generation should be explicit and intended"
  (Joon); a training job on a GPU node must not silently spend ten minutes integrating.
- `generate_dataset(cfg.data)` is the one place generation happens; the script calls it.
  `load_or_generate_source(cfg.data)` is the notebook's explicit opt-in to generation;
  `Experiment.from_config` and `train` still never generate.
- The reference isochrons of [ADR-0017](0017-isochrons-by-auto-continuation.md) follow
  the same pattern. A config in `configs/isochrons/` composes a data config, whose
  system it traces, and `compute_isochrons` saves `<out_dir>/<name>-<hash>.nc`, the
  hash over what decides the result; `load_isochrons` never computes and raises
  `FileNotFoundError` naming `scripts/compute_isochrons.py`. Unlike
  `generate_dataset`, `compute_isochrons` refuses an existing file, since a foliation
  costs hours and a rerun would compute the same one.

### 4. `num_steps` is the unit of a run; the loader covers it in whole epochs

The config field is `num_steps` (Joon: easier to grasp); the window source is sized with
`num_steps=` (`epochs = ceil(num_steps / batches_per_epoch)`,
[ADR-0008](0008-dataset-format-and-sampling.md) D3) and the trainer runs exactly
`num_steps`. The logger adds `epoch = step / batches_per_epoch` to every record and the
run header prints the epoch count.

### 5. Logging: `PrintLogger` always; wandb when asked, in its own modes

`wandb: off` is the default (`PrintLogger` only). `wandb: online` / `offline` wrap
`wandb.init(mode=…, dir=run_dir, config=resolved_config, group=…)` in a `WandbLogger`;
offline runs are synced later with `wandb sync`. The composed logger is one-step delayed
(`DelayedLogger`, [ADR-0009](0009-trainer-losses-schedules-checkpoints.md) §2). Multirun
sweeps share a `group` named after the sweep directory.
`build_logger(..., wandb_run=...)` is exposed so the notebook's logger is the script's;
an existing wandb run is logged to as it is and is the caller's to finish.

- *Rejected*: wandb as the default. CI and tests must not need it; the import happens
  only when a wandb mode is selected.

### 6. Runs: one `Run` object; checkpoints hold the config; resume is explicit

The run directory is Hydra's (`runs/<date>/<time>`; `runs/multirun/…/<job>` under `-m`).
Its layout is one object, `experiment.Run`
([`run.py`](../../src/deep_isochron/experiment/run.py)): `config.yaml` (resolved),
`metadata.json` (config, dataset hash, x64, git SHA, batches per epoch) and
`checkpoints/` (Orbax, [ADR-0009](0009-trainer-losses-schedules-checkpoints.md) §6,
with the same metadata as `custom_metadata`). The construction before the loop is
`Experiment.from_config(cfg, run_dir)` (run, device, source, trainer, state, loaders,
evaluator), and `train(cfg, run_dir)` is `Experiment.from_config(...).train()`.

- *The notebook gets the script's objects.* `exp = Experiment.from_config(cfg, run_dir)`
  gives the notebook the same objects as the script, and `exp.run.checkpointer()` writes
  checkpoints that carry the config, so `load_run` works whichever loop ran. A model
  that never had a config reopens through `load_run(dir, template=state)`, the only
  option, since Orbax stores array leaves, not Equinox structure.
  `build_validation` binds held-out windows and optional independent references.
  Each phase reference has its own input digest and payload checksum. The inputs
  include physical system, coordinates, phase origin, calibration sampling, grid,
  numerical settings and algorithm version. A numerical field depends on its
  shooting recipe and cycle. A different grid leaves existing files available.
  Build a reference explicitly or supply a digest-named archive. Version 3
  stores the realized orbit and period outside the recipe. Verify the local
  payload before resume and retain each earlier archive when settings change.
  Each evaluation records the reference identity, weights, region, thresholds,
  score, coverage and step in `evaluation.jsonl`. See [ADR-0021](0021-scientific-evaluation.md).
- **The final step is always checkpointed**: `Checkpointer.save(..., force=True)`
  overrides the `save_every` policy for the last step, so `load_run` /
  `load_model(run_dir)` return the trained state without arithmetic on `save_every`.
  `OrbaxCheckpointer.save` returns whether it saved, and the trainer forces when the
  loop's last step was not saved. `load_run(run_dir, step)` rebuilds model and trainer
  from the stored config and restores.
- `resume=True` continues the specified run. The command-line option
  `resume=<directory>` selects the same operation. The latest state and
  deterministic batch offset restore the stream. Before changing metadata,
  compare the dataset identity and resolved configuration. A longer duration,
  logging cadence, periodic save interval and monitor changes are allowed. A change
  to the training recipe, validation observations or selection criteria requires
  another experiment. The history records previous settings and reference
  identities. Analysis can load the latest, an explicit retained step, or a
  named winner via `best=`. The returned state's step resolves the selector.
- *`config.yaml` is the latest truth.* `Run.open` reads it first and falls back to the
  checkpoints' `custom_metadata` (fixed at directory creation, so it cannot follow a
  resume).
- *One construction style* (review round 1, 2026-10-13): objects that the experiment
  layer owns (`Run`, `Loaders`, `Experiment`) construct themselves with a `from_config`
  classmethod (`Run.from_config(cfg, run_dir, metadata, resume=...)`,
  `Loaders.from_config(cfg, source, device, start_step=...)`,
  `Experiment.from_config(cfg, run_dir, resume=...)`); library objects (model, loss,
  schedule, optimizer, evaluator, logger, source) keep the free `build_*` functions,
  because `model`/`training`/`data` must not know configs (§2). `Run.open` reads, it
  does not construct from a config, so it keeps its name.

## Consequences

- [`scripts/train.py`](../../scripts/train.py) is new, `scripts/generate_data.py` is a
  thin wrapper, and `scripts/diagnostics/bench_dataloader.py --config …` benchmarks a training
  config's own pipeline and model.
- `deep_isochron.experiment` holds `instantiate`, `data`, `model`, `training`, `logging`
  and `run`; [`tests/test_experiment.py`](../../tests/test_experiment.py) composes every
  shipped config and runs tiny trainings end to end, including reopening and resuming.
- `Checkpointer.save` returns `bool` and takes `force`; `Trainer.train` forces the final
  checkpoint.
- CI ([`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)): lint, `ty`,
  Markdown math, the `ci` Hypothesis profile without `slow`; a `slow` job with the slow
  tests and a 20-step `train.py` run on a tiny generated dataset.
- The notebook moves onto `hydra.compose` + the builders (D5, Joon).

## Alternatives rejected

*Superseded 2026-12-21.* A warm start in another directory lost earlier candidates and changed what the winners meant.


Alternatives rejected for a single decision are listed under that decision.

- *Superseded 2026-10-07*: the run layout written out in `run.py`, with
  `run.train(cfg, run_dir)` calling the builders in turn and `resume=<run_dir>`
  restoring that run's latest state into the new run directory. Replaced because the
  notebook's own loop could not produce a run that `load_run` reopens: the layout lived
  only in `run.py`.
- *Superseded 2026-10-13*: the names `Run.create` and `Experiment.setup` of the
  2026-10-07 design. Replaced by `from_config` classmethods so that every object the
  experiment layer owns constructs itself the same way (Decision 6, one construction
  style).

## History

- 2026-10-05 (`experiment-config`): accepted; the six choices were taken with Joon
  before implementation.
- 2026-10-07 (`run-layout`): Decision 6 rewritten. The layout became the `Run` object
  and the construction `Experiment.setup`; resuming became explicit; `build_evaluator`,
  `build_logger(wandb_run=...)` and `load_or_generate_source` were exposed.
- 2026-10-13 (`run-layout`, review round 1): one construction style; `Run.create` and
  `Experiment.setup` became `Run.from_config` and `Experiment.from_config`.
- 2026-10-27 (`prose`): restructured to the format of
  [ADR-0019](0019-adrs-describe-the-current-design.md).
- 2026-10-29 (`auto-isochrons`, review round 3): Decision 1 admits structured-config
  schemas per group; the isochron group is the first, with the shared `cycle/` group.
- 2026-10-28 (`auto-isochrons`): Decision 3 covers the isochron configs
  (`configs/isochrons/`, `compute_isochrons`, `load_isochrons`); Hydra's submitit
  launcher joins as the dependency group `slurm`, with
  `configs/hydra/launcher/slurm.yaml` for training and isochron jobs alike.
- 2026-10-29 (`docs-layout`): links follow the scripts into `scripts/diagnostics/`.
- 2026-10-29 (`plotting`): the config group `configs/phase_field/` (schema
  `PhaseFieldConfig`, `t_end` of `phase_at_points` per system), composed on its own by
  `compose_group`; the isochron configs do not carry it, since it is not theirs.
- 2026-12-21 (`evaluation`) — amended for the contracts in [ADR-0021](0021-scientific-evaluation.md).
- 2026-12-24 (`evaluation`) — separate reference construction from scoring.
