---
type: guide
status: current
updated: 2026-12-24
verified_by: "scripts/evaluation_replay.py, tests/test_experiment.py and tests/test_replay.py"
sources:
  - "ADR-0021"
  - "scripts/evaluation_replay.py"
---

# Monitor a phase field and reproduce the score

Use the same observation windows to select models while measuring phase on a
separate grid. The monitor is off by default. A run needs its dataset to train,
but replay needs only its saved state, configuration, event and reference.

## Run a small experiment

From the repository root, choose fresh output directories. Each training command
generates twelve trajectories, runs six updates with the monitor enabled, repeats
those updates without it, and compares the saved arrays and both winning steps.
Each replay command starts a new process.

```bash
uv run python scripts/evaluation_replay.py train bautin runs/example-bautin
uv run python scripts/evaluation_replay.py replay bautin runs/example-bautin
uv run python scripts/evaluation_replay.py train fhn runs/example-fhn
uv run python scripts/evaluation_replay.py replay fhn runs/example-fhn
```

Bautin supplies an analytic phase. For FitzHugh–Nagumo, the script computes and
uses two numerical phase readings one period apart after 100 time units.
It checks their difference and the final distance to the cycle against 1e-6.
Replay reads the original field. Only the optional refinement needs a new solve.
Neither calculation uses AUTO. Full coverage on these coarse grids gives no
bound on the reliable inner radius.

## Configure the next run

Generate a standalone archive with either command.

```bash
uv run python scripts/generate_reference.py data=bautin reference=analytical
uv run python scripts/generate_reference.py data=fhn reference=numerical
```

For a fresh run enable `validation.monitors.phase.enabled=true`. Set exactly
one source. Use `validation.monitors.phase.build=true reference.grid.size=6`
to build the configured reference, or set
`validation.monitors.phase.path=/absolute/path/to/<identity>.npz` to load it.
A missing external archive fails unless that identity is archived in the
resumed run. Keep digest filenames. Version 3 separates recipe inputs from
the measured origin and period and checks the payload independently.
Use the reader at `104f14d` with older archives. They stay untouched.
Weights and region change the score without changing the archive.

A different physical system produces a warning. Convert coordinates and phase
units to the physical state order and turns before constructing the comparison.

The default criteria are `mean` for `val/mse` and `final` for `val/final_mse`.
Set `checkpoint.criteria.mean.enabled=false` or
`checkpoint.criteria.final.enabled=false` before a new run to disable either.
With both disabled the latest state remains available. Use
`checkpoint.save_every=50` to retain periodic checkpoints. Equal scores keep
the earlier step. The criteria only see observation losses.

Each prediction error sums the squared component errors and averages over
subsequent times and windows. Historical means counted the supplied input.
The final error still scores the last time. Reconstruction includes the input.
Early and late errors describe validation windows by start time. The current
mixed training sampler can classify starts differently near the split. The
sampling round owns that correction. An empty bucket returns a zero count and
an undefined mean.

## Replay in a notebook

Run the following cells after the Bautin example. The state gives the resolved
step. Use that event's configuration because the grid may have changed on resume.

```python
import json
from pathlib import Path
import jax.numpy as jnp
import numpy as np
from deep_isochron.experiment import load_run, load_reference
from deep_isochron.analysis.calibration import PhaseAlignment
from deep_isochron.analysis.model import phase_field
from deep_isochron.experiment.validation import build_phase_monitor
from deep_isochron.utils.masked import masked_map
from deep_isochron.utils.numerics import phase_difference

directory = Path("runs/example-bautin/on")
cfg, state = load_run(directory, best="mean")
step = int(state.step)
events = (directory / "evaluation.jsonl").read_text().splitlines()
event = next(e for e in map(json.loads, events) if e["step"] == step)
settings = event["validation"]["monitors"]["phase"]
ref = load_reference(directory / "references" / (event["reference"] + ".npz"))
model = state.model
scores = build_phase_monitor(ref, settings)(model)
np.testing.assert_allclose(
    scores["phase/mse"], event["metrics"]["phase/mse"], rtol=0, atol=1e-12
)
alignment = PhaseAlignment(scores["phase/orientation"], scores["phase/offset"])
print(step, scores["phase/overlap_count"], scores["phase/prediction_coverage"])
```

The signed shortest arc uses turns. A positive half turn wins
the tie. The reference coverage uses the entire prescribed region. Prediction
coverage uses its valid reference subset. The score uses their overlap.
The analytic mask records known basin membership. Numerical convergence
and phase finiteness are separate checks. A missing membership mask leaves
the domain unknown. At zero valid mass the score is undefined. A vanishing calibration resultant
leaves the offset undefined even though the minimized chordal loss is two.
A weak fit still gives an offset. Report the weak flag and both coverages.
Pass `alignment=alignment` to `plot_phase_comparison` to use this same convention.

Use `load_run(directory)` for latest, `load_run(directory, step=step)` for a retained
step or `load_model(directory, best="final")` for the other winner. Only retained
steps can be replayed. A scalar in the event log alone cannot restore a discarded
model.

## Refine the grid with a fixed alignment

This cell uses equal weights again. The smaller square changes the measure, so
the two means answer different questions. Refit only if the model or calibration
changes.

```python
from deep_isochron.experiment import build_reference, save_reference

fine = build_reference(
    dict(
        system=ref.inputs["system"],
        grid=dict(lower=-0.15, upper=0.15, size=8),
        samples=ref.inputs["samples"],
    )
)
assert fine.identity != ref.identity
np.testing.assert_array_equal(fine.cycle_points, ref.cycle_points)
save_reference(fine, directory / "references")
pred = phase_field(model, jnp.asarray(fine.points)).mask_nonfinite()
errors = masked_map(
    lambda p, q: phase_difference(alignment.to_reference(p), q) ** 2,
    pred,
    fine.field.mask_nonfinite(),
)
print(step, fine.identity, errors.mean())
```

For a numerical field use the original solver settings and cycle origin. The
FitzHugh–Nagumo example centers the smaller square on the unstable equilibrium.
For paired amplitudes use `analysis.calibration.amplitude_scale` to fit a
signed slope through zero. Apply it to both the amplitude and its residual.

## Check dynamics independently

Import `predict_flow`, `compare_fields` and `phase_velocity` from
`deep_isochron.analysis.conjugacy`. Each lag starts from zero. Repeated,
negative and zero lags retain input order. Save the route and method with
the experiment. Use the ordinary model call for prediction, or specify
`route="latent", method="cartesian"` or `route="physical"` to integrate.
Check solver success separately from finiteness and exclude zero when scoring.

Physical error is prediction minus observation. Its first derivative is
the negative of the physical field residual. The latent residual is mapped
observation minus prediction, so its first derivative has the same sign
as the latent field residual. At rest the absolute residual still applies.

Compute phase velocity along the true field, multiply by relative orientation
and subtract reciprocal learned period. For amplitude, use
`a, rate = jax.jvp(model.amplitude, (x,), (velocity,))` and subtract
`model.floquet_exponent() * a` from the rate. Give each derivative its own
mask and a safe point before evaluation. Use the model's declared normalization
when comparing magnitudes.

## Supply a closure or continue the experiment

A custom callable returns two mappings. The first contains all required
observation losses. The second may contain undefined diagnostics. The trainer
propagates exceptions from either calculation. Here the closure reuses the
resolved validation inputs and adds a separate diagnostic. Continue a copy
so that later winners cannot displace the original replay checkpoint.

```python
from shutil import copytree
from deep_isochron.experiment import Experiment
from deep_isochron.training import ListLogger

cfg.num_steps = 8
cfg.reference.grid.size = 8
continued_dir = copytree(directory, directory.parent / "continued")
exp = Experiment.from_config(cfg, continued_dir, resume=True)


def validate(model):
    losses, monitors = exp.validate(model)
    return losses, {**monitors, "probe/period": model.period()}


continued = exp.trainer.train(
    exp.state,
    exp.loaders.train,
    num_steps=2,
    evaluate=validate,
    required_losses=("val/mse", "val/final_mse"),
    eval_every=cfg.eval_every,
    checkpointer=exp.run.checkpointer(),
    logger=ListLogger(),
)
assert int(continued.step) == 8
```

Use `exp.train()` instead of the manual loop for automatic event recording.
The manual loop's logger owns its records. A resume restores the latest state
and skips exactly the batches already consumed. It can extend the run, change
logging or periodic save frequency and revise monitors. Changing the training
recipe, held-out observations or selection criteria requires a new experiment.
See [ADR-0021](../decisions/0021-scientific-evaluation.md) for the decision.

## Validation events

Read each new `evaluation.jsonl` row as one explicit validation event.
Training records default to `kind="training"`. The archive receives validation
events before dashboard thinning, including the final step. Older rows may
lack a kind. Keep their original keys when replaying them.

| Earlier key | Current key |
|---|---|
| `period` | `model/period` |
| `kappa` | `model/floquet_exponent` |
| `nf/<parameter>` | unchanged |
| `roundtrip/max` | `bijection/roundtrip_max` |
| `jac/sv_min`, `jac/sv_max` | `bijection/sv_min`, `bijection/sv_max` |
| `jac/sv_min/<i>`, `jac/sv_max/<i>` | `bijection/layer_<i>/sv_min`, `bijection/layer_<i>/sv_max` |
| `phase/coverage` | `phase/prediction_coverage` |
| `phase/circ_std`, `amplitude/scale` | offline checks only |
