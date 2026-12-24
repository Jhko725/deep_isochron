---
type: guide
status: current
updated: 2026-12-21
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
stores two numerical phase readings one period apart after 100 time units.
It checks their difference and the final distance to the cycle against 1e-6.
Replay reads the original field. Only the optional refinement needs a new solve.
Neither calculation uses AUTO. Full coverage on these coarse grids gives no
bound on the reliable inner radius.

## Configure the next run

For a dataset generated with the matching data configuration, add
`validation.phase.enabled=true validation.phase.size=6` to the training command
to compute a uniform analytic grid. For a stored reference add
`validation.phase.path=/absolute/path/to/<identity>.npz` as well. The filename is
the digest of the resolved inputs. A missing file fails before training.
A different physical system produces a warning. Convert coordinates and phase
units to the physical state order and turns before constructing the comparison.

The default criteria are `mean` for `val/mse` and `final` for `val/final_mse`.
Set `checkpoint.criteria.mean.enabled=false` or
`checkpoint.criteria.final.enabled=false` before a new run to disable either.
With both disabled the latest state remains available. Use
`checkpoint.save_every=50` to retain additional snapshots. Equal scores keep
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
from deep_isochron.analysis import fit_phase_alignment
from deep_isochron.analysis.domains import map_points
from deep_isochron.analysis.comparison import compare_phase

directory = Path("runs/example-bautin/on")
cfg, state = load_run(directory, best="mean")
step = int(state.step)
events = (directory / "evaluation.jsonl").read_text().splitlines()
event = next(e for e in map(json.loads, events) if e["step"] == step)
settings = event["validation"]["phase"]
ref = load_reference(directory / "references" / (event["reference"] + ".npz"))
model = state.model
alignment = fit_phase_alignment(
    map_points(model.phase, ref.calibration),
    ref.labels,
    points=ref.calibration,
    orientation=settings["orientation"],
    tolerance=settings["tolerance"],
    weak_threshold=settings["weak_threshold"],
)
field = compare_phase(
    model,
    ref.points,
    ref.phase,
    alignment,
    reference_membership=ref.membership,
    converged=ref.converged,
    weights=jnp.asarray(settings["weights"]),
    region=jnp.asarray(settings["region"]),
)
np.testing.assert_allclose(
    field.mean_squared_error, event["metrics"]["phase/mse"], rtol=0, atol=1e-12
)
print(step, field.score.count, field.reference_coverage, field.prediction_coverage)
```

`field.error` is the signed shortest arc in turns. A positive half turn wins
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
from deep_isochron.experiment import compute_reference, save_reference

axis = jnp.linspace(-0.15, 0.15, 8)
points = jnp.stack(jnp.meshgrid(axis, axis), axis=-1)
fine = compute_reference(ref.inputs["system"], points, samples=ref.inputs["samples"])
assert fine.identity != ref.identity
np.testing.assert_array_equal(fine.calibration, ref.calibration)
save_reference(fine, directory / "references")
result = compare_phase(
    model,
    fine.points,
    fine.phase,
    alignment,
    reference_membership=fine.membership,
    converged=fine.converged,
)
print(step, fine.identity, result.mean_squared_error)
```

For a numerical field use the original solver settings and cycle origin. The
FitzHugh–Nagumo example centers the smaller square on the unstable equilibrium.
For paired amplitudes, `compare_amplitude(predicted, reference)` fits a signed
scale through zero and retains residuals. A free intercept would hide a shift
of the zero-amplitude cycle.

## Check dynamics independently

`compare_flow(model, initial, times, reference)` pairs each elapsed time with
its reference state. Pass any order, including repeated or negative times.
A concrete array can include zero. When tracing a dynamic time axis under JAX,
remove zero first so the result length is static. Use `route="latent"` for
Cartesian integration or `route="physical"` for the induced physical field.
`compare_fields` reports reference minus learned velocity. At zero speed its
angle and log ratio are undefined. At a nonsmooth knot, autodiff reports the
selected branch, so also check a finite interval. `compare_transport` uses the
learned rates. Pass `amplitude=False` for a phase-only model with a period.
Use `deformation(model, points)` from `deep_isochron.analysis` without a reference.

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
cfg.validation.phase.size = 8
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
logging or snapshot frequency and revise monitors. Changing the training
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
