"""Run the evaluation example or replay its winner in a fresh process."""

import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from deep_isochron.analysis.calibration import (
    fit_phase_alignment,
    search_phase_orientation,
)
from deep_isochron.analysis.model import phase_field
from deep_isochron.experiment import (
    build_reference,
    compose,
    generate_dataset,
    load_reference,
    load_run,
    Run,
    save_reference,
    train,
)
from deep_isochron.utils.numerics import phase_difference


def demonstrate(root: Path, system: str) -> None:
    """Train twice with identical streams and compare all state leaves and winners."""
    root.mkdir(parents=True, exist_ok=False)
    cfg = compose(
        f"data={system}",
        f"data.out_dir={root}/data",
        "data.n_trajectories=12",
        "data.time.n=61",
        "data.time.t1=12.",
        "model.inn.blocks=2",
        "windows.length=10",
        "windows.batch=16",
        "windows.sampling.kind=uniform",
        "validation.fraction=0.25",
        "validation.batch=8",
        "num_steps=6",
        "eval_every=2",
        "reference.grid.size=6",
    )
    generate_dataset(cfg.data)
    if system == "fhn":
        axis = jnp.linspace(-1.5, 1.5, 6)
        points = jnp.stack(jnp.meshgrid(axis, axis), axis=-1)
        ref = build_reference(
            dict(
                system=dict(cfg.data.system),
                points=points,
                numerical=True,
                start=(3.0, 3.0),
                t_end=100.0,
                samples=128,
                batch_size=6,
            ),
        )
        cfg.validation.monitors.phase.path = str(save_reference(ref, root / "cache"))
    else:
        cfg.validation.monitors.phase.build = True
    cfg.validation.monitors.phase.enabled = True
    monitored = train(cfg, root / "on")
    cfg.validation.monitors.phase.enabled = False
    cfg.validation.monitors.physics = False
    cfg.validation.monitors.latent = False
    control = train(cfg, root / "off")

    def selection(directory: Path):
        """Read both observation losses from every validation."""
        events = (directory / "evaluation.jsonl").read_text().splitlines()
        return [
            (
                event["step"],
                event["metrics"]["val/mse"],
                event["metrics"]["val/final_mse"],
            )
            for event in map(json.loads, events)
        ]

    assert selection(root / "on") == selection(root / "off")
    assert eqx.tree_equal(
        jax.tree.leaves(eqx.filter(monitored, eqx.is_array)),
        jax.tree.leaves(eqx.filter(control, eqx.is_array)),
    )
    with (
        Run.open(root / "on").checkpointer() as a,
        Run.open(root / "off").checkpointer() as b,
    ):
        assert a.best_steps == b.best_steps
        print(system, "identical state and winners", a.best_steps)


def replay(root: Path, system: str) -> None:
    """Read the original event, reconstruct its score and reuse its alignment."""
    directory = root / "on"
    cfg, state = load_run(directory, best="mean")
    events = [
        json.loads(line)
        for line in (directory / "evaluation.jsonl").read_text().splitlines()
    ]
    event = next(row for row in events if row["step"] == int(state.step))
    ref = load_reference(directory / "references" / (event["reference"] + ".npz"))
    settings = event["validation"]["monitors"]["phase"]
    raw = phase_field(state.model, jnp.asarray(ref.cycle_points)).filled(jnp.nan)
    labels = jnp.asarray(ref.cycle_phases)
    tolerance = settings["tolerance"]
    if settings["orientation"] == "search":
        fit, losses, tie = search_phase_orientation(raw, labels, tolerance=tolerance)
    else:
        fit, _ = fit_phase_alignment(
            raw, labels, orientation=settings["orientation"], tolerance=tolerance
        )

    def score(reference, region, weights):
        """Replay with independent direct weighted sums."""
        raw = phase_field(state.model, jnp.asarray(reference.points), batch_size=7)
        q = jnp.asarray(reference.phase)
        valid = jnp.isfinite(q) & region
        for support in (reference.in_basin, reference.converged):
            if support is not None:
                valid = valid & support
        overlap = valid & raw.valid & jnp.isfinite(raw.values)
        errors = phase_difference(fit.to_reference(raw.values), q)
        w = jnp.broadcast_to(weights, q.shape)
        mass = jnp.sum(jnp.where(valid, w, 0.0))
        common = jnp.sum(jnp.where(overlap, w, 0.0))
        return (
            jnp.sum(jnp.where(overlap, w * errors**2, 0.0)) / common,
            mass / jnp.sum(jnp.where(region, w, 0.0)),
            common / mass,
        )

    scalar, coverage, prediction = score(
        ref, jnp.asarray(settings["region"]), jnp.asarray(settings["weights"])
    )
    np.testing.assert_allclose(
        coverage, event["metrics"]["phase/reference_coverage"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        prediction, event["metrics"]["phase/prediction_coverage"], rtol=0, atol=1e-12
    )
    assert np.isfinite(scalar)
    np.testing.assert_allclose(
        scalar, event["metrics"]["phase/mse"], atol=1e-12, rtol=0
    )
    print(
        system,
        "step",
        event["step"],
        ref.identity,
        "mse",
        scalar,
        "coverage",
        float(coverage),
        float(prediction),
    )
    axis = jnp.linspace(-0.15, 0.15, 8)
    center = jnp.array([0.90656707, -0.25820883]) if system == "fhn" else jnp.zeros(2)
    points = center + jnp.stack(jnp.meshgrid(axis, axis), axis=-1)
    fine = build_reference(
        dict(
            system=ref.inputs["system"],
            points=points,
            numerical=system == "fhn",
            start=(3.0, 3.0),
            t_end=100.0,
            samples=ref.inputs["samples"],
            batch_size=8,
        ),
    )
    assert fine.identity != ref.identity
    np.testing.assert_array_equal(fine.cycle_points, ref.cycle_points)
    save_reference(fine, directory / "references")
    print("refined", fine.identity, *map(float, score(fine, True, 1.0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "replay"))
    parser.add_argument("system", choices=("bautin", "fhn"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    (demonstrate if args.action == "train" else replay)(
        args.root.resolve(), args.system
    )
