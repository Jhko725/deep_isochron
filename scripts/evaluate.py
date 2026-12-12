"""Evaluate a saved run's checkpoint and file the metrics in its run directory.

    uv run python scripts/evaluate.py runs/2026-10-05/12-00-00
    uv run python scripts/evaluate.py runs/2026-10-05/12-00-00 --step 2500
    uv run python scripts/evaluate.py ci-run --name short windows.length=10

Restores the run's state at ``--step`` (the latest by default), evaluates its model
with ``evaluation_metrics`` on the run's own validation windows, prints the metrics and
writes them to ``<run_dir>/evaluations/<name>/step_<n>.json``
(``experiment.evaluate_run``). The remaining arguments are dot-notation overrides of
the run's stored config, for other windows or another dataset; a result with overrides
needs its own ``--name``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from deep_isochron.experiment import evaluate_run, evaluation_file, Run


def main() -> None:
    """Evaluate the run the arguments name, then print its metrics and the file."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--step", type=int, default=None, help="checkpoint step (latest)")
    ap.add_argument("--name", default="validation", help="name of the result")
    ap.add_argument("overrides", nargs="*", help="key=value on the stored config")
    args = ap.parse_args()
    for name in ("absl", "jax", "orbax"):
        logging.getLogger(name).setLevel(logging.WARNING)
    step = Run.open(args.run_dir).latest_step() if args.step is None else args.step
    if step is None:
        raise SystemExit(f"no checkpoint under {args.run_dir}")
    metrics = evaluate_run(args.run_dir, step, overrides=args.overrides, name=args.name)
    for k, v in metrics.items():
        print(f"{k}: {v:.6g}")
    print(f"wrote {evaluation_file(args.run_dir, args.name, step)}")


if __name__ == "__main__":
    main()
