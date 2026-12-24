"""Independent phase references, addressed by their resolved inputs."""

import hashlib
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ..analysis.ode import find_limit_cycle
from ..analysis.ode.phase import asymptotic_phase
from ..systems import AbstractODE
from ..utils.batching import batch_map
from .instantiate import instantiate


def _digest(inputs: dict) -> str:
    """Canonical identity of the reference recipe."""
    return hashlib.sha256(
        json.dumps(inputs, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


class PhaseReference(eqx.Module):
    """Raw field, diagnostics and one endpoint-free calibration orbit."""

    inputs: dict = eqx.field(static=True)
    points: Array
    phase: Array
    calibration: Array
    labels: Array
    distance: Array
    discrepancy: Array
    membership: Array | None = None
    converged: Array | None = None

    @property
    def identity(self) -> str:
        """Independent of evaluation weights, model and workers."""
        return _digest(self.inputs)

    def check(self) -> None:
        """Reject mismatched arrays and incompatible phase conventions."""
        if self.inputs["coordinates"] != "physical" or self.inputs["units"] != "turns":
            raise ValueError("Convert coordinates and phase units before comparing")
        if self.inputs["version"] != 2 or not np.array_equal(
            self.points, self.inputs["points"]
        ):
            raise ValueError("Inconsistent reference inputs")
        if self.inputs["numerical"] != (self.converged is not None):
            raise ValueError("Inconsistent convergence evidence")
        if any(
            a.shape != self.points.shape[:-1]
            for a in (
                self.phase,
                self.membership,
                self.converged,
                self.distance,
                self.discrepancy,
            )
            if a is not None
        ):
            raise ValueError("Inconsistent field shape")
        if self.calibration.shape != (
            self.inputs["samples"],
            self.points.shape[-1],
        ) or not np.array_equal(self.calibration[0], self.inputs["origin"]):
            raise ValueError("Inconsistent calibration orbit")
        if not np.allclose(
            self.labels, np.arange(len(self.calibration)) / len(self.calibration)
        ):
            raise ValueError("Inconsistent phase labels")


def compute_reference(
    system_config: dict,
    points: Array,
    *,
    numerical: bool = False,
    start: tuple[float, float] = (1.0, 0.0),
    settle: float = 10.0,
    t_end: float = 20.0,
    samples: int = 64,
    mesh: int = 8,
    tolerance: float = 1e-6,
    batch_size: int | None = None,
) -> PhaseReference:
    """Evaluate an analytic chart or read phase after a numerical flow."""
    system = instantiate(system_config)
    points = jnp.asarray(points, dtype=jnp.float64)
    labels = jnp.arange(samples, dtype=float) / samples
    membership = (
        None
        if getattr(type(system), "in_basin", None) in (None, AbstractODE.in_basin)
        else batch_map(
            system.in_basin, points, ndim=points.ndim - 1, batch_size=batch_size
        )
    )
    if numerical:
        cycle = find_limit_cycle(system, jnp.asarray(start), t_settle=settle, m=mesh)
        _, orbit = cycle.sample(samples)

        def read(x):
            """Read twice, one period apart."""
            return asymptotic_phase(cycle, x, t_end=t_end, n_samples=samples)

        data = eqx.filter_jit(batch_map)(
            read, points, ndim=points.ndim - 1, batch_size=batch_size
        )
        phase, distance, discrepancy = data.phase, data.distance, data.discrepancy
        converged = (distance < tolerance) & (discrepancy < tolerance)
        settings = dict(
            start=list(start),
            settle=settle,
            t_end=t_end,
            mesh=mesh,
            tolerance=tolerance,
            solver=cycle.config.params(),
            period=float(cycle.period),
        )
    else:
        orbit = jax.vmap(system.limit_cycle)(labels)
        phase = batch_map(
            system.phase, points, ndim=points.ndim - 1, batch_size=batch_size
        )
        converged = None
        distance = discrepancy = jnp.full_like(phase, jnp.nan)
        settings = {}
    inputs = dict(
        version=2,
        system=system_config,
        points=points.tolist(),
        origin=orbit[0].tolist(),
        coordinates="physical",
        units="turns",
        samples=samples,
        numerical=numerical,
        settings=settings,
    )
    ref = PhaseReference(
        inputs,
        points,
        phase,
        orbit,
        labels,
        distance,
        discrepancy,
        membership,
        converged,
    )
    ref.check()
    return ref


def _checksum(arrays: dict) -> str:
    """Detect a damaged or mixed payload before replay."""
    h = hashlib.sha256()
    for k, v in sorted(arrays.items()):
        a = np.asarray(v)
        h.update(str((k, a.dtype, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_reference(reference: PhaseReference, directory: Path) -> Path:
    """Save one reference without replacing any other grid."""
    reference.check()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{reference.identity}.npz"
    arrays = {
        k: v for k, v in vars(reference).items() if k != "inputs" and v is not None
    }
    np.savez(
        path, inputs=json.dumps(reference.inputs), checksum=_checksum(arrays), **arrays
    )
    return path


def load_reference(path: Path, *, expected: dict | None = None) -> PhaseReference:
    """Verify the recipe, identity and array payload. Never build on a cache miss."""
    with np.load(path, allow_pickle=False) as archive:
        inputs = json.loads(str(archive["inputs"]))
        if _digest(inputs) != path.stem or (
            expected is not None and _digest(expected) != path.stem
        ):
            raise ValueError("Stale reference settings")
        arrays = {
            k: archive[k] for k in archive.files if k not in ("inputs", "checksum")
        }
        if _checksum(arrays) != str(archive["checksum"]):
            raise ValueError("Damaged reference")
    ref = PhaseReference(inputs, **jax.tree.map(jnp.asarray, arrays))
    ref.check()
    return ref
