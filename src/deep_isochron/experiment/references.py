"""Independent phase references, addressed by their resolved inputs."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..analysis.ode import find_limit_cycle, SHOOTING_SOLVER_CONFIG
from ..analysis.ode.phase import phase_at_points
from ..systems import AbstractODE
from ..utils.batching import batch_map
from ..utils.masked import MaskedArray
from .instantiate import instantiate


def _digest(inputs: dict) -> str:
    """Canonical identity of the reference recipe."""
    return hashlib.sha256(
        json.dumps(inputs, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _checksum(arrays: dict) -> str:
    """Detect a damaged or mixed payload before replay."""
    h = hashlib.sha256()
    for k, v in sorted(arrays.items()):
        a = np.asarray(v)
        h.update(str((k, a.dtype, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _point_spec(points: np.ndarray) -> dict:
    """Identify arbitrary points without storing coordinates twice."""
    return dict(
        shape=list(points.shape),
        dtype=str(points.dtype),
        digest=_checksum({"points": points}),
    )


def _grid(spec: dict) -> np.ndarray:
    """Square physical grid with x varying along columns."""
    axis = np.linspace(spec["lower"], spec["upper"], spec["size"])
    return np.stack(np.meshgrid(axis, axis), axis=-1)


@dataclass(frozen=True)
class PhaseReference:
    """Host archive of raw turns and independent basin and convergence evidence.

    inputs determines identity before solving. outcomes records realized
    origin and period. cycle_points and cycle_phases sample one open period.
    Missing diagnostics are None. Distance uses physical units and discrepancy
    uses turns.
    """

    inputs: dict
    outcomes: dict
    points: np.ndarray
    phase: np.ndarray
    cycle_points: np.ndarray
    cycle_phases: np.ndarray
    in_basin: np.ndarray | None = None
    converged: np.ndarray | None = None
    distance: np.ndarray | None = None
    discrepancy: np.ndarray | None = None

    @property
    def identity(self) -> str:
        """Digest of the canonical construction recipe."""
        return _digest(self.inputs)

    @property
    def field(self) -> MaskedArray:
        """Intersect known restrictions without discarding nonfinite readings."""
        valid = np.ones(self.phase.shape, bool)
        for support in (self.in_basin, self.converged):
            if support is not None:
                valid &= support
        return MaskedArray(jnp.asarray(self.phase), jnp.asarray(valid))

    def check(self) -> None:
        """Check provenance, coordinates and the open calibration orbit."""
        i = self.inputs
        if i["coordinates"] != "physical" or i["units"] != "turns":
            raise ValueError("Convert coordinates and units before scoring")
        if (
            i["version"] != 3
            or i["precision"] != "float64"
            or not i["system"].get("_target_")
        ):
            raise ValueError("Inconsistent reference inputs")
        if "grid" in i:
            matches = np.array_equal(_grid(i["grid"]), self.points)
        else:
            matches = _point_spec(self.points) == i["points"]
        if (
            not matches
            or self.points.dtype != np.float64
            or not np.isfinite(self.points).all()
        ):
            raise ValueError("Inconsistent coordinates")
        self._check_evidence()
        n = i["samples"]
        if (
            self.cycle_points.shape != (n, self.points.shape[-1])
            or not np.isfinite(self.cycle_points).all()
            or not np.array_equal(self.cycle_points[0], self.outcomes["origin"])
        ):
            raise ValueError("Inconsistent calibration orbit")
        if (
            not np.array_equal(self.cycle_phases, np.arange(n) / n)
            or not 0 < self.outcomes["period"] < np.inf
        ):
            raise ValueError("Inconsistent phase labels or period")

    def _check_evidence(self) -> None:
        """Require numerical diagnostics together and boolean support arrays."""
        for x in (
            self.phase,
            self.in_basin,
            self.converged,
            self.distance,
            self.discrepancy,
        ):
            if x is not None and x.shape != self.points.shape[:-1]:
                raise ValueError("Inconsistent field shape")
        for x in (self.in_basin, self.converged):
            if x is not None and x.dtype != bool:
                raise ValueError("Expected boolean evidence")
        for x in (self.converged, self.distance, self.discrepancy):
            if self.inputs["numerical"] != (x is not None):
                raise ValueError("Inconsistent convergence evidence")
        if self.converged is not None:
            self._check_convergence(self.converged)

    def _check_convergence(self, mask: np.ndarray) -> None:
        """Recompute the archived joint threshold decision."""
        if self.distance is not None and self.discrepancy is not None:
            settings = self.inputs["read"]
            expected = (self.distance < settings["tol_distance"]) & (
                self.discrepancy < settings["tol_phase"]
            )
            if not np.array_equal(expected, mask):
                raise ValueError("Inconsistent tolerances")


def reference_inputs(cfg: dict | DictConfig) -> dict:
    """Resolve construction choices before integration, excluding batch size."""
    c = (
        OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        if isinstance(cfg, DictConfig)
        else cfg
    )
    assert isinstance(c, dict)
    numerical = c.get("numerical", False)
    i = dict(
        version=3,
        precision="float64",
        system=c["system"],
        coordinates="physical",
        units="turns",
        origin="shooting" if numerical else "analytic",
        samples=c.get("samples", 64),
        numerical=numerical,
        upstream=c.get("upstream", []),
    )
    if ("points" in c) == ("grid" in c):
        raise ValueError("Specify points or grid")
    if "points" in c:
        i["points"] = _point_spec(np.asarray(c["points"], float))
    else:
        i["grid"] = c["grid"]
    if numerical:
        i["shooting"] = dict(
            start=c.get("start", [1.0, 0.0]),
            t_settle=c.get("settle", 10.0),
            m=c.get("mesh", 8),
            tol=c.get("shooting_tol", 1e-8),
            settle_tol=c.get("settle_tol", 1e-6),
            max_returns=100,
            t_max=None,
        )
        i["solver"] = SHOOTING_SOLVER_CONFIG.params()
        i["read"] = dict(
            t_end=c.get("t_end", 20.0),
            n_samples=c.get("read_samples", 1024),
            newton_steps=c.get("newton_steps", 4),
            tol_distance=c.get("tol_distance", 1e-6),
            tol_phase=c.get("tol_phase", 1e-6),
        )
    return json.loads(json.dumps(i, allow_nan=False))


def build_reference(cfg: dict | DictConfig) -> PhaseReference:
    """Construct an independent reference in float64 without writing files."""
    if not jax.config.x64_enabled:
        raise RuntimeError("References require float64")
    i = reference_inputs(cfg)
    system = instantiate(i["system"])
    points = _grid(i["grid"]) if "grid" in i else np.asarray(cfg["points"], float)
    if points.shape[-1] != system.dim or i["samples"] < 1:
        raise ValueError("Invalid dimension or samples")
    x = jnp.asarray(points)
    labels = np.arange(i["samples"]) / i["samples"]
    batch = cfg.get("batch_size", 4096)

    def evaluate(f):
        """Map one analytical reading over all physical points."""
        return np.asarray(batch_map(f, x, ndim=x.ndim - 1, batch_size=batch))

    basin = None
    if getattr(type(system), "in_basin", None) not in (None, AbstractODE.in_basin):
        basin = evaluate(system.in_basin)
    converged = distance = discrepancy = None
    if i["numerical"]:
        shooting = i["shooting"].copy()
        cycle = find_limit_cycle(
            system, jnp.asarray(shooting.pop("start"), float), **shooting
        )
        _, orbit = cycle.sample(i["samples"])
        period = cycle.period
        mask, data = phase_at_points(cycle, x, batch_size=batch, **i["read"])
        converged = np.asarray(mask)
        phase = np.asarray(data.phase)
        distance = np.asarray(data.distance)
        discrepancy = np.asarray(data.discrepancy)
    else:
        orbit = jax.vmap(system.limit_cycle)(jnp.asarray(labels))
        period = system.period()
        phase = evaluate(system.phase)
    outcomes = dict(origin=orbit[0].tolist(), period=float(period))
    ref = PhaseReference(
        i,
        outcomes,
        points,
        phase,
        np.asarray(orbit),
        labels,
        basin,
        converged,
        distance,
        discrepancy,
    )
    ref.check()
    return ref


def save_reference(reference: PhaseReference, directory: Path) -> Path:
    """Keep existing verified archives intact. Never overwrite corruption."""
    reference.check()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{reference.identity}.npz"
    if path.exists():
        load_reference(path, expected=reference.inputs)
        return path
    arrays = {k: v for k, v in vars(reference).items() if isinstance(v, np.ndarray)}
    arrays["outcomes"] = np.asarray(json.dumps(reference.outcomes, allow_nan=False))
    with path.open("xb") as stream:
        np.savez(
            stream,
            inputs=json.dumps(reference.inputs),
            identity=reference.identity,
            checksum=_checksum(arrays),
            **arrays,
        )
    return path


def load_reference(path: Path, *, expected: dict | None = None) -> PhaseReference:
    """Verify the recipe digest, name, evidence and payload before use."""
    with np.load(path, allow_pickle=False) as archive:
        inputs = json.loads(str(archive["inputs"]))
        if inputs.get("version") != 3:
            raise ValueError("Use the original reader for historical archives")
        if (
            _digest(inputs) != path.stem
            or str(archive["identity"]) != path.stem
            or (expected is not None and _digest(expected) != path.stem)
        ):
            raise ValueError("Stale reference settings")
        arrays = {
            k: archive[k]
            for k in archive.files
            if k not in ("inputs", "identity", "checksum")
        }
        if _checksum(arrays) != str(archive["checksum"]):
            raise ValueError("Damaged reference")
    ref = PhaseReference(inputs, json.loads(str(arrays.pop("outcomes"))), **arrays)
    ref.check()
    return ref
