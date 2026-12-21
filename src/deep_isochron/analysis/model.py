r"""Analyses of a trained model against a reference cycle.

A model's phase has its own origin and may run either way round the cycle, so before a
learned phase field, isochron or metric is compared with a reference, the two phases
have to be aligned: ``phase_offset(model, cycle)`` gives the model's phase ``offset``
where its learned cycle crosses the reference cycle's section in the direction of the
flow, and the ``sense`` in which the model's phase advances in time, so that the
reference phase $\vartheta$ corresponds to the model phase
$\mathrm{sense}\cdot\vartheta + \mathrm{offset}$.
Use ``compare_phase`` for the aligned error.

This module is the seam between ``model/``, which knows no reference, and
``analysis.ode``, which knows no model (ADR-0012).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
from jaxtyping import Array, Float

from ..model.base import AbstractPhaseAmplitudeModel
from ..utils.numerics import phase_difference, wrap_phase
from .domains import map_points, spatial_weights
from .ode.limit_cycle import LimitCycle, TIME_TOL


def phase_sense(
    model: AbstractPhaseAmplitudeModel, cycle: LimitCycle
) -> Float[Array, ""]:
    """``+1`` when the model's phase increases along its own prediction, ``−1`` when it
    decreases: the sign of the shortest-arc phase change over a thousandth of the
    reference period from the reference cycle's phase origin."""
    ts = jnp.array([0.0, 1e-3]) * cycle.period
    xt, _ = model(ts, cycle.x0s[0])
    return jnp.sign(phase_difference(model.phase(xt[1]), model.phase(xt[0])))


def phase_offset(
    model: AbstractPhaseAmplitudeModel,
    cycle: LimitCycle,
    *,
    n_samples: int = 1024,
    newton_steps: int = 8,
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    r"""The model's phase at the reference cycle's phase 0, and the sense of its phase.

    The learned cycle is sampled at `n_samples` phases; among its crossings of
    ``cycle.section`` in the direction of the flow (the signed distance increasing
    with the phase, in the model's sense), the one nearest ``cycle.x0s[0]`` is taken
    and polished by ``optimistix.Newton`` on the signed distance.

    **Arguments:**

    - `model`: The trained model.
    - `cycle`: The reference cycle, whose section and phase origin define phase 0.
    - `n_samples`: The phases at which the learned cycle is sampled.
    - `newton_steps`: The Newton steps allowed for the polish.

    **Returns:**

    ``(offset, sense)``: the model phase of the crossing, in turns, wrapped to
    $[0, 1)$, and `phase_sense`. A reference phase $\vartheta$ is the model phase
    $\mathrm{sense}\cdot\vartheta + \mathrm{offset}$.

    A missing forward crossing or a failed polish returns an undefined offset.
    """
    sense = phase_sense(model, cycle)

    def distance(theta, args):
        del args
        return cycle.section.signed_distance(model.cycle_point(theta))

    thetas = jnp.linspace(0.0, 1.0, n_samples, endpoint=False)
    values = jax.vmap(lambda t: distance(t, None))(thetas)
    following = jnp.roll(values, -1)
    forward = (values * following <= 0) & (sense * (following - values) > 0)
    if not bool(forward.any()):
        return jnp.asarray(jnp.nan), sense
    points = jax.vmap(model.cycle_point)(thetas)
    gap = jnp.linalg.norm(points - cycle.x0s[0], axis=1)
    seed = thetas[jnp.argmin(jnp.where(forward, gap, jnp.inf))]
    sol = optx.root_find(
        distance,
        optx.Newton(rtol=0.0, atol=TIME_TOL),
        seed,
        max_steps=newton_steps,
        throw=False,
    )
    return jnp.where(
        sol.result == optx.RESULTS.successful, wrap_phase(sol.value), jnp.nan
    ), sense


class PhaseAlignment(eqx.Module):
    """One phase convention per calibration, including failed fits."""

    orientation: Array
    offset: Array
    points: Array | None
    weights: Array
    valid_weight: Array
    resultant: Array
    loss: Array
    candidates: Array | None
    tie: Array
    weak: Array
    tolerance: Array
    weak_threshold: Array
    method: str = eqx.field(static=True)

    @property
    def coverage(self) -> Array:
        """Fraction of calibration mass available, independent of fit success."""
        total = jnp.sum(self.weights)
        return self.valid_weight / jnp.where(total > 0, total, jnp.nan)

    @property
    def indeterminate(self) -> Array:
        """Positive mass with a vanishing resultant and no supplied offset."""
        return (
            (self.valid_weight > 0)
            & (self.resultant <= self.tolerance)
            & ~jnp.isfinite(self.offset)
        )

    @property
    def ambiguous(self) -> Array:
        """A missing offset or indistinguishable signs."""
        return self.tie | ~jnp.isfinite(self.offset)

    def to_reference(self, raw: Array) -> Array:
        """Express model phases in reference turns."""
        return wrap_phase(self.orientation * (raw - self.offset))

    def to_model(self, reference: Array) -> Array:
        """Request the model curve for a reference label."""
        return wrap_phase(self.orientation * reference + self.offset)


def fit_phase_alignment(
    raw: Array,
    reference: Array,
    *,
    orientation: int | str = 1,
    weights: Array | None = None,
    offset: float | Array | None = None,
    points: Array | None = None,
    tolerance: float = 1e-12,
    weak_threshold: float = 1e-3,
    method: str = "paired",
) -> PhaseAlignment:
    """Fit a circular mean on common support. Search scores use (+1, -1) order."""
    if orientation not in (1, -1, "search"):
        raise ValueError("Expected orientation +1, -1 or search")
    if raw.shape != reference.shape or not 0 <= tolerance <= weak_threshold <= 1:
        raise ValueError("Check calibration shapes and thresholds")
    w = spatial_weights(raw.shape, weights)
    valid = jnp.isfinite(raw) & jnp.isfinite(reference)
    mass = jnp.sum(jnp.where(valid, w, 0.0))
    signs = jnp.array([1.0, -1.0])

    def moment(sign):
        """Weighted complex mean of the model offset."""
        delta = jnp.where(valid, raw, 0.0) - sign * jnp.where(valid, reference, 0.0)
        return jnp.sum(
            jnp.where(valid, w, 0.0) * jnp.exp(2j * jnp.pi * delta)
        ) / jnp.where(mass > 0, mass, jnp.nan)

    z = jax.vmap(moment)(signs)
    r = jnp.minimum(jnp.abs(z), 1.0)
    scores = 2 * (
        1 - (r if offset is None else jnp.real(z * jnp.exp(-2j * jnp.pi * offset)))
    )
    search = orientation == "search"
    tie = search & (jnp.abs(scores[0] - scores[1]) <= tolerance)
    i = jnp.where(search, jnp.where(tie, 0, jnp.argmin(scores)), int(orientation == -1))
    b = (
        jnp.where(r[i] > tolerance, jnp.angle(z[i]) / (2 * jnp.pi), jnp.nan)
        if offset is None
        else jnp.asarray(offset, dtype=float)
    )
    return PhaseAlignment(
        signs[i],
        wrap_phase(b),
        points,
        w,
        mass,
        r[i],
        scores[i],
        scores if search else None,
        tie,
        (offset is None) & (r[i] > tolerance) & (r[i] < weak_threshold),
        jnp.asarray(tolerance),
        jnp.asarray(weak_threshold),
        "supplied" if offset is not None and method == "paired" else method,
    )


def align_phase(
    model,
    cycle: LimitCycle,
    *,
    method: str = "cycle_average",
    orientation: int | str = 1,
    n_samples: int = 256,
) -> PhaseAlignment:
    """Calibrate on one period or on the learned cycle's directed crossing."""
    require(model, "phase calibration", "phase")
    if method == "section_crossing":
        require(model, "section crossing", "cycle_point", "__call__")
        offset, sense = phase_offset(model, cycle, n_samples=n_samples)
        point = model.cycle_point(offset)
        return fit_phase_alignment(
            offset[None],
            jnp.zeros(1),
            orientation=-1 if sense < 0 else 1,
            offset=offset,
            points=point[None],
            method=method,
        )
    if method != "cycle_average":
        raise ValueError(f"Unknown calibration {method}")
    times, points = cycle.sample(n_samples)
    return fit_phase_alignment(
        map_points(model.phase, points),
        times / cycle.period,
        orientation=orientation,
        points=points,
        method=method,
    )


def require(model, operation: str, *names: str) -> None:
    """Identify a missing capability before tracing a batched calculation."""
    for name in names:
        if not hasattr(model, name):
            raise TypeError(
                f"{type(model).__name__} cannot perform {operation}: missing {name}"
            )


class Deformation(eqx.Module):
    """Local geometry of the learned change of coordinates."""

    points: Array
    jacobian: Array
    singular_values: Array
    determinant: Array
    condition: Array
    latent_radius: Array


def deformation(model, points: Array, *, batch_size: int | None = None) -> Deformation:
    """Evaluate the map alone, keeping singular and poorly conditioned points."""
    require(model, "deformation", "bijection")
    h = model.bijection
    jac = map_points(jax.jacfwd(h), points, batch_size)
    sv = jnp.linalg.svd(jac, compute_uv=False)
    radius = jnp.linalg.norm(map_points(h, points, batch_size), axis=-1)
    return Deformation(
        points, jac, sv, jnp.linalg.det(jac), sv[..., 0] / sv[..., -1], radius
    )
