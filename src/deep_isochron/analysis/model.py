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
from .calibration import fit_phase_alignment, PhaseAlignment
from .domains import map_points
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


def align_phase_on_cycle(
    model, cycle: LimitCycle, *, orientation: int = 1, n_samples: int = 256
) -> PhaseAlignment:
    """Fit once on an endpoint-free orbit in increasing reference turns."""
    times, points = cycle.sample(n_samples)
    fit, _ = fit_phase_alignment(
        map_points(model.phase, points), times / cycle.period, orientation=orientation
    )
    return fit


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
