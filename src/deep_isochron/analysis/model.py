r"""Analyses of a trained model against a reference cycle.

This module is the seam between ``model/``, which knows no reference, and
``analysis.ode``, which knows no model (ADR-0012).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from ..systems import AbstractODE
from ..utils.batching import batch_map
from ..utils.masked import MaskedArray
from ..utils.numerics import wrap_phase
from .calibration import fit_phase_alignment, PhaseAlignment
from .ode.limit_cycle import LimitCycle, TIME_TOL


@runtime_checkable
class PhaseModel(Protocol):
    """Pointwise raw phase capability, without assuming a known basin."""

    def phase(self, x: Float[Array, " dim"], /) -> Float[Array, ""]:
        """Return raw model turns."""
        ...


def phase_field(
    model: PhaseModel,
    points: Float[Array, "*domain dim"],
    *,
    batch_size: int | None = None,
) -> MaskedArray:
    """Read raw turns with known basin restrictions. Unknown support is unrestricted."""
    require(model, "phase field", "phase")
    values = batch_map(model.phase, points, ndim=points.ndim - 1, batch_size=batch_size)
    valid = jnp.ones(values.shape, bool)
    if getattr(type(model), "in_basin", None) not in (None, AbstractODE.in_basin):
        valid = batch_map(
            getattr(model, "in_basin"),
            points,
            ndim=points.ndim - 1,
            batch_size=batch_size,
        )
    return MaskedArray(values, valid)


def align_phase_on_cycle(
    model: PhaseModel, cycle: LimitCycle, *, orientation: int = 1, n_samples: int = 256
) -> PhaseAlignment:
    """Use one endpoint-free period of reference turns and known model support."""
    times, points = cycle.sample(n_samples)
    raw = phase_field(model, points)
    fit, _ = fit_phase_alignment(
        raw.filled(jnp.nan), times / cycle.period, orientation=orientation
    )
    return fit


def align_phase_at_section(
    model, cycle: LimitCycle, *, n_samples: int = 1024, newton_steps: int = 8
) -> PhaseAlignment:
    """Polish the closest forward crossing in temporal order.

    Missing crossings, zero direction or failed Newton steps give NaN offsets.
    Fixed iteration counts permit batched failures under jit and vmap.
    """
    require(model, "section alignment", "cycle_point", "phase_direction")
    if n_samples < 2 or newton_steps < 0:
        raise ValueError("Invalid section sampling")
    direction = model.phase_direction()
    theta = wrap_phase(
        jnp.where(direction < 0, -1.0, 1.0) * jnp.arange(n_samples) / n_samples
    )
    points = jax.vmap(model.cycle_point)(theta)
    signed = cycle.section.signed_distance
    d = jax.vmap(signed)(points)
    forward = (d <= 0) & (jnp.roll(d, -1) > 0) & (jnp.abs(direction) == 1)
    gap = jnp.linalg.norm(points - cycle.x0s[0], axis=-1)
    seed = theta[jnp.argmin(jnp.where(forward, gap, jnp.inf))]

    def distance(t):
        """Evaluate the section in raw turns."""
        return signed(model.cycle_point(wrap_phase(t)))

    def step(_, state):
        """Freeze failed lanes at a finite argument."""
        t, ok = state
        f, slope = jax.value_and_grad(distance)(t)
        usable = ok & jnp.isfinite(f) & jnp.isfinite(slope) & (slope != 0)
        candidate = t - jnp.where(usable, f, 0.0) / jnp.where(usable, slope, 1.0)
        good = usable & jnp.isfinite(candidate)
        return jnp.where(good, candidate, 0.0), good

    t, ok = jax.lax.fori_loop(0, newton_steps, step, (seed, forward.any()))
    f, slope = jax.value_and_grad(distance)(t)
    ok = (
        ok
        & (jnp.abs(f) <= TIME_TOL)
        & (slope * direction > 0)
        & (jnp.abs(t - seed) <= 1 / n_samples + TIME_TOL)
    )
    return PhaseAlignment(direction, jnp.where(ok, wrap_phase(t), jnp.nan))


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
    jac = batch_map(jax.jacfwd(h), points, ndim=points.ndim - 1, batch_size=batch_size)
    sv = jnp.linalg.svd(jac, compute_uv=False)
    radius = jnp.linalg.norm(
        batch_map(h, points, ndim=points.ndim - 1, batch_size=batch_size), axis=-1
    )
    return Deformation(
        points, jac, sv, jnp.linalg.det(jac), sv[..., 0] / sv[..., -1], radius
    )
