"""Independent signed-lag predictions and differential conjugacy diagnostics."""

import copy
from collections.abc import Callable

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from ..systems.normal_forms.integration import resolve_integration
from ..utils.batching import batch_map
from ..utils.numerics import angle_between
from .model import require


class FlowPrediction(eqx.Module):
    """Physical and optional latent states, with separate solver status."""

    physical: Float[Array, "*domain lag dim"]
    latent: Float[Array, "*domain lag latent_dim"] | None
    success: Bool[Array, "*domain lag"]


def predict_flow(
    model,
    initial: Float[Array, "*domain dim"],
    times: Float[Array, " lag"],
    *,
    route: str = "model",
    method: str | None = None,
    batch_size: int | None = None,
) -> FlowPrediction:
    """Predict independently from zero at each requested lag in input order.

    The ordinary model call has no solver status and counts as successful
    when it returns. Keep zero for reconstruction, excluding it when scoring.
    Only the latent route accepts a normal form integration method.
    """
    if method is not None and route != "latent":
        raise ValueError("Only latent integration accepts a method")
    if route == "model":
        require(model, "prediction", "__call__")

        def endpoint(x, t):
            """Use the model's native reconstruction even at zero."""
            y, z = model(jnp.stack((jnp.zeros_like(t), t)), x)
            return y[-1], None if z is None else z[-1], jnp.asarray(True)
    elif route in ("latent", "physical"):
        require(
            model, "latent conjugacy", "bijection", "latent_dynamics", "solver_config"
        )
        require(model.bijection, "latent conjugacy", "inverse")
        cfg = copy.replace(model.solver_config, throw=False)
        physical = route == "physical"
        if physical:
            require(model, "physical prediction", "flow")
        integration = (
            None
            if physical
            else resolve_integration(
                model.latent_dynamics.default_integration if method is None else method
            )
        )

        def endpoint(x, t):
            """Avoid zero-duration solves, including under vectorization."""
            h = model.bijection
            ts = jnp.stack((jnp.zeros_like(t), jnp.where(t == 0, 1.0, t)))
            sol = (
                model.flow(ts, x, config=cfg)
                if physical
                else model.latent_dynamics.flow(
                    ts, h(x), integration=integration, config=cfg
                )
            )
            assert sol.ys is not None
            u = sol.ys[-1]
            y, z = (u, h(u)) if physical else (h.inverse(u), u)
            return (
                jnp.where(t == 0, x, y),
                jnp.where(t == 0, h(x), z),
                (t == 0) | (sol.result == dfx.RESULTS.successful),
            )
    else:
        raise ValueError(f"Unknown route {route}")
    return FlowPrediction(
        *batch_map(
            lambda x: jax.vmap(lambda t: endpoint(x, t))(times),
            initial,
            ndim=initial.ndim - 1,
            batch_size=batch_size,
        )
    )


def log_speed_ratio(reference: Array, learned: Array) -> Array:
    """Log learned speed minus log reference speed. Undefined at rest."""
    a, b = (jnp.linalg.norm(v, axis=-1) for v in (reference, learned))
    ok = (a > 0) & (b > 0) & jnp.isfinite(a) & jnp.isfinite(b)
    return jnp.log(jnp.where(ok, b, jnp.nan)) - jnp.log(jnp.where(ok, a, jnp.nan))


def phase_velocity(
    phase: Callable[[Float[Array, " dim"]], Float[Array, ""]],
    x: Float[Array, " dim"],
    velocity: Float[Array, " dim"],
) -> Float[Array, ""]:
    """Directional derivative in raw turns per time, before relative orientation.

    The local lift of wrap_phase has unit derivative even at the rounding
    seam. Require a finite reading, since a masked constant NaN can have
    zero tangent. Callers apply basin masks and safe inputs before the JVP.
    """
    value, rate = jax.jvp(phase, (x,), (velocity,))
    return jnp.where(jnp.isfinite(value), rate, jnp.nan)


class FieldComparison(eqx.Module):
    """Fields before and after the coordinate change."""

    points: Float[Array, "*domain dim"]
    field: Float[Array, "*domain dim"]
    learned_field: Float[Array, "*domain dim"]
    pushed_field: Float[Array, "*domain latent"]
    latent_field: Float[Array, "*domain latent"]

    @property
    def residual(self) -> Array:
        """Physical field minus induced field."""
        return self.field - self.learned_field

    @property
    def latent_residual(self) -> Array:
        """Pushed velocity minus latent field."""
        return self.pushed_field - self.latent_field

    @property
    def speeds(self) -> tuple[Array, Array]:
        """Reference and learned speeds, undefined for relative errors at rest."""
        return tuple(
            jnp.linalg.norm(f, axis=-1) for f in (self.field, self.learned_field)
        )

    @property
    def direction_valid(self) -> Array:
        """Direction and speed ratio require finite, nonzero speeds."""
        a, b = self.speeds
        return (a > 0) & (b > 0) & jnp.isfinite(a) & jnp.isfinite(b)

    @property
    def angle(self) -> Array:
        """Unsigned angle in radians where both velocities are nonzero."""
        return angle_between(self.field, self.learned_field)

    @property
    def log_speed_ratio(self) -> Array:
        """Relative speed on moving points."""
        return log_speed_ratio(self.field, self.learned_field)


def compare_fields(
    model, system, points: Array, *, batch_size: int | None = None
) -> FieldComparison:
    """Compare velocities where the map is differentiable. Knots use the AD branch."""
    require(model, "compare_fields", "bijection", "rhs", "latent_dynamics")
    require(model.bijection, "compare_fields", "inverse")

    def velocities(x):
        """Compute the pushforward without constructing a Jacobian."""
        f = system.rhs(0.0, x)
        z, pushed = jax.jvp(model.bijection, (x,), (f,))
        g = model.latent_dynamics.rhs(0.0, z)
        learned = jax.jvp(model.bijection.inverse, (z,), (g,))[1]
        return f, learned, pushed, g

    return FieldComparison(
        points,
        *batch_map(velocities, points, ndim=points.ndim - 1, batch_size=batch_size),
    )
