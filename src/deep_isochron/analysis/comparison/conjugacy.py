"""Finite and infinitesimal comparisons in physical and latent coordinates."""

import copy

import diffrax as dfx
import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
from jaxtyping import Array

from ..domains import map_points
from ..model import PhaseAlignment, require
from ..ode import find_equilibrium, floquet


class FlowComparison(eqx.Module):
    """Paired trajectories. Time is the penultimate state axis."""

    initial: Array
    times: Array
    reference: Array
    predicted: Array
    latent_reference: Array | None
    latent_predicted: Array | None
    success: Array
    route: str = eqx.field(static=True)

    @property
    def valid(self) -> Array:
        """Usable physical samples, independent of phase or latent chart failure."""
        return (
            self.success
            & jnp.isfinite(self.reference).all(axis=-1)
            & jnp.isfinite(self.predicted).all(axis=-1)
        )

    @property
    def error(self) -> Array:
        """Prediction minus observed state."""
        return jnp.where(
            self.valid[..., None], self.predicted - self.reference, jnp.nan
        )

    @property
    def latent_residual(self) -> Array | None:
        """Mapped observations minus latent predictions."""
        if self.latent_reference is None or self.latent_predicted is None:
            return None
        return self.latent_reference - self.latent_predicted


def _predict(model, x: Array, t: Array, route: str):
    """Start each solve at zero so either time direction is independent."""
    ts = jnp.stack((jnp.zeros_like(t), t))
    if route == "model":
        y, _ = model(ts, x)
        return y[-1], None, jnp.all(jnp.isfinite(y[-1]))
    h = model.bijection
    cfg = copy.replace(model.solver_config, throw=False)
    if route == "physical":
        sol = model.flow(ts, x, config=cfg)
        y = sol.ys[-1]
        z = h(y)
    else:
        method = "cartesian" if route == "latent" else "closed_form"
        sol = model.latent_dynamics.flow(ts, h(x), integration=method, config=cfg)
        z = sol.ys[-1]
        y = h.inverse(z)
    ok = (sol.result == dfx.RESULTS.successful) & jnp.all(jnp.isfinite(y))
    return jnp.where(ok, y, jnp.nan), jnp.where(ok, z, jnp.nan), ok


def _requested_lags(times: Array, reference: Array) -> tuple[Array, Array]:
    """Filter a concrete time axis. Dynamic compiled axes must already omit zero."""
    if isinstance(times, jax.core.Tracer):
        return eqx.error_if(
            times, jnp.any(times == 0), "Remove zero before tracing dynamic lags"
        ), reference
    with jax.ensure_compile_time_eval():
        keep = times != 0
    return times[keep], reference[..., keep, :]


def compare_flow(
    model,
    initial: Array,
    times: Array,
    reference: Array,
    *,
    route: str = "closed_form",
    latent: bool | None = None,
    batch_size: int | None = None,
) -> FlowComparison:
    """Pair elapsed times with states before dropping zero. Use fixed lags under jit."""
    if route not in ("closed_form", "latent", "physical", "model"):
        raise ValueError(f"Unknown route {route}")
    if not hasattr(model, "bijection") and route == "closed_form":
        route = "model"
    if route != "model" or latent:
        require(
            model, "latent conjugacy", "bijection", "latent_dynamics", "solver_config"
        )
        require(model.bijection, "latent conjugacy", "inverse")
    if route == "model" and latent:
        raise ValueError("Select a conjugacy route for latent predictions")
    if reference.shape != initial.shape[:-1] + (times.size, initial.shape[-1]):
        raise ValueError("Pair each time with its reference state")
    times, reference = _requested_lags(times, reference)

    def predict(x):
        """Evaluate the requested lags in input order."""
        return jax.vmap(lambda t: _predict(model, x, t, route))(times)

    y, z, ok = map_points(predict, initial, batch_size)
    use = z is not None and latent is not False
    mapped = map_points(model.bijection, reference, batch_size) if use else None
    return FlowComparison(
        initial, times, reference, y, mapped, z if use else None, ok, route
    )


class FieldComparison(eqx.Module):
    """Fields before and after the coordinate change."""

    points: Array
    field: Array
    learned_field: Array
    pushed_field: Array
    latent_field: Array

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
        a, b = self.speeds
        u = self.field / jnp.where(a > 0, a, jnp.nan)[..., None]
        v = self.learned_field / jnp.where(b > 0, b, jnp.nan)[..., None]
        return 2 * jnp.arctan2(
            jnp.linalg.norm(u - v, axis=-1), jnp.linalg.norm(u + v, axis=-1)
        )

    @property
    def log_speed_ratio(self) -> Array:
        """Log learned speed relative to reference speed."""
        a, b = self.speeds
        return jnp.log(jnp.where(self.direction_valid, b, jnp.nan)) - jnp.log(
            jnp.where(self.direction_valid, a, jnp.nan)
        )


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
        return f, model.rhs(0.0, x), pushed, model.latent_dynamics.rhs(0.0, z)

    return FieldComparison(points, *map_points(velocities, points, batch_size))


class TransportComparison(eqx.Module):
    """Rates along the reference field and intrinsic model rates."""

    points: Array
    phase_velocity: Array | None
    amplitude_rate: Array | None
    amplitude: Array | None
    period: Array | None
    floquet_exponent: Array | None

    @property
    def phase_valid(self) -> Array | None:
        """Pointwise phase velocity availability."""
        return (
            None if self.phase_velocity is None else jnp.isfinite(self.phase_velocity)
        )

    @property
    def amplitude_valid(self) -> Array | None:
        """Pointwise amplitude rate availability."""
        return (
            None if self.amplitude_rate is None else jnp.isfinite(self.amplitude_rate)
        )

    @property
    def phase_residual(self) -> Array | None:
        """Departure from one turn per learned period."""
        if self.phase_velocity is None or self.period is None:
            return None
        return self.phase_velocity - 1 / self.period

    @property
    def amplitude_residual(self) -> Array | None:
        """Departure from exponential decay at the learned rate."""
        if (
            self.amplitude_rate is None
            or self.amplitude is None
            or self.floquet_exponent is None
        ):
            return None
        return self.amplitude_rate - self.floquet_exponent * self.amplitude


def compare_transport(
    model,
    system,
    points: Array,
    alignment: PhaseAlignment,
    *,
    phase: bool = True,
    amplitude: bool = True,
    batch_size: int | None = None,
) -> TransportComparison:
    """Differentiate the unit phase and amplitude along the true field."""
    if phase:
        require(model, "phase transport", "phase", "period")
    if amplitude:
        require(model, "amplitude transport", "amplitude", "floquet_exponent")

    def rates(x):
        """Each coordinate has its own validity."""
        f = system.rhs(0.0, x)
        velocity = a = da = None
        if phase:
            z, dz = jax.jvp(lambda y: jnp.exp(2j * jnp.pi * model.phase(y)), (x,), (f,))
            velocity = alignment.orientation * jnp.imag(jnp.conj(z) * dz) / (2 * jnp.pi)
            if hasattr(model, "in_basin"):
                velocity = jnp.where(model.in_basin(x), velocity, jnp.nan)
        if amplitude:
            a, da = jax.jvp(model.amplitude, (x,), (f,))
            da = jnp.where(jnp.isfinite(a), da, jnp.nan)
        return velocity, da, a

    return TransportComparison(
        points,
        *map_points(rates, points, batch_size),
        model.period() if phase else None,
        model.floquet_exponent() if amplitude else None,
    )


def _winding(spectrum: Array, period: Array) -> Array:
    """Winding in the positive rotation convention for an unstable focus."""
    alpha, beta = spectrum[0].real, jnp.abs(spectrum[0].imag)
    return jnp.where(
        (alpha > 0) & (beta > 0), (2 * jnp.pi / period - beta) / alpha, jnp.nan
    )


class InvariantComparison(eqx.Module):
    """Each spectrum and cycle rate is evaluated on its own system."""

    equilibrium: Array
    learned_equilibrium: Array
    field_at_learned: Array
    learned_field_at_reference: Array
    latent_of_reference: Array
    eigenvalues: Array
    learned_eigenvalues: Array
    period: Array
    learned_period: Array
    floquet_exponent: Array
    learned_floquet_exponent: Array

    @property
    def displacement(self) -> Array:
        """Distance between the two equilibria."""
        return jnp.linalg.norm(self.learned_equilibrium - self.equilibrium)

    @property
    def winding(self) -> tuple[Array, Array]:
        """Reference and learned logarithmic winding coefficients."""
        return _winding(self.eigenvalues, self.period), _winding(
            self.learned_eigenvalues, self.learned_period
        )


def compare_invariants(model, system, cycle) -> InvariantComparison:
    """Solve for the reference equilibrium from the shooting mesh centroid."""
    require(
        model,
        "compare_invariants",
        "equilibrium",
        "latent_eigenvalues",
        "bijection",
        "rhs",
        "period",
        "floquet_exponent",
    )
    if not eqx.tree_equal(system, cycle.ode):
        raise ValueError("Cycle and system disagree")
    x, ok = find_equilibrium(system, jnp.mean(cycle.x0s, axis=0))
    if not ok:
        raise ValueError("Reference equilibrium did not converge")
    y = model.equilibrium()
    spectrum = jnp.linalg.eigvals(jax.jacfwd(lambda p: system.rhs(0.0, p))(x))
    return InvariantComparison(
        x,
        y,
        system.rhs(0.0, y),
        model.rhs(0.0, x),
        model.bijection(x),
        spectrum,
        model.latent_eigenvalues(),
        cycle.period,
        model.period(),
        floquet(cycle).exponents[1],
        model.floquet_exponent(),
    )
