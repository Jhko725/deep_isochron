"""Intrinsic quantities in each oscillator's own coordinates."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from .model import require
from .ode import floquet, LimitCycle


class Invariants(eqx.Module):
    """Physical fixed point, its spectrum, cycle time and transverse rate per time."""

    equilibrium: Float[Array, " dim"]
    eigenvalues: Array
    period: Float[Array, ""]
    floquet_exponent: Float[Array, ""]


def reference_invariants(
    cycle: LimitCycle, equilibrium: Float[Array, " dim"]
) -> Invariants:
    """Linearize the cycle's ODE at the caller's chosen equilibrium."""
    jac = jax.jacfwd(lambda x: cycle.ode.rhs(0.0, x))(equilibrium)
    return Invariants(
        equilibrium, jnp.linalg.eigvals(jac), cycle.period, floquet(cycle).exponents[1]
    )


def learned_invariants(model) -> Invariants:
    """Use the model's own physical equilibrium and latent spectrum."""
    require(
        model,
        "learned invariants",
        "equilibrium",
        "latent_eigenvalues",
        "period",
        "floquet_exponent",
    )
    return Invariants(
        model.equilibrium(),
        model.latent_eigenvalues(),
        model.period(),
        model.floquet_exponent(),
    )


def winding(
    a: Array | float, omega0: Array | float, omega1: Array | float
) -> Float[Array, ""]:
    """Increasing phase shift in radians per unit log radius near a repelling focus.

    Supply signed equilibrium and cycle rates in radians per time in one chart.
    The raw Bautin coefficient is (omega1 - omega0)/a. A reversed chart flips
    both rates. Unknown rotations, zero rates and nonpositive growth give NaN.
    """
    ok = (
        (a > 0)
        & (omega0 != 0)
        & (omega1 != 0)
        & jnp.isfinite(jnp.array([a, omega0, omega1])).all()
    )
    return jnp.sign(omega1) * (omega1 - omega0) / jnp.where(ok, a, jnp.nan)
