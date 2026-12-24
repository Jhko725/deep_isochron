"""Finite and infinitesimal comparisons in physical and latent coordinates."""

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
from jaxtyping import Array

from ..model import require
from ..ode import find_equilibrium, floquet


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
