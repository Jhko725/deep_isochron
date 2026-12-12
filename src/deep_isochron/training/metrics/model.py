"""The metrics read from the model alone, each an ``AbstractModelMetric``:
``NormalFormPhysics`` and ``AutoencoderPhysics`` report the period and the contraction
rate of the model's latent dynamics, and ``FixedPoint`` compares the model's equilibrium
and its eigenvalue there with the system's.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float

from ...analysis.ode.equilibrium import find_equilibrium
from ...model.autoencoder import PhaseAmplitudeAutoencoder
from ...model.base import AbstractPhaseAmplitudeModel
from ...model.conjugacy import ConjugateLatentDynamics
from ...model.latent_dynamics import PhaseAmplitudeLatentDynamics
from ...systems import AbstractODE
from .base import AbstractModelMetric


class NormalFormPhysics(AbstractModelMetric):
    """``period`` and ``kappa`` of a `ConjugateLatentDynamics` from its normal form's
    closed forms, with the normal form's parameters as ``nf/<name>``."""

    def __call__(
        self, model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """The period, the Floquet exponent and the parameters of the normal form.

        **Raises:**

        `TypeError` when `model` is not a `ConjugateLatentDynamics`."""
        if not isinstance(model, ConjugateLatentDynamics):
            raise TypeError(
                "NormalFormPhysics needs a ConjugateLatentDynamics, "
                f"got {type(model).__name__}."
            )
        nf = model.latent_dynamics
        out = {"period": nf.period(), "kappa": nf.floquet_exponent()}
        for name, value in nf.params().items():
            out[f"nf/{name}"] = jnp.asarray(value)
        return out


class AutoencoderPhysics(AbstractModelMetric):
    """``period`` ``2π/|ω|`` and ``kappa`` ``κ`` of a `PhaseAmplitudeAutoencoder`
    whose latent dynamics is a `PhaseAmplitudeLatentDynamics`."""

    def __call__(
        self, model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """The period and the contraction rate of the latent dynamics.

        **Raises:**

        `TypeError` when `model` is not such an autoencoder."""
        if not (
            isinstance(model, PhaseAmplitudeAutoencoder)
            and isinstance(model.latent_dynamics, PhaseAmplitudeLatentDynamics)
        ):
            raise TypeError(
                "AutoencoderPhysics needs a PhaseAmplitudeAutoencoder with "
                f"PhaseAmplitudeLatentDynamics, got {type(model).__name__}."
            )
        dyn = model.latent_dynamics
        return {"period": 2 * math.pi / jnp.abs(dyn.omega), "kappa": dyn.kappa}


class FixedPoint(AbstractModelMetric):
    r"""The learned equilibrium ``H⁻¹(0)`` of a `ConjugateLatentDynamics` and the
    learned eigenvalue at the latent origin, against the system's.

    It reports ``fixed_point/distance``, the Euclidean distance between the two
    equilibria, and ``fixed_point/eig_real_error`` and ``fixed_point/eig_imag_error``,
    the real and imaginary parts of the learned eigenvalue minus `eigenvalue`. The
    errors are signed. The model preserves orientation by construction
    (`BiLipschitzLinear` keeps ``det W > 0``), so an imaginary part of the wrong sign
    is a failure of the model, and an absolute value would hide it. Build it from a
    system with `from_system`.

    **Arguments:**

    - `equilibrium`: The system's equilibrium.
    - `eigenvalue`: The system's eigenvalue there, the member of the conjugate pair
        whose imaginary part has the sign of the rotation, as `from_system` picks it.
    """

    equilibrium: Float[Array, " dim"]
    eigenvalue: Complex[Array, ""]

    @classmethod
    def from_system(cls, ode: AbstractODE, guess: Float[Array, " 2"]) -> FixedPoint:
        r"""The metric for the planar system `ode`, its equilibrium found by Newton's
        method from `guess`.

        The eigenvalues $\alpha \pm i\beta$, $\beta > 0$, of the Jacobian $J$ of
        ``ode.rhs`` at the equilibrium form a conjugate pair, which has no first
        member. The stored one is $\alpha + i\beta\operatorname{sign}(J_{21})$, so
        that the sign of its imaginary part is the sense of rotation, as it is in a
        normal form's ``eigenvalues_origin()[0]``, $\rho(0) + i\omega(0)$. The rule
        rests on two facts about a real 2×2 matrix with complex eigenvalues:
        $J_{12} J_{21} < 0$, and the linear flow turns counterclockwise exactly when
        $J_{21} > 0$, since $J_{21}$ is the angular velocity at $(1, 0)$. The rule
        was deduced for this metric and is not taken from a source. The eigenvalues
        are read from the trace and the determinant of the 2×2 Jacobian.

        **Arguments:**

        - `ode`: The planar system.
        - `guess`: A point near its equilibrium, for Newton's method.

        **Returns:**

        The `FixedPoint` metric of the system.

        **Raises:**

        `ValueError` when `ode` is not planar, since the trace and determinant form
        and the rotation-sense rule hold only for a 2×2 Jacobian; when Newton's method
        does not converge, since the metric would
        then compare the model with a point that is not an equilibrium, or when the
        eigenvalues at the equilibrium are real, since no rotation sense picks a
        member of the pair.
        """
        if ode.dim != 2:
            raise ValueError(
                f"FixedPoint needs a planar system, got {type(ode).__name__} of "
                f"dimension {ode.dim}."
            )
        x, converged = find_equilibrium(ode, guess)
        if not bool(converged):
            raise ValueError(
                f"Newton's method from {guess} did not converge to an equilibrium of "
                f"{type(ode).__name__}; it stopped at {x}."
            )
        jac = jax.jacfwd(lambda u: ode.rhs(0.0, u))(x)
        alpha = jnp.trace(jac) / 2
        beta_sq = jnp.linalg.det(jac) - alpha**2
        if not bool(beta_sq > 0):
            raise ValueError(
                f"The eigenvalues of {type(ode).__name__} at its equilibrium {x} are "
                "real, so no rotation sense picks one of them."
            )
        imag = jnp.sqrt(beta_sq) * jnp.sign(jac[1, 0])
        return cls(equilibrium=x, eigenvalue=jax.lax.complex(alpha, imag))

    def __call__(
        self, model: AbstractPhaseAmplitudeModel
    ) -> dict[str, Float[Array, ""]]:
        """The distance between the equilibria and the signed errors of the
        eigenvalue.

        **Raises:**

        `TypeError` when `model` is not a `ConjugateLatentDynamics`."""
        if not isinstance(model, ConjugateLatentDynamics):
            raise TypeError(
                "FixedPoint needs a ConjugateLatentDynamics, "
                f"got {type(model).__name__}."
            )
        error = model.latent_dynamics.eigenvalues_origin()[0] - self.eigenvalue
        return {
            "fixed_point/distance": jnp.linalg.norm(
                model.equilibrium() - self.equilibrium
            ),
            "fixed_point/eig_real_error": jnp.real(error),
            "fixed_point/eig_imag_error": jnp.imag(error),
        }
