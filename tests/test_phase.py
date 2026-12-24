"""The asymptotic phase (``deep_isochron.analysis.ode.phase``, roadmap O3) and the
phase helpers ``wrap_phase`` and ``phase_difference``.

The oracles: ``x - math.floor(x)`` for ``wrap_phase``, and that wrap less 1 above one
half for ``phase_difference``; the exact nearest point of Hopf's unit circle for
`nearest_cycle_time`; the closed-form phase of the Bautin and Winfree normal forms,
integrated with ``integration="cartesian"`` so that the solver is what is tested; the
phase along the cycle, $t/T$; the flow law
$\\Theta(\\Phi_s x) = \\Theta(x) + s/T$; and (``slow``) the coworker's stored
FitzHugh–Nagumo isochrons near the cycle.
"""

import copy
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from deep_isochron.analysis.model import align_phase_at_section
from deep_isochron.analysis.ode import (
    asymptotic_phase,
    find_equilibrium,
    find_limit_cycle,
    LimitCycle,
    nearest_cycle_time,
    phase_at_points,
    reanchor,
)
from deep_isochron.model import ConjugateLatentDynamics
from deep_isochron.model.invertible import BiLipschitzLinear
from deep_isochron.systems import FitzhughNagumo
from deep_isochron.systems.normal_forms import (
    BautinNormalForm,
    HopfNormalForm,
    WinfreeNormalForm,
)
from deep_isochron.utils.numerics import phase_difference, wrap_phase
from hypothesis import given, settings, strategies as st
from jaxtyping import Array, Float

from .helpers import (
    assert_close,
    FHN_ANCHOR,
    golden_isochron,
    GOLDEN_NEAR_CYCLE,
    golden_phase,
    PHASE_T_END,
    TOL,
)


INTEGRATION = {"integration": "cartesian"}  # the solver is under test, not the chart
NORMAL_FORMS = {
    # counterclockwise, with a radius-dependent angular rate (w0 != w)
    "bautin": BautinNormalForm(a=1.0, b=0.3, w=1.5, w0=0.5, **INTEGRATION),
    # clockwise, with Winfree's twist
    "winfree": WinfreeNormalForm(a=-0.25, w=-0.5, **INTEGRATION),
}


def _cycle(ode, x0) -> LimitCycle:
    """The cycle of `ode` with phase 0 at ``(1, 0)``."""
    cycle = find_limit_cycle(ode, jnp.asarray(x0), t_settle=10.0, m=4)
    return reanchor(cycle, jnp.array([1.0, 0.0]))


@pytest.fixture(scope="module", params=list(NORMAL_FORMS))
def normal_form_cycle(request) -> LimitCycle:
    """The unit-circle cycle of a normal form of `NORMAL_FORMS`."""
    return _cycle(NORMAL_FORMS[request.param], [1.2, 0.1])


def _points(radii, angles) -> Float[Array, "n 2"]:
    """The points at every pair of `radii` and `angles`."""
    r, a = np.meshgrid(radii, angles)
    return jnp.asarray(np.stack([r * np.cos(a), r * np.sin(a)], axis=-1).reshape(-1, 2))


def _phase(cycle: LimitCycle, xs: Float[Array, "n 2"], t_end: float):
    return jax.jit(jax.vmap(lambda x: asymptotic_phase(cycle, x, t_end=t_end)))(xs)


def _gap(a, b) -> np.ndarray:
    """The unsigned shortest arc in turns."""
    return np.abs(phase_difference(a, b))


# ---------------------------------------------------------------------- 1. wraps --
def _floor_wrap(x: float) -> float:
    """The oracle for `wrap_phase`: `x` less its floor."""
    return x - math.floor(x)


def _floor_difference(a: float, b: float) -> float:
    """The oracle for `phase_difference`: the floor wrap of ``a - b``, less 1 above
    one half."""
    r = _floor_wrap(a - b)
    return r - 1 if r > 0.5 else r


def test_wrap_phase_and_phase_difference_equal_the_floor_wrap():
    """`wrap_phase` equals ``x - math.floor(x)`` and `phase_difference` equals that
    wrap of ``a - b`` less 1 above one half, bit for bit, on multiples of $1/n$ and on
    random phases, for Python floats, NumPy and JAX arrays, under ``jit`` and under
    ``vmap``; a negative phase within half an ulp of 0 wraps to 0, half a turn maps to
    $+\\tfrac12$, and the derivative of the difference is 1 away from the seam. A JAX
    array in either argument gives a JAX array, and NumPy arrays or Python floats give
    a NumPy array; a phase array and a scalar offset broadcast."""
    rng = np.random.default_rng(0)
    phases = [k / n for n in (7, 64, 100) for k in range(-3 * n, 3 * n)]
    phases += rng.uniform(-1e3, 1e3, 1000).tolist()
    phases += [0.5, -0.5, 1.0, -1.0, 0.0]
    others = rng.uniform(-3.0, 3.0, len(phases)).tolist()
    others[-5:] = [0.0, 0.0, 0.5, -0.5, 0.5]
    wrap_expected = np.array([_floor_wrap(x) for x in phases], dtype=np.float64)
    difference_expected = np.array(
        [_floor_difference(a, b) for a, b in zip(phases, others, strict=True)],
        dtype=np.float64,
    )
    a, b = jnp.asarray(phases), jnp.asarray(others)
    wraps = {
        "jax": wrap_phase(a),
        "jit": jax.jit(wrap_phase)(a),
        "vmap": jax.vmap(wrap_phase)(a),
        "numpy": wrap_phase(np.asarray(phases)),
        "scalars": np.array([wrap_phase(x) for x in phases]),
    }
    differences = {
        "jax": phase_difference(a, b),
        "jit": jax.jit(phase_difference)(a, b),
        "vmap": jax.vmap(phase_difference)(a, b),
        "numpy": phase_difference(np.asarray(phases), np.asarray(others)),
        "scalars": np.array(
            [phase_difference(x, y) for x, y in zip(phases, others, strict=True)]
        ),
    }
    for name, value in wraps.items():
        assert np.array_equal(np.asarray(value), wrap_expected), f"wrap {name}"
    for name, value in differences.items():
        assert np.array_equal(np.asarray(value), difference_expected), f"diff {name}"
    for got in (wraps, differences):
        assert isinstance(got["numpy"], np.ndarray)
        assert isinstance(got["jax"], jax.Array)
    for value in (wrap_phase(0.3), phase_difference(0.3, 0.1)):
        assert isinstance(value, np.ndarray) and value.shape == ()
    assert isinstance(phase_difference(jnp.asarray(0.3), 0.1), jax.Array)
    assert phase_difference(jnp.linspace(0, 1, 5, endpoint=False), 0.7).shape == (5,)
    assert float(wrap_phase(-1e-20)) == 0.0
    assert float(wrap_phase(jnp.asarray(-1e-20))) == 0.0
    assert float(phase_difference(0.5, 0.0)) == 0.5
    assert float(jax.grad(phase_difference)(0.3, 0.1)) == 1.0


# ------------------------------------------------------- 2. nearest_cycle_time --
@pytest.fixture(scope="module")
def hopf_cycle() -> LimitCycle:
    """Hopf's unit circle, counterclockwise at angular rate 2, phase 0 at ``(1, 0)``."""
    return _cycle(HopfNormalForm(a=1.0, w=2.0, **INTEGRATION), [0.3, 0.1])


def test_nearest_cycle_time_finds_the_radial_projection(hopf_cycle):
    """Under `vmap`, for points on both sides of the circle and between samples, so
    that the Newton steps in time are traced and of either sign,
    `nearest_cycle_time` returns the radial projection, at the time that is its angle
    as a fraction of the period, and reports convergence."""
    angles = np.linspace(-np.pi, np.pi, 13, endpoint=False) + 1e-3
    xs = _points([0.5, 1.0, 1.7], angles)
    t, point, converged = jax.vmap(lambda y: nearest_cycle_time(hopf_cycle, y))(xs)
    on_circle = np.asarray(xs) / np.linalg.norm(np.asarray(xs), axis=1, keepdims=True)
    assert_close(point, on_circle, atol=TOL["limit_cycle"])
    expected = wrap_phase(np.arctan2(on_circle[:, 1], on_circle[:, 0]) / (2 * np.pi))
    period = float(hopf_cycle.period)
    assert _gap(np.asarray(t) / period, expected).max() < TOL["limit_cycle"]
    assert np.all(np.asarray(converged))


def test_find_equilibrium_finds_the_normal_forms_origin(normal_form_cycle):
    """From a guess off the origin, under `jit`, `find_equilibrium` returns the origin
    of the normal form and reports convergence; from a guess on the cycle it still
    converges, since Newton on the field has no other root to find."""
    ode = normal_form_cycle.ode
    x, converged = jax.jit(find_equilibrium)(ode, jnp.array([0.3, -0.2]))
    assert_close(x, jnp.zeros(2), atol=TOL["limit_cycle"])
    assert bool(converged)


def test_align_phase_at_section_is_the_reference_origins_angle_in_the_models_phase():
    """For a model conjugate to the cycle's own normal form by the identity, with the
    origin moved off ``(1, 0)``, `align_phase_at_section` returns the polar angle of
    ``x0s[0]``, which is the normal form's own phase there: the polar angle over $2\\pi$
    for the counterclockwise form and its negative, wrapped, for the clockwise one. The
    sense is $+1$ for both, since a conjugacy model's phase increases with time whatever
    the orientation of its form (ADR-0020 decision 1)."""
    for form in (HopfNormalForm(a=1.0, w=2.0), HopfNormalForm(a=1.0, w=-2.0)):
        cycle = _cycle(form, [0.3, 0.1])
        cycle = reanchor(cycle, jnp.array([0.2, 0.9]))
        model = ConjugateLatentDynamics(
            form, BiLipschitzLinear(dim=2, max_lipschitz=2.0, key=jax.random.key(0))
        )
        fit = align_phase_at_section(model, cycle)
        offset, sense = fit.offset, fit.orientation
        x0 = np.asarray(cycle.x0s[0])
        angle = np.arctan2(x0[1], x0[0])
        expected = wrap_phase(np.sign(float(form.w)) * angle / (2 * np.pi))
        assert _gap(offset, expected).max() < TOL["limit_cycle"]
        assert float(sense) == 1.0


# -------------------------------------------------------- 3. asymptotic_phase --
def test_asymptotic_phase_is_the_closed_form_phase(normal_form_cycle):
    """On an annulus from 0.3 to 2.5 times the cycle radius, the asymptotic phase
    differs from the normal form's closed-form phase by one constant: phase 0 is at
    ``(1, 0)``, where the closed form is 0 too."""
    ode = normal_form_cycle.ode
    xs = _points([0.3, 0.7, 1.0, 1.6, 2.5], np.linspace(-np.pi, np.pi, 16))
    result = _phase(normal_form_cycle, xs, PHASE_T_END["normal_forms"])
    closed_form = jax.vmap(ode.phase)(xs)
    offset = float(ode.phase(jnp.array([1.0, 0.0])))
    assert _gap(result.phase, closed_form - offset).max() < TOL["phase"]
    assert np.asarray(result.discrepancy).max() < TOL["phase"]
    assert np.asarray(result.distance).max() < TOL["phase"]


def test_asymptotic_phase_on_the_cycle_is_t_over_T(normal_form_cycle):
    """At the cycle point reached a time $t$ after phase 0, the phase is
    $t/T$."""
    times, points = normal_form_cycle.sample(16)
    result = _phase(normal_form_cycle, points, PHASE_T_END["normal_forms"])
    expected = np.asarray(times) / float(normal_form_cycle.period)
    assert _gap(result.phase, expected).max() < TOL["phase"]


@settings(max_examples=10, deadline=None)
@given(
    radius=st.floats(0.3, 2.5),
    angle=st.floats(-np.pi, np.pi),
    s=st.floats(0.0, 10.0),
)
def test_asymptotic_phase_advances_with_the_flow(hopf_cycle, radius, angle, s):
    """$\\Theta(\\Phi_s x) = \\Theta(x) + s/T$ on Hopf's basin."""
    x = jnp.array([radius * np.cos(angle), radius * np.sin(angle)])
    y = hopf_cycle.ode.flow_to(s, x, config=hopf_cycle.config)
    t_end = PHASE_T_END["normal_forms"]
    a, b = _phase(hopf_cycle, jnp.stack([x, y]), t_end).phase
    advance = s / float(hopf_cycle.period)
    assert _gap(b - a, advance).max() < TOL["phase"]


@pytest.mark.protects(
    "a cycle found in reverse time would return the phase of the reversed flow"
)
def test_asymptotic_phase_refuses_a_repelling_cycle(hopf_cycle):
    """A cycle found in reverse time is repelling, and its phase is refused."""
    with pytest.raises(ValueError, match="attracting"):
        asymptotic_phase(
            copy.replace(hopf_cycle, reverse_time=True), jnp.ones(2), t_end=1.0
        )


# ------------------------------------------------------------- 4. phase_at_points --
def test_phase_at_points_orients_the_field_and_masks_the_equilibrium(hopf_cycle):
    """``field[i, j]`` is the phase at ``(xs[j], ys[i])``; the equilibrium at the
    origin, whose orbit never reaches the cycle, is the one masked point, with
    ``nan`` in the field and its diagnostics returned."""
    xs, ys = jnp.linspace(-1.5, 1.5, 5), jnp.linspace(-1.0, 1.0, 3)
    t_end = PHASE_T_END["normal_forms"]
    mask, result = phase_at_points(
        hopf_cycle, jnp.stack(jnp.meshgrid(xs, ys), axis=-1), t_end=t_end, batch_size=4
    )
    field = jnp.where(mask, result.phase, jnp.nan)
    assert field.shape == mask.shape == result.phase.shape == (3, 5)
    expected = np.ones((3, 5), dtype=bool)
    expected[1, 2] = False
    np.testing.assert_array_equal(np.asarray(mask), expected)
    assert np.isnan(field[1, 2]) and float(result.distance[1, 2]) > 0.5
    one = asymptotic_phase(hopf_cycle, jnp.array([xs[4], ys[0]]), t_end=t_end)
    assert_close(field[0, 4], one.phase, atol=TOL["jit_eager"])


@pytest.mark.protects("in float32 the grid would return wrong phases without warning")
def test_phase_at_points_refuses_float32(hopf_cycle):
    """`phase_at_points` raises `RuntimeError` when float64 is off."""
    with jax.enable_x64(False), pytest.raises(RuntimeError, match="float64"):
        phase_at_points(hopf_cycle, jnp.zeros(2), t_end=1.0)


# ------------------------------------------------------------ 5. FitzHugh–Nagumo --
@pytest.mark.slow
@pytest.mark.parametrize("k", [26, 51, 100])
def test_fitzhugh_nagumo_phase_on_the_coworkers_isochrons(k):
    """The points of the coworker's isochron file `k` within `GOLDEN_NEAR_CYCLE` of the
    cycle carry its phase. Farther out, near the source, a stored point's position
    error times the steep phase gradient there exceeds a radian; direct integration
    over five periods confirms the phase computed here, not the stored one."""
    ode = FitzhughNagumo()
    cycle = reanchor(
        find_limit_cycle(ode, jnp.array([1.0, 0.5]), t_settle=50.0), FHN_ANCHOR
    )
    _, samples = cycle.sample(4096)
    _, points = golden_isochron(k)
    distance = np.linalg.norm(points[:, None] - np.asarray(samples)[None], axis=2).min(
        1
    )
    near = jnp.asarray(points[distance < GOLDEN_NEAR_CYCLE])
    assert near.shape[0] >= 10
    result = _phase(cycle, near, PHASE_T_END["fitzhugh_nagumo"])
    assert _gap(result.phase, golden_phase(k)).max() < TOL["golden_phase"]


def test_batched_section(hopf_cycle) -> None:
    """Temporal order selects opposite hits, with missing and stationary lanes."""
    from types import SimpleNamespace

    from deep_isochron.analysis.model import align_phase_at_section

    def fit(sign, height):
        cycle = hopf_cycle
        model = SimpleNamespace(
            phase_direction=lambda: sign,
            cycle_point=lambda t: (
                cycle.section.point
                + cycle.section.normal * (jnp.sin(2 * jnp.pi * t) - height)
            ),
        )
        return align_phase_at_section(model, cycle, n_samples=16).offset

    offsets = jax.jit(jax.vmap(fit))(
        jnp.array([1.0, -1.0, 0.0, 1.0]), jnp.array([0.0, 0.0, 0.0, 2.0])
    )
    np.testing.assert_allclose(offsets, [0.0, 0.5, jnp.nan, jnp.nan])
