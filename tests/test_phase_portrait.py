"""The numbers that the animations of ``plotting.phase_portrait`` compute on the normal
form of the talk, one smoke test per animation, and the two basin checks.

The phase shift that `animate_kick` labels is pinned against an independent oracle: the
polar angle of each kicked copy twelve periods after the kick, when the kick has relaxed
onto the cycle. The points of `animate_isochron_sync` are pinned by their closed-form
phase at every frame, the seeded phase at the start included. The bands that
`animate_phase_field` paints after each backward step are pinned by the isostable
coordinate and the panel's known Floquet multiplier e^{-1}.

Each animation is saved as a GIF at its smallest frame count and inspected no further.
`animate_kick` refuses a kick that leaves the basin and `animate_isochron_sync` a seed
outside it, since the phase there is meaningless. The figure tests run under the
project style, as the notebooks do.
"""

import copy
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from deep_isochron.plotting import (
    animate_isochron_sync,
    animate_kick,
    animate_phase_field,
    configure_rcparams,
    PortraitStyle,
)
from deep_isochron.plotting.phase_portrait.drawing import _SAMPLES_PER_FRAME
from deep_isochron.plotting.phase_portrait.field import _FIELD_RESOLUTION, _field_scene
from deep_isochron.plotting.phase_portrait.kick import _kick_scene
from deep_isochron.plotting.phase_portrait.sync import _sync_scene
from deep_isochron.systems.normal_forms import BautinNormalForm, WinfreeNormalForm
from deep_isochron.utils.numerics import phase_difference
from jaxtyping import Float
from matplotlib.animation import PillowWriter

from .helpers import TOL


# Panel 2 of the contact sheet: T = 1 and μ = e^{-1} = 0.37, so a kick relaxes visibly
PANEL_2 = BautinNormalForm(a=1 / 3, b=0.5, w=2 * np.pi, w0=2 * np.pi - 2 / 3)
# Winfree's model with the paper's hole: the disk r <= 0.25 is outside the basin
WINFREE_HOLE = WinfreeNormalForm(a=0.25, w=-0.5)
KICKS = np.array([[0.75, 0.0], [-0.75, 0.0]])
"""The default scene of the talk: a kick to the right and one to the left."""
PHASES = np.array([0.0, 0.5])
RADII = np.linspace(0.5, 1.6, 5)
"""The default scene of the synchrony slide: five points on each of two isochrons."""
SMOKE_STYLE = copy.replace(
    PortraitStyle(),
    frames_per_period=1,
    fps=1,
    pause_seconds=0.0,
    hold_seconds=0.0,
    dpi=20,
)
"""The project style at the fewest frames and pixels, for the smoke tests: one frame
per period, no pause or hold, and 20 dots per inch."""


def test_kick_phase_shift_matches_relaxed_angles():
    """Twelve periods after the kick, the signed difference of polar angles between
    each copy and the reference, in turns, is the phase shift of the scene."""
    n_periods = 13
    scene = _kick_scene(
        PANEL_2,
        kick_phase=0.83,
        kicks=KICKS,
        n_periods=n_periods,
        frames_per_period=20,
    )
    final = np.asarray(scene.trajectories[:, -1])
    angles = np.arctan2(final[:, 1], final[:, 0]) / (2 * np.pi)
    relaxed = phase_difference(angles[1:], angles[0])
    np.testing.assert_allclose(
        np.asarray(scene.phase_shifts), relaxed, rtol=0.0, atol=TOL["relaxed_phase"]
    )


def test_animate_kick_saves_a_gif(tmp_path: Path):
    """`animate_kick` saves the default kicks over two periods, the fewest it accepts,
    as a GIF."""
    with matplotlib.rc_context():
        configure_rcparams()
        animation = animate_kick(
            PANEL_2, kick_phase=0.83, kicks=KICKS, n_periods=2, style=SMOKE_STYLE
        )
        animation.save(
            tmp_path / "kick.gif",
            writer=PillowWriter(fps=SMOKE_STYLE.fps),
            dpi=SMOKE_STYLE.dpi,
        )
        plt.close("all")


@pytest.mark.protects("a kick outside the basin would give a meaningless phase shift")
def test_animate_kick_refuses_a_kick_outside_the_basin():
    """A kick into the hole of Winfree's model, outside the basin, raises `ValueError`
    naming the kick, since its phase shift would be meaningless."""
    with pytest.raises(ValueError, match=r"kicks \[1\]"):
        animate_kick(
            WINFREE_HOLE,
            kick_phase=0.0,
            kicks=np.array([[0.1, 0.0], [-0.9, 0.0]]),
            n_periods=4,
        )


def test_sync_points_advance_one_turn_per_period():
    """At every frame, the start included, the closed-form phase of every flowed point
    is `(θ₀ + t/T) mod 1`."""
    frames_per_period = 20
    n_periods = 2
    scene = _sync_scene(
        PANEL_2,
        phases=PHASES,
        radii=RADII,
        n_periods=n_periods,
        frames_per_period=frames_per_period,
    )
    frames = scene.trajectories[:, :, ::_SAMPLES_PER_FRAME]
    phases = np.asarray(jax.vmap(jax.vmap(jax.vmap(PANEL_2.phase)))(frames))
    elapsed = np.arange(n_periods * frames_per_period + 1) / frames_per_period
    expected = (PHASES[:, None] + elapsed[None]) % 1.0
    np.testing.assert_allclose(
        phase_difference(phases, expected[:, None]),
        0.0,
        rtol=0.0,
        atol=TOL["closed_form"],
    )


def test_animate_isochron_sync_saves_a_gif(tmp_path: Path):
    """`animate_isochron_sync` saves the default scene over one period, the fewest it
    accepts, as a GIF."""
    with matplotlib.rc_context():
        configure_rcparams()
        animation = animate_isochron_sync(
            PANEL_2, phases=PHASES, radii=RADII, n_periods=1, style=SMOKE_STYLE
        )
        animation.save(
            tmp_path / "sync.gif",
            writer=PillowWriter(fps=SMOKE_STYLE.fps),
            dpi=SMOKE_STYLE.dpi,
        )
        plt.close("all")


@pytest.mark.protects("seeds outside the basin would be drawn off their isochron")
def test_animate_isochron_sync_refuses_a_seed_outside_the_basin():
    """Seeds at radius 0.1 in the hole of Winfree's model, outside the basin, raise
    `ValueError` naming the phase and the radius of each, since they would be drawn off
    their isochron."""
    with pytest.raises(ValueError, match=r"\(0\.0, 0\.1\), \(0\.5, 0\.1\)"):
        animate_isochron_sync(
            WINFREE_HOLE, phases=PHASES, radii=np.array([0.1, 1.0]), n_periods=5
        )


def _field_grid() -> Float[np.ndarray, " n"]:
    """The grid of each axis that `animate_phase_field` paints in the default style."""
    box = PortraitStyle().box
    return np.linspace(-box, box, _FIELD_RESOLUTION)


def test_field_scene_step_masks_match_the_closed_form():
    """After each backward step n the painted band is `|Ψ| ≤ tolerance · e^n` pixel for
    pixel, since the panel's Floquet multiplier is e^{-1}; Ψ is the closed-form
    amplitude coordinate of each grid point."""
    tolerance, n_periods = 0.05, 6
    grid = _field_grid()
    scene = _field_scene(PANEL_2, tolerance=tolerance, n_periods=n_periods, grid=grid)
    xs, ys = np.meshgrid(grid, grid)
    points = jnp.asarray(np.stack((xs.ravel(), ys.ravel()), axis=1))
    _, psi = np.asarray(jax.vmap(PANEL_2.to_phase_amplitude)(points)).T
    psi = psi.reshape(xs.shape)
    for n in range(n_periods + 1):
        expected = np.abs(psi) <= tolerance * np.exp(n)
        np.testing.assert_array_equal(np.asarray(scene.step_mask(n)), expected)


def test_animate_phase_field_saves_a_gif(tmp_path: Path):
    """`animate_phase_field` saves one backward step, the fewest it accepts, as a
    GIF."""
    with matplotlib.rc_context():
        configure_rcparams()
        animation = animate_phase_field(
            PANEL_2, tolerance=0.05, n_periods=1, style=SMOKE_STYLE
        )
        animation.save(
            tmp_path / "field.gif",
            writer=PillowWriter(fps=SMOKE_STYLE.fps),
            dpi=SMOKE_STYLE.dpi,
        )
        plt.close("all")
