"""The numbers that the animations of ``plotting.phase_portrait`` compute on the normal
form of the talk, one smoke test per animation, and the two basin checks.

The phase shift that `animate_kick` labels is pinned against an independent oracle: the
polar angle of each kicked copy twelve periods after the kick, when the kick has relaxed
onto the cycle. The points of `animate_isochron_sync` are pinned by the closed-form
phase, which equals the phase of the group's drawn isochron at every frame, the seeded
phase at the start included, and its φ labels by their distance from the foreground
curves. The bands that `animate_phase_field` paints are pinned by the isostable
coordinate, the panel's known Floquet multiplier e^{-1} and the closed-form phase.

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
from deep_isochron.plotting.phase_portrait.drawing import (
    _SAMPLES_PER_FRAME,
    _TEXT_BOX_PAD,
)
from deep_isochron.plotting.phase_portrait.field import _FIELD_RESOLUTION, _field_scene
from deep_isochron.plotting.phase_portrait.kick import _kick_scene
from deep_isochron.plotting.phase_portrait.labels import _MIN_LABEL_CLEARANCE_PX
from deep_isochron.plotting.phase_portrait.sync import _INNER_RADIUS, _sync_scene
from deep_isochron.systems.normal_forms import BautinNormalForm, WinfreeNormalForm
from deep_isochron.utils.numerics import phase_difference
from jaxtyping import Float
from matplotlib.animation import PillowWriter
from matplotlib.transforms import Bbox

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


def test_sync_points_stay_on_their_moving_isochron():
    """At every frame, the start included, the closed-form phase of every point is
    `(θ₀ + t/T) mod 1`, and so is the phase of its group's drawn isochron."""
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
        phase_difference(np.asarray(scene.isochron_phases), expected),
        0.0,
        rtol=0.0,
        atol=TOL["closed_form"],
    )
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


def _box_gap(box: Bbox, points: Float[np.ndarray, "k 2"]) -> Float[np.ndarray, " k"]:
    """The distance in pixels from each display point of `points` to the box `box`,
    zero for a point inside it."""
    dx = np.maximum(np.maximum(box.x0 - points[:, 0], points[:, 0] - box.x1), 0.0)
    dy = np.maximum(np.maximum(box.y0 - points[:, 1], points[:, 1] - box.y1), 0.0)
    return np.hypot(dx, dy)


def test_sync_labels_clear_the_foreground():
    """In the final hold of the default scene under the project style, each φ label's
    white box lies inside the phase plane, touches neither the clock's box nor the
    other label's, and keeps `_MIN_LABEL_CLEARANCE_PX` from the foreground: the cycle
    and the two seeded isochrons sampled densely from the closed form, and the point
    markers, each measured with its drawn width."""
    style = PortraitStyle()
    n_periods = 5
    with matplotlib.rc_context():
        configure_rcparams()
        animation = animate_isochron_sync(
            PANEL_2, phases=PHASES, radii=RADII, n_periods=n_periods, style=style
        )
        fig = plt.gcf()  # the figure that animate_isochron_sync has just created
        # a canvas draw would otherwise start the animation and redraw its first frame
        fig.canvas.mpl_disconnect(animation._first_draw_id)
        animation._func((n_periods * style.frames_per_period, True))
        fig.canvas.draw()
        plane = fig.axes[0]
        pad = _TEXT_BOX_PAD * style.dpi / 72
        px = style.dpi / 72  # pixels per point
        labels = [
            t.get_window_extent().padded(pad)
            for t in plane.texts
            if t.get_zorder() == 6
        ]
        (clock,) = [
            t.get_window_extent().padded(pad)
            for t in plane.texts
            if t.get_zorder() == 10
        ]
        to_display = plane.transData.transform
        cycle = to_display(
            np.asarray(PANEL_2.limit_cycle(jnp.linspace(0.0, 1.0, 20000)))
        )
        radii = jnp.linspace(_INNER_RADIUS, style.box * np.sqrt(2), 200000)
        isochrons = [
            to_display(np.asarray(PANEL_2.isochron(phase, radii))) for phase in PHASES
        ]
        markers = to_display(
            np.concatenate(
                [line.get_xydata() for line in plane.lines if line.get_zorder() == 5]
            )
        )
        plane_box = plane.get_window_extent()
        plt.close("all")
    assert len(labels) == len(PHASES)
    for i, box in enumerate(labels):
        assert plane_box.x0 <= box.x0 and box.x1 <= plane_box.x1
        assert plane_box.y0 <= box.y0 and box.y1 <= plane_box.y1
        assert not box.overlaps(clock)
        assert not any(box.overlaps(other) for j, other in enumerate(labels) if j != i)
        clearance = min(
            float(_box_gap(box, cycle).min()) - style.cycle_width * px / 2,
            *(
                float(_box_gap(box, c).min()) - style.trace_width * px / 2
                for c in isochrons
            ),
            float(_box_gap(box, markers).min()) - style.point_size * px / 2,
        )
        assert clearance >= _MIN_LABEL_CLEARANCE_PX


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


def test_field_scene_masks_match_the_closed_form():
    """After each backward step n the painted band is `|Ψ| ≤ tolerance · e^n` pixel for
    pixel, since the panel's Floquet multiplier is e^{-1}, and the lap-1 band with the
    point at each clock phase c of a lap is `(|Ψ| ≤ tolerance) & (Θ ≤ c)`; Θ and Ψ are
    the closed-form phase–amplitude coordinates of each grid point."""
    tolerance, n_periods = 0.05, 6
    grid = _field_grid()
    scene = _field_scene(PANEL_2, tolerance=tolerance, n_periods=n_periods, grid=grid)
    xs, ys = np.meshgrid(grid, grid)
    points = jnp.asarray(np.stack((xs.ravel(), ys.ravel()), axis=1))
    theta, psi = np.asarray(jax.vmap(PANEL_2.to_phase_amplitude)(points)).T
    theta, psi = theta.reshape(xs.shape), psi.reshape(xs.shape)
    for n in range(n_periods + 1):
        expected = np.abs(psi) <= tolerance * np.exp(n)
        np.testing.assert_array_equal(np.asarray(scene.step_mask(n)), expected)
    frames_per_period = PortraitStyle().frames_per_period
    for j in range(1, frames_per_period + 1):
        clock = j / frames_per_period
        np.testing.assert_array_equal(
            np.asarray(scene.lap_mask(clock)),
            (np.abs(psi) <= tolerance) & (theta <= clock),
            err_msg=f"clock {clock}",
        )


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
