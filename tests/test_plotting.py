"""The numbers that the plotting code computes, and one smoke test per public figure
function, which calls it and inspects nothing: the figures are judged by eye.

The figures of ``plotting.isochrons`` build on a hand-made foliation of Hopf's cycle
and a model conjugate to the same normal form by the identity, so the isochron gaps and
the matched distance they report are at round-off; ``Isochron.log_polar`` and
``hairpins`` are pinned against a radial isochron and a bent curve.

The data half of ``plotting.deformation`` is pinned by laws: a sheet mapped by the
identity is itself, the area and anisotropy metrics of a linear map are the logarithms
of its determinant and condition number by NumPy's SVD of the matrix, those of a
reflection are zero, the stages and stage maps of a two-layer model end at the model's
own map in both directions, the reversed stage sequence is the forward one played
backward, and the limits are the padded union box. ``plotting.scales.clipped_norm`` and
``factor_ticks`` are pinned on hand-made values with literal ends, and
``SheetStyle.tint`` by a hand-blended color.

The hand-set layers of ``plotting.schematic_layers`` are pinned by the affine layer's
spacing per column, the spline's band and pinch and its band moving with $x_1$, the
trajectories by fitting the box, and the linear layer by NumPy's SVD of its matrix.
"""

import colorcet as cc
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from deep_isochron.data import TimeSeriesDataSource
from deep_isochron.model import ConjugateLatentDynamics
from deep_isochron.model.invertible import (
    BiLipschitzLinear,
    CouplingFlow,
    MonotonicRQSpline,
    SequentialINN,
)
from deep_isochron.plotting import (
    draw_data,
    draw_latent_initial,
    draw_latent_trajectories,
    draw_prediction,
    plot_coupling_warps,
    plot_inn_stack,
    plot_isochron_hairpins,
    plot_isochron_match,
    plot_phase_comparison,
    plot_phase_field,
    plot_source_trajectories,
    resolve_colors,
    schematic_affine_coupling,
    schematic_linear,
    schematic_spline_coupling,
    schematic_trajectories,
)
from deep_isochron.plotting.deformation import (
    animate_deformation,
    ANISOTROPY,
    AREA,
    plot_deformation,
    plot_deformation_strip,
    Sheet,
    sheet_limits,
    SheetConfig,
    SheetStyle,
    stage_labels,
    stage_maps,
    stage_sheets,
)
from deep_isochron.plotting.deformation.sheet import _stage_sequence
from deep_isochron.plotting.scales import clipped_norm, factor_ticks
from hypothesis import example, given
from jaxtyping import Array, Float
from matplotlib.animation import PillowWriter
from matplotlib.colors import Normalize

from .helpers import hand_foliation, HAND_FOLIATION_FORM, TOL
from .strategies import perturb, planar_matrices


matplotlib.use("Agg")


@pytest.fixture(scope="module")
def foliation():
    """`hand_foliation`, once per module."""
    return hand_foliation()


@pytest.fixture(scope="module")
def model():
    """The conjugacy model of the foliation's normal form through an identity
    bijection: its phase is the normal form's."""
    return ConjugateLatentDynamics(
        HAND_FOLIATION_FORM,
        BiLipschitzLinear(dim=2, max_lipschitz=2.0, key=jax.random.key(0)),
    )


@pytest.fixture(scope="module")
def field():
    """The normal form's phase on a 12×12 grid over ``[-2, 2]²``, ``nan`` within 0.2
    of the origin: ``(xs, ys, field)``."""
    xs = ys = np.linspace(-2.0, 2.0, 12)
    grid = jnp.asarray(np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2))
    phase = np.asarray(jax.vmap(HAND_FOLIATION_FORM.phase)(grid)).reshape(12, 12)
    masked = np.hypot(*np.meshgrid(xs, ys)) < 0.2
    return xs, ys, np.where(masked, np.nan, phase)


def test_plot_phase_field_smoke(field, foliation):
    """`plot_phase_field` draws the phase field with the cycle and every isochron."""
    xs, ys, phase = field
    fig, ax = plt.subplots()
    plot_phase_field(ax, xs, ys, phase, foliation.cycle, foliation.isochrons, every=1)
    plt.close(fig)


def test_phase_comparison_isochron_gaps_of_the_identity_model(field, foliation, model):
    """For the identity model every isochron is a level set of the model's phase: the
    gaps of the two isochrons are at round-off."""
    xs, ys, phase = field
    fig, result = plot_phase_comparison(
        xs, ys, phase, foliation.cycle, model, foliation.isochrons, name="hopf"
    )
    assert result.isochron_gaps.shape == (2,) and result.isochron_gaps.max() < 1e-9
    plt.close(fig)


def test_isochron_match_gaps_of_the_identity_model(foliation, model):
    """The figure draws without a model, and with the identity model the gaps between
    the learned and the reference isochrons are at round-off."""
    fig, _ = plot_isochron_match(foliation)
    plt.close(fig)
    fig, gaps = plot_isochron_match(foliation, model)
    assert gaps.max() < 1e-9
    plt.close(fig)


def test_isochron_hairpins_matches_the_identity_model(foliation, model):
    """The identity model's matched distance to the chosen isochron is at round-off."""
    fig, match = plot_isochron_hairpins(foliation, model, index=1, name="hopf")
    assert match.matched_distance.max() < 1e-9
    plt.close(fig)


def test_isochron_log_polar_and_hairpins(foliation):
    """A radial isochron has constant angle about the origin and no hairpins; a curve
    that reverses its angle by a quarter turn has one."""
    iso = foliation.isochrons[1]
    log_r, turns = iso.log_polar(np.zeros(2))
    assert np.allclose(np.diff(turns), 0.0)
    assert np.allclose(10**log_r, np.hypot(*iso.points.T))
    assert iso.hairpins(np.zeros(2)).size == 0
    angles = np.concatenate(
        [np.linspace(0, np.pi / 2, 20), np.linspace(np.pi / 2, 0, 20)[1:]]
    )
    bent = iso.__class__(
        phase=iso.phase,
        base_point=iso.base_point,
        points=np.column_stack([np.cos(angles), np.sin(angles)]),
        eta=np.zeros_like(angles),
        arclength=np.zeros_like(angles),
        stop=iso.stop,
    )
    assert list(bent.hairpins(np.zeros(2))) == [19]


@pytest.fixture(scope="module")
def trajectories() -> Float[np.ndarray, "2 50 2"]:
    """Two synthetic trajectories in $[-1, 1]^2$: a spiral arc and a straight
    segment."""
    t = np.linspace(0.0, 1.0, 50)
    spiral = 0.8 * t[:, None] * np.stack([np.cos(6 * t), np.sin(6 * t)], axis=-1)
    segment = np.stack([t - 0.5, 0.5 * t - 0.9], axis=-1)
    return np.stack([spiral, segment])


def test_plot_source_trajectories_smoke(trajectories: Float[np.ndarray, "2 50 2"]):
    """`plot_source_trajectories` draws a source of the two trajectories."""
    source = TimeSeriesDataSource(np.linspace(0.0, 1.0, 50), trajectories)
    fig = plot_source_trajectories(source)
    plt.close(fig)


@pytest.fixture(scope="module")
def square_sheet(trajectories: Float[np.ndarray, "2 50 2"]) -> Sheet:
    """A sheet of 8×8 cells on $[-1, 1]^2$ with the two trajectories and one extra
    curve of another length, an arc of 30 samples."""
    s = np.linspace(0.0, 2.0, 30)
    arc = 0.6 * np.stack([np.cos(s), np.sin(s)], axis=-1)
    return Sheet(
        (-1.0, -1.0, 1.0, 1.0),
        trajectories,
        curves=(arc,),
        config=SheetConfig(cells=8),
    )


@pytest.fixture(scope="module")
def layers() -> tuple[BiLipschitzLinear, CouplingFlow]:
    """The two layers of ``configs/model/conjugacy.yaml``, perturbed by `perturb` so
    that neither is the identity it is at initialization."""
    k_linear, k_coupling, k_perturb = jax.random.split(jax.random.key(3), 3)
    linear = BiLipschitzLinear(dim=2, max_lipschitz=2.0, key=k_linear)
    coupling = CouplingFlow(
        dim=2,
        bijection=MonotonicRQSpline(num_bins=9, xy_range=(-4.0, 4.0)),
        key=k_coupling,
    )
    k_a, k_b = jax.random.split(k_perturb)
    return perturb(linear, k_a), perturb(coupling, k_b)


def _assert_sheets_close(actual: Sheet, desired: Sheet, tol: float) -> None:
    """Every array leaf of `actual`, the extra curves included, within `tol` of the
    same leaf of `desired`, and the same config."""
    assert actual.config == desired.config
    actual_leaves, desired_leaves = jax.tree.leaves(actual), jax.tree.leaves(desired)
    assert len(actual_leaves) == len(desired_leaves)
    for index, (a, d) in enumerate(zip(actual_leaves, desired_leaves)):
        np.testing.assert_allclose(
            np.asarray(a), np.asarray(d), rtol=tol, atol=tol, err_msg=f"leaf {index}"
        )


def test_sheet_map_identity_is_the_sheet(square_sheet):
    """The identity maps every leaf of a sheet to itself exactly, the ragged extra
    curve included, and carries the config."""
    mapped = square_sheet.map(lambda x: x)
    assert len(mapped.curves) == 1
    _assert_sheets_close(mapped, square_sheet, 0.0)


@given(matrix=planar_matrices(bound=2.0, min_det=0.1))
@example(matrix=np.eye(2))
def test_area_and_anisotropy_of_a_linear_map(
    square_sheet, matrix: Float[np.ndarray, "2 2"]
):
    r"""Under $x \mapsto A x$ every cell has log area $\log \det A$ and log
    anisotropy $\log(\sigma_{\max} / \sigma_{\min})$, against NumPy's determinant and
    SVD of $A$, the identity among the matrices."""
    a = jnp.asarray(matrix)
    log_area = AREA.fn(lambda x: a @ x, square_sheet.centers)
    log_anisotropy = ANISOTROPY.fn(lambda x: a @ x, square_sheet.centers)
    singular = np.linalg.svd(matrix, compute_uv=False)
    tol = TOL["cell_metric_affine"]
    np.testing.assert_allclose(
        log_area, np.log(np.linalg.det(matrix)), rtol=0.0, atol=tol
    )
    np.testing.assert_allclose(
        log_anisotropy, np.log(singular[0] / singular[1]), rtol=0.0, atol=tol
    )


def test_area_and_anisotropy_of_a_reflection_are_zero(square_sheet):
    r"""The reflection $\operatorname{diag}(1, -1)$ reverses orientation and keeps every
    area and shape: log area 0 from $|\det J| = 1$, and log anisotropy 0."""
    reflection = jnp.diag(jnp.array([1.0, -1.0]))
    tol = TOL["cell_metric_affine"]
    for metric in (AREA, ANISOTROPY):
        values = metric.fn(lambda x: reflection @ x, square_sheet.centers)
        np.testing.assert_allclose(
            values, 0.0, rtol=0.0, atol=tol, err_msg=metric.label
        )


def test_stage_sheets_count_and_endpoints(square_sheet, layers):
    """In both directions: one sheet per layer plus the start, the start unchanged, and
    the last equal to the sheet mapped by the composed model, or by its inverse, which
    moves the sheet."""
    model = SequentialINN(layers)
    for inverse, whole in [(False, model), (True, model.inverse)]:
        stages = stage_sheets(layers, square_sheet, inverse=inverse)
        assert len(stages) == len(layers) + 1
        assert stages[0] is square_sheet
        _assert_sheets_close(stages[-1], square_sheet.map(whole), TOL["jit_eager"])
        assert not np.allclose(stages[-1].nodes, square_sheet.nodes)


def test_stage_maps_match_stage_sheets(square_sheet, layers):
    """In both directions, the sheet mapped by stage map `k` is stage sheet `k`, for
    every stage of a two-layer model."""
    for inverse in (False, True):
        maps = stage_maps(layers, inverse=inverse)
        stages = stage_sheets(layers, square_sheet, inverse=inverse)
        assert len(maps) == len(stages) == 3
        for k in range(3):
            _assert_sheets_close(square_sheet.map(maps[k]), stages[k], TOL["jit_eager"])


def test_stage_labels(layers):
    """The identity first, then each layer's class in the order applied, marked
    inverted when the stages run backward."""
    assert stage_labels(layers) == (
        "stage 0 / 2 — identity",
        "stage 1 / 2 — BiLipschitzLinear (layer 1)",
        "stage 2 / 2 — CouplingFlow (layer 2)",
    )
    assert stage_labels(layers, inverse=True) == (
        "stage 0 / 2 — identity",
        "stage 1 / 2 — CouplingFlow⁻¹ (layer 1)",
        "stage 2 / 2 — BiLipschitzLinear⁻¹ (layer 2)",
    )


def test_sheet_limits_pad_the_union(square_sheet):
    r"""A sheet and its translate by $(3, -1)$ span $[-1, 4] \times [-2, 1]$, padded by
    5 % of that extent on each side, as four floats."""
    shifted = square_sheet.map(lambda x: x + jnp.array([3.0, -1.0]))
    limits = sheet_limits([square_sheet, shifted])
    assert len(limits) == 4 and all(isinstance(v, float) for v in limits)
    np.testing.assert_allclose(
        limits,
        [-1.0 - 0.25, -2.0 - 0.15, 4.0 + 0.25, 1.0 + 0.15],
        rtol=0.0,
        atol=TOL["identity"],
    )


def test_sheet_limits_and_fill_values(square_sheet):
    """The undeformed sheet's limits without a pad are its box, and the fill values of
    an `arange` of cell values repeat each cell's value over its `4 × 4` sub-quads."""
    assert square_sheet.limits(0.0) == (-1.0, -1.0, 1.0, 1.0)
    values = np.arange(64.0).reshape(8, 8)
    fine = square_sheet.fill_values(values)
    assert fine.shape == (32, 32)
    np.testing.assert_array_equal(fine[0:4, 0:4], values[0, 0])


def test_clipped_norm_pools_zeros_and_widens_a_degenerate_range():
    """The zeros of the pool count: the magnitudes `0, 0, 0, 0, 1, 2, 3, 4` have the
    linearly interpolated 0.75 quantile 2.25 (3.25 without the zeros). A degenerate
    range is widened to a unit range: `(-1, 1)` and `(0, 1)` for all zeros, and
    `(c, c + 1)` for a constant `c` that is not symmetric."""
    zeros = np.zeros(4)
    spread = jnp.array([-4.0, 3.0, -2.0, 1.0])
    symmetric = clipped_norm([zeros, spread], 0.75, symmetric=True)
    np.testing.assert_allclose(
        (symmetric.vmin, symmetric.vmax), (-2.25, 2.25), rtol=0.0, atol=TOL["identity"]
    )
    assert symmetric.clip
    stretched = np.linspace(0.1, 1.5, 16).reshape(4, 4)
    sequential = clipped_norm(stretched, 1.0, symmetric=False)
    assert (sequential.vmin, sequential.vmax) == (0.1, 1.5) and sequential.clip
    all_zero_symmetric = clipped_norm(np.zeros((4, 4)), 0.98, symmetric=True)
    assert (all_zero_symmetric.vmin, all_zero_symmetric.vmax) == (-1.0, 1.0)
    all_zero = clipped_norm(np.zeros((4, 4)), 0.98, symmetric=False)
    assert (all_zero.vmin, all_zero.vmax) == (0.0, 1.0)
    constant = clipped_norm(np.full((4, 4), 0.25), 0.98, symmetric=False)
    assert (constant.vmin, constant.vmax) == (0.25, 1.25)


def test_plot_deformation_smoke(layers, trajectories):
    """`plot_deformation` draws the two-layer model at its default keywords."""
    fig = plot_deformation(layers, trajectories)
    plt.close(fig)


def test_factor_ticks_rule():
    """A wide range is ticked by the 1–3–10 series, a range with fewer than three of
    those by the 1–2–5 series, and a range with fewer than two of those by at least two
    located ticks inside it; each tick sits at its factor's logarithm, labeled by the
    factor after the given prefix."""
    ticks, labels = factor_ticks(Normalize(-2.5, 2.5), "×")
    assert labels == ("×0.1", "×0.3", "×1", "×3", "×10")
    np.testing.assert_allclose(
        ticks, np.log([0.1, 0.3, 1.0, 3.0, 10.0]), rtol=0.0, atol=TOL["identity"]
    )
    ticks, labels = factor_ticks(Normalize(-0.8, 0.8), "×")
    assert labels == ("×0.5", "×1", "×2")
    _, labels = factor_ticks(Normalize(-0.8, 0.8))
    assert labels == ("0.5", "1", "2")
    ticks, labels = factor_ticks(Normalize(-0.2, 0.2), "×")
    assert len(ticks) >= 2 and len(labels) == len(ticks)
    assert all(-0.2 <= t <= 0.2 for t in ticks)


def test_stage_sequence_reversed_is_the_forward_one_backward(square_sheet, layers):
    """Reversed, the forward stage sequence is the forward sheets in reverse order, leaf
    by leaf, with the inverted labels, and the area metric at its last stage, evaluated
    at the deformed sheet's centers, is the negated forward metric of the same cells:
    the log area factor of an inverse is the negative."""
    forward, forward_maps, _ = _stage_sequence(
        layers, square_sheet, inverse=False, reverse=False
    )
    sheets, maps, labels = _stage_sequence(
        layers, square_sheet, inverse=False, reverse=True
    )
    assert len(sheets) == len(forward) == len(labels) == len(layers) + 1
    for actual, desired in zip(sheets, stage_sheets(layers, square_sheet)[::-1]):
        for a, d in zip(jax.tree.leaves(actual), jax.tree.leaves(desired), strict=True):
            np.testing.assert_array_equal(a, d)
    assert labels == stage_labels(layers, inverse=True)
    n = len(layers)
    np.testing.assert_allclose(
        AREA.fn(maps[n], sheets[0].centers),
        -AREA.fn(forward_maps[n], square_sheet.centers),
        rtol=0.0,
        atol=TOL["cell_metric_affine"],
    )


def test_plot_deformation_strip_smoke(layers, trajectories):
    """`plot_deformation_strip` draws the stages of the two-layer model at its default
    keywords."""
    fig = plot_deformation_strip(layers, trajectories)
    plt.close(fig)


def test_animate_deformation_saves_a_gif(layers, trajectories, tmp_path):
    """`animate_deformation` saves the stages of a single layer, its smallest frame
    count, as a GIF."""
    animation = animate_deformation(layers[0], trajectories)
    animation.save(tmp_path / "flipbook.gif", writer=PillowWriter(fps=2))
    plt.close("all")


def test_sheet_style_tint_blends_over_white():
    """The blend of `SheetStyle.tint` at a colormap's low end is the hand-blended
    literal: a quarter of the color over three quarters of white."""
    two_colors = matplotlib.colors.ListedColormap([(0.2, 0.6, 1.0), (1.0, 1.0, 1.0)])
    np.testing.assert_allclose(
        SheetStyle(fill_alpha=0.25).tint(two_colors)(0.0),
        (0.8, 0.9, 1.0, 1.0),
        rtol=0.0,
        atol=TOL["identity"],
    )


def test_resolve_colors_forms():
    """One color is repeated, and a sequence and a listed colormap are cycled from their
    first entry."""
    n = 5
    for spec, first in [
        ("k", "k"),
        (("r", "g"), "r"),
        (cc.cm.glasbey_dark, cc.cm.glasbey_dark.colors[0]),
    ]:
        colors = resolve_colors(spec, n)
        assert len(colors) == n
        assert colors[0] == first


# --- schematic ---


@pytest.fixture(scope="module")
def schematic_inputs(
    model,
) -> tuple[
    Float[np.ndarray, "2 20 2"],
    Float[np.ndarray, "2 20 2"],
    Float[np.ndarray, "65 2"],
    Float[np.ndarray, " 2"],
]:
    """Two windows of the model from $(1.5, 0)$ and $(0, -1.2)$ over 20 times in
    $[0, 1]$: `(xt, yt, cycle_points, equilibrium)`, the cycle closed by repeating its
    first point."""
    ts = jnp.linspace(0, 1, 20)
    x0s = jnp.array([[1.5, 0.0], [0.0, -1.2]])
    xt, yt = jax.vmap(model, in_axes=(None, 0))(ts, x0s)
    cycle = np.asarray(
        HAND_FOLIATION_FORM.limit_cycle(jnp.linspace(0, 1, 64, endpoint=False))
    )
    cycle_points = np.vstack([cycle, cycle[:1]])
    return (
        np.asarray(xt),
        np.asarray(yt),
        cycle_points,
        np.asarray(model.equilibrium()),
    )


def test_schematic_drawers_smoke(schematic_inputs):
    """`draw_data`, `draw_latent_initial`, `draw_latent_trajectories` and
    `draw_prediction` each draw the two windows at the default style."""
    xt, yt, cycle_points, equilibrium = schematic_inputs
    fig, axes = plt.subplots(1, 4)
    draw_data(axes[0], xt, cycle_points, equilibrium)
    draw_latent_initial(axes[1], yt[:, 0], cycle_points)
    draw_latent_trajectories(axes[2], yt, cycle_points)
    draw_prediction(axes[3], xt, xt, cycle_points, equilibrium)
    plt.close(fig)


# --- schematic_layers ---


@pytest.fixture(scope="module")
def warp_layers() -> tuple[CouplingFlow, CouplingFlow]:
    """The hand-set affine and spline coupling layers at their defaults."""
    return schematic_affine_coupling(), schematic_spline_coupling()


def test_affine_coupling_keeps_uniform_spacing_per_column(warp_layers):
    """At $x_1 = -0.5, 0, 0.5$ the default affine layer maps equally spaced $x_2$ to
    equally spaced images, with a spacing that differs between the three columns; and
    the images of $x_2 = 0.5$ at $x_1 = -1, 0, 1$ are not collinear, so a line of
    constant $x_2$ bends."""
    affine, _ = warp_layers
    x2s = jnp.linspace(-1.0, 1.0, 9)
    spacings = []
    for x1 in (-0.5, 0.0, 0.5):
        points = jnp.stack([jnp.full_like(x2s, x1), x2s], axis=-1)
        differences = jnp.diff(jax.vmap(affine)(points)[:, 1])
        np.testing.assert_allclose(
            differences, differences[0], rtol=0, atol=TOL["closed_form"]
        )
        spacings.append(float(differences[0]))
    assert float(np.min(np.diff(np.sort(spacings)))) > 0.05
    line = jax.vmap(affine)(jnp.array([[-1.0, 0.5], [0.0, 0.5], [1.0, 0.5]]))
    first, second = line[1] - line[0], line[2] - line[0]
    assert abs(float(first[0] * second[1] - first[1] * second[0])) > 0.1


def _warp_slopes(
    spline: CouplingFlow, x1: float, x2s: Float[Array, " n"]
) -> Float[Array, " n"]:
    """The slopes of the spline's warp at `x1`, by autodiff, at `x2s`."""
    bijection = jax.tree.map(lambda a: a[0], spline.make_bijection(jnp.array([x1])))
    return jax.vmap(jax.grad(bijection))(x2s)


def test_spline_warp_has_a_band_and_a_pinch(warp_layers):
    """At the middle $x_1$ the default spline warp's largest slope exceeds 5, and its
    smallest slope inside the pinch, $x_2 \\in (0.5, 0.9)$, is below 0.3 and below
    half its slope at $x_2 = -0.6$, outside both features, so the pinch is a plateau
    and not the warp's gentle slope everywhere."""
    _, spline = warp_layers
    lo, hi = spline.template.xy_range
    x2s = jnp.linspace(lo, hi, 2001)
    x1 = 0.5 * (lo + hi)
    slopes = _warp_slopes(spline, x1, x2s)
    assert float(jnp.max(slopes)) > 5
    pinch = (x2s > 0.5) & (x2s < 0.9)
    flattest = float(jnp.min(jnp.where(pinch, slopes, jnp.inf)))
    assert flattest < 0.3
    assert flattest < 0.5 * float(_warp_slopes(spline, x1, jnp.array([-0.6]))[0])


def test_spline_band_moves_with_x1(warp_layers):
    """The $x_2$ of the default spline warp's largest slope at $x_1 = $ `lo` and at
    $x_1 = $ `hi` differ by at least 0.6 of the band center's travel, 0.8."""
    _, spline = warp_layers
    lo, hi = spline.template.xy_range
    x2s = jnp.linspace(lo, hi, 2001)
    steepest = [
        float(x2s[jnp.argmax(_warp_slopes(spline, x1, x2s))]) for x1 in (lo, hi)
    ]
    assert steepest[1] - steepest[0] >= 0.6 * 0.8


@pytest.mark.parametrize("box", [(-1.0, 1.0), (2.0, 5.0)])
def test_schematic_trajectories_fit_the_box(box):
    """The default trajectories lie strictly inside the box and span more than half
    its width."""
    trajectories = schematic_trajectories(box)
    lo, hi = box
    assert np.all((trajectories > lo) & (trajectories < hi))
    assert np.ptp(trajectories[..., 0]) > 0.5 * (hi - lo)


def test_schematic_linear_rotates_and_stretches():
    """The hand-set linear layer has a positive determinant, singular values (by
    NumPy's SVD) a factor above 1.5 apart, and a matrix that is not symmetric, so not a
    pure stretch."""
    layer = schematic_linear()
    weight = np.asarray(layer.weight)
    assert np.linalg.det(weight) > 0
    singular_values = np.linalg.svd(weight, compute_uv=False)
    assert singular_values[0] > 1.5 * singular_values[1]
    assert abs(weight[0, 1] - weight[1, 0]) > 0.1


# --- coupling_warp and inn_stack ---


@pytest.fixture(scope="module")
def warp_trajectories() -> Float[np.ndarray, "t q 2"]:
    """Three short schematic trajectories in the unit box."""
    return schematic_trajectories((-1.0, 1.0), n=3, samples=20)


def test_plot_coupling_warps_smoke(warp_layers, warp_trajectories):
    """`plot_coupling_warps` draws the hand-set affine and spline layers."""
    fig = plot_coupling_warps(*warp_layers, warp_trajectories)
    plt.close(fig)


def test_plot_inn_stack_smoke(warp_trajectories):
    """`plot_inn_stack` draws the hand-set linear and spline layers."""
    fig = plot_inn_stack(
        schematic_linear(), schematic_spline_coupling(), warp_trajectories
    )
    plt.close(fig)


def test_supplied_phase_calibration(field, foliation, model):
    """A deliberate eighth-turn bias survives plotting and the spatial reduction."""
    from deep_isochron.analysis.calibration import (
        fit_phase_alignment,
    )
    from deep_isochron.analysis.model import phase_field
    from deep_isochron.utils.numerics import phase_difference

    xs, ys, phase = field
    grid = jnp.stack(jnp.meshgrid(xs, ys), axis=-1)
    labels = jnp.arange(4.0) / 4
    fit, _ = fit_phase_alignment(labels + 0.125, labels)
    error = phase_difference(
        fit.to_reference(phase_field(model, grid).filled(jnp.nan)), jnp.asarray(phase)
    )
    fig, result = plot_phase_comparison(
        xs, ys, phase, foliation.cycle, model, foliation.isochrons, alignment=fit
    )
    plt.close(fig)
    np.testing.assert_allclose(result.isochron_gaps, 0.125)
    np.testing.assert_allclose(jnp.nanmean(error**2), 0.125**2)
