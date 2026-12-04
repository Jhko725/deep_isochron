"""The deformation figures: a domain | image pair, a strip of stages and a flipbook of a
planar bijection, each drawn from the bijection's layers and a batch of trajectories.

`plot_deformation`, `plot_deformation_strip` and `animate_deformation` take the layers
and the trajectories and default the rest: the box from the trajectories, the `AREA`
metric, a `SheetConfig` and a `SheetStyle`. Each builds the `Sheet`, maps it through the
stages, evaluates the metric from each stage's composed map at the cell centers and
pools the drawn stages, the identity stage 0 left out, into one `clipped_norm`, so
every panel of a figure shares one colorbar, ticked from the range by a 1–3–10 or
1–2–5 rule. With `inverse=True` each figure draws the pullback of a regular sheet in
the latent plane through the inverse layers, and with `reverse=True` it plays its
stages backward, from the deformed sheet to the regular one; the two combine.
`draw_sheet` draws one sheet on an axes, for a custom figure or a metric defined
outside the package, and `draw_trajectories` its trajectories alone; a `SheetStyle`
holds the drawing constants.

The design and its decisions are in `docs/changes/2026-10-30-deformation-plots.md`.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from jaxtyping import Array, Float
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, QuadMesh
from matplotlib.colors import Normalize
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Affine2D

from ...model.invertible import AbstractBijection
from ..scales import clipped_norm, factor_ticks
from ..style import add_colorbar, resolve_colors, set_limits
from .metrics import AREA, CellMetric
from .sheet import _padded_box, _stage_sequence, Sheet, sheet_limits, SheetConfig
from .style import SheetStyle


def draw_sheet(
    ax: Axes,
    sheet: Sheet,
    values: Float[np.ndarray, "c c"],
    norm: Normalize,
    metric: CellMetric,
    style: SheetStyle = SheetStyle(),
) -> QuadMesh:
    """Draw `sheet` on `ax` with its cells filled by `values` in the colormap of
    `metric`; every deformation figure calls it.

    From the bottom up: the fill, the mesh polylines, the circles, the extra curves
    (one gray line collection, without a halo), the trajectories with a white halo,
    and a black triangle at the start of each trajectory, pointing along its first
    segment in this panel's coordinates. The fill colors the sub-quads of
    `sheet.fill_nodes`, each cell's value repeated over its sub-quads.

    The fill is drawn opaque in `style.tint(metric.cmap)`, the colormap blended over
    white by `style.fill_alpha`.

    **Arguments:**

    - `ax`: The axes to draw on.
    - `sheet`: The sheet, in the domain or in the image of a map.
    - `values`: The value of each mesh cell, indexed `[iy, ix]`, such as
        `np.asarray(metric.fn(stage_maps(layers)[k], sheet.centers))`.
    - `norm`: The color range of `values`, such as a `clipped_norm`.
    - `metric`: The metric that `values` come from; its `cmap` colors the fill.
    - `style`: The drawing constants.

    **Returns:**

    The fill, for a colorbar.
    """
    fill_nodes = np.asarray(sheet.fill_nodes)
    fill = ax.pcolormesh(
        fill_nodes[..., 0],
        fill_nodes[..., 1],
        sheet.fill_values(values),
        shading="flat",
        cmap=style.tint(metric.cmap),
        norm=norm,
        edgecolors="none",
        antialiased=False,
        zorder=0,
    )
    ax.add_collection(
        LineCollection(
            list(np.asarray(sheet.lines)),
            colors=style.mesh_color,
            linewidths=style.mesh_width,
            zorder=1,
        )
    )
    ax.add_collection(
        LineCollection(
            list(np.asarray(sheet.circles)),
            colors=style.circle_color,
            linewidths=style.circle_width,
            zorder=2,
        )
    )
    if sheet.curves:
        ax.add_collection(
            LineCollection(
                [np.asarray(curve) for curve in sheet.curves],
                colors=style.extra_curve_color,
                linewidths=style.extra_curve_width,
                zorder=2.5,
            )
        )
    draw_trajectories(ax, np.asarray(sheet.trajectories), style)
    return fill


def draw_trajectories(
    ax: Axes,
    trajectories: Float[np.ndarray, "t q 2"],
    style: SheetStyle = SheetStyle(),
) -> None:
    """Draw `trajectories` on `ax` with a white halo, and a black triangle at the start
    of each, pointing along its first segment in this panel's coordinates.

    `draw_sheet` draws a sheet's trajectories with it, and `coupling_warp`'s grid
    panels draw theirs. The curves are at z-order 3 and the triangles at 5.

    **Arguments:**

    - `ax`: The axes to draw on.
    - `trajectories`: The trajectories, each a polyline of `q` samples, `q` at least 2.
    - `style`: The drawing constants; `curve_colors`, `curve_width`, `halo_width` and
        `marker_size` are used.
    """
    for trajectory, color in zip(
        trajectories, resolve_colors(style.curve_colors, len(trajectories)), strict=True
    ):
        ax.plot(
            *trajectory.T,
            color=color,
            linewidth=style.curve_width,
            path_effects=style.halo,
            zorder=3,
        )
        ax.plot(
            *trajectory[0],
            marker=_start_marker(trajectory),
            markersize=style.marker_size,
            color=style.marker_color,
            markeredgecolor=style.marker_edge_color,
            markeredgewidth=style.marker_edge_width,
            linestyle="none",
            zorder=5,
        )


def _start_marker(trajectory: Float[np.ndarray, "q 2"]) -> MarkerStyle:
    """The triangle marker at the start of `trajectory`, pointing along its first
    segment."""
    dx, dy = trajectory[1] - trajectory[0]
    # "^" points up; rotating it by the segment's angle − 90° points it along.
    turn = Affine2D().rotate_deg(np.degrees(np.arctan2(dy, dx)) - 90.0)
    return MarkerStyle("^").transformed(turn)


def _layers(
    transforms: AbstractBijection | Sequence[AbstractBijection],
) -> tuple[AbstractBijection, ...]:
    """The layers of `transforms`: a single bijection is one layer."""
    if isinstance(transforms, AbstractBijection):
        return (transforms,)
    return tuple(transforms)


@dataclass(frozen=True)
class _Stages:
    """The stages that a figure draws, in drawing order.

    **Attributes:**

    - `sheets`: The sheet of each stage.
    - `values`: The metric's value of each cell of each stage, indexed `[iy, ix]`.
    - `labels`: The `stage_labels` entry of each stage.
    - `norm`: The color range pooled over the stages.

    A frozen dataclass, not an `eqx.Module`: it never enters JAX tracing and also
    carries strings and a matplotlib `Normalize`, so the `Sheet`s it holds are the one
    exception to NumPy-only leaves.
    """

    sheets: tuple[Sheet, ...]
    values: tuple[Float[np.ndarray, "c c"], ...]
    labels: tuple[str, ...]
    norm: Normalize


def _stages(
    layers: tuple[AbstractBijection, ...],
    trajectories: Float[np.ndarray, "t q 2"] | Float[Array, "t q 2"],
    stages: Sequence[int] | None,
    *,
    metric: CellMetric,
    inverse: bool,
    reverse: bool,
    box: Sequence[float] | None,
    curves: Sequence[Float[np.ndarray, "_ 2"]],
    config: SheetConfig,
    style: SheetStyle,
) -> _Stages:
    """Build the sheet, map it through the stages of `layers`, and evaluate the metric
    at each stage in `stages`, every stage `0, …, len(layers)` if `None`, and the color
    range pooled over them.

    With `box` `None`, the box is the bounding box of `trajectories` padded by
    `config.box_pad` of its extent on each side; with `inverse`, `box` and
    `trajectories` lie in the latent plane. The sequence of stages is
    `_stage_sequence(layers, sheet, inverse, reverse)`, and the value of stage `k` is
    the metric of its composed map `k` at the cell centers of its stage 0.

    **Returns:**

    The sheet, the cell values and the label of each selected stage, and the
    `clipped_norm` at `style.color_limit_quantile` of the values of the stages after
    stage 0, or of stage 0's when it is the only stage drawn.

    **Raises:**

    `ValueError` if `stages` is empty or names a stage outside `0, …, len(layers)`.
    """
    selected = tuple(range(len(layers) + 1)) if stages is None else tuple(stages)
    outside = [k for k in selected if not 0 <= k <= len(layers)]
    if not selected or outside:
        raise ValueError(
            f"stages must be a non-empty selection of 0, …, {len(layers)}, got "
            f"{selected}; out of range: {outside}."
        )
    if box is None:
        box = _padded_box(np.asarray(trajectories).reshape(-1, 2), config.box_pad)
    sheet = Sheet(box, trajectories, curves=curves, config=config)
    sheets, maps, labels = _stage_sequence(layers, sheet, inverse, reverse)
    values = tuple(np.asarray(metric.fn(maps[k], sheets[0].centers)) for k in selected)
    # Stage 0 is the identity relative to itself in either direction, so its values are
    # all zero; it joins the pool only when it is the one stage drawn.
    pool = [v for k, v in zip(selected, values, strict=True) if k != 0] or list(values)
    return _Stages(
        sheets=tuple(sheets[k] for k in selected),
        values=values,
        labels=tuple(labels[k] for k in selected),
        norm=clipped_norm(pool, style.color_limit_quantile, metric.symmetric),
    )


def _plane_labels(
    inverse: bool, reverse: bool
) -> tuple[tuple[str, str], tuple[str, str]]:
    """The axis labels of the first and the last stage of a sequence.

    The regular sheet lies in the data plane, $x$, $y$, and in the latent plane, $u$,
    $v$, with `inverse`; the deformed sheet lies in the other plane. The first stage is
    the regular sheet unless `reverse`.
    """
    regular, deformed = ("$x$", "$y$"), ("$u$", "$v$")
    if inverse:
        regular, deformed = deformed, regular
    return (deformed, regular) if reverse else (regular, deformed)


def _colorbar(
    fig: plt.Figure,
    axes: Sequence[Axes],
    fill: QuadMesh,
    norm: Normalize,
    metric: CellMetric,
    style: SheetStyle,
) -> None:
    """Add one colorbar of `fill` at the right of `axes`, laid out by the colorbar
    fields of `style`: ticked by `factor_ticks` for a `log_scale` metric, with a `×`
    before each factor of a symmetric one, and by matplotlib's default ticks and labels
    otherwise."""
    ticks, tick_labels = (
        factor_ticks(norm, "×" if metric.symmetric else "")
        if metric.log_scale
        else (None, None)
    )
    add_colorbar(
        fig,
        axes,
        fill,
        label=metric.label,
        ticks=ticks,
        tick_labels=tick_labels,
        shrink=style.colorbar_shrink,
        aspect=style.colorbar_aspect,
        pad=style.colorbar_pad,
        tick_fontsize=style.colorbar_tick_fontsize,
        label_above=style.colorbar_label_above,
    )


def plot_deformation(
    transforms: AbstractBijection | Sequence[AbstractBijection],
    trajectories: Float[np.ndarray, "t q 2"] | Float[Array, "t q 2"],
    *,
    metric: CellMetric = AREA,
    inverse: bool = False,
    reverse: bool = False,
    box: Sequence[float] | None = None,
    curves: Sequence[Float[np.ndarray, "_ 2"]] = (),
    config: SheetConfig = SheetConfig(),
    style: SheetStyle = SheetStyle(),
) -> plt.Figure:
    """Draw the domain | image pair of a bijection: the sheet on the left, its image
    under every layer on the right, both filled by the metric of the whole map.

    The domain panel holds the first stage of the sequence and the image panel the
    last. The regular sheet spans the box exactly, and the deformed sheet spans its
    `Sheet.limits` padded by `style.limit_pad`. Each panel's axes are those of its
    plane: $x$, $y$ for the data plane and $u$, $v$ for the latent plane. By default
    the domain panel holds the regular sheet in the data plane; with `reverse` the pair
    is swapped, and the fill is the metric of the opposite map at the deformed sheet.
    Both panels are at equal aspect and titled `"domain"` and `"image"`. One colorbar
    at the right shows the metric.

    **Arguments:**

    - `transforms`: The bijection, or its layers in the order a forward pass applies
        them, such as the `transforms` of a `SequentialINN`.
    - `trajectories`: The trajectories to draw, each a polyline of `q` samples.
    - `metric`: The value that fills each cell.
    - `inverse`: Whether to draw the pullback: the sheet is built on `box` in the
        latent plane and pulled back through the inverse layers, last layer first; pass
        latent-plane trajectories.
    - `reverse`: Whether to play the stages backward, from the deformed sheet to the
        regular one. `inverse` and `reverse` are independent, and all four
        combinations are allowed.
    - `box`: The box `(x_lo, y_lo, x_hi, y_hi)` of the regular sheet, in the latent
        plane with `inverse`; if `None`, the trajectories' bounding box padded by
        `config.box_pad`.
    - `curves`: Extra polylines to draw, such as isochrons.
    - `config`: The resolution of the sheet.
    - `style`: The drawing constants.

    **Returns:**

    The figure: its axes are the domain panel, the image panel and the colorbar.
    """
    layers = _layers(transforms)
    drawn = _stages(
        layers,
        trajectories,
        (0, len(layers)),
        metric=metric,
        inverse=inverse,
        reverse=reverse,
        box=box,
        curves=curves,
        config=config,
        style=style,
    )
    fig, axes = plt.subplots(1, 2, figsize=style.figsize_pair, layout="constrained")
    domain, image = axes
    reference, deformed = drawn.sheets[0], drawn.sheets[-1]
    values, norm = drawn.values[-1], drawn.norm
    fill = draw_sheet(domain, reference, values, norm, metric, style)
    draw_sheet(image, deformed, values, norm, metric, style)
    # The regular mesh fills its box exactly; the deformed sheet gets `style.limit_pad`.
    set_limits(domain, reference.limits(pad=style.limit_pad if reverse else 0.0))
    set_limits(image, deformed.limits(pad=0.0 if reverse else style.limit_pad))
    first_axes, last_axes = _plane_labels(inverse, reverse)
    for ax, title, (xlabel, ylabel) in [
        (domain, "domain", first_axes),
        (image, "image", last_axes),
    ]:
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    _colorbar(fig, list(axes), fill, norm, metric, style)
    return fig


def plot_deformation_strip(
    transforms: AbstractBijection | Sequence[AbstractBijection],
    trajectories: Float[np.ndarray, "t q 2"] | Float[Array, "t q 2"],
    *,
    stages: Sequence[int] | None = None,
    metric: CellMetric = AREA,
    inverse: bool = False,
    reverse: bool = False,
    box: Sequence[float] | None = None,
    curves: Sequence[Float[np.ndarray, "_ 2"]] = (),
    config: SheetConfig = SheetConfig(),
    style: SheetStyle = SheetStyle(),
) -> plt.Figure:
    """Draw a row of panels, one per selected stage of a bijection, each filled by the
    metric of the map from the domain to that stage.

    Every panel spans the `sheet_limits` of the drawn stages, padded by
    `style.limit_pad`, at equal aspect and is titled by its `stage_labels` entry, broken
    onto two lines at its first `" — "`; only the leftmost carries the axis labels,
    those of the plane of the sequence's first stage, as in `plot_deformation`. The
    color range is pooled over the drawn stages, and one colorbar at the right shows
    it.

    **Arguments:**

    - `transforms`: The bijection, or its layers in the order a forward pass applies
        them.
    - `trajectories`: The trajectories to draw.
    - `stages`: The stages to draw, from left to right, each in `0, …, len(layers)`;
        every stage if `None`.
    - `metric`, `box`, `curves`, `config`, `style`: As in `plot_deformation`.
    - `inverse`: Whether to draw the pullback: the sheet is built on `box` in the
        latent plane and pulled back through the inverse layers, last layer first; pass
        latent-plane trajectories.
    - `reverse`: Whether to play the stages backward, from the deformed sheet to the
        regular one; stage `k` is then stage `n − k` of the direction played.
        `inverse` and `reverse` are independent.

    **Returns:**

    The figure: its axes are the panels from left to right, then the colorbar.

    **Raises:**

    `ValueError` if `stages` is empty or names a stage out of range.
    """
    layers = _layers(transforms)
    drawn = _stages(
        layers,
        trajectories,
        stages,
        metric=metric,
        inverse=inverse,
        reverse=reverse,
        box=box,
        curves=curves,
        config=config,
        style=style,
    )
    count = len(drawn.sheets)
    fig, axes = plt.subplots(
        1,
        count,
        figsize=(style.strip_panel_width * count, style.strip_height),
        layout="constrained",
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    panels = list(axes[0])
    limits = sheet_limits(drawn.sheets, pad=style.limit_pad)
    fills = [
        draw_sheet(ax, sheet, value, drawn.norm, metric, style)
        for ax, sheet, value in zip(panels, drawn.sheets, drawn.values, strict=True)
    ]
    for ax, label in zip(panels, drawn.labels, strict=True):
        set_limits(ax, limits)
        ax.set_title(label.replace(" — ", "\n", 1), fontsize=style.label_fontsize)
    (xlabel, ylabel), _ = _plane_labels(inverse, reverse)
    panels[0].set_xlabel(xlabel)
    panels[0].set_ylabel(ylabel)
    _colorbar(fig, panels, fills[0], drawn.norm, metric, style)
    return fig


def animate_deformation(
    transforms: AbstractBijection | Sequence[AbstractBijection],
    trajectories: Float[np.ndarray, "t q 2"] | Float[Array, "t q 2"],
    *,
    interval_ms: int = 1000,
    metric: CellMetric = AREA,
    inverse: bool = False,
    reverse: bool = False,
    box: Sequence[float] | None = None,
    curves: Sequence[Float[np.ndarray, "_ 2"]] = (),
    config: SheetConfig = SheetConfig(),
    style: SheetStyle = SheetStyle(),
) -> FuncAnimation:
    """Animate the stages of a bijection as a flipbook: one frame per stage on a single
    panel, stage 0 first.

    Each frame clears the panel and redraws its stage over the `sheet_limits` of every
    stage, padded by `style.limit_pad`, with the stage's label in a white box at the
    upper left. The colorbar at the right of the panel is created once, from a color
    range pooled over every stage.

    The caller saves the animation with the writer of their choice, such as a GIF by
    `PillowWriter`. An MP4 that a slide deck plays, at the default `interval_ms`, is

        animation.save(
            "flipbook.mp4",
            dpi=160,
            writer=FFMpegWriter(
                fps=1,
                codec="libx264",
                extra_args=["-pix_fmt", "yuv420p", "-r", "24"],
            ),
        )

    The output rate `-r 24` makes ffmpeg repeat each frame up to 24 frames per second,
    because video players handle a 1 fps stream badly. The `yuv420p` pixel format
    needs `figsize_frame × dpi` to be even in both dimensions: the default
    `style.figsize_frame` at `dpi=160` gives 1280×720. Without an `ffmpeg` on `PATH`,
    the `video` extra (`uv sync --extra video`) installs `imageio-ffmpeg`, and
    `matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()`
    points matplotlib at its binary.

    **Arguments:**

    - `transforms`: The bijection, or its layers in the order a forward pass applies
        them.
    - `trajectories`: The trajectories to draw.
    - `interval_ms`: The time each frame is shown, in milliseconds.
    - `metric`, `box`, `curves`, `config`, `style`: As in `plot_deformation`.
    - `inverse`: Whether to draw the pullback: the sheet is built on `box` in the
        latent plane and pulled back through the inverse layers, last layer first; pass
        latent-plane trajectories.
    - `reverse`: Whether to play the stages backward, from the deformed sheet to the
        regular one. `inverse` and `reverse` are independent.

    **Returns:**

    The animation; its figure stays open until the caller closes it.
    """
    layers = _layers(transforms)
    drawn = _stages(
        layers,
        trajectories,
        None,
        metric=metric,
        inverse=inverse,
        reverse=reverse,
        box=box,
        curves=curves,
        config=config,
        style=style,
    )
    limits = sheet_limits(drawn.sheets, pad=style.limit_pad)
    fig, ax = plt.subplots(figsize=style.figsize_frame, layout="constrained")

    def draw(k: int) -> QuadMesh:
        ax.clear()
        fill = draw_sheet(
            ax, drawn.sheets[k], drawn.values[k], drawn.norm, metric, style
        )
        set_limits(ax, limits)
        ax.text(
            0.015,
            0.975,
            drawn.labels[k],
            transform=ax.transAxes,
            family="monospace",
            fontsize=style.label_fontsize,
            ha="left",
            va="top",
            zorder=10,
            bbox=dict(
                boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", alpha=0.9
            ),
        )
        return fill

    _colorbar(fig, [ax], draw(0), drawn.norm, metric, style)
    return FuncAnimation(
        fig,
        lambda k: (draw(k),),
        frames=len(drawn.sheets),
        interval=interval_ms,
        blit=False,
        repeat=False,
    )
