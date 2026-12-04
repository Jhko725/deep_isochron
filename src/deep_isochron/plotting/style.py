"""The project's matplotlib style, and the drawing helpers the figures share: a curve
colored by a value, one color per curve from a color specification, a panel's box and
format, and a colorbar with chosen ticks."""

from collections.abc import Sequence
from typing import cast

import colorcet as cc
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from jaxtyping import Float
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Colormap, ListedColormap, Normalize, to_rgba
from matplotlib.ticker import MaxNLocator, NullLocator
from matplotlib.typing import ColorType


def configure_rcparams():
    """Set the project's default plot style: a grid, open spines, the glasbey
    color cycle, and 600 dpi figures."""
    plt.rc("axes", grid=True, prop_cycle=cycler(color=cc.cm.glasbey_light.colors))
    plt.rc("axes.spines", top=False, right=False)
    plt.rc("grid", color="lightgray", linestyle="--")
    plt.rc("font", size=12)
    plt.rc("savefig", dpi=600)


def pale(color: ColorType, amount: float = 0.55) -> tuple[float, float, float]:
    """`color` blended `amount` of the way toward white, opaque, for a band under a
    line of the full color: pre-blended rather than translucent, so that overlapping
    bands do not stack to a darker tone."""
    rgb = np.asarray(to_rgba(color)[:3])
    return tuple(rgb + amount * (1.0 - rgb))


def colored_curve(
    ax: Axes,
    points: Float[np.ndarray, "n 2"],
    values: Float[np.ndarray, " n"],
    cmap: Colormap,
    norm: Normalize,
    linewidth: float = 1.0,
    linestyle: str = "solid",
) -> LineCollection:
    """Draw `points` as a curve on `ax`, each segment colored by the mean of `values`
    at its ends.

    **Returns:**

    The collection, for a colorbar.
    """
    segments = list(np.stack([points[:-1], points[1:]], axis=1))
    collection = LineCollection(
        segments, cmap=cmap, norm=norm, linewidths=linewidth, linestyles=linestyle
    )
    collection.set_array(0.5 * (values[:-1] + values[1:]))
    ax.add_collection(collection)
    return collection


def resolve_colors(colors: object, n: int) -> list:
    """Give one color per curve for `n` curves from `colors`, such as a
    `SheetStyle.curve_colors`.

    **Arguments:**

    - `colors`: One matplotlib color, repeated for every curve; a sequence of colors,
        cycled from its first entry; or a `ListedColormap`, whose colors are cycled
        the same way.
    - `n`: The number of curves.

    **Returns:**

    A list of `n` colors.

    **Raises:**

    `ValueError` if `colors` is none of the three forms.
    """
    if isinstance(colors, ListedColormap):
        # type-level only: the stubs type `colors` as `ArrayLike`; it is a list here.
        colors = list(cast(Sequence[ColorType], colors.colors))
    else:
        try:
            # type-level only: the trial is what decides whether `colors` is one color.
            to_rgba(cast(ColorType, colors))
            return [colors] * n
        except (ValueError, TypeError):  # a sequence of colors raises one or the other
            if (
                isinstance(colors, str)
                or not isinstance(colors, Sequence)
                or not colors
            ):
                raise ValueError(f"curve_colors={colors!r} is not a color") from None
    return [colors[i % len(colors)] for i in range(n)]


def set_limits(ax: Axes, limits: Sequence[float]) -> None:
    """Set the box of `ax` to `limits` and format it as a map panel: equal aspect, at
    most seven ticks per axis at round steps, and no grid.

    **Arguments:**

    - `ax`: The axes.
    - `limits`: The box `(x_lo, y_lo, x_hi, y_hi)`, such as the result of
        `sheet_limits`.

    **Raises:**

    `ValueError` if `limits` does not have four entries.
    """
    if len(limits) != 4:
        raise ValueError(
            f"limits must be (x_lo, y_lo, x_hi, y_hi), got {len(limits)} entries."
        )
    x_lo, y_lo, x_hi, y_hi = (float(v) for v in limits)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect("equal")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5]))
    ax.grid(False)


def add_colorbar(
    fig: plt.Figure,
    axes: Sequence[Axes],
    mappable: ScalarMappable,
    *,
    label: str,
    ticks: Sequence[float] | None,
    tick_labels: Sequence[str] | None,
    shrink: float,
    aspect: float,
    pad: float,
    tick_fontsize: float,
    label_above: bool,
) -> None:
    """Add one colorbar of `mappable` at the right of `axes`, with the given ticks, no
    tick marks and no minor ticks.

    **Arguments:**

    - `fig`: The figure that holds `axes`.
    - `axes`: The panels that share the colorbar.
    - `mappable`: The artist whose colormap and norm the colorbar shows, such as the
        fill that `draw_sheet` returns.
    - `label`: The colorbar's label.
    - `ticks`: The tick positions, in the units of the mappable's norm; `None` keeps
        matplotlib's default ticks.
    - `tick_labels`: The text of each tick; `None` exactly when `ticks` is `None`.
    - `shrink`: The colorbar's length as a fraction of the panels' height.
    - `aspect`: The ratio of the colorbar's length to its width.
    - `pad`: The gap between the panels and the colorbar, as a fraction of the panels'
        width.
    - `tick_fontsize`: The font size of the tick labels, in points.
    - `label_above`: Whether the label is the colorbar's title, horizontal above the
        bar and aligned to its right edge; otherwise it is the rotated label at the
        bar's side.

    **Raises:**

    `ValueError` if only one of `ticks` and `tick_labels` is `None`.
    """
    if (ticks is None) != (tick_labels is None):
        raise ValueError("ticks and tick_labels must both be given or both be None.")
    bar = fig.colorbar(
        mappable,
        ax=list(axes),
        location="right",
        shrink=shrink,
        aspect=aspect,
        pad=pad,
    )
    if label_above:
        # Right-aligned, so a title wider than the bar extends over the gap to the
        # panels rather than past the figure's edge.
        bar.ax.set_title(label, loc="right")
    else:
        bar.set_label(label)
    if ticks is not None and tick_labels is not None:
        bar.set_ticks(list(ticks), labels=list(tick_labels))
    bar.ax.yaxis.set_minor_locator(NullLocator())
    bar.ax.tick_params(length=0, labelsize=tick_fontsize)


def curve_colors(colors: object, n: int) -> list:
    """Turn `colors` into a list of `n` colors, one per curve.

    **Arguments:**

    - `colors`: One matplotlib color, a sequence of colors, or a `ListedColormap`.
    - `n`: The number of curves.

    **Returns:**

    A list of `n` colors: the one color repeated, or the colors of the sequence or the
    colormap cycled in order.

    **Raises:**

    `ValueError` if `colors` is none of these.
    """
    if isinstance(colors, ListedColormap):
        # type-level only: the stubs type `colors` as `ArrayLike`; it is a list here.
        colors = list(cast(Sequence[ColorType], colors.colors))
    else:
        try:
            # type-level only: the trial is what decides whether `colors` is one color.
            to_rgba(cast(ColorType, colors))
            return [colors] * n
        except (ValueError, TypeError):  # a sequence of colors raises one or the other
            if (
                isinstance(colors, str)
                or not isinstance(colors, Sequence)
                or not colors
            ):
                raise ValueError(f"curve_colors={colors!r} is not a color") from None
    return [colors[i % len(colors)] for i in range(n)]
