"""Color scale utilities for any figure: a color range clipped at a quantile of the
values, so that a few extreme entries do not wash out the rest, and the colorbar ticks
of a logarithmic quantity.

`clipped_norm` pools the values of every panel that shares one colorbar and returns a
clipped `matplotlib.colors.Normalize`, either symmetric about 0 or between a low and a
high quantile. `factor_ticks` ticks a range of logarithms at round factors.
"""

import math
from collections.abc import Sequence

import jax
import numpy as np
from jaxtyping import Array, Float
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator


def clipped_norm(
    values: Sequence[Float[np.ndarray, "..."] | Float[Array, "..."]]
    | Float[np.ndarray, "..."]
    | Float[Array, "..."],
    quantile: float,
    symmetric: bool,
) -> Normalize:
    """Build a clipped color range from the `quantile` of the pooled `values`.

    The entries of every array are pooled, and a degenerate range is widened to a unit
    range.

    **Arguments:**

    - `values`: One array, or a sequence of arrays such as one per panel, NumPy or
        JAX, of any shapes.
    - `quantile`: The quantile of the pooled values at the ends of the range.
    - `symmetric`: Whether the range is `[-m, m]`, with `m` the `quantile` of the
        magnitudes; otherwise it runs from the `1 - quantile` to the `quantile` of the
        values.

    **Returns:**

    A `Normalize` with `clip=True`. A degenerate range, one with `m = 0` or with the
    low end not below the high end, is widened to a unit range: `(-1, 1)` when
    `symmetric`, and `(lo, lo + 1)` from its low end `lo` otherwise. An empty pool
    gives `(-1, 1)` or `(0, 1)`.

    **Raises:**

    `ValueError` if `quantile` is not in `(0.5, 1]`.
    """
    if not 0.5 < quantile <= 1.0:
        raise ValueError(f"quantile must lie in (0.5, 1], got {quantile}.")
    arrays = [values] if isinstance(values, np.ndarray | jax.Array) else values
    pool = np.concatenate([np.ravel(np.asarray(v)) for v in arrays])
    if symmetric:
        m = float(np.quantile(np.abs(pool), quantile)) if pool.size else 0.0
        m = m if m > 0.0 else 1.0
        return Normalize(-m, m, clip=True)
    if not pool.size:
        return Normalize(0.0, 1.0, clip=True)
    lo, hi = (float(q) for q in np.quantile(pool, [1.0 - quantile, quantile]))
    return Normalize(lo, hi if hi > lo else lo + 1.0, clip=True)


def factor_ticks(
    norm: Normalize, prefix: str = ""
) -> tuple[tuple[float, ...], tuple[str, ...]]:
    r"""Choose the colorbar ticks of a quantity that is the natural logarithm of a
    factor or a ratio, from the range of `norm`, each labeled by its factor.

    The ticks are the factors of the 1–3–10 series ($10^k$ and $3 \cdot 10^k$ for
    integer $k$) whose logarithms lie in `[norm.vmin, norm.vmax]`. If fewer than three
    qualify, they are those of the 1–2–5 series instead; if fewer than two of those
    qualify, they are the ticks of `MaxNLocator(5)` on the logarithmic axis inside the
    range, labeled to two significant digits.

    **Arguments:**

    - `norm`: The color range, in units of the natural logarithm.
    - `prefix`: The text before each factor, such as `"×"` for a metric that is
        symmetric about 0.

    **Returns:**

    The tick positions, at the logarithms of the factors, and the labels: each factor
    `v` written as `prefix` followed by `v`.

    **Raises:**

    `ValueError` if `norm` lacks an end.
    """
    lo, hi = norm.vmin, norm.vmax
    if lo is None or hi is None:
        raise ValueError(f"norm must have both ends set, got ({lo}, {hi}).")
    decades = range(math.floor(lo / math.log(10)) - 1, math.ceil(hi / math.log(10)) + 2)
    factors: list[float] = []
    digits = "g"
    for mantissas, minimum in (((1.0, 3.0), 3), ((1.0, 2.0, 5.0), 2)):
        factors = [
            m * 10.0**k
            for k in decades
            for m in mantissas
            if lo <= math.log(m * 10.0**k) <= hi
        ]
        if len(factors) >= minimum:
            break
    else:
        located = MaxNLocator(5).tick_values(lo, hi)
        factors = [math.exp(t) for t in located if lo <= t <= hi]
        digits = ".2g"
    return (
        tuple(math.log(v) for v in factors),
        tuple(f"{prefix}{v:{digits}}" for v in factors),
    )
