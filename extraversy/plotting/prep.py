"""Data preparation shared by the plotting functions (no drawing here)."""

import numpy as np
import pandas as pd

from countries import NORTH, country_name, group_labels

from .style import CLUSTER_COLORS, GROUP_COLORS

CITATION_LEVEL_TITLES = ["Level 0: same country", "Level 1: same cluster", "Level 2: other clusters"]


def clean_country_year(df):
    """Country-year table with ``country`` as a column, unique columns and integer years."""
    data = df.copy()
    if "country" not in data.columns:        # country is in the index
        data = data.reset_index()
    data = data.loc[:, ~data.columns.duplicated()]
    data["year"] = data["year"].astype(int)
    return data


def _year_slice(data, year):
    """Rows of ``data`` for one year, one row per country, indexed by country."""
    return data[data.year == year].drop_duplicates("country").set_index("country")


def bubble_diameter(n, smin=25, smax=700, scale=1.2):
    """Marker diameter whose area grows with sqrt(n), with a guaranteed minimum size."""
    area = smin + (smax - smin) * np.sqrt(n / n.max())
    return np.sqrt(area) * scale


def paired_year_frame(df, value_col, years, *, size_df=None, size_col="Ntot",
                      north=NORTH, name_of=country_name):
    """Countries present in both years, ready for the paired-bubble plots.

    Columns: ``f0`` / ``f1`` (value in the first / last year), ``N1`` (size in the
    last year), ``N1_plot`` (``N1`` with missing values as 0), ``group``
    (Global North / South), ``name`` and ``diam`` (marker diameter). Rows are sorted
    by decreasing size so that the largest bubbles are drawn first.

    ``size_df`` supplies the sizes from a different table; countries without a size
    there are kept and get the minimum marker size. Without it, sizes come from ``df``
    and countries with a missing size are dropped.
    """
    y0, y1 = years
    data = clean_country_year(df)
    first, last = _year_slice(data, y0), _year_slice(data, y1)

    if size_df is None:
        frame = pd.DataFrame({
            "f0": first[value_col].astype(float),
            "f1": last[value_col].astype(float),
            "N1": last[size_col].astype(float),
        }).dropna()                          # only countries present in both years
    else:
        frame = pd.DataFrame({
            "f0": first[value_col].astype(float),
            "f1": last[value_col].astype(float),
        }).dropna()
        sizes = _year_slice(clean_country_year(size_df), y1)[size_col]
        frame["N1"] = sizes.reindex(frame.index).astype(float)

    if frame.empty:
        raise ValueError(f"No countries in common between {y0} and {y1}")

    frame["N1_plot"] = frame["N1"].fillna(0)
    frame = frame.sort_values("N1_plot", ascending=False)
    frame["group"] = group_labels(frame.index, north)
    frame["name"] = frame.index.map(name_of)
    frame["diam"] = bubble_diameter(frame["N1_plot"])
    return frame


def axis_limits(frame, pad=0.04, columns=("f0", "f1")):
    """Common (low, high) axis limits for the paired columns, padded on both sides."""
    low = min(frame[c].min() for c in columns) - pad
    high = max(frame[c].max() for c in columns) + pad
    return low, high


def zscore_frame(z_scores, weights_by_country, north=NORTH):
    """Citation z-scores with infinities masked, plus ``group`` and ``size`` columns."""
    data = z_scores.replace([np.inf, -np.inf], np.nan).copy()
    data["group"] = group_labels(data["country"], north)
    data["size"] = data["country"].map(weights_by_country)
    return data


def arcsinh_transform(lin=2.0):
    """Symmetric-log style transform ``arcsinh(x / lin)`` for z-score axes."""
    return lambda values: np.arcsinh(np.asarray(values, float) / lin)


def symlog_ticks(values, decades=range(0, 7), min_ticks=4):
    """Round tick values (0 and +-1, 10, 100, ...) inside the range of ``values``.

    If that gives fewer than ``min_ticks``, the finer 1-3-10 steps (+-1, 3, 10, 30, ...) are used.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return []

    def inside(multipliers):
        positive = [m * 10.0 ** k for k in decades for m in multipliers]
        candidates = sorted({-tick for tick in positive} | {0.0} | set(positive))
        return [tick for tick in candidates if values.min() <= tick <= values.max()]

    ticks = inside((1,))
    return ticks if len(ticks) >= min_ticks else inside((1, 3))


def zscore_box_scatter_args(z_scores, weights_by_country, *, north, symlog, lin,
                            size_title, color_title, size_legend_values):
    """Data frame and keyword arguments shared by all z-score box/scatter plots."""
    data = zscore_frame(z_scores, weights_by_country, north)
    return data, dict(
        size_column="size", color_column="clust",
        category_order=list(GROUP_COLORS), category_palette=GROUP_COLORS,
        color_palette=CLUSTER_COLORS, size_title=size_title, color_title=color_title,
        size_legend_values=size_legend_values,
        value_transform=arcsinh_transform(lin) if symlog else None,
        value_ticks=symlog_ticks if symlog else None,
        x_label="Citation z-score (arcsinh scale)" if symlog else "Citation z-score")
