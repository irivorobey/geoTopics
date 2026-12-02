"""Building blocks of the horizontal box-and-scatter plots (Matplotlib).

Each function draws or computes one thing. :func:`plotting.annotate.annotate_points`
(labels) and :mod:`plotting.common` (legends, spines) complete the set.
"""

import matplotlib as mpl
import numpy as np
import pandas as pd

from .common import size_to_area, swarm_offsets
from .style import (
    BLACK, GREY, WHITE, MAIN_COLOR,
    BOX_LINE_WIDTH, FAT_LINE_WIDTH, GRID_ALPHA, SCATTER_ALPHA, SCATTER_EDGE_WIDTH,
)


def draw_box(ax, values, position, *, edgecolor=MAIN_COLOR, fillcolor=WHITE, alpha=1, width=0.55):
    """One horizontal box (no fliers) of ``values`` at row ``position``."""
    ax.boxplot(values, positions=[position], vert=False, widths=width, patch_artist=True,
               showfliers=False, zorder=1,
               boxprops={"facecolor": fillcolor, "alpha": alpha,
                         "edgecolor": edgecolor, "linewidth": BOX_LINE_WIDTH},
               medianprops={"color": edgecolor, "linewidth": FAT_LINE_WIDTH},
               whiskerprops={"color": edgecolor, "linewidth": BOX_LINE_WIDTH},
               capprops={"color": edgecolor, "linewidth": BOX_LINE_WIDTH})


def jitter_offsets(values, rng, mode="swarm", width=0.15):
    """Vertical offsets for points sharing a row: uniform in ``±width`` or a swarm."""
    if mode == "uniform":
        return rng.uniform(-width, width, len(values))
    return swarm_offsets(values, rng)


def scatter_areas(sizes, reference, *, transform=None, area_range=(5, 60)):
    """Marker areas for ``sizes``: ``transform(sizes)`` or a log scale spanning ``reference``."""
    if transform:
        return transform(np.asarray(sizes, dtype=float))
    return size_to_area(sizes, np.nanmin(reference), np.nanmax(reference), *area_range)


def draw_scatter(ax, x, y, areas, *, colors=None, palette=None, order=(), edgecolor=MAIN_COLOR):
    """Scatter of points; coloured by category (``colors``/``palette``/``order``) or all grey."""
    if colors is None:
        ax.scatter(x, y, s=areas, color=GREY, edgecolor=BLACK,
                   linewidth=SCATTER_EDGE_WIDTH, alpha=SCATTER_ALPHA, zorder=3)
        return
    palette = palette or {}
    for value in order:
        mask = colors.eq(value).to_numpy()
        if not mask.any():
            continue
        ax.scatter(x[mask], y[mask], s=np.asarray(areas)[mask] if hasattr(areas, "__len__") else areas,
                   color=palette.get(value, GREY), edgecolor=edgecolor, linewidth=SCATTER_EDGE_WIDTH,
                   alpha=SCATTER_ALPHA, label=str(value), zorder=3)


def label_candidates(subset, x, y, row, areas, *, column, values, label_column=None):
    """Points of ``subset`` whose ``column`` is in ``values``, as ``annotate_points`` inputs.

    Returns tuples ``(x, y, row, label, area)``.
    """
    keys = subset[column].astype(str)
    selected = np.flatnonzero(keys.isin(set(map(str, values))).to_numpy())
    area_values = np.asarray(areas, dtype=float)
    candidates = []
    for index in selected:
        label = subset.iloc[index][label_column] if label_column else keys.iloc[index]
        if pd.isna(label):
            continue
        area = float(area_values[index]) if area_values.ndim else float(area_values)
        candidates.append((float(x[index]), float(y[index]), float(row), str(label), area))
    return candidates


def format_category_axis(ax, positions, title, *, label_padding=None):
    """Title, category tick labels, limits (room for label rows if padded), inverted y, grid."""
    ax.set_title(title or "", loc="left", pad=6)
    ax.set_yticks(list(positions.values()), [str(v) for v in positions], rotation=90, va="center")
    if label_padding is not None:
        ax.set_ylim(min(positions.values()) - label_padding, max(positions.values()) + label_padding)
    else:
        ax.set_ylim(-0.6, len(positions) - 0.4)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=GRID_ALPHA)


def layout_figure_header(fig, axes, title, *, has_legend, owns_figure):
    """Reserve room for the legend row and title, then draw the title."""
    has_title = title is not None
    top = 1 if not has_legend and not has_title else (1.04 if not has_legend else 1.07)
    if owns_figure:
        fig.tight_layout(rect=(0, 0, 1, top))
    if not has_title:
        return
    if owns_figure:
        fig.suptitle(title, x=axes[0].get_position().x0, y=top, ha="left", va="top")
    else:
        axes[0].text(
            0, 1.2, title, transform=axes[0].transAxes,
            ha="left", va="bottom", fontsize=mpl.rcParams["axes.titlesize"],
            fontweight=mpl.rcParams["axes.titleweight"], clip_on=False,
        )
