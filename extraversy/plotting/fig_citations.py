"""Figures of the citations section."""

import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter
from scipy import stats

from countries import *
from .style import *
from .common import *
from .prep import *
from .annotate import *
from .atoms import *
from .plotly_tmp import *

from .charts import *


# Shared citation plotting functions



def plot_zscore_boxplots(z_scores, weights_by_country, north=NORTH, symlog=True, lin=2.0,
                         xlims=None, pad=0.04, size_label="Citations received (weighted)",
                         size_ticks=(1e3, 1e4, 1e5), seed=0,
                         title="Citation z-scores by country group",
                         panel_titles=None, color_label="Citation cluster"):
    data, kwargs = zscore_box_scatter_args(
        z_scores, weights_by_country, north=north, symlog=symlog, lin=lin,
        size_title=size_label, color_title=color_label, size_legend_values=size_ticks)
    fig, axes = plot_box_scatter_matplotlib(
        data, [f"zscore_{i}" for i in range(3)], "group", title=title,
        panel_titles=panel_titles or CITATION_LEVEL_TITLES, seed=seed, size_area_range=(8, 120), **kwargs)
    if xlims is not None:
        for ax in axes:
            ax.set_xlim(xlims)
    plt.show()
    return fig, axes


def plot_citation_zscore_panel(ax, z_scores, weights_by_country, value_column, *,
                               north=NORTH, symlog=False, lin=2.0, seed=0,
                               panel_title="", size_legend_values=None,
                               show_size_legend=False, show_color_legend=False, size_reference=None):
    """Draw one citation z-score box/scatter panel onto an existing axis."""
    data, kwargs = zscore_box_scatter_args(
        z_scores, weights_by_country, north=north, symlog=symlog, lin=lin,
        size_title="Citation weight", color_title="Citation cluster",
        size_legend_values=size_legend_values)
    return plot_box_scatter_matplotlib(
        data, value_column, "group", title=None, panel_titles=[panel_title],
        show_size_legend=show_size_legend, show_color_legend=show_color_legend,
        seed=seed, ax=ax, size_area_range=(8, 120), size_reference=size_reference, **kwargs)


def _citation_legends(fig, left_ax, right_ax, citation_analyses, size_ticks, size_reference, north,
                      size_area_range=(8, 120)):
    """One legend row above the dashboard: marker sizes on the left, cluster colours (with year) on the right."""
    size_handles = [
        marker_handle(rf"$10^{{{int(round(np.log10(tick)))}}}$", color=WHITE, markeredgecolor=BLACK,
                      markersize=np.sqrt(size_to_area(tick, *size_reference, *size_area_range)))
        for tick in size_ticks
    ]
    cluster_handles = []
    for year, result in citation_analyses.items():
        present = set(zscore_frame(result["z_scores"], result["weights_by_country"], north)["clust"].dropna())
        for cluster, color in CLUSTER_COLORS.items():
            if cluster in present:
                cluster_handles.append(marker_handle(f"{cluster} ({year})", color=color, markersize=7))
    # keep room for the legend row, then align it with the edges of the outer axes (not of the figure)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.93))
    fig.canvas.draw()
    left, right = left_ax.get_position().x0, right_ax.get_position().x1
    fig.legend(handles=size_handles, title="Citation weight", loc="upper left",
               bbox_to_anchor=(left, 1.0), bbox_transform=fig.transFigure, borderaxespad=0, borderpad=0,
               ncol=len(size_handles), frameon=False, alignment="left")
    fig.legend(handles=cluster_handles, title="Citation cluster", loc="upper right",
               bbox_to_anchor=(right, 1.0), bbox_transform=fig.transFigure, borderaxespad=0, borderpad=0,
               ncol=2, frameon=False, alignment="right")


def plot_citations_dashboard(citation_analyses, *, title="Citation z-scores by year",
                             panel_titles=None, north=NORTH, symlog=False, lin=2.0,
                             size_ticks=(1e3, 1e4, 1e5), seed=0, figsize=None):
    """Make one Matplotlib dashboard column per year and one row per citation level."""
    years = list(citation_analyses)
    if not years:
        raise ValueError("Provide at least one year of citation results")
    panel_titles = panel_titles or CITATION_LEVEL_TITLES
    levels = [f"zscore_{level}" for level in range(len(panel_titles))]
    # one marker-size scale for every panel, so that a single legend describes them all
    all_sizes = np.concatenate([zscore_frame(r["z_scores"], r["weights_by_country"], north)["size"].dropna().to_numpy()
                                for r in citation_analyses.values()])
    size_reference = (all_sizes.min(), all_sizes.max())
    panels = []
    for col, year in enumerate(years):
        result = citation_analyses[year]
        for row, value_column in enumerate(levels):
            def draw_panel(ax, z_scores=result["z_scores"], weights=result["weights_by_country"],
                           column=value_column, panel_title=f"{year} · {panel_titles[row]}",
                           reference=size_reference):
                return plot_citation_zscore_panel(
                    ax, z_scores, weights, column, north=north, symlog=symlog,
                    lin=lin, seed=seed, panel_title=panel_title,
                    size_legend_values=size_ticks, size_reference=reference)
            panels.append({"plot": draw_panel, "row": row, "col": col,
                           "key": f"{year}_{value_column}"})
    fig, axes, results = compose_matplotlib_dashboard(
        panels, nrows=len(levels), ncols=len(years),
        figsize=figsize or (FIGURE_WIDTH_IN, 3.4 * len(levels)),
        title=None, layout="constrained")
    _citation_legends(fig, axes[0, 0], axes[0, -1], citation_analyses, size_ticks, size_reference, north)
    for ax in np.asarray(axes, dtype=object).flat:          # colour the group names like the groups
        if ax is None:
            continue
        for tick in ax.get_yticklabels():
            if tick.get_text() in GROUP_COLORS:
                tick.set_color(GROUP_COLORS[tick.get_text()])
    return fig, axes, results
