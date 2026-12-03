"""Figures of the clustering section."""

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


def configure_cluster_colors():
    """Adapt the shared cluster palette to the numeric IDs used by the map."""
    return {
        -1: CLUSTER_COLORS["No cluster"],
        **{
            int(label.split()[-1]): color
            for label, color in CLUSTER_COLORS.items()
            if label.startswith("Cluster ")
        },
    }


def _left_title(ax, text, pad=None):
    """Replace the centred year title by a left-aligned panel title."""
    ax.set_title("", loc="center")
    ax.set_title(text, loc="left", fontsize=FONT_SIZE_TITLE, fontweight="normal", pad=pad)


def _framed(ax, margin=None):
    """Show a full frame (all four spines) on a panel, without ticks (``margin``: padding inside it)."""
    ax.set_axis_on()
    if margin is not None:
        ax.margins(margin)
        ax.autoscale_view()
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
    style_spines(ax)


def _hang_field_labels(ax, top=0.97, below=None, gap_pt=2):
    """Hang the rotated field names from the top edge of the axes, so they lie inside it.

    ``below={"Veterinary": "Dentistry"}`` hangs a name directly under another one (here Veterinary
    under Dentistry, towards the zero line) instead of from the top, to keep neighbouring names apart.
    """
    labels = {text.get_text(): text for text in ax.texts if text.get_rotation() == 90}
    for text in labels.values():
        x, _ = text.get_position()
        text.set_position((x, top))
        text.set_va("top")
    if not below:
        return
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    for name, anchor in below.items():
        if name in labels and anchor in labels:
            bottom_px = labels[anchor].get_window_extent(renderer).y0 - gap_pt / 72 * fig.dpi
            x, _ = labels[name].get_position()
            labels[name].set_position((x, (bottom_px - axes_box.y0) / axes_box.height))


def plot_cluster_dynamics(cluster_inputs, cluster_colors, years, countries, world_map, country_metadata, plotting_module):
    """Draw cluster dynamics, maps, and interest metrics for the selected years."""
    panel_letters = "BCDEFGH"   # panel A is the cluster flow
    mapping = cluster_inputs["mapping"]
    sample_years = cluster_inputs["sample_years"]
    interest_metrics = cluster_inputs["interest_metrics"]
    subfields = plotting_module.df_subfield.subfield_id.to_list()
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 3.0 + 2.6 * len(years) + 1.4))
    grid = fig.add_gridspec(
        2 + len(years), 2,
        height_ratios=[1.5, 1.0] + [1.5] * len(years),
        hspace=0.3, wspace=0.05,
    )
    flow_axis = fig.add_subplot(grid[0, :])
    preprocessed = plotting_module.dyn_clusters_preprocess(
        df_mapping=mapping, year_list=sample_years, color_dict_tmp=cluster_colors
    )
    country_info = plotting_module.dyn_clusters_country_info(
        preprocessed, country_list=countries
    )
    plotting_module.dyn_clusters_plot(preprocessed, country_info, ax=flow_axis,
                                      base_fontsize=FONT_SIZE, title=None, ylabel=None,
                                      label_fontsize=FONT_SIZE, line_width=LINE_WIDTH_THIN,
                                      grid_linewidth=LINE_WIDTH_THIN)
    style_spines(flow_axis)
    flow_axis.set_title("A: Dynamic clusters", loc="left", fontsize=FONT_SIZE_TITLE, fontweight="normal")

    for index, year in enumerate(years[:2]):
        axis = fig.add_subplot(grid[1, index])
        plotting_module.plot_cluster_map(
            ax=axis, year=year, df_mapping=mapping, world=world_map,
            df_country=country_metadata, color_dict_tmp=cluster_colors,
            title_fontsize=FONT_SIZE_TITLE, line_width=LINE_WIDTH_THIN,
        )
        _left_title(axis, f"{panel_letters[index]}: Cluster map {year}")
        _framed(axis, margin=0.03)
    for index, year in enumerate(years):
        metric_axis = fig.add_subplot(grid[2 + index, :])
        plotting_module.draw_linear(
            metric_axis, interest_metrics.xs(year)[subfields], year, 10,
            cluster_colors, field_font=FONT_SIZE_HEATMAP, field_height=0.55,
            title_fontsize=FONT_SIZE_TITLE,
            line_width=LINE_WIDTH, domain_font=FONT_SIZE,
            domain_bbox=dict(facecolor=WHITE, edgecolor="none", pad=1.5, alpha=ANNOTATION_ALPHA),
            domain_y=0.03, domain_dx=1.0,
            field_linestyle="--", domain_line_width=0.8,
        )
        _framed(metric_axis)
        _hang_field_labels(metric_axis, below={"Veterinary": "Dentistry"})
        _left_title(metric_axis, f"{panel_letters[len(years[:2]) + index]}: Cluster topic representation {year}")
    return fig
