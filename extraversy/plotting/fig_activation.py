"""Figures of the activation section."""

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

from .maps import build_activation_map, load_world_map


def plot_active_country_count(active_countries):
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 6.5))
    ax.plot(active_countries["year"], active_countries["n_countries"],
            color=MAIN_COLOR, linewidth=FAT_LINE_WIDTH, marker="o", markersize=MARKER_SIZE,
            markerfacecolor=WHITE, markeredgewidth=MARKER_EDGE_WIDTH)
    ax.set_xlabel("Year", size=FONT_SIZE)
    ax.set_ylabel("Number of countries", size=FONT_SIZE)
    ax.tick_params(axis="both", labelsize=FONT_SIZE)
    ax.grid(alpha=GRID_ALPHA)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_activation_year_map(activation_map, cmap):
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 4.0))
    activation_map.plot(
        column="year", cmap=cmap, linewidth=LINE_WIDTH_THIN, edgecolor=WHITE,
        legend=True,
        legend_kwds={"label": "Activation year", "shrink": 0.6,
                     "orientation": "vertical", "pad": 0.01},
        missing_kwds={"color": GREY, "label": "No data"},
        ax=ax,
    )
    ax.set_axis_off()
    plt.tight_layout()
    return fig


def plot_activation_map_with_country_count(activation_map, active_countries, cmap):
    fig, ax_map = plt.subplots(figsize=(FIGURE_WIDTH_IN, 4.0))
    activation_map.plot(
        column="year", cmap=cmap, linewidth=LINE_WIDTH_THIN, edgecolor=WHITE,
        legend=True,
        legend_kwds={"label": "Activation year", "shrink": 0.6,
                     "orientation": "vertical", "pad": 0.01},
        missing_kwds={"color": GREY, "label": "No data"},
        ax=ax_map,
    )
    ax_map.set_axis_off()
    ax_line = fig.add_axes([0.12, 0.15, 0.7, 0.7])
    ax_line.set_facecolor("none")
    ax_line.plot(
        active_countries["year"], active_countries["n_countries"],
        color=MAIN_COLOR, linewidth=FAT_LINE_WIDTH, marker="o", markersize=MARKER_SIZE_SMALL,
        markerfacecolor=WHITE, markeredgecolor=MAIN_COLOR, markeredgewidth=MARKER_EDGE_WIDTH,
        zorder=10,
    )
    ax_line.set_xlabel("Year", fontsize=FONT_SIZE)
    ax_line.set_ylabel("Number of countries", fontsize=FONT_SIZE)
    ax_line.tick_params(axis="both", labelsize=FONT_SIZE)
    ax_line.grid(alpha=GRID_ALPHA, zorder=0)
    ax_line.spines["top"].set_visible(False)
    ax_line.spines["right"].set_visible(False)
    ax_line.set_zorder(ax_map.get_zorder() + 1)
    return fig


def plot_activation_map_with_year_scale(activation_map, active_countries, cmap):
    year_min = int(min(activation_map["year"].min(), active_countries["year"].min()))
    year_max = int(max(activation_map["year"].max(), active_countries["year"].max()))
    norm = mpl.colors.Normalize(vmin=year_min, vmax=year_max)
    fig, ax_map = plt.subplots(figsize=(FIGURE_WIDTH_IN, 4.0))
    activation_map.plot(
        column="year", cmap=cmap, vmin=year_min, vmax=year_max,
        linewidth=LINE_WIDTH_THIN, edgecolor=MAIN_COLOR, legend=False,
        missing_kwds={"color": GREY, "label": "No data"}, ax=ax_map,
    )
    ax_map.set_axis_off()
    ax_line = fig.add_axes([0.2, 0.17, 0.7, 0.68])
    ax_line.set_facecolor("none")
    ax_line.plot(
        active_countries["year"], active_countries["n_countries"],
        color=MAIN_COLOR, linewidth=FAT_LINE_WIDTH, marker="o", markersize=MARKER_SIZE_SMALL,
        markerfacecolor=WHITE, markeredgecolor=MAIN_COLOR, markeredgewidth=MARKER_EDGE_WIDTH,
        zorder=10,
    )
    ax_line.set_xlim(year_min, year_max)
    ax_line.set_ylabel("Number of countries", fontsize=FONT_SIZE)
    ax_line.tick_params(axis="y", labelsize=FONT_SIZE, length=0)
    ax_line.set_xlabel("")
    ax_line.tick_params(axis="x", bottom=False, top=False, labelbottom=False, labeltop=False)
    ax_line.tick_params(axis="y", left=False, right=False, labelleft=True, labelright=False)
    ax_line.grid(alpha=GRID_ALPHA, zorder=0)
    ax_line.set_zorder(ax_map.get_zorder() + 1)

    colorbar_axis = fig.add_axes([ax_line.get_position().x0,
                                  ax_line.get_position().y0-0.025,
                                  ax_line.get_position().width, 0.025])
    scalar_mappable = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    scalar_mappable.set_array([])
    colorbar = fig.colorbar(scalar_mappable, cax=colorbar_axis, orientation="horizontal")
    ticks = np.arange(int(np.ceil(year_min / 10) * 10), year_max + 1, 10)
    ticks = np.unique(np.concatenate(([year_min], ticks)))
    colorbar.set_ticks(ticks)
    colorbar.ax.xaxis.set_ticks_position("both")
    colorbar.ax.xaxis.set_label_position("bottom")
    colorbar.ax.tick_params(axis="x", labelsize=FONT_SIZE, length=4, pad=4)
    colorbar.set_label("Activation Year", fontsize=FONT_SIZE, labelpad=8)
    return fig
