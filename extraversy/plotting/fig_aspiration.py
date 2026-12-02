"""Figures of the aspiration-network section."""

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


def plot_polycentrism_trends(polycentrism_by_year, ax=None):
    if ax is None:
        _, ax1 = plt.subplots(figsize=(FIGURE_WIDTH_IN, 6.5))
    else:
        ax1 = ax

    # N_eff on the left axis
    #ax1.plot(polycentrism_by_year.index, polycentrism_by_year['N_eff'], 'ok', markersize=5)
    ax1.plot(polycentrism_by_year.index, polycentrism_by_year['N_eff'], 'o-', color=GREY, markersize=MARKER_SIZE)
    # ax1.set_xlabel('Year', size=9)
    ax1.tick_params(labelsize=FONT_SIZE)
    ax1.set_ylabel(r'$N_{dominant}$', size=FONT_SIZE, color=GREY)
    ax1.grid(alpha=GRID_ALPHA)

    # N_eff_relative on the right axis
    ax2 = ax1.twinx()
    #ax2.plot(polycentrism_by_year.index, polycentrism_by_year['N_eff_relative'], 'sk', markersize=5)
    ax2.plot(polycentrism_by_year.index, polycentrism_by_year['N_eff_relative'], 's-', color=MAIN_COLOR, markersize=MARKER_SIZE)
    ax2.set_ylabel(r'$N_{dominant}/N_{active}$', size=FONT_SIZE, color=MAIN_COLOR)

    # --- trend line for N_eff_relative from 2010 onward ---
    post2010 = polycentrism_by_year.loc[polycentrism_by_year.index >= 2010, 'N_eff_relative'].dropna()
    years = post2010.index.values
    values = post2010.values

    slope, intercept, r_value, p_value, std_err = stats.linregress(years, values)
    fit_line = slope * years + intercept

    dashed_line(ax2, years, fit_line, alpha=FIT_LINE_ALPHA, zorder=2)

    # annotation with p-value
    ax2.annotate(
        r"\shortstack{"
        + f"trend 2010–{years.max()}"
        + r"\\"
        + f"slope = {slope:.4f}/yr, p = {p_value:.5f}"
        + "}",
        xy=(years[-1], fit_line[-1]),
        xytext=(0.98, 0.35), textcoords='axes fraction',
        ha='right', va='bottom',
        fontsize=FONT_SIZE, color=BLACK,
        bbox=dict(boxstyle='round', fc=WHITE, ec=BLACK, alpha=ANNOTATION_ALPHA)
    )
    ax2.tick_params(labelsize=FONT_SIZE)

    return ax1


def plot_dominant_country_heatmap(page_rank_table, dominant_countries, order="mean", group_first=False,
                                  top_k=5, manual_iso2=None, iso2_by_name=None, ax=None, show_legend=True):
    """Plot PageRank values and annual ranks for the dominant countries."""
    short_names = {
        "Korea, Republic of": "South Korea",
        "Netherlands, Kingdom of the": "Netherlands",
        "Russian Federation": "Russia",
        "Taiwan, Province of China": "Taiwan",
        "United Kingdom of Great Britain and Northern Ireland": "UK",
        "United States of America": "USA",
    }
    label_colors = GROUP_COLORS
    manual_iso2 = manual_iso2 or {}
    iso2_by_name = iso2_by_name or {}
    data = page_rank_table.copy()
    if "index" in data.columns:
        data = data.set_index("index")
    year_columns = [column for column in data.columns if str(column).strip().isdigit()]
    if not year_columns:
        raise ValueError("No year columns found in the PageRank table")
    numeric_values = data[year_columns].apply(pd.to_numeric, errors="coerce")
    annual_ranks = numeric_values.rank(ascending=False, method="first")
    countries_present = [country for country in dominant_countries if country in numeric_values.index]
    selected_values = numeric_values.loc[countries_present]
    first_year = numeric_values.apply(lambda row: row.first_valid_index(), axis=1)
    if order == "first_year":
        selected_values = selected_values.loc[
            sorted(selected_values.index, key=lambda country: (first_year[country], -selected_values.loc[country].mean()))
        ]
    else:
        selected_values = selected_values.loc[selected_values.mean(axis=1).sort_values(ascending=False).index]

    iso2_codes = [iso2_by_name.get(str(country).strip()) or manual_iso2.get(country)
                  for country in selected_values.index]
    is_north = pd.Series(iso2_codes, index=selected_values.index).isin(NORTH).to_numpy()
    if group_first:
        ordering = np.lexsort((np.arange(len(selected_values)), ~is_north))
        selected_values, is_north = selected_values.iloc[ordering], is_north[ordering]
    selected_ranks = annual_ranks.loc[selected_values.index, selected_values.columns]
    selected_values = selected_values.rename(index=lambda country: short_names.get(country, country))

    cmap = LinearSegmentedColormap.from_list("gray_to_main", [GREY, MAIN_COLOR])
    value_min, value_max = np.nanmin(selected_values.values), np.nanmax(selected_values.values)
    norm = Normalize(value_min, value_max)
    if ax is None:
        _, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, max(6, 0.5 * len(selected_values))))
    fig = ax.figure
    sns.heatmap(selected_values, cmap=cmap, vmin=value_min, vmax=value_max, cbar=False,
                ax=ax, yticklabels=selected_values.index, linewidths=LINE_WIDTH_THIN, linecolor=WHITE)
    rank_values, plot_values = selected_ranks.to_numpy(), selected_values.to_numpy()
    for row_index in range(rank_values.shape[0]):
        for column_index in range(rank_values.shape[1]):
            rank = rank_values[row_index, column_index]
            if np.isfinite(rank) and rank <= top_k:
                rgb = cmap(norm(plot_values[row_index, column_index]))[:3]
                luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                ax.text(column_index + 0.5, row_index + 0.5, int(rank), ha="center", va="center",
                        fontsize=FONT_SIZE_HEATMAP, fontweight="bold", color=WHITE if luminance < 0.5 else BLACK)
    ax.set_yticklabels(ax.get_yticklabels(), size=FONT_SIZE, rotation=0)
    ax.set_ylabel("")
    for label, north in zip(ax.get_yticklabels(), is_north):
        label.set_color(label_colors["Global North" if north else "Global South"])
    ax.set_xticks(np.arange(0, len(selected_values.columns), 5) + 0.5)
    ax.set_xticklabels(selected_values.columns[::5], size=FONT_SIZE, rotation=90)
    colorbar_axis = ax.inset_axes([1.02, 0, 0.015, 1])
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=colorbar_axis)
    colorbar.set_label("PageRank", size=FONT_SIZE)
    colorbar.ax.tick_params(axis="y", labelsize=FONT_SIZE)
    if show_legend:
        ax.legend(
            handles=[Patch(color=label_colors["Global North"], label="Global North"),
                     Patch(color=label_colors["Global South"], label="Global South")],
            loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
            fontsize=FONT_SIZE, ncol=2,
        )
    return fig

def plot_network_sensitivity(sensitivity_results):
    sensitivity_distance_exponents = sorted(sensitivity_results['alpha'].unique())
    sensitivity_neighbor_limits = sorted(sensitivity_results['k'].unique())

    n_rows = len(sensitivity_distance_exponents)
    n_cols = len(sensitivity_neighbor_limits)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(FIGURE_WIDTH_IN, 2.5*n_rows), 
                               sharex=True, sharey=True)

    highlight_color = MAIN_COLOR  # for k=5 and alpha=0.5
    default_color = GREY
    fit_start_year = 2010

    for i, distance_exponent in enumerate(sensitivity_distance_exponents):
        for j, neighbor_limit in enumerate(sensitivity_neighbor_limits):
            ax = axes[i, j]
        
            subset = sensitivity_results[(sensitivity_results['alpha'] == distance_exponent) & (sensitivity_results['k'] == neighbor_limit)].sort_values('index')
        
            is_highlight = (neighbor_limit == 5 and distance_exponent == 0.5)
            color = highlight_color if is_highlight else default_color
            linewidth = FAT_LINE_WIDTH if is_highlight else LINE_WIDTH
            alpha_line = 1.0 if is_highlight else LINE_ALPHA_MUTED
        
            ax.plot(subset['index'], subset['N_eff_relative'], 
                    color=color, linewidth=linewidth, alpha=alpha_line)
        
            # --- linear fit from 2005 onward ---
            fit_data = subset[subset['index'] >= fit_start_year].dropna(subset=['N_eff_relative'])
        
            if len(fit_data) >= 2:
                years = fit_data['index'].values
                values = fit_data['N_eff_relative'].values
                slope, intercept, r_value, p_value, std_err = stats.linregress(years, values)
                fit_line = slope * years + intercept
            
                dashed_line(ax, years, fit_line, alpha=FIT_LINE_ALPHA)
            
                ax.text(0.03, 0.05, f"slope={slope:.4f}\np={p_value:.3f}",
                        transform=ax.transAxes, fontsize=FONT_SIZE, va='bottom', ha='left',
                        bbox=dict(boxstyle='round', fc=WHITE, ec=GREY, alpha=ANNOTATION_ALPHA))
        
            if i == 0:
                ax.set_title(f'k={neighbor_limit}', fontsize=FONT_SIZE, loc="left")
            if j == 0:
                ax.set_ylabel(f'α={distance_exponent}', fontsize=FONT_SIZE)
        
            ax.grid(alpha=GRID_ALPHA)

    fig.text(0.5, 0.02, 'Year', ha='center', fontsize=FONT_SIZE)
    fig.text(0.02, 0.5, r'$N_{dominant}/N_{active}$', va='center', rotation='vertical', fontsize=FONT_SIZE)

    plt.tight_layout(rect=[0.03, 0.03, 1, 1])

    plt.show()


COL = {"North": GLOBAL_NORTH, "South": GLOBAL_SOUTH}
C03, C23 = GREY, MAIN_COLOR
SHORT = {"United Kingdom of Great Britain and Northern Ireland": "UK",
         "United States of America": "US",
         "Russian Federation": "Russia"}

def _grp(a):                      # Accept both short and full macroarea names.
    s = str(a).lower()
    return "South" if "south" in s else "North" if "north" in s else None

LABELS = {"excess": "Excess PageRank share: Global South",
          "excess_norm": "Normalised excess of PageRank from the Global South",
          "z": "z-score of PageRank from the Global South",
          "E": "Enrichment $E$ of PageRank from the Global South"}

def plot_enrichment_change(dd, groups, countries=None, years=(2003, 2023),
                           metric="excess", p_thr=0.05, figsize=None, save=None,
                           ax=None, show_legend=True):
    y0, y1 = years
    d = dd[dd["target"] != "ALL"].copy()
    d["excess"] = d["share"] - d["null_mean"]
    d["excess_norm"] = d["excess"] / (1 - d["null_mean"])
    if metric not in LABELS:
        raise ValueError(f"Unknown metric {metric!r}; choose from {sorted(LABELS)}.")
    if countries is not None:
        missing = sorted(set(countries) - set(d["target"]))
        if missing:
            warnings.warn("Countries not present in the enrichment table: " + ", ".join(missing))
        d = d[d["target"].isin(countries)]

    val = d.pivot(index="target", columns="year", values=metric)[[y0, y1]].dropna()
    pv = d.pivot(index="target", columns="year", values="p").loc[val.index, [y0, y1]]
    delta = val[y0].sort_values()  # Order countries by their initial value.
    val, pv = val.loc[delta.index], pv.loc[delta.index]

    g = {name: _grp(area) for name, area in groups.items()}

    def display_country_name(country):
        full_name = country_name(country)
        return SHORT.get(full_name, full_name)

    owns_figure = ax is None
    if owns_figure:
        if figsize is None:
            figsize = (FIGURE_WIDTH_IN, max(4.0, 0.38 * len(val) + 2))
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    y = np.arange(len(val))

    for yi, country in zip(y, val.index):
        color = COL.get(g.get(country), BLACK)
        x0, x1 = val.loc[country, y0], val.loc[country, y1]
        ax.annotate("", xy=(x1, yi), xytext=(x0, yi),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=LINE_WIDTH,
                                    shrinkA=4, shrinkB=4))
        for year, marker_color in ((y0, C03), (y1, C23)):
            significant = pv.loc[country, year] <= p_thr
            ax.scatter(val.loc[country, year], yi, s=HIGHLIGHT_MARKER_AREA, zorder=3,
                       facecolor=marker_color if significant else WHITE,
                       edgecolor=marker_color, linewidth=LINE_WIDTH)

        label_year = y0 if abs(x0) <= abs(x1) else y1
        label_x = val.loc[country, label_year]
        arrow_direction = np.sign(x1 - x0)
        direction = (-arrow_direction if label_year == y0 else arrow_direction)
        if direction == 0:
            direction = 1
        ax.annotate(
            display_country_name(country),
            xy=(label_x, yi), xytext=(8 * direction, 0),
            textcoords="offset points", ha="left" if direction > 0 else "right",
            va="center", fontsize=FONT_SIZE, fontweight="bold",
            color=BLACK, annotation_clip=False, zorder=5,
        )

    reference_vline(ax, 1 if metric == "E" else 0, zorder=0)
    ax.set_yticks(y)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.set_ylim(-0.7, len(val) - 0.3)
    ax.set_xlabel(LABELS[metric])
    ax.grid(axis="x", alpha=GRID_ALPHA)
    style_spines(ax, color=None, linewidth=None)

    handles = dumbbell_legend_handles(str(y0), str(y1), fr"$p\geq {p_thr}$")
    if show_legend:
        bottom_legend(fig, handles, ncol=3, fontsize=FONT_SIZE)
    if owns_figure:
        fig.tight_layout(rect=(0, 0.12 if show_legend else 0.02, 1, 1))

    max_abs_value = float(np.nanmax(np.abs(val.to_numpy()))) if val.size else 0.0
    x_limit = max(max_abs_value * 1.15, 0.1)
    for _ in range(8):
        ax.set_xlim(-x_limit, x_limit)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        label_extents = [
            artist.get_window_extent(renderer)
            for artist in ax.texts
            if artist.get_text() in {display_country_name(country) for country in val.index}
        ]
        if not label_extents:
            break
        axes_box = ax.bbox
        left_overflow = max(0.0, axes_box.x0 - min(extent.x0 for extent in label_extents))
        right_overflow = max(0.0, max(extent.x1 for extent in label_extents) - axes_box.x1)
        overflow = max(left_overflow, right_overflow)
        if overflow <= 1:
            break
        available_width = max(axes_box.width - 2 * overflow, axes_box.width * 0.5)
        x_limit *= axes_box.width / available_width

    if save:
        fig.savefig(save, dpi=SAVE_DPI, bbox_inches="tight")
    return fig, ax, delta


def plot_aspiration_network_dashboard(polycentrism_by_year, page_rank_table,
                                      dominant_countries, enrichment_table,
                                      country_groups, *, years=(2003, 2023),
                                      metric="excess", panel_titles=None, iso2_by_name=None):
    """Compose the three aspiration plots on a fixed-width, 2:1 dashboard."""
    panel_titles = panel_titles or {
        "polycentrism": "A: Polycentrism over time",
        "page_rank": "B: Dominant country PageRank",
        "enrichment": "C: Global South origin contribution",
    }
    dominant_count = len(set(dominant_countries))
    enrichment_count = enrichment_table.loc[
        enrichment_table["target"] != "ALL", "target"
    ].nunique()
    figure_height = 5
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, figure_height))
    grid = fig.add_gridspec(
        2, 2, width_ratios=(2, 1), height_ratios=(1, 1),
        hspace=0.3, wspace=0.3,
    )
    polycentrism_ax = fig.add_subplot(grid[0, 0])
    heatmap_ax = fig.add_subplot(grid[1, 0])
    enrichment_ax = fig.add_subplot(grid[:, 1])

    plot_polycentrism_trends(polycentrism_by_year, ax=polycentrism_ax)
    plot_dominant_country_heatmap(
        page_rank_table, dominant_countries, ax=heatmap_ax, show_legend=False,
        iso2_by_name=iso2_by_name,
    )
    plot_enrichment_change(
        enrichment_table, country_groups, countries=dominant_countries,
        years=years, metric=metric, ax=enrichment_ax, show_legend=False,
    )

    polycentrism_ax.set_title(panel_titles["polycentrism"], loc="left")
    heatmap_ax.set_title(panel_titles["page_rank"], loc="left")
    enrichment_ax.set_title(panel_titles["enrichment"], loc="left")
    legend_handles = dumbbell_legend_handles(str(years[0]), str(years[1]), "$p$ not significant")
    bottom_legend(fig, legend_handles, ncol=5, anchor=(0.5, -0.1), fontsize=FONT_SIZE)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.95, bottom=0.1)
    axes = {
        "polycentrism": polycentrism_ax,
        "page_rank": heatmap_ax,
        "enrichment": enrichment_ax,
    }
    return fig, axes
