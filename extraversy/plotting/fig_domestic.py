"""Figures of the domestic / international production section."""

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
from .legends import ColorLegend, SizeLegend, add_legends


def plot_metric_distribution(summary, color, ylabel, ylim=None, title="Metric distribution over time"):
    """Plot yearly quantiles from a precomputed distribution summary."""
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 7.0))
    plot_quantile_band(ax, summary["quantiles"], color=color, ylabel=ylabel, title=title, ylim=ylim)
    plt.tight_layout()
    return fig


def plot_international_distance_comparison(country_year_metrics, international_distance_metrics,
                                           title="International distance comparison", ax=None,
                                           annotate_countries=None, annotation_kwargs=None,
                                           annotation_offset_points=7, annotation_group_max_size=4,
                                           point_size_scale=1.0, point_edgewidth=SCATTER_EDGE_WIDTH,
                                           years=(2000, 2023)):
    y0, y1 = years
    # Countries without a publication count in the last year keep the minimum marker size.
    S = paired_year_frame(international_distance_metrics, "distance", years,
                          size_df=country_year_metrics)
    low, high = axis_limits(S)
    x_title = f"Distance domestic vs international, {y0}"
    y_title = f"Distance domestic vs international, {y1}"
    if ax is not None:
        plot_paired_bubbles_matplotlib(
            ax, S, x_column="f0", y_column="f1", size_column="diam",
            group_column="group", palette=GROUP_COLORS,
            edgecolor=BLACK, linewidth=point_edgewidth, size_is_diameter=True,
            size_scale=point_size_scale, annotate_countries=annotate_countries,
            annotation_kwargs=annotation_kwargs,
            annotation_offset_points=annotation_offset_points,
            annotation_group_max_size=annotation_group_max_size)
        ax.set_xlabel(x_title)
        ax.set_ylabel(y_title)
        return ax

    fig = plot_paired_bubbles_plotly(
        S, x_column="f0", y_column="f1", size_column="diam", group_column="group",
        palette=GROUP_COLORS, low=low, high=high, x_title=x_title, y_title=y_title, title=title,
        size_scale=point_size_scale, edgewidth=point_edgewidth,
        width=PLOTLY_FIGURE_WIDTH, height=1260)
    fig.show()


def plot_country_alpha_distribution(
    alpha_results, cumulative=False, group_by="group", title=None, ax=None,
    show_size_legend=True, show_color_legend=True, point_size_scale=1.0,
    annotate_countries=None, jitter_width=0.24, panel_title="Country-level alpha",
    size_legend_where=None, color_legend_where=None, legend_title_position="over",
):
    """Plot country-level alpha estimates with volume and region encoded."""
    results = alpha_results.copy()
    palette = GROUP_COLORS
    if group_by == "group":
        category_column = "group"
        category_order = ["Global North", "Global South"]
        category_palette = palette
    else:
        category_column = "area"
        category_order = results.groupby("area")["alpha"].median().sort_values().index.tolist()
        category_palette = {area: BLACK for area in category_order}

    low, high = results["log_ntotfinal"].min(), results["log_ntotfinal"].max()
    results["_plot_size"] = results["log_ntotfinal"]
    results["_plot_color"] = results["group"]
    results["_plot_category"] = results[category_column]
    results["_plot_label"] = (results["name"] if "name" in results
                              else results["country"].map(country_name))
    selected_labels = set(map(str, annotate_countries or []))
    results["_plot_annotate"] = (
        results["country"].astype(str).isin(selected_labels)
        | results["_plot_label"].astype(str).isin(selected_labels)
    )

    def size_transform(values):
        values = np.asarray(values, dtype=float)
        if high == low:
            return np.full_like(values, 127.5 * point_size_scale)
        return point_size_scale * (5 + 245 * ((values - low) / (high - low)) ** 1.5)

    ticks = list(range(int(np.ceil(low)), int(np.floor(high)) + 1))
    default_title = "Cumulative alpha by country group" if cumulative else "Country-level alpha by group"
    plot_title = None if title is False else (title or default_title)
    size_title = "$N_{tot}^{cum}$ last year" if cumulative else "$N_{tot}$ last year"
    owns_axis = ax is None
    fig, axes = plot_box_scatter_matplotlib(
        results, "alpha", "_plot_category", size_column="_plot_size",
        color_column="_plot_color", title=plot_title, panel_titles=[panel_title],
        category_order=category_order, category_palette=category_palette,
        color_palette=palette, size_title=size_title,
        color_title="UNCTAD classification", size_legend_values=ticks,
        size_legend_labels=[rf"$10^{{{value}}}$" for value in ticks],
        size_transform=size_transform, x_label="", figsize=(FIGURE_WIDTH_IN, 6.3),
        seed=0, jitter="uniform", ax=ax,
        show_size_legend=show_size_legend, show_color_legend=show_color_legend,
        size_legend_where=size_legend_where, color_legend_where=color_legend_where,
        legend_title_position=legend_title_position,
        annotation_column="_plot_annotate",
        annotation_values=[True] if selected_labels else None,
        annotation_label_column="_plot_label", jitter_width=jitter_width,
    )
    ax = axes[0]
    reference_vline(ax, 1)
    exponent = r"N_{tot}^{cum} \propto (N_{coll}^{cum})^{\alpha}" if cumulative else r"N_{tot} \propto N_{coll}^{\alpha}"
    ax.set_xlabel(rf"$\alpha$  (${exponent}$)")
    ax.set_ylabel("")
    style_spines(ax)
    if owns_axis:
        fig.tight_layout()
    return fig, axes


def plot_country_powerlaw_panels(
    country_year_data,
    fit_results,
    countries=("CN", "TN", "FR", "US"),
    axes=None,
    output_path="figures/alpha_panels.png",
    colorbar_orientation="vertical",
    title_prefix = None
):
    """Plot cumulative domestic and collaborative production by country.

    ``country_year_data`` is the prepared cumulative table (``country_alpha_data_cumulative``)."""
    data = country_year_data.copy()   # cumulative table prepared by analysis.domestic_international
    cmap = LinearSegmentedColormap.from_list("grey_to_main", [GREY, MAIN_COLOR])
    group_colors = GROUP_COLORS
    fits = fit_results.drop_duplicates("country").set_index("country")
    available = set(data["country"].dropna()) & set(fits.index)
    selected = [country for country in countries if country in available]
    if not selected:
        raise ValueError("No requested countries have data and a fitted regression.")

    years = data.loc[data["country"].isin(selected), "year"]
    year_norm = Normalize(years.min(), years.max())
    if axes is None:
        n_cols = min(2, len(selected))
        n_rows = int(np.ceil(len(selected) / n_cols))
        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(FIGURE_WIDTH_IN, 5.5 * n_rows),
            squeeze=False, layout="constrained",
        )
    else:
        axes = np.asarray(axes, dtype=object)
        fig = axes.flat[0].figure
    panel_axes = np.asarray(axes, dtype=object).reshape(-1)
    if len(panel_axes) < len(selected):
        raise ValueError("Provide one power law axis for each selected country.")
    for ax in panel_axes[len(selected):]:
        ax.set_visible(False)
    panel_axes = panel_axes[:len(selected)]

    for country, ax in zip(selected, panel_axes):
        country_data = data.loc[data["country"] == country]
        country_data = country_data[
            (country_data["Ntot_alpha"] > 0) & (country_data["Ncoll_alpha"] > 0)
        ]
        fit = fits.loc[country]
        ax.scatter(
            country_data["Ncoll_alpha"], country_data["Ntot_alpha"],
            c=country_data["year"], cmap=cmap, norm=year_norm,
            s=SCATTER_AREA, edgecolor=BLACK, linewidth=LINE_WIDTH_THIN, alpha=SCATTER_ALPHA_DENSE, zorder=3,
        )
        x_fit = np.logspace(
            np.log10(country_data["Ncoll_alpha"].min()),
            np.log10(country_data["Ncoll_alpha"].max()), 100,
        )
        ax.plot(
            x_fit, 10**fit["intercept"] * x_fit**fit["alpha"],
            color=group_colors[fit["group"]], linewidth=FAT_LINE_WIDTH,
            label=rf"$\alpha$ = {fit['alpha']:.2f} ± {fit['se']:.2f}, $R^2$ = {fit['r2']:.2f}",
        )
        dashed_line(
            ax, x_fit, country_data["Ntot_alpha"].iloc[0] * x_fit / country_data["Ncoll_alpha"].iloc[0],
            label=r"$\alpha = 1$",
        )
        ax.set(
            xscale="log", yscale="log",
            xlabel=r"$N_{coll}^{cum}$", ylabel=r"$N_{tot}^{cum}$",
        )
        title_to_plot = f"{country_name(country)} ({fit['group']})"
        if title_prefix is not None and len(title_prefix) == len(selected):
            title_to_plot = f"{title_prefix[selected.index(country)]}{title_to_plot}"
        ax.set_title(title_to_plot, loc="left")
        ax.grid(alpha=GRID_ALPHA)
        ax.tick_params(axis="both", labelsize=FONT_SIZE)
        ax.legend(frameon=False, loc="upper left", fontsize=FONT_SIZE)
        sns.despine(ax=ax)

    colorbar = fig.colorbar(
        ScalarMappable(norm=year_norm, cmap=cmap),
        ax=panel_axes.tolist(), orientation=colorbar_orientation,
        location="bottom" if colorbar_orientation == "horizontal" else "right",
        shrink=1.0 if colorbar_orientation == "horizontal" else 0.8,
        pad= 0.02,
        aspect=40 if colorbar_orientation == "horizontal" else 20,
    )
    colorbar.set_label("Year", size=FONT_SIZE, labelpad=4)
    colorbar.ax.tick_params(labelsize=FONT_SIZE)
    if output_path is not None:
        save_figure(fig, output_path, dpi=SAVE_DPI, transparent=True, bbox_inches="tight")
    return fig, axes


def plot_country_alpha_dashboard(
    country_year_data,
    alpha_results,
    countries=("CN", "TN", "FR", "US"),
    output_path="figures/alpha_dashboard.png",
    title="Cumulative country alpha and production trajectories",
    point_size_scale=1.5,
    annotate_countries=None,
    jitter_width=0.24,
):
    """Combine the cumulative alpha distribution and country power law panels."""
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 8.0), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[2, 1, 1])
    alpha_ax = fig.add_subplot(grid[0, :])
    country_axes = np.array([
        [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])],
        [fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])],
    ])

    plot_country_alpha_distribution(
        alpha_results, cumulative=True, title=False, panel_title="A: Country-level alpha", ax=alpha_ax,
        show_size_legend=True, show_color_legend=False,
        size_legend_where="above right", legend_title_position="beside",
        point_size_scale=point_size_scale,
        annotate_countries=annotate_countries,
        jitter_width=jitter_width,
    )
    y_tick_colors = GROUP_COLORS
    for tick in alpha_ax.get_yticklabels():
        if tick.get_text() in y_tick_colors:
            tick.set_color(y_tick_colors[tick.get_text()])

    plot_country_powerlaw_panels(
        country_year_data, alpha_results, countries=countries,
        axes=country_axes, output_path=None, colorbar_orientation="horizontal", title_prefix=["B: ", "C: ", "D: ", "E: "]
    )
    for ax in [alpha_ax, *country_axes.flat]:
        style_spines(ax, color=None, linewidth=None)
        # ax.set_title(ax.get_title(), loc="left")
    # fig.suptitle(title, x=alpha_ax.get_position().x0, ha="left")
    if output_path is not None:
        # save_figure(fig, output_path, dpi=SAVE_DPI, transparent=True, bbox_inches="tight")
        save_figure(fig, output_path, backend="pgf", bbox_inches="tight")
    return fig, {"alpha": alpha_ax, "powerlaw": country_axes}


def plot_domestic_international_dashboard(country_year_metrics, international_distance_metrics,
                                         domestic_quantiles, distance_quantiles,
                                         title=None,
                                         panel_titles=None, annotate_domestic_countries=None,
                                         annotate_international_countries=None,
                                         domestic_annotation_kwargs=None,
                                         international_annotation_kwargs=None,
                                         domestic_annotation_offset_points=7,
                                         international_annotation_offset_points=7,
                                         domestic_annotation_group_max_size=4,
                                         international_annotation_group_max_size=4,
                                         domestic_point_size_scale=1,
                                         international_point_size_scale=1.0,
                                         domestic_point_edgewidth=SCATTER_EDGE_WIDTH,
                                         international_point_edgewidth=SCATTER_EDGE_WIDTH,
                                         domestic_years=(2013, 2023),
                                         international_years=(2000, 2023),
                                         size_legend_ticks=(1e3, 1e4, 1e5)):
    """Compose yearly distributions and matched-year comparisons.

    ``domestic_years`` / ``international_years`` are the (first, last) years compared
    in panels C and D. The bubbles of C and D are sized by the publication count of the last year; the size
    legend (``size_legend_ticks``) follows the marker scale of panel C.

    Annotation arguments accept individual names or explicit groups, for example
    ["France", ["US", "Russia"]].
    """
    panel_titles = panel_titles or {
        "domestic": "Domestic production share",
        "distance": "Domestic/international distance",
        "comparison": "Domestic production by country",
        "international_comparison": "International distance comparison",
    }
    domestic_q, distance_q = domestic_quantiles, distance_quantiles   # yearly quantile tables from the analysis

    year0, year1 = domestic_years
    paired = paired_year_frame(country_year_metrics, "frac_national", domestic_years)
    palette = GROUP_COLORS

    panels = [
        {"plot": plot_quantile_band, "data": {"quantiles": domestic_q},
         "kwargs": {"color": MAIN_COLOR, "ylabel": "Fraction of domestic production",
                    "ylim": (0.3, 1.02)}, "title": "A: " +  panel_titles["domestic"],
         "row": 0, "col": 0, "key": "domestic_distribution"},
        {"plot": plot_quantile_band, "data": {"quantiles": distance_q},
         "kwargs": {"color": MAIN_COLOR,
                    "ylabel": "Distance between domestic and international"},
         "title": "B: " +  panel_titles["distance"], "row": 0, "col": 1,
         "key": "distance_distribution"},
        {"plot": plot_paired_bubbles_matplotlib, "data": {"data": paired},
         "kwargs": {"x_column": "f0", "y_column": "f1", "size_column": "diam",
                    "group_column": "group", "palette": palette,
                    "edgecolor": BLACK,
                    "size_is_diameter": True,
                    "size_scale": domestic_point_size_scale,
                    "linewidth": domestic_point_edgewidth,
                    "annotate_countries": annotate_domestic_countries,
                    "annotation_kwargs": domestic_annotation_kwargs,
                    "annotation_offset_points": domestic_annotation_offset_points,
                    "annotation_group_max_size": domestic_annotation_group_max_size},
         "title": "C: " + panel_titles.get("comparison", "Domestic production by country"),
         "row": 1, "col": 0, "key": "domestic_comparison"},
        {"plot": plot_international_distance_comparison,
         "data": {"country_year_metrics": country_year_metrics,
                  "international_distance_metrics": international_distance_metrics},
         "kwargs": {"annotate_countries": annotate_international_countries,
                    "annotation_kwargs": international_annotation_kwargs,
                    "annotation_offset_points": international_annotation_offset_points,
                    "annotation_group_max_size": international_annotation_group_max_size,
                    "point_size_scale": international_point_size_scale,
                    "point_edgewidth": international_point_edgewidth,
                    "years": international_years},
         "title": "D: " + panel_titles.get("international_comparison",
                                   "International distance comparison"),
         "row": 1, "col": 1, "key": "international_comparison"},
    ]
    fig, axes, results = compose_matplotlib_dashboard(
        panels, nrows=2, ncols=2, figsize=(FIGURE_WIDTH_IN, 7.0), height_ratios=[4, 7],
        title=title, layout=None)
    axes[1, 0].set_xlabel(f"Fraction domestic production, {year0}")
    axes[1, 0].set_ylabel(f"Fraction domestic production, {year1}")
    axes[1, 1].set_xlabel(f"Distance domestic vs international, {international_years[0]}")
    axes[1, 1].set_ylabel(f"Distance domestic vs international, {international_years[1]}")
    fig.subplots_adjust(left=0.08, right=0.96, top=0.94, bottom=0.19,
                        hspace=0.35, wspace=0.25)
    n_max = paired["N1_plot"].max()
    marker_area = lambda n: (bubble_diameter(pd.Series([n, n_max])).iloc[0] * domestic_point_size_scale) ** 2
    add_legends(axes, [
        SizeLegend("$N_{tot}$ last year", size_legend_ticks, area_function=marker_area, where="under left",
                   labels=[rf"$10^{{{int(round(np.log10(tick)))}}}$" for tick in size_legend_ticks]),
        ColorLegend("UNCTAD classification", palette, where="under right"),
    ], gap_pt=16)
    return fig, axes, results
