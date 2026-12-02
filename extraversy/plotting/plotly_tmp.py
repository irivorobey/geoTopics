"""Plotly versions of the plots (interactive figures) -- temporary home.

Everything Plotly-specific lives here, apart from the Matplotlib code in the notebook and in
the other plotting modules. Functions return (or show) a plotly.graph_objects.Figure.
"""

import matplotlib.colors as mcolors
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from countries import NORTH
from .atoms import jitter_offsets
from .prep import CITATION_LEVEL_TITLES, axis_limits, paired_year_frame, zscore_box_scatter_args
from .style import (
    BLACK, GREY, WHITE, MAIN_COLOR, GROUP_COLORS,
    LINE_WIDTH, LINE_WIDTH_THIN, SCATTER_ALPHA, SCATTER_EDGE_WIDTH, BOX_FILL_ALPHA,
    PLOTLY_FIGURE_WIDTH, PLOTLY_FONT_FAMILY, PLOTLY_FONT_SIZE,
)


# --- Shared layout --------------------------------------------------------------

def plotly_layout(fig, title, width, height, **layout):
    """Shared Plotly layout: serif font, white template, left-aligned title."""
    fig.update_layout(
        font=dict(family=PLOTLY_FONT_FAMILY, size=PLOTLY_FONT_SIZE),
        template="plotly_white",
        title=dict(text=title, x=0, xanchor="left"),
        width=width, height=height, **layout,
    )
    return fig


def plotly_dashed_line():
    """Line spec for dashed reference lines in Plotly shapes / vlines."""
    return dict(color=BLACK, width=LINE_WIDTH, dash="dash")


# --- Box + scatter ----------------------------------------------------------------

def plot_box_scatter_plotly(data, value_columns, category_column, *, size_column=None, color_column=None,
                            title="Distribution with observations", panel_titles=None,
                            category_order=None, category_palette=None, color_palette=None,
                            size_title="Point size", color_title="Point color",
                            size_legend_values=None, size_legend_labels=None, marker_size_transform=None,
                            value_transform=None, hover_data_columns=None, hovertemplate=None,
                            jitter="swarm", x_label=None, width=PLOTLY_FIGURE_WIDTH, height=None, seed=0):
    """Draw interactive horizontal box-and-scatter panels with separate size/color legends."""
    values = [value_columns] if isinstance(value_columns, str) else list(value_columns)
    panel_titles = values if panel_titles is None else panel_titles
    category_order = category_order or list(data[category_column].dropna().unique())
    category_palette, color_palette = category_palette or {}, color_palette or {}
    rng = np.random.default_rng(seed)
    positions = {category: i for i, category in enumerate(category_order)}
    fig = make_subplots(rows=len(values), cols=1, subplot_titles=panel_titles, vertical_spacing=0.08)
    for annotation in fig.layout.annotations or []:
        annotation.update(x=0, xanchor="left")
    color_values = list(data[color_column].dropna().unique()) if color_column else [None]
    for row, value_col in enumerate(values, 1):
        valid = data.dropna(subset=[value_col, category_column]).copy()
        for category, y_pos in positions.items():
            subset = valid[valid[category_column] == category]
            x = subset[value_col].to_numpy(dtype=float)
            x = value_transform(x) if value_transform else x
            good = np.isfinite(x)
            x, subset = x[good], subset.iloc[np.flatnonzero(good)]
            if len(x):
                fig.add_trace(go.Box(x=x, y0=y_pos, orientation="h", width=0.55, boxpoints=False,
                                     fillcolor=category_palette.get(category, GREY),
                                     line=dict(color=BLACK, width=LINE_WIDTH_THIN), showlegend=False, hoverinfo="skip"), row=row, col=1)
            for color_value in color_values:
                points = subset if color_value is None else subset[subset[color_column] == color_value]
                if points.empty:
                    continue
                px = points[value_col].to_numpy(dtype=float)
                px = value_transform(px) if value_transform else px
                offsets = jitter_offsets(px, rng, jitter)
                marker_size = marker_size_transform(points[size_column].to_numpy(dtype=float)) if size_column and marker_size_transform else None
                if marker_size is None and size_column:
                    size_values = np.log10(np.clip(points[size_column].astype(float), 1, None))
                    size_limits = np.log10(np.clip([data[size_column].min(), data[size_column].max()], 1, None))
                    marker_size = np.interp(size_values, size_limits, [7, 24]) if size_limits[1] > size_limits[0] else np.full(len(points), 10.0)
                elif marker_size is None:
                    marker_size = 8
                point_customdata = points[hover_data_columns].to_numpy() if hover_data_columns else None
                color = color_palette.get(color_value, GREY) if color_column else GREY
                fig.add_trace(go.Scatter(x=px, y=y_pos + offsets, mode="markers",
                                         marker=dict(size=marker_size, color=color, opacity=SCATTER_ALPHA,
                                                     line=dict(color=GREY, width=LINE_WIDTH_THIN)),
                                         customdata=point_customdata,
                                         name=str(color_value) if color_column else "observations",
                                         legendgroup=f"color-{color_value}", legend="legend2",
                                         showlegend=bool(color_column and row == 1),
                                         hovertemplate=hovertemplate or f"{category}<br>{value_col}: %{{x:.3g}}<extra></extra>"), row=row, col=1)
        fig.update_yaxes(tickmode="array", tickvals=list(positions.values()),
                         ticktext=[str(v) for v in positions], autorange="reversed", row=row, col=1)
        fig.update_xaxes(title_text=x_label or value_col, row=row, col=1)
    if size_column:
        size_legend_values = size_legend_values or list(np.nanquantile(data[size_column].dropna(), [0.25, 0.5, 0.75]))
        lo, hi = data[size_column].min(), data[size_column].max()
        for i, value in enumerate(size_legend_values):
            log_limits = np.log10(np.clip([lo, hi], 1, None))
            diameter = (float(np.asarray(marker_size_transform([value]))[0]) if marker_size_transform else
                        float(np.interp(np.log10(max(float(value), 1)), log_limits, [7, 24])) if log_limits[1] > log_limits[0] else 10)
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                                     marker=dict(size=diameter, color=GREY),
                                     name=(size_legend_labels[i] if size_legend_labels else f"{value:g}"),
                                     legend="legend", showlegend=True, hoverinfo="skip"))
    plotly_layout(fig, title, width, height or max(500, 420 * len(values)),
                  legend=dict(title=size_title, x=0, y=1.14, xanchor="left", orientation="h"),
                  legend2=dict(title=color_title, x=1, y=1.14, xanchor="right", orientation="h"),
                  margin=dict(t=130))
    return fig


# --- Paired-year bubbles ----------------------------------------------------------

def plot_paired_bubbles_plotly(data, *, x_column, y_column, size_column,
                               group_column, palette, low, high, x_title, y_title,
                               title="Matched-year comparison", size_is_diameter=True,
                               size_scale=1.0, edgewidth=SCATTER_EDGE_WIDTH,
                               width=PLOTLY_FIGURE_WIDTH, height=1260):
    """Create an interactive matched-year bubble plot with a 1:1 reference line."""
    fig = go.Figure()
    fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high,
                  line=plotly_dashed_line(), layer="below")
    for group, color in palette.items():
        subset = data[data[group_column] == group]
        if subset.empty:
            continue
        marker_values = subset[size_column] * size_scale
        marker_size = marker_values if size_is_diameter else np.sqrt(marker_values)
        names = subset["name"].to_numpy() if "name" in subset else subset.index.to_numpy()
        weights = subset["N1"].to_numpy() if "N1" in subset else np.full(len(subset), np.nan)
        fig.add_trace(go.Scatter(
            x=subset[x_column], y=subset[y_column], mode="markers", name=group,
            marker=dict(size=marker_size, color=color, opacity=SCATTER_ALPHA,
                        line=dict(color=WHITE, width=edgewidth)),
            customdata=np.c_[names, weights],
            hovertemplate=("<b>%{customdata[0]}</b><br>" + x_title + ": %{x:.2f}<br>" +
                           y_title + ": %{y:.2f}<br>Ntot: %{customdata[1]:,.0f}<extra></extra>"),
        ))
    plotly_layout(fig, title, width, height,
                      xaxis=dict(title=x_title, range=[low, high]),
                      yaxis=dict(title=y_title, range=[low, high], scaleanchor="x", scaleratio=1),
                      legend=dict(title="UNCTAD classification"), hoverlabel=dict(bgcolor=WHITE))
    return fig


def plot_domestic_share_comparison(country_year_metrics, title="Domestic production share comparison",
                                  years=(2013, 2023)):
    y0, y1 = years
    S = paired_year_frame(country_year_metrics, "frac_national", years)
    low, high = axis_limits(S)
    fig = plot_paired_bubbles_plotly(
        S, x_column="f0", y_column="f1", size_column="diam", group_column="group",
        palette=GROUP_COLORS, low=low, high=high,
        x_title=f"Fraction domestic production, {y0}", y_title=f"Fraction domestic production, {y1}", title=title,
        width=PLOTLY_FIGURE_WIDTH, height=1260)
    fig.show()


# --- Alpha estimates --------------------------------------------------------------

def plot_country_alpha_interactive(alpha_results, group_by="group", title="Cumulative alpha by country group"):
    """Show the cumulative country-level alpha estimates as a Plotly box and scatter plot."""
    results = alpha_results.copy()
    palette = GROUP_COLORS
    if group_by == "group":
        category_column = "group"
        category_order = ["Global North", "Global South"]
    else:
        category_column = "area"
        category_order = results.groupby("area")["alpha"].median().sort_values().index.tolist()

    results["_plot_category"] = results[category_column]
    y_positions = {category: index for index, category in enumerate(category_order)}
    rng = np.random.default_rng(0)
    results["_plot_y"] = results[category_column].map(y_positions) + rng.uniform(-0.15, 0.15, len(results))

    size_low, size_high = results["log_ntotfinal"].min(), results["log_ntotfinal"].max()
    if size_high == size_low:
        results["_plot_size"] = 12.5
    else:
        area = 5 + 245 * ((results["log_ntotfinal"] - size_low) / (size_high - size_low)) ** 1.5
        results["_plot_size"] = np.sqrt(area) * 1.6

    def rgba(color, opacity):
        red, green, blue = (int(channel * 255) for channel in mcolors.to_rgb(color))
        return f"rgba({red},{green},{blue},{opacity})"

    fig = go.Figure()
    for category in category_order:
        category_data = results[results[category_column] == category]
        color = palette.get(category, BLACK)
        fig.add_trace(go.Box(
            x=category_data["alpha"], y0=y_positions[category], orientation="h", width=0.6,
            fillcolor=rgba(color, BOX_FILL_ALPHA), line=dict(color=color, width=LINE_WIDTH),
            boxpoints=False, showlegend=False, hoverinfo="skip",
        ))

    for group, color in palette.items():
        group_data = results[results["group"] == group]
        fig.add_trace(go.Scatter(
            x=group_data["alpha"], y=group_data["_plot_y"], mode="markers", name=group,
            marker=dict(size=group_data["_plot_size"], sizemode="diameter", color=color,
                        opacity=SCATTER_ALPHA, line=dict(color=MAIN_COLOR, width=LINE_WIDTH_THIN)),
            customdata=np.c_[group_data["name"], group_data["area"], group_data["se"],
                             group_data["r2"], group_data["n"], group_data["ntotfinal"],
                             group_data["qvalue_alpha1"]],
            hovertemplate=("<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                           "α = %{x:.2f} ± %{customdata[2]:.2f}<br>"
                           "R² = %{customdata[3]:.2f}, n = %{customdata[4]:.0f} years<br>"
                           "Cumulative Ntot, final year: %{customdata[5]:,.0f}<br>"
                           "q (α = 1): %{customdata[6]:.3f}<extra></extra>"),
        ))

    fig.add_vline(x=1, line=plotly_dashed_line())
    plotly_layout(
        fig, title, PLOTLY_FIGURE_WIDTH, 650 if group_by == "group" else 870,
        xaxis=dict(title="α  (N<sub>tot</sub><sup>cum</sup> ∝ (N<sub>coll</sub><sup>cum</sup>)<sup>α</sup>)"),
        yaxis=dict(tickmode="array", tickvals=list(y_positions.values()),
                   ticktext=list(y_positions.keys()), autorange="reversed", title=""),
        legend=dict(title="UNCTAD classification"), hoverlabel=dict(bgcolor=WHITE),
    )
    return fig


# --- Citation z-scores ------------------------------------------------------------

def plot_zscore_boxplots_plotly(z_scores, weights_by_country, north=NORTH, symlog=False, lin=2.0,
                                xlims=None, pad=0.04, size_label="Citations received (weighted)",
                                size_ticks=(1e3, 1e4, 1e5, 1e6), seed=0, width=PLOTLY_FIGURE_WIDTH, height=1250,
                                title="Citation z-scores by country group",
                                panel_titles=None, color_label="Citation cluster"):
    data, kwargs = zscore_box_scatter_args(
        z_scores, weights_by_country, north=north, symlog=symlog, lin=lin,
        size_title=size_label, color_title=color_label, size_legend_values=size_ticks)
    fig = plot_box_scatter_plotly(
        data, [f"zscore_{i}" for i in range(3)], "group", title=title,
        panel_titles=panel_titles or CITATION_LEVEL_TITLES, width=width, height=height, seed=seed, **kwargs)
    if xlims is not None:
        transform = kwargs["value_transform"]
        transformed_lims = transform(np.asarray(xlims, dtype=float)) if transform else xlims
        for row in range(1, 4):
            fig.update_xaxes(range=list(transformed_lims), row=row, col=1)
    return fig


# --- Unused leftovers (kept for now) ----------------------------------------------

def _header(fig, text, rank, group):
    """Legend entry without a marker, used as a section title."""
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                             marker=dict(size=0.1, opacity=0), name=f"<b>{text}</b>",
                             legendgroup=group, legendrank=rank,
                             showlegend=True, hoverinfo="skip"))


def size_to_diameter(n, lo, hi, dmin=3, dmax=15):
    return np.interp(np.log10(np.clip(n, 1, None)),
                     [np.log10(lo), np.log10(hi)], [dmin, dmax])
