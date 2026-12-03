"""Generic chart builders: box-and-scatter, quantile bands, paired bubbles, dashboard composer."""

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


# Generalized box-and-scatter plotting functions

def plot_box_scatter_matplotlib(data, value_columns, category_column, *, size_column=None, color_column=None,
                                title="Distribution with observations", panel_titles=None,
                                category_order=None, category_palette=None, color_palette=None,
                                size_title="Point size", color_title="Point color",
                                size_legend_values=None, size_legend_labels=None, size_transform=None,
                                value_transform=None, x_label=None, figsize=None, seed=0,
                                show_size_legend=True, show_color_legend=True,
                                size_area_range=(5, 60), scatter_edgecolor=MAIN_COLOR, jitter="swarm",
                                box_alpha=1, box_edgecolor=MAIN_COLOR, box_fillcolor=WHITE, ax=None,
                                annotation_column=None, annotation_values=None,
                                annotation_label_column=None, annotation_fontsize=FONT_SIZE_ANNOTATION,
                                annotation_color=MAIN_COLOR, annotation_row_offset=0.5,
                                annotation_gap=5, annotation_group_max_size=5, jitter_width=0.15,
                                size_reference=None, size_legend_where=None, color_legend_where=None,
                                value_ticks=None, legend_title_position="over"):
    """Draw one horizontal box-and-scatter panel per value column.

    ``value_transform`` rescales the values before drawing. With ``value_ticks`` (a list of original
    values, or a function of the panel's original values returning one) the x ticks are placed at the
    transformed positions but labelled with the original values.

    ``show_size_legend`` / ``show_color_legend`` switch the legends on. With the default placement
    they sit above the first panel; pass ``size_legend_where`` / ``color_legend_where`` (for example
    ``"above left"``, ``"under center"``, ``"right"``; see :mod:`plotting.legends`) to place them
    around the whole plot instead.
    """
    values = [value_columns] if isinstance(value_columns, str) else list(value_columns)
    panel_titles = values if panel_titles is None else panel_titles
    category_order = category_order or list(data[category_column].dropna().unique())
    category_palette = category_palette or {}
    color_palette = color_palette or {}
    rng = np.random.default_rng(seed)
    n_panels = len(values)
    owns_figure = ax is None
    if owns_figure:
        fig, axes = plt.subplots(n_panels, 1, figsize=figsize or (FIGURE_WIDTH_IN, 3.6 * n_panels),
                                 squeeze=False, sharex=True)
        axes = axes[:, 0]
    else:
        if n_panels != 1:
            raise ValueError("An externally supplied axis supports exactly one value column")
        fig, axes = ax.figure, np.asarray([ax], dtype=object)
    positions = {category: i for i, category in enumerate(category_order)}
    color_values = list(data[color_column].dropna().unique()) if color_column else []

    for ax, value_col, panel_title in zip(axes, values, panel_titles):
        valid = data.dropna(subset=[value_col, category_column]).copy()
        point_labels = []
        for category, y_pos in positions.items():
            subset = valid[valid[category_column] == category]
            vals = subset[value_col].to_numpy(dtype=float)
            vals = value_transform(vals) if value_transform else vals
            vals = vals[np.isfinite(vals)]
            if len(vals):
                draw_box(ax, vals, y_pos, edgecolor=box_edgecolor, fillcolor=box_fillcolor, alpha=box_alpha)
            subset = subset.dropna(subset=[size_column]) if size_column else subset
            if subset.empty:
                continue
            x = subset[value_col].to_numpy(dtype=float)
            x = value_transform(x) if value_transform else x
            y = y_pos + jitter_offsets(x, rng, jitter, jitter_width)
            reference = data[size_column] if size_reference is None else np.asarray(size_reference, dtype=float)
            areas = (scatter_areas(subset[size_column], reference, transform=size_transform,
                                   area_range=size_area_range) if size_column else 35)
            draw_scatter(ax, x, y, areas, colors=subset[color_column] if color_column else None,
                         palette=color_palette, order=color_values, edgecolor=scatter_edgecolor)
            if annotation_column and annotation_values:
                point_labels += label_candidates(
                    subset, x, y, y_pos, areas, column=annotation_column,
                    values=annotation_values, label_column=annotation_label_column)
        if value_transform and value_ticks is not None:
            raw = valid[value_col].to_numpy(dtype=float)
            ticks = np.asarray(value_ticks(raw) if callable(value_ticks) else value_ticks, dtype=float)
            ax.set_xticks(value_transform(ticks))
            ax.set_xticklabels([f"{tick:g}".replace("-", "\u2212") for tick in ticks])
        format_category_axis(ax, positions, panel_title,
                             label_padding=annotation_row_offset + 0.4 if point_labels else None)
        if point_labels:
            point_x, point_y, point_rows, point_texts, point_areas = zip(*point_labels)
            annotate_points(
                ax, point_x, point_y, point_areas, point_texts,
                rows=point_rows, keys=point_rows, row_offset=annotation_row_offset,
                max_group_size=annotation_group_max_size, gap_px=annotation_gap,
                color=annotation_color, font_size=annotation_fontsize)
        style_spines(ax)

    axes[-1].set_xlabel(x_label or values[0])
    if size_legend_where or color_legend_where:
        from .legends import ColorLegend, SizeLegend, add_legends
        specs = []
        if show_size_legend and size_column and size_title is not None and data[size_column].notna().any():
            ticks = size_legend_values or list(np.nanquantile(data[size_column].dropna(), [0.25, 0.5, 0.75]))
            specs.append(SizeLegend(size_title, ticks, (np.nanmin(data[size_column]), np.nanmax(data[size_column])),
                                    area_range=size_area_range, labels=size_legend_labels,
                                    where=size_legend_where or "above left",
                                    title_position=legend_title_position))
        if show_color_legend and color_column and color_values and color_title is not None:
            specs.append(ColorLegend(color_title, {str(v): color_palette.get(v, GREY) for v in color_values},
                                     where=color_legend_where or "above right",
                                     title_position=legend_title_position))
        layout_figure_header(fig, axes, title, has_legend=False, owns_figure=owns_figure)
        if specs:
            add_legends(axes, specs)
        return fig, axes
    legend_rows = []
    legend_offset = 0 if panel_title is None else 0.05

    if show_size_legend and size_column and size_title is not None and data[size_column].notna().any():
        if size_legend_values is None:
            size_legend_values = list(np.nanquantile(data[size_column].dropna(), [0.25, 0.5, 0.75]))
        if size_legend(fig, axes[0], size_legend_values,
                       np.nanmin(data[size_column]), np.nanmax(data[size_column]),
                       title=size_title, labels=size_legend_labels,
                       area_range=size_area_range, offset=legend_offset):
            legend_rows.append("size")
    if show_color_legend and color_column and color_values and color_title is not None:
        color_legend(fig, axes[0], color_values, color_palette, title=color_title, offset=legend_offset)
        legend_rows.append("color")
    layout_figure_header(fig, axes, title, has_legend=bool(legend_rows), owns_figure=owns_figure)
    return fig, axes


# Generalized quantile-band and paired-year comparison plots

def plot_quantile_band(ax, quantiles, *, color, ylabel="", title=None, ylim=None, xlabel="Year",
                      ribbon_labels=("5-95%", "10-90%", "25-75%", "Median")):
    """Add nested quantile ribbons and a median line to a Matplotlib axis."""
    for lower, upper, alpha, label in [(0.05, 0.95, QUANTILE_BAND_ALPHAS[0], ribbon_labels[0]),
                                       (0.10, 0.90, QUANTILE_BAND_ALPHAS[1], ribbon_labels[1]),
                                       (0.25, 0.75, QUANTILE_BAND_ALPHAS[2], ribbon_labels[2])]:
        ax.fill_between(quantiles.index, quantiles[lower], quantiles[upper],
                        color=color, alpha=alpha, linewidth=0, label=label)
    ax.plot(quantiles.index, quantiles[0.50], color=color, linewidth=FAT_LINE_WIDTH, label=ribbon_labels[3])
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if title:
        ax.set_title(title, loc="left")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(loc="best")
    ax.grid(alpha=GRID_ALPHA)
    return ax

def annotate_paired_bubbles_matplotlib(ax, data, selected_countries, *, x_column, y_column,
                                         size_column, size_is_diameter=False, size_scale=1.0,
                                         max_group_size=4, annotation_offset_points=7,
                                         annotation_kwargs=None):
    """Annotate selected countries without collisions.

    Nested country lists force a shared group label; a flat list groups only overlapping markers.
    """
    if data.empty or not selected_countries:
        return
    groups, explicit, names = resolve_label_groups(data, selected_countries)
    selected = sorted({position for group in groups for position in group})
    if not selected:
        return
    local = {position: k for k, position in enumerate(selected)}
    selected_data = data.iloc[selected]
    x_values = selected_data[x_column].to_numpy(dtype=float)
    y_values = selected_data[y_column].to_numpy(dtype=float)
    plot_data = data.dropna(subset=[x_column, y_column, size_column])
    return annotate_points(
        ax, x_values, y_values,
        marker_areas(selected_data[size_column], size_scale, size_is_diameter), names[selected],
        groups=[[local[position] for position in group] for group in groups] if explicit else None,
        max_group_size=max_group_size, above_score=y_values - x_values,
        obstacles=(plot_data[x_column], plot_data[y_column],
                   marker_areas(plot_data[size_column], size_scale, size_is_diameter)),
        offset_points=annotation_offset_points, style=annotation_kwargs)


def plot_paired_bubbles_matplotlib(ax, data, *, x_column, y_column, size_column,
                                   group_column, palette, edgecolor=WHITE,
                                   alpha=SCATTER_ALPHA, linewidth=SCATTER_EDGE_WIDTH, size_is_diameter=False,
                                   size_scale=1.0, annotate_countries=None, annotation_kwargs=None,
                                   annotation_offset_points=7, annotation_group_max_size=4):
    """Add grouped bubbles and a 1:1 reference line to a Matplotlib axis."""
    minimum_xy = min(data[x_column].min(), data[y_column].min())
    axis_low, axis_high = max(float(minimum_xy) - 0.2, 0.0), 1.1
    ax.set_xlim(axis_low, axis_high)
    ax.set_ylim(axis_low, axis_high)
    dashed_line(ax, [axis_low, axis_high], [axis_low, axis_high], color=MAIN_COLOR, zorder=1)
    for group, color in palette.items():
        subset = data[data[group_column] == group]
        if subset.empty:
            continue
        sizes = subset[size_column].to_numpy(dtype=float) * size_scale
        ax.scatter(subset[x_column], subset[y_column],
                   s=sizes ** 2 if size_is_diameter else sizes, color=color, alpha=alpha,
                   edgecolors=edgecolor, linewidths=linewidth, label=group, zorder=2)
    ax.set_aspect("equal", adjustable="box")
    annotate_paired_bubbles_matplotlib(
        ax, data, annotate_countries, x_column=x_column, y_column=y_column,
        size_column=size_column, size_is_diameter=size_is_diameter, size_scale=size_scale,
        max_group_size=annotation_group_max_size,
        annotation_offset_points=annotation_offset_points,
        annotation_kwargs=annotation_kwargs,
    )
    return ax


def compose_matplotlib_dashboard(panels, *, nrows, ncols, figsize=None,
                                height_ratios=None, width_ratios=None,
                                sharex=False, sharey=False,
                                title=None, title_kwargs=None,
                                layout=None, panel_spacing=None):
    """Arrange independent Matplotlib plotting functions in a dashboard grid.

    Each panel is a mapping with a ``plot`` callable and optional ``data``,
    ``kwargs``, ``title``, ``row``, ``col``, ``rowspan``, and ``colspan`` keys.
    Rows and columns are zero-based. Plot functions should accept ``ax`` as a
    keyword argument and draw into that axis. A plot function's return value is
    stored in the returned panel-results mapping.

    Example::

        panels = [
            {"plot": plot_distribution, "data": summary, "kwargs": {"color": MAIN_COLOR},
             "title": "Distribution", "row": 0, "col": 0},
            {"plot": plot_scatter, "data": country_data,
             "kwargs": {"x": "x", "y": "y"}, "row": 0, "col": 1},
        ]
        fig, axes, results = compose_matplotlib_dashboard(
            panels, nrows=1, ncols=2, figsize=(12, 5))
    """
    if nrows < 1 or ncols < 1:
        raise ValueError("nrows and ncols must be positive integers")

    fig = plt.figure(figsize=figsize, layout=layout)
    grid = fig.add_gridspec(nrows, ncols, height_ratios=height_ratios,
                            width_ratios=width_ratios)
    axes_array = np.empty((nrows, ncols), dtype=object)
    axes_array[:] = None
    results = {}
    occupied = set()
    first_axis = None

    for panel_index, panel in enumerate(panels):
        row = panel.get("row", panel_index // ncols)
        col = panel.get("col", panel_index % ncols)
        rowspan = panel.get("rowspan", 1)
        colspan = panel.get("colspan", 1)
        if row < 0 or col < 0 or row + rowspan > nrows or col + colspan > ncols:
            raise ValueError(f"Panel {panel_index} lies outside the {nrows}x{ncols} grid")
        coordinates = {(r, c) for r in range(row, row + rowspan)
                       for c in range(col, col + colspan)}
        overlap = occupied.intersection(coordinates)
        if overlap:
            raise ValueError(f"Panel {panel_index} overlaps an earlier panel at {sorted(overlap)}")
        occupied.update(coordinates)
        ax = fig.add_subplot(
            grid[row:row + rowspan, col:col + colspan],
            sharex=first_axis if sharex else None,
            sharey=first_axis if sharey else None,
        )
        if first_axis is None:
            first_axis = ax
        for r, c in coordinates:
            axes_array[r, c] = ax

        plot_function = panel.get("plot")
        if not callable(plot_function):
            raise TypeError(f"Panel {panel_index} requires a callable under 'plot'")
        kwargs = dict(panel.get("kwargs", {}))
        data = panel.get("data")
        if "ax" in kwargs:
            raise ValueError("Pass the target axis through the panel, not kwargs['ax']")
        if data is None:
            result = plot_function(ax=ax, **kwargs)
        elif isinstance(data, dict):
            result = plot_function(**data, ax=ax, **kwargs)
        else:
            result = plot_function(data, ax=ax, **kwargs)
        if panel.get("title") is not None:
            ax.set_title(panel["title"], loc="left")
        results[panel.get("key", panel_index)] = result

    for row in range(nrows):
        for col in range(ncols):
            if axes_array[row, col] is None:
                axes_array[row, col] = fig.add_subplot(
                    grid[row, col],
                    sharex=first_axis if sharex and first_axis is not None else None,
                    sharey=first_axis if sharey and first_axis is not None else None,
                )
    styled_axes = set()
    for ax in axes_array.flat:
        if id(ax) in styled_axes:
            continue
        styled_axes.add(id(ax))
        style_spines(ax, color=None, linewidth=None)
        ax.grid(True, alpha=GRID_ALPHA)

    if title is not None:
        _title_kwargs = {"x": 0, "ha": "left", **(title_kwargs or {})}
        fig.suptitle(title, **_title_kwargs)
    if panel_spacing:
        fig.subplots_adjust(**panel_spacing)
    return fig, axes_array, results
