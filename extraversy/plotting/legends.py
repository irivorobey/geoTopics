"""Legend constructor: describe a legend and say where it goes relative to the plot.

Usage on a dashboard (``target`` = every axis the legends should "wrap")::

    add_legends(axes, [
        SizeLegend("Citation weight", ticks=(1e3, 1e4, 1e5), reference=(lo, hi), where="above left"),
        ColorLegend("Citation cluster", {"Cluster 0": GREY, "Cluster 1": PURPLE}, where="above right"),
    ])

Usage on a single plot is the same with ``target=ax``; the plot functions that have
``show_*_legend`` flags build these specs for you and accept a ``*_legend_where`` argument.

``where`` is ``"<above|under> <left|center|right>"`` (outside the plot, aligned with the
plot's edges, not the figure's) or just ``"left"`` / ``"right"`` (beside the plot).
For ``above``, ``title_position="over"`` puts the legend above the plot title, ``"under"`` puts it
between the plot and its title (the title is pushed up) and ``"beside"`` puts it on the title's
row (for a left-aligned title with a right-aligned legend).

Legends are placed with figure-level ``fig.legend``. The figure should use constrained
layout, ``tight_layout`` or no layout engine; for the first two the room needed by the
legends is reserved automatically.
"""

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine

from .common import line_handle, marker_handle, patch_handle, size_to_area
from .style import BLACK, WHITE

VERTICAL = ("above", "under")
HORIZONTAL = ("left", "center", "right")


# --- Legend descriptions -------------------------------------------------------

class LegendSpec:
    """Base class: a title, the handles it shows and where it goes."""

    def __init__(self, title=None, *, where="above left", title_position="over", ncol=None,
                 bold_title=True, fontsize=None):
        self.title, self.where, self.title_position = title, where, title_position
        self.ncol, self.bold_title, self.fontsize = ncol, bold_title, fontsize

    def handles(self):
        raise NotImplementedError

    def default_ncol(self, handles):
        return max(1, len(handles))


class HandleLegend(LegendSpec):
    """A legend of ready-made handles (``marker_handle``, ``line_handle``, ...)."""

    def __init__(self, handles, title=None, **kwargs):
        super().__init__(title, **kwargs)
        self._handles = list(handles)

    def handles(self):
        return self._handles


class SizeLegend(LegendSpec):
    """White circles whose area follows ``size_to_area`` between ``reference = (lo, hi)``.

    With ``area_function`` (value -> marker area in pt^2) the areas come from that function instead, e.g.
    ``lambda pagerank: node_scale * pagerank`` for the network drawings (``reference`` is then unused)."""

    def __init__(self, title, ticks, reference=None, *, area_range=(5, 60), labels=None,
                 edgecolor=BLACK, facecolor=WHITE, area_function=None, **kwargs):
        super().__init__(title, **kwargs)
        self.ticks, self.reference, self.area_range = list(ticks), reference, area_range
        self.labels, self.edgecolor, self.facecolor = labels, edgecolor, facecolor
        self.area_function = area_function

    def handles(self):
        labels = self.labels or [f"{tick:g}" for tick in self.ticks]
        if self.area_function is not None:
            areas = [float(self.area_function(tick)) for tick in self.ticks]
        else:
            lo, hi = self.reference
            areas = [float(size_to_area(tick, lo, hi, *self.area_range)) for tick in self.ticks]
        return [marker_handle(label, color=self.facecolor, markeredgecolor=self.edgecolor,
                              markersize=np.sqrt(area))
                for area, label in zip(areas, labels)]


class ColorLegend(LegendSpec):
    """Coloured circles, one per ``{label: color}`` entry (rectangles for the Global North / South colours)."""

    def __init__(self, title, colors, *, markersize=7, **kwargs):
        super().__init__(title, **kwargs)
        self.colors, self.markersize = dict(colors), markersize

    def handles(self):
        return [patch_handle(label, color) if label in ("Global North", "Global South")
                else marker_handle(label, color=color, markersize=self.markersize)
                for label, color in self.colors.items()]


class LineLegend(ColorLegend):
    """Coloured line segments, one per ``{label: color}`` entry."""

    def handles(self):
        return [line_handle(label, color) for label, color in self.colors.items()]


# --- Placement -------------------------------------------------------------------

def _parse_where(where):
    tokens = where.replace("-", " ").replace(",", " ").split()
    if tokens in (["left"], ["right"]):
        return "side", tokens[0]
    if len(tokens) == 2 and tokens[0] in VERTICAL and tokens[1] in HORIZONTAL:
        return tokens[0], tokens[1]
    raise ValueError(f"where={where!r}: use '<above|under> <left|center|right>', 'left' or 'right'")


def _resolve(target):
    """(figure, flat list of axes) for an Axes, a sequence / array of Axes, or a Figure."""
    if isinstance(target, Figure):
        axes = list(target.axes)
    elif isinstance(target, Axes):
        axes = [target]
    else:
        axes = [ax for ax in np.asarray(target, dtype=object).flat if ax is not None]
    if not axes:
        raise ValueError("add_legends needs at least one axis")
    return axes[0].figure, axes


def _bold(text):
    # usetex ignores the font weight, so ask LaTeX for bold
    return rf"\textbf{{{text}}}" if mpl.rcParams["text.usetex"] else text


def _title_top(axes, renderer, fig_height):
    """Top of the highest axes title, in figure fractions (None if no axis has a title)."""
    tops = []
    for ax in axes:
        for loc in ("left", "center", "right"):
            text = ax.get_title(loc=loc)
            if text:
                title = {"left": ax._left_title, "center": ax.title, "right": ax._right_title}[loc]
                tops.append(title.get_window_extent(renderer).y1 / fig_height)
    return max(tops) if tops else None


def _set_rect(fig, rect):
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(rect=(rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]))
    else:
        fig.tight_layout(rect=rect)


def add_legends(target, legends, *, gap_pt=6, reserve=True, max_iter=4):
    """Create ``legends`` (a list of :class:`LegendSpec`) around the plot made of ``target`` axes.

    Returns the matplotlib legends in the same order.
    """
    fig, axes = _resolve(target)
    specs = list(legends)
    made = []
    for spec in specs:
        handles = spec.handles()
        _, horizontal = _parse_where(spec.where)
        legend = fig.legend(handles=handles, title=spec.title, loc="upper left",
                            alignment=horizontal if horizontal in HORIZONTAL else "left",
                            ncol=spec.ncol or spec.default_ncol(handles), frameon=False,
                            borderpad=0, borderaxespad=0, fontsize=spec.fontsize)
        if spec.title and spec.bold_title:
            legend.get_title().set_text(_bold(spec.title))
            legend.get_title().set_fontweight("bold")
        made.append(legend)

    has_layout = fig.get_layout_engine() is not None
    rect = [0.0, 0.0, 1.0, 1.0]
    pushed = {}                                    # legends that already pushed the axes titles up

    def place():
        """Position every legend around the current axes; returns how far they stick out of the figure."""
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        width_px, height_px = fig.bbox.width, fig.bbox.height
        gap_x, gap_y = gap_pt / 72 * fig.dpi / width_px, gap_pt / 72 * fig.dpi / height_px
        boxes = [ax.get_position() for ax in axes]
        left, right = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
        bottom, top = min(b.y0 for b in boxes), max(b.y1 for b in boxes)
        tight = [ax.get_tightbbox(renderer) for ax in axes]
        tight_left = min(b.x0 for b in tight) / width_px
        tight_right = max(b.x1 for b in tight) / width_px
        tight_bottom = min(b.y0 for b in tight) / height_px
        title_top = _title_top(axes, renderer, height_px)

        overflow = dict(top=0.0, bottom=0.0, left=0.0, right=0.0)
        # legends above the plot with the same title position hang from one common top edge
        group_height = {}
        for spec, legend in zip(specs, made):
            if _parse_where(spec.where)[0] == "above":
                height = legend.get_window_extent(renderer).height / height_px
                group_height[spec.title_position] = max(group_height.get(spec.title_position, 0.0), height)
        for spec, legend in zip(specs, made):
            vertical, horizontal = _parse_where(spec.where)
            extent = legend.get_window_extent(renderer)
            legend_w, legend_h = extent.width / width_px, extent.height / height_px
            if vertical == "side":
                x = tight_right + gap_x if horizontal == "right" else tight_left - gap_x - legend_w
                legend.set_loc("center left")
                legend.set_bbox_to_anchor((x, (bottom + top) / 2), transform=fig.transFigure)
                overflow["right" if horizontal == "right" else "left"] = max(
                    overflow["right" if horizontal == "right" else "left"],
                    (x + legend_w - 1 + gap_x) if horizontal == "right" else (gap_x - x))
                continue
            anchor_x = {"left": left, "center": (left + right) / 2, "right": right}[horizontal]
            loc_h = {"left": "left", "center": "center", "right": "right"}[horizontal]
            if vertical == "above":
                if spec.title_position == "under" and title_top is not None:
                    if "under" not in pushed:      # make room between plot and title
                        pushed["under"] = group_height["under"] * height_px / fig.dpi * 72 + gap_pt
                        for ax in axes:
                            for loc in ("left", "center", "right"):
                                text = ax.get_title(loc=loc)
                                if text:
                                    ax.set_title(text, loc=loc, pad=mpl.rcParams["axes.titlepad"] + pushed["under"])
                    y = top + gap_y
                elif spec.title_position == "beside":      # same row as the title, right next to the plot
                    y = top + gap_y
                else:
                    y = max(top, title_top or top) + gap_y
                y += group_height[spec.title_position]      # common top edge of the group
                legend.set_loc(f"upper {loc_h}")
                legend.set_bbox_to_anchor((anchor_x, y), transform=fig.transFigure)
                overflow["top"] = max(overflow["top"], y - 1 + gap_y)
            else:
                y = tight_bottom - gap_y
                legend.set_loc(f"upper {loc_h}")
                legend.set_bbox_to_anchor((anchor_x, y), transform=fig.transFigure)
                overflow["bottom"] = max(overflow["bottom"], legend_h - y + gap_y)
        return overflow

    overflow = place()
    for _ in range(max_iter if (reserve and has_layout) else 0):
        if max(overflow.values()) <= 1e-3:
            break
        rect = [rect[0] + overflow["left"], rect[1] + overflow["bottom"],
                rect[2] - overflow["right"], rect[3] - overflow["top"]]
        _set_rect(fig, rect)
        overflow = place()
    return made
