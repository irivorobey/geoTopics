"""Small reusable plotting atoms shared by the notebook's plotting functions.

Everything here takes an existing ``ax`` / ``fig`` / ``go.Figure`` and draws or
configures one thing, using only the constants from :mod:`plotting.style`.
"""

import os
import shutil
import subprocess
import tempfile

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .style import (
    BLACK, GREY, WHITE, MAIN_COLOR,
    LINE_WIDTH, LINE_WIDTH_THIN, FAT_LINE_WIDTH, SAVE_DPI,
    GLOBAL_NORTH, GLOBAL_SOUTH, HIGHLIGHT_MARKER_AREA,
)


# --- Scales and jitter -------------------------------------------------------

def size_to_area(n, lo, hi, amin=5, amax=60):
    """Map counts to marker areas, linear in log10 between ``lo`` and ``hi``."""
    values = np.asarray(n, dtype=float)
    lo, hi = float(lo), float(hi)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.full_like(values, (amin + amax) / 2, dtype=float)
    return np.interp(np.log10(np.clip(values, 1, None)),
                     [np.log10(max(lo, 1)), np.log10(max(hi, 1))], [amin, amax])


def swarm_offsets(x, rng, nbins=40, halfwidth=0.32):
    """Vertical offsets that spread points sharing a bin of ``x`` (beeswarm-like)."""
    x = np.asarray(x, float)
    off = np.zeros(len(x))
    if len(x) < 2:
        return off
    edges = np.linspace(x.min(), x.max(), nbins + 1)
    bins = np.digitize(x, edges[1:-1])
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        if len(idx) > 1:
            off[idx] = rng.permutation(np.linspace(-halfwidth, halfwidth, len(idx)))
    return off


# --- Axes helpers ------------------------------------------------------------

def style_spines(ax, color=MAIN_COLOR, linewidth=LINE_WIDTH_THIN):
    """Show all four spines; recolor / resize them unless ``None`` is passed."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        if color is not None:
            spine.set_color(color)
        if linewidth is not None:
            spine.set_linewidth(linewidth)
    return ax


def dashed_line(ax, x, y, *, color=BLACK, linewidth=LINE_WIDTH, alpha=None, zorder=None, **kwargs):
    """Dashed reference / trend line through (x, y)."""
    if alpha is not None:
        kwargs["alpha"] = alpha
    if zorder is not None:
        kwargs["zorder"] = zorder
    return ax.plot(x, y, color=color, linestyle="--", linewidth=linewidth, **kwargs)


def reference_vline(ax, x, *, color=BLACK, linewidth=LINE_WIDTH, zorder=None):
    """Dashed vertical reference line at ``x``."""
    kwargs = {} if zorder is None else {"zorder": zorder}
    return ax.axvline(x, color=color, linestyle="--", linewidth=linewidth, **kwargs)


def save_figure(fig, path, **kwargs):
    """Save ``fig`` to ``path``, creating the folder first (keyword arguments go to savefig)."""
    path = os.fspath(path)
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(path, **kwargs)


def save_eps(fig, path, **kwargs):
    """Save ``fig`` as EPS, keeping the LaTeX fonts (and the look of semi-transparent markers).

    Matplotlib's own EPS backend has no transparency and is fragile with ``text.usetex``, so the figure is
    saved as PDF first (text typeset by LaTeX) and converted with Ghostscript's ``eps2write``, which flattens
    the transparency. Needs ``gs`` on the PATH. ``kwargs`` go to ``savefig`` (``bbox_inches="tight"`` by default).
    """
    ghostscript = shutil.which("gs")
    if ghostscript is None:
        raise RuntimeError("save_eps needs Ghostscript (`gs`) on the PATH")
    path = os.fspath(path)
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    kwargs.setdefault("bbox_inches", "tight")
    with tempfile.TemporaryDirectory() as scratch:
        pdf_path = os.path.join(scratch, "figure.pdf")
        fig.savefig(pdf_path, **kwargs)
        subprocess.run([ghostscript, "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=eps2write",
                        "-dEPSCrop", f"-sOutputFile={path}", pdf_path], check=True)


# --- Legend handles ----------------------------------------------------------

def marker_handle(label, **kwargs):
    """Legend key: a marker without a line (``color``, ``markerfacecolor``, ... via kwargs)."""
    return Line2D([], [], marker="o", linestyle="", label=label, **kwargs)


def patch_handle(label, color):
    """Legend key: a filled rectangle (used for the Global North / Global South colours)."""
    return Patch(facecolor=color, edgecolor=color, label=label)


def line_handle(label, color, linewidth=FAT_LINE_WIDTH):
    """Legend key: a line segment."""
    return Line2D([], [], color=color, linewidth=linewidth, label=label)


def hollow_marker_handle(label, edgecolor=BLACK, **kwargs):
    """Legend key: white marker with a coloured edge (e.g. 'not significant')."""
    return marker_handle(label, markerfacecolor=WHITE, markeredgecolor=edgecolor, **kwargs)


def dumbbell_legend_handles(first_label, second_label, p_label):
    """Keys for the two-year dumbbell plots: North / South, years, non-significant.

    The dots have the size of the dumbbell markers (``HIGHLIGHT_MARKER_AREA``, an area in pt^2)."""
    size = dict(markersize=np.sqrt(HIGHLIGHT_MARKER_AREA), markeredgewidth=LINE_WIDTH)
    return [
        patch_handle("Global North", GLOBAL_NORTH),
        patch_handle("Global South", GLOBAL_SOUTH),
        marker_handle(first_label, color=GREY, **size),
        marker_handle(second_label, color=MAIN_COLOR, **size),
        hollow_marker_handle(p_label, **size),
    ]


# --- Legends -----------------------------------------------------------------

def size_legend(fig, anchor_ax, values, lo, hi, *, title, labels=None,
                area_range=(5, 60), offset=0.0):
    """Figure legend of white circles whose sizes follow ``size_to_area``. Returns True if drawn."""
    handles = [
        marker_handle(labels[i] if labels else f"{v:g}", color=WHITE, markeredgecolor=BLACK,
                      markersize=np.sqrt(size_to_area(v, lo, hi, *area_range)))
        for i, v in enumerate(values)
    ]
    if not handles:
        return False
    fig.legend(handles=handles, title=title, loc="lower left", bbox_to_anchor=(0, 1 + offset),
               frameon=False, ncol=max(1, len(handles)), alignment="left",
               bbox_transform=anchor_ax.transAxes)
    return True


def _is_group(value):
    return str(value) in ("Global North", "Global South")


def color_legend(fig, anchor_ax, values, palette, *, title, offset=0.0):
    """Figure legend of coloured circles, one per category value."""
    handles = [patch_handle(str(v), palette.get(v, GREY)) if _is_group(v)
               else marker_handle(str(v), color=palette.get(v, GREY)) for v in values]
    fig.legend(handles=handles, title=title, loc="lower right", bbox_to_anchor=(1, 1 + offset),
               frameon=False, ncol=max(1, len(handles)), alignment="right",
               bbox_transform=anchor_ax.transAxes)


def bottom_legend(fig, handles, ncol, *, anchor=None, fontsize=None):
    """Single-row legend centred below the figure."""
    kwargs = {} if anchor is None else {"bbox_to_anchor": anchor}
    if fontsize is not None:
        kwargs["fontsize"] = fontsize
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, **kwargs)
