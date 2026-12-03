"""Shared plot style: single source of truth for colors, fonts, line widths, etc.

Usage in a notebook or module::

    from plotting.style import *      # constants
    from plotting.style import apply_style
    apply_style()                     # set matplotlib rcParams

Plotting functions should use only these names; change a value here and every
figure follows.
"""

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# --- Colors ------------------------------------------------------------------
MAIN_COLOR = "#242424"
GREY = "#C8C8C8"
MID_GREY = "#808080"
WHITE = "#FFFFFF"
BLACK = "#000000"
GLOBAL_NORTH = "#E69F00"
GLOBAL_SOUTH = "#009E73"
GROUP_COLORS = {"Global North": GLOBAL_NORTH, "Global South": GLOBAL_SOUTH}   # keys match countries.groups labels
CLUSTER_COLORS = {
    "No cluster": GREY,
    "Cluster 0": GREY,
    "Cluster 1": "#9E74A3",
    "Cluster 2": "#322933",
    "Cluster 5": "#480052",
    "Cluster 6": MID_GREY,
}

# --- Figure ------------------------------------------------------------------
FIGURE_WIDTH_IN = 7.09          # 18 cm, full-width journal figure
FIGURE_HEIGHT_IN = 8.0          # default figure height
PLOTLY_FIGURE_WIDTH = 1400
SAVE_DPI = 300

# --- Fonts -------------------------------------------------------------------
PLOT_FONT_FAMILY = "serif"
PLOTLY_FONT_FAMILY = "Computer Modern Roman, Latin Modern Roman, CMU Serif, DejaVu Serif, serif"
FONT_SIZE_TITLE = 12            # panel titles, suptitles
FONT_SIZE = 10                  # axis labels, ticks, legends, colorbars, text boxes
FONT_SIZE_ANNOTATION = 8        # bubble / country labels placed on the data
FONT_SIZE_HEATMAP = 6           # numbers inside heatmap cells
PLOTLY_FONT_SIZE = 13

# --- Line widths (pt; reused as px in Plotly) --------------------------------
LINE_WIDTH_THIN = 0.5           # spines, grid, map borders, leader lines, annotation boxes, marker edges
LINE_WIDTH = 1                  # regular lines, dashed reference / trend lines, hollow-marker edges
BOX_LINE_WIDTH = 1.5            # box-plot boxes, whiskers, caps
FAT_LINE_WIDTH = 2              # main data lines, box-plot medians, legend line keys

# --- Markers and scatter -----------------------------------------------------
MARKER_SIZE = 3                 # markers on line plots
MARKER_SIZE_SMALL = 1           # markers on small / inset line plots and legend keys
MARKER_EDGE_WIDTH = LINE_WIDTH  # edge of hollow markers on line plots
SCATTER_ALPHA = 0.6             # bubble / swarm points
SCATTER_ALPHA_DENSE = 0.3       # very dense point clouds (power-law panels)
SCATTER_EDGE_WIDTH = 0.2        # edge of bubble / swarm points
SCATTER_AREA = 55               # fixed-size scatter marker area (pt^2)
HIGHLIGHT_MARKER_AREA = 20     # large dumbbell markers (pt^2)

# --- Network drawings --------------------------------------------------------
GRAPH_NODE_SCALE = 2500         # node area (pt^2) = this * PageRank
GRAPH_EDGE_COLOR = MID_GREY
GRAPH_EDGE_WIDTH = 0.3          # many thin links: lighter than LINE_WIDTH_THIN
GRAPH_EDGE_ALPHA = 0.4
GRAPH_EDGE_CURVATURE = 0.15     # arc3 "rad" of the links

# --- Alphas ------------------------------------------------------------------
GRID_ALPHA = 0.3
ANNOTATION_ALPHA = 0.9          # annotation boxes, leader lines, text boxes
LINE_ALPHA_MUTED = 0.7          # de-emphasised lines
FIT_LINE_ALPHA = 0.8            # dashed fit / trend lines
BOX_FILL_ALPHA = 0.25           # Plotly box fill
QUANTILE_BAND_ALPHAS = (0.05, 0.15, 0.20)   # 5-95 %, 10-90 %, 25-75 % ribbons

# --- Annotations -------------------------------------------------------------
ANNOTATION_BOXSTYLE = "round,pad=0.25"
ANNOTATION_LINE_WIDTH = LINE_WIDTH_THIN


def apply_style(mathtext_fontset="dejavusans"):
    """Apply the shared style to matplotlib's global rcParams."""
    mpl.rcParams["figure.figsize"] = (FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN)
    mpl.rcParams.update({
        "font.family": PLOT_FONT_FAMILY,
        "mathtext.fontset": mathtext_fontset,
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE_TITLE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "figure.titlesize": FONT_SIZE_TITLE,
        "axes.titleweight": "bold",
        "figure.titleweight": "bold",
        "axes.linewidth": LINE_WIDTH_THIN,
        "grid.linewidth": LINE_WIDTH_THIN,
        "grid.alpha": GRID_ALPHA,
        "lines.linewidth": LINE_WIDTH,
        "lines.markersize": MARKER_SIZE,
        "legend.frameon": False,
        "savefig.dpi": SAVE_DPI,
    })
    _make_titles_bold()


def latex_bold(text):
    """``text`` ready to be drawn in bold: wrapped in ``\\textbf`` when matplotlib typesets with LaTeX
    (``text.usetex`` ignores the font weight), unchanged otherwise."""
    text = str(text)
    if not mpl.rcParams["text.usetex"] or not text or text.startswith("\\textbf{"):
        return text
    return rf"\textbf{{{text}}}"


def _make_titles_bold():
    """Make every axes title and figure title bold, also with ``text.usetex`` (where the weight is ignored).

    Wraps ``Axes.set_title`` and ``Figure.suptitle`` once; the wrapped text goes through :func:`latex_bold`."""
    original_set_title = getattr(Axes.set_title, "_original", Axes.set_title)
    original_suptitle = getattr(Figure.suptitle, "_original", Figure.suptitle)

    def set_title(self, label, *args, **kwargs):
        kwargs.setdefault("fontweight", "bold")
        return original_set_title(self, latex_bold(label), *args, **kwargs)

    def suptitle(self, t, **kwargs):
        kwargs.setdefault("fontweight", "bold")
        return original_suptitle(self, latex_bold(t), **kwargs)

    set_title._original, suptitle._original = original_set_title, original_suptitle
    Axes.set_title, Figure.suptitle = set_title, suptitle
