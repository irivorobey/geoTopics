"""Collision-free labels for marked points of a Matplotlib scatter plot.

One engine serves both the bubble plots (labels may sit anywhere around their
bubble) and the box plots (labels are confined to fixed rows between the boxes).

* Points whose markers overlap are merged into one group (capped at
  ``max_group_size``), drawn as a rectangle with a single stacked label.
* Every label is moved to the closest position that overlaps neither a marker
  (``obstacles``) nor another label, searching a pixel grid. If a layout does not fit,
  the font is shrunk step by step.
* Everything is computed in display (pixel) space, so the axes limits, the figure
  size and the layout must be final before calling :func:`annotate_points`.
"""

import warnings

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from .style import (
    BLACK, WHITE, FONT_SIZE_ANNOTATION, PLOT_FONT_FAMILY,
    ANNOTATION_ALPHA, ANNOTATION_BOXSTYLE, ANNOTATION_LINE_WIDTH,
)

GROUP_PAD_PX = 1          # markers whose circles (+ this padding) touch are grouped
OBSTACLE_PAD_PX = 2       # labels keep this distance from every marker
BOX_PAD_PX = 5            # padding between a group's markers and its rectangle
SEARCH_STEP_PX = 3.0      # grid step of the label position search
LABEL_GAP_PX = 2.0        # minimum gap between labels (and to markers)
FONT_SCALES = (1.0, 0.85, 0.7, 0.55)
BOX_ZORDER = 4
LABEL_ZORDER = 6


def marker_radius_px(area, dpi):
    """Radius in pixels of a scatter marker with area ``area`` (pt^2).

    Matplotlib's ``s`` is the area of the marker's bounding square, so the circle's
    diameter is ``sqrt(s)`` points.
    """
    return np.sqrt(np.maximum(area, 0)) / 2 * dpi / 72


def resolve_label_groups(data, selected):
    """Match requested labels (names or index codes) to rows of ``data``.

    ``selected`` holds names or codes; nested lists are explicit groups that share one
    label. Returns ``(groups, explicit, names)``: groups of row positions in ``data``, whether
    any explicit group was given, and the display name of every row (``data['name']`` if
    present, else its index code). Unknown entries trigger a warning.
    """
    requested = []
    explicit = False
    for entry in selected:
        if isinstance(entry, str):
            requested.append([entry])
        elif isinstance(entry, (list, tuple, set)):
            explicit = True
            requested.append([str(item) for item in entry])
        else:
            raise TypeError("Annotation entries must be country names or groups of names.")
    requested = [group for group in requested if group]

    codes = pd.Index(data.index).astype(str).to_numpy()
    names = (data["name"].fillna("").astype(str).to_numpy() if "name" in data else codes.copy())
    names = np.array([name if name.strip() else code for code, name in zip(codes, names)], dtype=object)
    position_of = {}
    for position, (code, name) in enumerate(zip(codes, names)):
        position_of.setdefault(code, position)
        position_of.setdefault(name, position)

    groups, missing = [], set()
    for group in requested:
        resolved = []
        for item in group:
            if item not in position_of:
                missing.add(item)
                continue
            if position_of[item] not in resolved:
                resolved.append(position_of[item])
        if resolved:
            groups.append(resolved)
    if missing:
        warnings.warn("Requested annotation countries not present in this plot: "
                      + ", ".join(sorted(missing)), stacklevel=3)
    return groups, explicit, names


def marker_areas(sizes, scale=1.0, is_diameter=False):
    """Scatter areas (pt^2) from sizes given as areas or as diameters, times ``scale``."""
    sizes = np.asarray(sizes, dtype=float) * scale
    return sizes ** 2 if is_diameter else sizes


def stack_text(names):
    """Several names as one label: LaTeX ``\\shortstack`` if usetex is on, else line breaks."""
    if mpl.rcParams["text.usetex"]:
        return r"\shortstack{" + r"\\".join(names) + "}"
    return "\n".join(names)


def group_overlapping(centers_px, radii_px, labels, *, keys=None, max_size=4):
    """Groups of points with overlapping markers, ordered left to right.

    Only points with the same ``key`` are merged. Groups larger than ``max_size`` are
    split into consecutive chunks (ordered by x, then label).
    """
    count = len(centers_px)
    parent = list(range(count))

    def find_root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left in range(count):
        for right in range(left + 1, count):
            if keys is not None and keys[left] != keys[right]:
                continue
            dx, dy = centers_px[left] - centers_px[right]
            radius_sum = radii_px[left] + radii_px[right]
            if dx * dx + dy * dy <= radius_sum * radius_sum:
                left_root, right_root = find_root(left), find_root(right)
                if left_root != right_root:
                    parent[right_root] = left_root

    components = {}
    for index in range(count):
        components.setdefault(find_root(index), []).append(index)
    groups = []
    for component in sorted(components.values(), key=lambda g: min(centers_px[g, 0])):
        component.sort(key=lambda index: (centers_px[index, 0], labels[index]))
        groups.extend(component[start:start + max_size]
                      for start in range(0, len(component), max_size))
    return groups


def split_groups(groups, centers_px, max_size):
    """Explicit groups, split into chunks of ``max_size`` and ordered left to right."""
    chunks = []
    for group in groups:
        chunks.extend(group[start:start + max_size] for start in range(0, len(group), max_size))
    chunks.sort(key=lambda g: min(centers_px[g, 0]))
    return chunks


def _extent(annotation, renderer):
    """Window extent of a label including its background box."""
    extent = annotation.get_window_extent(renderer)
    background = annotation.get_bbox_patch()
    if background is not None and background.get_visible():
        extent = mpl.transforms.Bbox.union([extent, background.get_window_extent(renderer)])
    return extent.expanded(1.02, 1.04)


def _free_positions(x0, x1, y0, y1, boxes, gap):
    """Boolean mask of candidate extents (arrays) overlapping none of ``boxes``."""
    clear = np.ones(len(x0), dtype=bool)
    for bx0, by0, bx1, by1 in boxes:
        clear &= ~((x0 < bx1 + gap) & (x1 > bx0 - gap) & (y0 < by1 + gap) & (y1 > by0 - gap))
    return clear


def _snap_leader_to_box(ax, annotation, rectangle, renderer):
    """Attach the leader line to the point of the group rectangle closest to the label."""
    fig = ax.figure
    box = rectangle.get_window_extent(renderer)
    text = _extent(annotation, renderer)
    center = np.array([(text.x0 + text.x1) / 2, (text.y0 + text.y1) / 2])
    if box.x0 <= center[0] <= box.x1 and box.y0 <= center[1] <= box.y1:
        edges = [
            (abs(center[0] - box.x0), (box.x0, np.clip(center[1], box.y0, box.y1))),
            (abs(center[0] - box.x1), (box.x1, np.clip(center[1], box.y0, box.y1))),
            (abs(center[1] - box.y0), (np.clip(center[0], box.x0, box.x1), box.y0)),
            (abs(center[1] - box.y1), (np.clip(center[0], box.x0, box.x1), box.y1)),
        ]
        closest = min(edges, key=lambda item: item[0])[1]
    else:
        closest = (np.clip(center[0], box.x0, box.x1), np.clip(center[1], box.y0, box.y1))
    text_anchor = annotation.get_transform().transform(annotation.get_position())
    annotation.xy = tuple(ax.transData.inverted().transform(closest))
    if annotation.anncoords == "data":      # fixed-row labels stay where they are
        return
    new_anchor = ax.transData.transform(annotation.xy)
    annotation.set_position(tuple((text_anchor - new_anchor) * 72 / fig.dpi))


def annotate_points(ax, x, y, areas, labels, *, groups=None, keys=None, max_group_size=4,
                    above_score=None, rows=None, row_offset=0.5, obstacles=None,
                    offset_points=7, gap_px=LABEL_GAP_PX, color=BLACK,
                    font_size=FONT_SIZE_ANNOTATION, style=None):
    """Label the given points without overlaps. Returns ``(annotations, rectangles)``.

    Parameters
    ----------
    x, y, areas, labels : arrays, one entry per labelled point (data coordinates;
        marker areas in pt^2).
    groups : explicit groups as lists of indices into the arrays; ``None`` groups
        overlapping markers automatically (see ``keys``, ``max_group_size``).
    keys : per-point keys; automatic grouping never merges points with different keys.
    above_score : per-point score; a group is labelled above its markers when its mean
        is >= 0. Needed unless ``rows`` is given.
    rows, row_offset : fixed-row mode for box plots. ``rows`` holds each point's row
        position (data y); the label sits ``row_offset`` data units above or below that
        row and may only move horizontally.
    obstacles : ``(x, y, areas)`` of every marker the labels must avoid.
    style : extra keyword arguments for ``ax.annotate`` (override the defaults).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    areas = np.asarray(areas, dtype=float)
    labels = np.asarray(labels, dtype=object)
    if len(x) == 0:
        return [], []
    if rows is None and above_score is None:
        raise ValueError("Provide above_score (free placement) or rows (fixed rows)")
    rows = None if rows is None else np.asarray(rows, dtype=float)
    above_score = None if above_score is None else np.asarray(above_score, dtype=float)
    style = dict(style or {})
    fig = ax.figure
    fig.canvas.draw()

    point_centers = ax.transData.transform(np.column_stack((x, y)))
    group_radii = marker_radius_px(areas, fig.dpi) + GROUP_PAD_PX
    if groups is None:
        groups = group_overlapping(point_centers, group_radii, labels, keys=keys,
                                   max_size=max_group_size)
    else:
        groups = split_groups([list(g) for g in groups], point_centers, max_group_size)
    up_sign = -1 if ax.yaxis_inverted() else 1

    def try_layout(font_scale, strict=True):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axis_left, axis_right = ax.bbox.x0 + 2, ax.bbox.x1 - 2
        axis_bottom, axis_top = ax.bbox.y0 + 2, ax.bbox.y1 - 2
        obstacle_boxes = np.zeros((0, 4))
        if obstacles is not None:
            ox, oy, oareas = (np.asarray(a, dtype=float) for a in obstacles)
            finite = np.isfinite(ox) & np.isfinite(oy) & np.isfinite(oareas)
            centers = ax.transData.transform(np.column_stack((ox[finite], oy[finite])))
            radii = marker_radius_px(oareas[finite], fig.dpi) + OBSTACLE_PAD_PX
            obstacle_boxes = np.column_stack((
                centers[:, 0] - radii, centers[:, 1] - radii,
                centers[:, 0] + radii, centers[:, 1] + radii)).reshape(-1, 4)

        annotations, rectangles, layout = [], [], []
        for group in groups:
            centers = ax.transData.transform(np.column_stack((x[group], y[group])))
            radii = marker_radius_px(areas[group], fig.dpi) + BOX_PAD_PX
            left_px = float(np.min(centers[:, 0] - radii))
            right_px = float(np.max(centers[:, 0] + radii))
            bottom_px = float(np.min(centers[:, 1] - radii))
            top_px = float(np.max(centers[:, 1] + radii))
            if rows is None:
                above = float(np.mean(above_score[group])) >= 0
            else:
                row_display_y = ax.transData.transform((x[group[0]], rows[group[0]]))[1]
                above = float(np.mean(centers[:, 1])) > row_display_y

            rectangle = None
            if len(group) > 1:
                corners = ax.transData.inverted().transform([[left_px, bottom_px], [right_px, top_px]])
                (left_data, bottom_data), (right_data, top_data) = np.min(corners, axis=0), np.max(corners, axis=0)
                rectangle = ax.add_patch(Rectangle(
                    (left_data, bottom_data), right_data - left_data, top_data - bottom_data,
                    fill=False, edgecolor=color, linewidth=ANNOTATION_LINE_WIDTH,
                    alpha=ANNOTATION_ALPHA, zorder=BOX_ZORDER))
                rectangles.append(rectangle)
                text = stack_text(list(labels[group]))
                anchor_display = ((left_px + right_px) / 2, top_px if above else bottom_px)
            else:
                text = labels[group[0]]
                anchor_display = tuple(centers[0])
            anchor = ax.transData.inverted().transform(anchor_display)

            if rows is None:
                offset, text_coords = (0, offset_points if above else -offset_points), "offset points"
                vertical = "bottom" if above else "top"
            else:
                # Data coordinates keep the label on its row if the layout changes later.
                label_y = rows[group[0]] + up_sign * row_offset * (1 if above else -1)
                offset, text_coords = (anchor[0], label_y), "data"
                vertical = "center"

            kwargs = {
                "ha": "center", "va": vertical, "color": color, "fontfamily": PLOT_FONT_FAMILY,
                "zorder": LABEL_ZORDER,
                "bbox": {"boxstyle": ANNOTATION_BOXSTYLE, "facecolor": WHITE,
                         "edgecolor": color if len(group) > 1 else "none",
                         "linewidth": ANNOTATION_LINE_WIDTH if len(group) > 1 else 0,
                         "alpha": ANNOTATION_ALPHA},
                "arrowprops": {"arrowstyle": "-", "color": color, "lw": ANNOTATION_LINE_WIDTH,
                               "alpha": ANNOTATION_ALPHA, "zorder": 5},
            }
            kwargs.update(style)
            kwargs["fontsize"] = style.get("fontsize", font_size) * font_scale
            annotation = ax.annotate(text, xy=anchor, xytext=offset,
                                     textcoords=text_coords, **kwargs)
            if annotation.arrow_patch is not None:
                annotation.arrow_patch.set_zorder(5)
            if annotation.get_bbox_patch() is not None:
                annotation.get_bbox_patch().set_zorder(7)
            annotations.append(annotation)
            layout.append((above, rectangle))

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        placed = []
        for annotation, (above, _rectangle) in zip(annotations, layout):
            base = _extent(annotation, renderer)
            original_x, original_y = annotation.get_position()
            min_dx, max_dx = axis_left - base.x0, axis_right - base.x1
            if rows is None:
                anchor_y = ax.transData.transform(annotation.xy)[1]
                min_dy, max_dy = axis_bottom - base.y0, axis_top - base.y1
                if above:
                    min_dy = max(min_dy, anchor_y - (base.y0 + base.y1) / 2 + 1)
                else:
                    max_dy = min(max_dy, anchor_y - (base.y0 + base.y1) / 2 - 1)
                fits = min_dx <= max_dx and min_dy <= max_dy
            else:
                min_dy = max_dy = 0.0
                fits = min_dx <= max_dx
            dx = dy = 0.0
            if fits:
                step = SEARCH_STEP_PX
                dxs = np.arange(np.ceil(min_dx / step) * step, max_dx + step, step)
                dxs = np.unique(np.clip(np.r_[dxs, min_dx, max_dx, 0.0], min_dx, max_dx))
                if rows is None:
                    dys = np.arange(np.ceil(min_dy / step) * step, max_dy + step, step)
                    dys = np.unique(np.clip(np.r_[dys, min_dy, max_dy, 0.0], min_dy, max_dy))
                else:
                    dys = np.array([0.0])
                dx_grid, dy_grid = np.meshgrid(dxs, dys)
                dxs, dys = dx_grid.ravel(), dy_grid.ravel()
                x0, x1 = base.x0 + dxs, base.x1 + dxs
                y0, y1 = base.y0 + dys, base.y1 + dys
                clear = _free_positions(x0, x1, y0, y1, obstacle_boxes, gap_px)
                clear &= _free_positions(x0, x1, y0, y1, placed, gap_px)
                valid = np.flatnonzero(clear)
                if len(valid):
                    choice = valid[int(np.argmin(dxs[valid] ** 2 + dys[valid] ** 2))]
                    dx, dy = float(dxs[choice]), float(dys[choice])
                    placed.append((x0[choice], y0[choice], x1[choice], y1[choice]))
                    fits = True
                else:
                    fits = False
            if not fits and strict:
                for artist in annotations + rectangles:
                    artist.remove()
                return None
            if rows is None:
                annotation.set_position((original_x + dx * 72 / fig.dpi, original_y + dy * 72 / fig.dpi))
            else:
                shifted = ax.transData.transform((original_x, original_y)) + (dx, 0.0)
                annotation.set_position(tuple(ax.transData.inverted().transform(shifted)))
            if not fits:
                placed.append((base.x0, base.y0, base.x1, base.y1))

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for annotation, (_above, rectangle) in zip(annotations, layout):
            if rectangle is not None:
                _snap_leader_to_box(ax, annotation, rectangle, renderer)
        fig.canvas.draw()
        return annotations, rectangles

    for font_scale in FONT_SCALES:
        result = try_layout(font_scale)
        if result is not None:
            return result
    warnings.warn("Could not fit all annotations without overlap inside the axes; "
                  "some labels may overlap.", stacklevel=2)
    return try_layout(FONT_SCALES[-1], strict=False)
