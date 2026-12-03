import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches


from collections import defaultdict
import numpy as np
import pandas as pd

import subfield_tree as sft
# import w1_tree as wt

PATH = "../data_clean/"

df_subfield = (
    pd.read_csv(PATH+"df_topics.csv")
    [["subfield_id", "subfield_name", "field_id", "field_name", "domain_id", "domain_name"]]
    .drop_duplicates()
    .sort_values(["domain_id", "field_id", "subfield_id"])
)
df_subfield.subfield_id = df_subfield.subfield_id.astype(int)
subfield_tree = sft.SubfieldTree(df_subfield)


def _tex(text):
    """Escape ``&`` so that labels also work with ``text.usetex = True``."""
    return text.replace("&", r"\&") if plt.rcParams["text.usetex"] else text


def draw_linear(ax, df, year, r_max, color_dict_tmp, field_font=12, field_height=0.7, title_fontsize=20, line_width=2,
                domain_font=None, domain_bbox=None, domain_y=0.01, domain_dx=0.1,
                field_linestyle="-", domain_line_width=2):

    df_pos = (
        df_subfield
        .reset_index(drop=True)
        .reset_index(names=["position"])
    )

    # Topic boundaries and names
    fields = (
        df_pos.groupby("field_id", as_index=False)
        .first()
        .sort_values(["domain_id", "field_id"])
    )

    position_field_list = fields["position"].to_list()
    names_field_list = fields["field_name"].to_list()

    field_dict = {
        "Environmental Science": "Environ. Sc.",
        "Physics and Astronomy": "Phys. & Astron.",
        "Earth and Planetary Sciences": "Earth & Planet.",
        "Economics, Econometrics and Finance": "Econ. & Finance",
        "Pharmacology, Toxicology and Pharmaceutics": "Pharma. & Toxicology",
        "Veterinary": "Veterinary",
        "Business, Management and Accounting": "Business & Account.",
        "Immunology and Microbiology": "Immun. & Microbio.",
        "Biochemistry, Genetics and Molecular Biology": "Biochem. & Genetics",
        "Arts and Humanities": "Arts & Humanities",
        "Agricultural and Biological Sciences": "Agricult. & Bio. Sc.",
        "Dentistry": "Dentistry",
        "Nursing": "Nursing",
        "Chemical Engineering": "Chemical Eng." 
    }

    n = df.shape[1]
    x = np.arange(n)

    # Plot curves with a light fill
    for i, row in df.iterrows():
        y = row.values
        color = color_dict_tmp[i]

        ax.plot(x, y, color=color, linewidth=line_width)
        ax.fill_between(x, 0, y, color=color, alpha=0.12)

    # Vertical lines and topic labels
    for pos, name in zip(position_field_list, names_field_list):
        ax.axvline(pos, color="grey", linewidth=0.8, alpha=0.7, linestyle=field_linestyle)

        label = _tex(field_dict.get(name, name))
        # if len(label.split()) > 3:
        #     label = " ".join(label.split()[:2]) + "\n" + " ".join(label.split()[2:])

        ax.text(
            pos+0.1, field_height, label,
            transform=ax.get_xaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=field_font,
            rotation=90
        )

    ax.axhline(0, color="grey", linewidth=0.8)

    ax.set_xlim(0, n - 1)
    ax.set_ylim(-2 * r_max, 3 * r_max)
    ax.set_xticks([])
    ax.set_yticks([])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    # Domain colour strip at the bottom
    domains = (
        df_pos.groupby("domain_name", as_index=False)
        .agg(start=("position", "min"), end=("position", "max"))
        .sort_values("start")
    )

    for _, domain in domains.iterrows():
        
        start = domain["start"] 
        ax.axvline(start, color="grey", linewidth=domain_line_width)

        ax.text(
            start+domain_dx, domain_y, _tex(domain.domain_name),
            transform=ax.get_xaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=field_font if domain_font is None else domain_font,
            fontweight="bold",
            rotation=0,
            bbox=domain_bbox,
            zorder=5,
        )
        # - 0.5
        # end = domain["end"] + 0.5

        # ax.axvspan(
        #     start, end,
        #     ymin=0.015, ymax=0.045,
        #     color=color,
        #     alpha=0.9,
        #     clip_on=False
        # )

    ax.set_title(str(year), fontsize=title_fontsize, fontweight="bold")



def dyn_clusters_preprocess(
    df_mapping,
    year_list,
    color_dict_tmp,
    n_countries_total=195,
    width=0.3,
):
    """
    Preprocess all information needed for the dynamic-cluster plot.

    This function does NOT depend on country_list, so it only needs
    to be run once if you want to change the highlighted countries.

    Returns
    -------
    dict
        All precomputed information needed for plotting.
    """

    # ------------------------------------------------------------
    # 1. Cluster sizes / rectangles
    # ------------------------------------------------------------

    df_tmp = (
        df_mapping
        .query("year in @year_list")
        .groupby(["dynamic_cluster", "year"], as_index=False)
        .country.nunique()
        .sort_values(
            ["year", "dynamic_cluster"],
            ascending=[False, True]
        )
        .assign(
            country_share=lambda df: df.country / n_countries_total
        )
        .reset_index(drop=True)
    )

    total_share = (
        df_tmp
        .query("year == 2023")
        .country_share
        .sum()
    )

    # One row in df_tmp -> one rectangle
    rectangles = []
    rectangle_colors = []

    for i, year_loop in enumerate(year_list):

        df_year = df_tmp.query("year == @year_loop")

        vert_coord = 0

        for _, row in df_year.iterrows():

            cluster = row["dynamic_cluster"]
            share = row["country_share"]

            x = len(year_list) - i - width
            y = vert_coord
            w = width
            h = share

            rectangles.append((x, y, w, h))
            rectangle_colors.append(color_dict_tmp[cluster])

            vert_coord += share

    # ------------------------------------------------------------
    # 2. Pre-split mapping by year
    # ------------------------------------------------------------

    year_df = {
        year: (
            df_mapping
            .query("year == @year")
            [["country", "dynamic_cluster"]]
            .copy()
        )
        for year in year_list
    }

    # ------------------------------------------------------------
    # 3. Precompute all country flows
    # ------------------------------------------------------------

    # ------------------------------------------------------------
    # 3. Precompute all country flows
    # ------------------------------------------------------------

    country_flows = [None] * len(rectangles)
    cluster_flows = [None] * len(rectangles)

    prev_y1 = {}

    for k, year_loop in enumerate(year_list[1:]):

        year_next = year_list[k]

        if k < len(year_list) - 3:
            year_prev = year_list[k + 2]
            year_prev_prev = year_list[k + 3]

        elif k < len(year_list) - 2:
            year_prev = year_list[k + 2]
            year_prev_prev = None

        else:
            year_prev = None
            year_prev_prev = None

        # --------------------------------------------------------
        # Build transition dataframe with explicit column names
        # --------------------------------------------------------

        df_transition = (
            year_df[year_loop]
            .rename(columns={
                "dynamic_cluster": "dynamic_cluster_cur"
            })
            .merge(
                year_df[year_next].rename(columns={
                    "dynamic_cluster": "dynamic_cluster_next"
                }),
                on="country",
                how="left",
            )
        )

        if year_prev is not None:
            df_transition = df_transition.merge(
                year_df[year_prev].rename(columns={
                    "dynamic_cluster": "dynamic_cluster_prev"
                }),
                on="country",
                how="left",
            )

        if year_prev_prev is not None:
            df_transition = df_transition.merge(
                year_df[year_prev_prev].rename(columns={
                    "dynamic_cluster": "dynamic_cluster_prev_prev"
                }),
                on="country",
                how="left",
            )

        # --------------------------------------------------------
        # Process every current cluster
        # --------------------------------------------------------

        clusters_this_year = (
            df_tmp
            .query("year == @year_loop")
            ["dynamic_cluster"]
            .tolist()
        )

        # IMPORTANT:
        # This must be shared across all current clusters
        # for this year transition.

        next_year_dict = {}

        # Initialize destination-cluster positions ONCE

        all_next_clusters = (
            df_transition["dynamic_cluster_next"]
            .dropna()
            .unique()
        )

        for next_cluster in all_next_clusters:
            next_cluster_idx = df_tmp.index[
                (df_tmp["year"] == year_next)
                & (
                    df_tmp["dynamic_cluster"]
                    == next_cluster
                )
            ][0]

            next_year_dict[next_cluster] = (
                rectangles[next_cluster_idx][1]
            )

        for cluster_loop in clusters_this_year:

            df_cluster = df_transition.query(
                "dynamic_cluster_cur == @cluster_loop"
            ).copy()

            # Same sorting as in the original code
            if year_prev_prev is not None:

                df_cluster = df_cluster.sort_values(
                    [
                        "dynamic_cluster_prev_prev",
                        "dynamic_cluster_prev",
                        "dynamic_cluster_next",
                    ]
                )

            elif year_prev is not None:

                df_cluster = df_cluster.sort_values(
                    [
                        "dynamic_cluster_prev",
                        "dynamic_cluster_next",
                    ]
                )

            else:

                df_cluster = df_cluster.sort_values(
                    ["dynamic_cluster_next"]
                )

            n_countries = len(df_cluster)

            # ----------------------------------------------------
            # Current rectangle
            # ----------------------------------------------------

            cur_cluster_idx = df_tmp.index[
                (df_tmp["year"] == year_loop)
                & (
                    df_tmp["dynamic_cluster"]
                    == cluster_loop
                )
            ][0]

            country_step = (
                rectangles[cur_cluster_idx][3]
                / n_countries
            )

            # ----------------------------------------------------
            # Country coordinates
            # ----------------------------------------------------

            y_cur = rectangles[cur_cluster_idx][1]

            country_flow_list = []
            cluster_flow_list = []

            for _, row in df_cluster.iterrows():

                country = row["country"]
                next_cluster = row["dynamic_cluster_next"]

                y1 = y_cur

                # Country disappears in the next year
                if pd.isna(next_cluster):
                    y_cur += country_step
                    continue

                y2 = prev_y1.get(
                    country,
                    next_year_dict[next_cluster],
                )

                x1 = len(year_list) - k - 1
                x2 = len(year_list) - k - width

                country_flow_list.append(
                    (
                        x1,
                        y1,
                        x2,
                        y2,
                        country,
                    )
                )

                # Short horizontal segment used for labels
                x1_cluster = (
                    len(year_list) - k - width
                )

                x2_cluster = (
                    len(year_list) - k
                )

                cluster_flow_list.append(
                    (
                        x1_cluster,
                        y2,
                        x2_cluster,
                        y2,
                        country,
                    )
                )

                # Update positions
                prev_y1[country] = y_cur

                next_year_dict[next_cluster] += country_step

                y_cur += country_step

            country_flows[cur_cluster_idx] = (
                country_flow_list
            )

            cluster_flows[cur_cluster_idx] = (
                cluster_flow_list
            )

    return {
        "df_tmp": df_tmp,
        "rectangles": rectangles,
        "rectangle_colors": rectangle_colors,
        "country_flows": country_flows,
        "cluster_flows": cluster_flows,
        "year_list": year_list,
        "width": width,
        "total_share": total_share,
    }


def dyn_clusters_country_info(preprocessed, country_list):
    """
    Prepare information needed to highlight selected countries.

    This is intentionally cheap: all flow coordinates have already
    been calculated during preprocessing.
    """

    country_set = set(country_list)

    country_flows = preprocessed["country_flows"]
    cluster_flows = preprocessed["cluster_flows"]

    highlighted_flows = []
    highlighted_cluster_flows = []

    for flows in country_flows:
        if flows is None:
            highlighted_flows.append([])
            continue

        highlighted_flows.append([
            flow
            for flow in flows
            if flow[4] in country_set
        ])

    for flows in cluster_flows:
        if flows is None:
            highlighted_cluster_flows.append([])
            continue

        highlighted_cluster_flows.append([
            flow
            for flow in flows
            if flow[4] in country_set
        ])

    return {
        "country_list": list(country_list),
        "country_set": country_set,
        "country_flows": highlighted_flows,
        "cluster_flows": highlighted_cluster_flows,
    }


def dyn_clusters_draw_flow(
    ax,
    x0,
    y0,
    x1,
    y1,
    curvature=0.5,
    color="grey",
    alpha=0.5,
    zorder=0,
    line_width=1.5,
):
    from matplotlib.path import Path
    import matplotlib.patches as patches

    dx = x1 - x0

    control1 = (x0 + curvature * dx, y0)
    control2 = (x1 - curvature * dx, y1)

    path = Path(
        [
            (x0, y0),
            control1,
            control2,
            (x1, y1),
        ],
        [
            Path.MOVETO,
            Path.CURVE4,
            Path.CURVE4,
            Path.CURVE4,
        ],
    )

    patch = patches.PathPatch(
        path,
        facecolor="none",
        edgecolor=color,
        linewidth=line_width,
        alpha=alpha,
        zorder=zorder,
    )

    ax.add_patch(patch)


def dyn_clusters_spread_labels(y_targets, gap, low=0.02, high=0.98):
    """Label positions closest to ``y_targets`` that are at least ``gap`` apart (inside [low, high]).

    Labels that would overlap are merged into a group, which is centred on its members' targets.
    """
    y_targets = np.asarray(y_targets, dtype=float)
    order = np.argsort(y_targets)
    targets = y_targets[order]
    groups = [[k] for k in range(len(targets))]

    def place(group):
        offsets = (np.arange(len(group)) - (len(group) - 1) / 2) * gap
        centre = np.mean(targets[group] - offsets)
        centre = np.clip(centre, low + (len(group) - 1) / 2 * gap, high - (len(group) - 1) / 2 * gap)
        return centre + offsets

    merged = True
    while merged:
        merged = False
        placed = [place(group) for group in groups]
        for k in range(len(groups) - 1):
            if placed[k][-1] + gap > placed[k + 1][0] + 1e-12:
                groups[k] = groups[k] + groups[k + 1]
                del groups[k + 1]
                merged = True
                break

    result = np.empty(len(targets))
    for group in groups:
        result[group] = place(group)
    out = np.empty(len(targets))
    out[order] = result
    return out


def dyn_clusters_plot(
    preprocessed,
    country_info,
    base_fontsize=20,
    figsize=(24, 12),
    label_offsets = {
        "RU": 0,
        "ZA": 0,
        "ID": 0.02,
        "FR": -0.01,
        "CN": -0.01,
        "BR": -0.025,
    },
    ax= None,
    title="DYNAMIC CLUSTERS",
    ylabel="Share of countries by cluster, %",
    line_width=1.5,
    grid_linewidth=1,
    label_fontsize=None,
):
    """
    Plot dynamic clusters and country flows.

    Parameters
    ----------
    preprocessed : dict
        Output of preprocess_dynamic_clusters().
    country_info : dict
        Output of prepare_country_info().

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """

    rectangles = preprocessed["rectangles"]
    rectangle_colors = preprocessed["rectangle_colors"]
    year_list_preproc = preprocessed["year_list"]

    country_flows = preprocessed["country_flows"]
    cluster_flows = preprocessed["cluster_flows"]

    country_set = country_info["country_set"]

    year_list = year_list_preproc[::-1]

    # ------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    if title:
        ax.set_title(
            title,
            fontsize=base_fontsize + 2,
            fontweight="bold",
        )

    # ------------------------------------------------------------
    # Cluster rectangles
    # ------------------------------------------------------------

    for (x, y, w, h), color in zip(
        rectangles,
        rectangle_colors,
    ):

        rect = mpatches.Rectangle(
            (x, y),
            w,
            h,
            edgecolor=None,
            facecolor=color,
            zorder=1,
        )

        ax.add_patch(rect)

    # ------------------------------------------------------------
    # Country flows
    # ------------------------------------------------------------

    for flows in country_flows:

        if flows is None:
            continue

        for x0, y0, x1, y1, country in flows:

            if country in country_set:
                dyn_clusters_draw_flow(
                    ax,
                    x0,
                    y0,
                    x1,
                    y1,
                    curvature=0.4,
                    color="black",
                    alpha=0.8,
                    zorder=2,
                    line_width=line_width,
                )

            else:
                dyn_clusters_draw_flow(
                    ax,
                    x0,
                    y0,
                    x1,
                    y1,
                    curvature=0.4,
                    color="lightgrey",
                    alpha=0.4,
                    zorder=2,
                    line_width=line_width,
                )

    # ------------------------------------------------------------
    # Cluster flows + country labels
    # ------------------------------------------------------------

    printed_list = []
    pending_labels = []   # (country, x_end, y_end, y_label), placed after all flows are drawn

    for flows in cluster_flows:

        if flows is None:
            continue

        for x0, y0, x1, y1, country in flows:

            if country in country_set:

                dyn_clusters_draw_flow(
                    ax,
                    x0,
                    y0,
                    x1,
                    y1,
                    curvature=0.4,
                    color="black",
                    alpha=0.2,
                    zorder=2,
                    line_width=line_width,
                )

                if country not in printed_list:

                    y_label = (
                        y1
                        + label_offsets.get(country, 0)
                    )

                    pending_labels.append((country, x1, y1, y_label))
                    printed_list.append(country)

            else:

                dyn_clusters_draw_flow(
                    ax,
                    x0,
                    y0,
                    x1,
                    y1,
                    curvature=0.4,
                    color="white",
                    alpha=0.2,
                    zorder=2,
                    line_width=line_width,
                )

    # ------------------------------------------------------------
    # Country labels: spread apart so that they do not overlap
    # ------------------------------------------------------------

    if pending_labels:
        label_size = base_fontsize + 2 if label_fontsize is None else label_fontsize
        axes_height_pt = ax.get_position().height * ax.figure.get_figheight() * 72
        positions = dyn_clusters_spread_labels(
            [y_label for *_, y_label in pending_labels],
            gap=1.1 * label_size / axes_height_pt,
        )
        for (country, x1, y1, _), y_label in zip(pending_labels, positions):
            ax.plot([x1 + 0.005, x1 + 0.06], [y1, y_label], color="black",
                    linewidth=line_width, alpha=0.5, zorder=2, solid_capstyle="butt")
            ax.text(
                x1 + 0.07,
                y_label,
                country,
                ha="left",
                va="center",
                fontsize=label_size,
                fontweight="bold",
            )

    # ------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------

    width = preprocessed["width"]

    if ylabel:
        ax.set_ylabel(ylabel, fontsize=base_fontsize)

    ax.set_xlim(0, len(year_list))
    ax.set_ylim(0, 1)

    ax.set_xticks(
        np.arange(len(year_list)) + 1 - width / 2
    )

    ax.set_xticklabels(
        year_list,
        fontsize=base_fontsize,
    )

    ax.set_yticks(
        np.linspace(0, 1, 6),
        labels=np.linspace(0, 100, 6, dtype=int),
    )

    ax.tick_params(
        axis="y",
        labelsize=base_fontsize,
    )

    ax.tick_params(
        axis="x",
        color="none",
    )

    ax.grid(
        axis="y",
        linestyle="-",
        linewidth=grid_linewidth,
        alpha=0.3,
        zorder=0,
    )

    ax.set_aspect("auto")

    return ax


def plot_cluster_map(
    ax,
    year,
    df_mapping,
    world,
    df_country,
    color_dict_tmp,
    title_fontsize=22,
    line_width=0.6,
):
    """
    Plot dynamic clusters on a world map for a given year.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis on which to draw the map.

    year : int
        Year to plot.

    df_mapping : pd.DataFrame
        Country-to-cluster mapping.

    world : geopandas.GeoDataFrame
        World geometries.

    df_country : pd.DataFrame
        Country code mapping containing 'alpha-2' and 'alpha-3'.

    color_dict_tmp : dict
        Mapping from dynamic cluster to color.

    Returns
    -------
    ax : matplotlib.axes.Axes
    """

    # ------------------------------------------------------------
    # Merge country cluster information with country codes
    # ------------------------------------------------------------

    mapping_year = (
        df_mapping
        .query("year == @year")
        .merge(
            df_country[["alpha-2", "alpha-3"]],
            left_on="country",
            right_on="alpha-2",
            how="left",
        )
    )

    # ------------------------------------------------------------
    # Merge with world geometry
    # ------------------------------------------------------------

    world_ = world.merge(
        mapping_year,
        left_on="ISO_A3_EH",
        right_on="alpha-3",
        how="left",
    )

    # ------------------------------------------------------------
    # Map cluster → color
    # ------------------------------------------------------------

    world_["color"] = (
        world_["dynamic_cluster"]
        .map(color_dict_tmp)
        .fillna("white")
    )

    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------

    world_.plot(
        color=world_["color"],
        edgecolor="#242424",
        linewidth=line_width,
        ax=ax,
    )

    # ------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------

    ax.set_axis_off()
    ax.margins(0)

    ax.set_title(
        year,
        fontsize=title_fontsize,
        fontweight="bold",
    )

    return ax


def plot_clustering_scores(
    ax,
    year_list,
    silhouette_score,
    ari_score_mean,
    modularity,
    vertical_lines=None,
    ylim=(0, 1.05),
    color_list = ["#7d222e", "#b35f6a", "#9D9D9D"]
):
    """
    Plot clustering quality scores over time.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis on which to draw the plot.

    year_list : array-like
        Years.

    silhouette_score : array-like
        Silhouette scores.

    ari_score_mean : array-like
        Mean ARI scores.

    modularity : array-like
        Modularity scores.

    vertical_lines : array-like, optional
        Years at which to draw vertical reference lines.

    ylim : tuple, optional
        Y-axis limits.

    Returns
    -------
    ax : matplotlib.axes.Axes
    """

    ax.plot(year_list, silhouette_score, color = color_list[0])
    ax.scatter(
        year_list,
        silhouette_score,
        label="silhouette",
        color = color_list[0]
    )

    ax.plot(year_list, ari_score_mean, color = color_list[1])
    ax.scatter(
        year_list,
        ari_score_mean,
        label="ARI",
        color = color_list[1]
    )

    ax.plot(year_list, modularity, color = color_list[2])
    ax.scatter(
        year_list,
        modularity,
        label="modularity",
        color = color_list[2]
    )

    if vertical_lines is not None:
        for year in vertical_lines:
            ax.axvline(year)

    ax.set_ylim(*ylim)
    ax.grid(alpha=0.3)

    ax.legend()

    return ax

