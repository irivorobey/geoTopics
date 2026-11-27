import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import seaborn as sns


from collections import defaultdict
import numpy as np
import pandas as pd

import subfield_tree as sft

def distance_heatmap(df_dist, country=None, country_name=None, ax=None, vmax=None, vmin=None, cmap = None):
    # year_list_active = df_cs.xs((country, mode), level=(0, 2)).sum(axis=1).to_frame("total").query("total >= 500").index.to_list()
    
    df_plot = (
        -df_dist
        # .xs((country, mode), level=(0, 1))
        # .pivot(columns="year_to", values="distance")
    )

    # inactive_years = ~df_plot.columns.isin(year_list_active)

    # df_plot.loc[inactive_years, :] = None
    # df_plot = df_plot.T
    # df_plot.loc[inactive_years, :] = None
    # df_plot.loc[:, inactive_years] = None
    # df_plot.loc[inactive_years, inactive_years] = None
    # display(df_dist_year.xs((country, "individual"), level=(0, 1)).loc[year_list_active].query("year_to in @year_list_active"))

    dist_std = df_dist.reset_index(names=["from"]).melt(id_vars="from", var_name="to").value.std().round(2)
    dist_max = df_dist.reset_index(names=["from"]).melt(id_vars="from", var_name="to").value.max().round(2)
    dist_med = df_dist.reset_index(names=["from"]).melt(id_vars="from", var_name="to").value.median().round(2)

    if ax is None:
        fig, ax = plt.subplots()

    if vmin is None:
        hm = sns.heatmap(df_plot, ax=ax, cbar=False, cmap=cmap,)
    else:
        hm = sns.heatmap(df_plot, ax=ax, cbar=False, cmap=cmap, vmin=-vmax, vmax=-vmin)

    # cbar = hm.collections[0].colorbar
    # cbar.ax.tick_params(labelrotation=-90, labelsize=12)
    # cbar.ax.locator_params(nbins=4)

    step=6
    x_ticks = range(0, len(df_plot.columns), step)
    y_ticks = range(0, len(df_plot.index), step)

    ax.annotate(
        f"STD = {dist_std}\nMax = {dist_max}\nMedian = {dist_med}",
        xy=(48, 3),
        # xytext=(0.98, 0.35), textcoords='axes fraction',
        ha='right', va='top',
        fontsize=15, color='black',
        bbox=dict(boxstyle='round', fc='white', ec='black', alpha=0.8)
    )

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(df_plot.columns[::step], rotation=45, ha="right")
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(df_plot.index[::step], rotation=0)
    ax.tick_params(labelsize=16)

    ax.set_title(country_name, fontsize=18)
    # ax.tick_params(labelsize=16)
    ax.set_xlabel("")
    ax.set_ylabel("")
import plotly.graph_objects as go
import numpy as np

def distance_heatmap_interactive(
    df_dist,
    country=None,
    country_name=None,
    vmax=None,
    vmin=None,
    cmap="Magma",
    figsize=(800, 700)
):
    df_plot = df_dist.copy()

    values = df_dist.to_numpy().flatten()
    values = values[np.isfinite(values)]

    dist_std = np.std(values, ddof=1).round(2)
    dist_max = np.max(values).round(2)
    dist_med = np.median(values).round(2)

    # Reverse the colormap
    colorscale = cmap.lower() + "_r"

    fig = go.Figure(
        data=go.Heatmap(
            z=df_plot.to_numpy(),
            x=df_plot.columns,
            y=df_plot.index,
            colorscale=colorscale,
            zmin=vmin,
            zmax=vmax,
            colorbar=dict(title="Distance"),
            hovertemplate=(
                "From: %{y}<br>"
                "To: %{x}<br>"
                "Distance: %{z:.4f}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=dict(
            text=(
                f"{country_name or country or ''}"
                f"<br><sup>STD = {dist_std} | "
                f"Max = {dist_max} | Median = {dist_med}</sup>"
            ),
            x=0.5,
        ),
        xaxis=dict(title="", tickangle=-45, nticks=20),
        yaxis=dict(title="", autorange="reversed", nticks=20),
        width=figsize[0],
        height=figsize[1],
        template="plotly_white",
    )

    return fig



def get_domain_pct(df, subfield_tree, domain):
    return int((
        df.to_frame("profile")
        .merge(subfield_tree.df_subfield[["subfield_id", "domain_id"]], left_index=True, right_on="subfield_id")
        .drop(columns="subfield_id")
        .query("domain_id == @domain")
        .profile
        .sum()
    ) * 100)


def plot_two_profiles(df1, df2, subfield_tree, w1_tree, labels=["Profile 1", "Profile 2"],
                      title="Tree-Wasserstein distance", names=None, top_n = 0, offset_dict = None):
    fig, ax = plt.subplots(figsize = (20, 5))

    df1 = df1[subfield_tree.ordered_subfield_ids]
    df2 = df2[subfield_tree.ordered_subfield_ids]

    ax.bar(df1.index.astype(str), df1.values, color="#1F6173", alpha=0.3)
    ax.scatter(df1.index.astype(str), df1.values, s=10, color="#1F6173", label=labels[0])

    ax.bar(df2.index.astype(str), df2.values, color="#D8370A", alpha=0.3)
    ax.scatter(df2.index.astype(str), df2.values, s=10, color="#D8370A", label=labels[1])

    x_ticks = []
    x_ticks_labels = []

    for i, domain in enumerate(subfield_tree.domain_list):
        start_domain = subfield_tree.df_subfield.query("domain_id == @domain").subfield_id.iloc[0].astype(str)
        domain_pct1 = get_domain_pct(df1, subfield_tree, domain)
        domain_pct2 = get_domain_pct(df2, subfield_tree, domain)
        ax.axvline(start_domain, color="grey")
        x_ticks.append(start_domain)
        x_ticks_labels.append(subfield_tree.domain_name_list[i]+f":\n{labels[0]} = {domain_pct1}%,\n{labels[1]} = {domain_pct2}%")

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_ticks_labels, fontdict={"horizontalalignment": "left"}, fontsize=14)

    for field in subfield_tree.field_list:
        start_domain = subfield_tree.df_subfield.query("field_id == @field").subfield_id.iloc[0].astype(str)
        ax.axvline(start_domain, color="grey", linestyle="--", alpha=0.2)

    if top_n > 0:
        top_n1 = df1.nlargest(top_n).index.astype(int)
        top_n2 = df2.nlargest(top_n).index.astype(int)

        top_n_list = list(set(top_n1).union(set(top_n2)))
        df_tmp = pd.concat([df1.loc[top_n_list], df2.loc[top_n_list]], axis=1)
        top_n_vals = df_tmp.max(axis=1).values.tolist()
        top_n_names = [subfield_tree.df_subfield.query(f"subfield_id == {subfield}").subfield_name.tolist()[0] for subfield in top_n_list]
        for subfield, offset_val in offset_dict.items():
            if subfield in top_n_list:
                idx = top_n_list.index(subfield)
                top_n_vals[idx] += offset_val
        

        for i in range(len(top_n_list)):
                # ax.axvline(subfield, color="black", linestyle="--", alpha=0.5)
            ax.text(str(top_n_list[i]), top_n_vals[i]+0.001, top_n_names[i], rotation=0, fontsize=12, ha="center", va="bottom", color="black")
    max_val_name = max(top_n_vals) + 0.001 if top_n_vals else 0
    max_val = max(df1.max(), df2.max(), max_val_name)

    y_limits = (0, max(max_val, max_val_name) + 0.01)
    plt.ylim(y_limits)

    plt.legend(fontsize=14)

    ax.grid(axis="y", alpha=0.3)
    
    wt_dist = np.round(w1_tree.dist(df1.to_frame(labels[0]).T, df2.to_frame(labels[1]).T).iloc[0, 0], 2)

    if names is None:
        names = labels

    if title is None:
        title = f"{names[0]} vs {names[1]}: W-tree = {wt_dist}"

    _ = ax.set_title(title, fontsize=16)
    _ = ax.set_ylabel("Subfield probability", fontsize=14)
    return fig
