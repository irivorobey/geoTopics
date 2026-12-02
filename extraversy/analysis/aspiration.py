"""Section: aspiration network, polycentrism and Global South origin of PageRank."""

import warnings

import networkx as nx
import numpy as np
import pandas as pd

from countries import NORTH
from results_io import DATA_ROOT, save_object, save_table

from .common import load_country_metadata

SECTION = "aspiration"
CONTRIBUTION_FILE = DATA_ROOT / "country_year_mode_subfield_frac_contribution_total.csv"
DISTANCE_FILE = DATA_ROOT / "raw" / "df_dist_matrix_frac_contribution.csv"


# Aspiration-network analysis functions

def prepare_aspiration_network_data(contribution_source, distance_source, country_names, min_publications=100):
    """Load contribution and distance files and build eligible directed country pairs."""
    contribution_rows = pd.read_csv(contribution_source).fillna(0)
    contribution_rows["totline"] = contribution_rows[
        [column for column in contribution_rows.columns[3:]]
    ].sum(axis=1)
    country_year = (contribution_rows.pivot_table(
        index=["country", "year"], columns="mode", values="totline", aggfunc="sum"
    ).reset_index())
    country_year["Ntot"] = country_year["collaborative"] + country_year["individual"]
    country_year["frac_national"] = country_year["individual"] / country_year["Ntot"]
    country_year = country_year[["country", "year", "frac_national", "Ntot"]]
    country_year["Ntot_smooth"] = country_year.groupby("country")["Ntot"].transform(
        lambda values: values.rolling(window=3, center=True, min_periods=1).mean()
    )
    country_year["growth_from_smooth"] = country_year.groupby("country")["Ntot_smooth"].transform(
        lambda values: values / values.shift(1)
    )

    distance_data = pd.read_csv(distance_source)
    individual_matrices = distance_data.loc[distance_data["mode"] == "individual"].copy()
    individual_matrices = individual_matrices.drop(columns="mode")
    distance_rows = []
    for year, yearly_data in individual_matrices.groupby("year"):
        distance_matrix = yearly_data.drop(columns=["country", "year"]).set_index(yearly_data["country"])
        country_codes = distance_matrix.index.tolist()
        for row_index, country_a in enumerate(country_codes):
            for column_index, country_b in enumerate(country_codes):
                if column_index <= row_index:
                    continue
                distance_value = distance_matrix.loc[country_a, country_b]
                if pd.notna(distance_value):
                    distance_rows.append({"year": year, "c1": country_a, "c2": country_b, "distance": distance_value})
                    distance_rows.append({"year": year, "c1": country_b, "c2": country_a, "distance": distance_value})
    country_pairs = pd.DataFrame(distance_rows)

    publication_lookup = {
        year: dict(zip(group["country"], group["Ntot"]))
        for year, group in country_year.groupby("year")
    }
    country_pairs["nP1"] = country_pairs.apply(
        lambda row: publication_lookup[row["year"]][row["c1"]], axis=1
    )
    country_pairs["nP2"] = country_pairs.apply(
        lambda row: publication_lookup[row["year"]][row["c2"]], axis=1
    )
    eligible_pairs = country_pairs.loc[
        (country_pairs["nP1"] > min_publications)
        & (country_pairs["nP2"] > min_publications)
    ].copy()
    eligible_pairs["log_attr"] = np.log10(eligible_pairs["nP2"].clip(lower=1))
    eligible_pairs["c1name"] = eligible_pairs["c1"].map(country_names)
    eligible_pairs["c2name"] = eligible_pairs["c2"].map(country_names)
    return {
        "country_year_metrics": country_year,
        "country_pairs": country_pairs,
        "eligible_country_pairs": eligible_pairs,
    }


def build_aspiration_network(country_pair_data, distance_exponent, neighbor_limit):
    """Build one directed network per year from the highest-scoring country pairs."""
    scored_pairs = country_pair_data.copy()
    scored_pairs["relevance_score"] = scored_pairs["log_attr"] / scored_pairs["distance"] ** distance_exponent
    networks_by_year = {}
    for year, yearly_pairs in scored_pairs.groupby("year"):
        selected_edges = []
        for source_country in yearly_pairs["c1"].drop_duplicates():
            candidates = yearly_pairs.loc[
                (yearly_pairs["c1"] == source_country)
                & (yearly_pairs["nP1"] < yearly_pairs["nP2"])
            ].nlargest(neighbor_limit, "relevance_score")
            selected_edges.append(candidates)
        selected_edges = pd.concat(selected_edges, ignore_index=True) if selected_edges else pd.DataFrame()
        networks_by_year[year] = nx.from_pandas_edgelist(
            selected_edges, source="c1name", target="c2name", create_using=nx.DiGraph()
        )
    return networks_by_year


def calculate_page_rank(networks_by_year):
    """Calculate PageRank by country for each yearly network."""
    page_rank_columns = {
        year: pd.Series(nx.pagerank(network), name=year)
        for year, network in networks_by_year.items()
    }
    return pd.DataFrame(page_rank_columns)


def calculate_participation_ratio(page_rank_by_country):
    """Summarize effective and relative numbers of participating countries by year."""
    page_rank = page_rank_by_country.dropna(axis=0, how="all")
    effective_count = 1 / page_rank.apply(lambda values: (values.dropna() / values.sum()).pow(2).sum())
    active_count = page_rank.notna().sum(axis=0)
    return pd.DataFrame({
        "N_eff": effective_count,
        "n_countries": active_count,
        "N_eff_relative": effective_count / active_count,
    })


def dominant_set(country_scores, target_coverage=0.62):
    """Return the countries needed to cover a target share of total PageRank."""
    sorted_scores = country_scores.dropna().sort_values(ascending=False)
    cumulative_share = sorted_scores.cumsum() / sorted_scores.sum()
    count = np.searchsorted(cumulative_share.to_numpy(), target_coverage) + 1
    return sorted_scores.index[:count].tolist()


def analyze_aspiration_network(eligible_country_pairs, distance_exponent=0.5, neighbor_limit=5, country_name_to_iso2=None):
    """Run the selected network analysis and return tables, networks, and dominant sets."""
    networks = build_aspiration_network(eligible_country_pairs, distance_exponent, neighbor_limit)
    page_rank = calculate_page_rank(networks)
    polycentrism = calculate_participation_ratio(page_rank)
    dominant_by_year = {year: dominant_set(page_rank[year]) for year in page_rank.columns}
    dominant_countries = set(country for values in dominant_by_year.values() for country in values)
    page_rank_table = page_rank.rename_axis("country").reset_index().rename(columns={"country": "index"})
    country_name_to_iso2 = country_name_to_iso2 or {}
    page_rank_table["country_iso2"] = page_rank_table["index"].map(country_name_to_iso2)
    page_rank_table["macroarea"] = np.where(page_rank_table["country_iso2"].isin(NORTH), "Global North", "Global South")
    for year, network in networks.items():
        year_scores = dict(zip(page_rank_table["index"], page_rank_table[year]))
        nx.set_node_attributes(network, dict(zip(page_rank_table["index"], page_rank_table["macroarea"])), name="area")
        nx.set_node_attributes(network, year_scores, name="PR")
    return {
        "networks_by_year": networks,
        "page_rank_by_country": page_rank_table,
        "polycentrism_by_year": polycentrism,
        "dominant_countries_by_year": dominant_by_year,
        "dominant_countries": dominant_countries,
    }


def calculate_network_sensitivity(eligible_country_pairs, distance_exponents, neighbor_limits):
    """Run the PageRank participation analysis over a parameter grid."""
    rows = []
    for exponent in distance_exponents:
        for limit in neighbor_limits:
            networks = build_aspiration_network(eligible_country_pairs, exponent, limit)
            page_rank = calculate_page_rank(networks)
            metrics = calculate_participation_ratio(page_rank).reset_index()
            metrics["k"] = limit
            metrics["alpha"] = exponent
            rows.append(metrics)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def origin_matrix(G, d=0.85, weight="weight"):
    nodes = list(G.nodes())
    N = len(nodes)
    W = nx.to_numpy_array(G, nodelist=nodes, weight=weight)   # W[i, j]: i -> j
    out = W.sum(axis=1, keepdims=True)
    # Treat dangling nodes as uniformly connected, as in standard PageRank.
    P = np.divide(W, out, out=np.full_like(W, 1.0 / N), where=out > 0)
    O = (1 - d) / N * np.linalg.solve(np.eye(N) - d * P.T, np.eye(N))
    return nodes, O


# ---------------------------------------------------------------
# 2. PageRank share received from a set of origin countries
# ---------------------------------------------------------------
def _share(O, target_idx, origin_idx, exclude_self=True):
    sub = O[target_idx, :].copy()
    if exclude_self:                       # Exclude walkers starting at the target itself.
        sub[np.arange(len(target_idx)), target_idx] = 0.0
    return sub[:, origin_idx].sum() / sub.sum()


def origin_share(O, nodes, targets, origins, exclude_self=True):
    idx = {n: i for i, n in enumerate(nodes)}
    return _share(O, [idx[t] for t in targets], [idx[o] for o in origins], exclude_self)


# ---------------------------------------------------------------
# 3. Enrichment against random origin sets of the same size, sampled from `pool`.
# ---------------------------------------------------------------
def enrichment(O, nodes, targets, origins, n_perm=2000, exclude_self=True,
               pool=None, seed=0):
    """Compare observed PageRank origins with random origin sets of equal size."""
    rng = np.random.default_rng(seed)
    idx = {node: index for index, node in enumerate(nodes)}
    target_idx = np.array([idx[target] for target in targets], dtype=int)
    origin_idx = np.array([idx[origin] for origin in origins], dtype=int)
    if len(target_idx) == 0 or len(origin_idx) == 0:
        raise ValueError(
            f"Empty set: {len(target_idx)} targets, {len(origin_idx)} origins. "
            "Check country names and group attributes."
        )

    pool_idx = (np.arange(len(nodes)) if pool is None
                else np.array([idx[node] for node in pool], dtype=int))
    if len(origin_idx) > len(pool_idx):
        raise ValueError("The origin set is larger than the null-model pool.")

    target_contributions = O[target_idx, :].copy()
    if exclude_self:
        target_contributions[np.arange(len(target_idx)), target_idx] = 0.0
    denominator = target_contributions.sum()
    observed = target_contributions[:, origin_idx].sum() / denominator

    pool_contributions = target_contributions[:, pool_idx].sum(axis=0)
    if len(origin_idx) == len(pool_idx):
        null = np.full(n_perm, pool_contributions.sum() / denominator)
    else:
        random_keys = rng.random((n_perm, len(pool_idx)))
        sampled = np.argpartition(random_keys, len(origin_idx) - 1, axis=1)[:, :len(origin_idx)]
        null = np.take(pool_contributions, sampled).sum(axis=1) / denominator

    null_std = null.std(ddof=1) if n_perm > 1 else np.nan
    return {
        "share": observed,
        "null_mean": null.mean(),
        "E": observed / null.mean(),
        "z": (observed - null.mean()) / null_std,
        "p": (1 + np.sum(null >= observed)) / (n_perm + 1),
    }



# ---------------------------------------------------------------
# 4. Global South origin share for each target and year.
# ---------------------------------------------------------------
def south_origin_table(snapshots, targets, d=0.85,
                       group_attr="area", south_label="Global South", **kw):
    rows = []
    for year, G in snapshots.items():
        nodes, O = origin_matrix(G, d=d)
        south = [n for n, a in G.nodes(data=group_attr) if a == south_label]
        if not south:
            raise ValueError(f"Year {year}: no nodes have {group_attr} == {south_label!r}.")
        active_targets = [t for t in targets if t in G]
        missing = set(targets) - set(active_targets)
        if missing:
            warnings.warn(f"Year {year}: targets absent from graph: {sorted(missing)}")
        for label, tg in [("ALL", active_targets)] + [(t, [t]) for t in active_targets]:
            if not tg:
                continue
            r = enrichment(O, nodes, tg, south, **kw)
            rows.append({"year": year, "target": label, **r})
    return pd.DataFrame(rows)


def run(distance_exponent=0.5, neighbor_limit=5, min_publications=100, origin_years=(2003, 2023),
        n_perm=5000, damping=0.85, sensitivity=False,
        sensitivity_distance_exponents=(0.25, 0.5, 0.75, 1.0), sensitivity_neighbor_limits=(3, 5, 7, 10)):
    """Run the aspiration-network analysis, save its tables and networks; returns them as a dict."""
    _, country_name_by_iso2, _, _, _, iso2_by_country_name = load_country_metadata(str(DATA_ROOT))
    data = prepare_aspiration_network_data(CONTRIBUTION_FILE, DISTANCE_FILE, country_name_by_iso2,
                                           min_publications=min_publications)
    eligible_pairs = data["eligible_country_pairs"]
    analysis = analyze_aspiration_network(
        eligible_pairs, distance_exponent=distance_exponent, neighbor_limit=neighbor_limit,
        country_name_to_iso2=iso2_by_country_name)
    networks = analysis["networks_by_year"]

    years = [year for year in origin_years if year in networks]
    if len(years) != 2:
        raise ValueError(f"Aspiration networks for both {origin_years} are required.")
    targets = sorted(set(networks[years[0]]) & set(networks[years[1]]))
    enrichment_by_target = south_origin_table(
        {year: networks[year] for year in years}, targets, d=damping, group_attr="area",
        south_label="Global South", n_perm=n_perm, seed=0)

    page_rank_table = analysis["page_rank_by_country"]
    country_groups = dict(zip(page_rank_table["index"], page_rank_table["macroarea"]))
    results = {
        "polycentrism_by_year": analysis["polycentrism_by_year"],
        "page_rank_by_country": page_rank_table,
        "origin_enrichment_by_target": enrichment_by_target,
        "country_year_metrics": data["country_year_metrics"],
    }
    if sensitivity:
        results["network_sensitivity"] = calculate_network_sensitivity(
            eligible_pairs, list(sensitivity_distance_exponents), list(sensitivity_neighbor_limits))

    save_table(results["polycentrism_by_year"], SECTION, "polycentrism_by_year", index=True)
    save_table(results["page_rank_by_country"], SECTION, "page_rank_by_country")
    save_table(results["origin_enrichment_by_target"], SECTION, "origin_enrichment_by_target")
    save_table(results["country_year_metrics"], SECTION, "country_year_metrics")
    if sensitivity:
        save_table(results["network_sensitivity"], SECTION, "network_sensitivity")
    objects = {
        "aspiration_networks_by_year": networks,
        "dominant_countries_by_year": analysis["dominant_countries_by_year"],
        "dominant_countries": sorted(analysis["dominant_countries"]),
        "country_groups": country_groups,
    }
    for name, obj in objects.items():
        save_object(obj, SECTION, name)
    return {**results, **objects}
