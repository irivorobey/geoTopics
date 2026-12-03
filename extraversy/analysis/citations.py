"""Section: citation z-scores against the null model (same country / same cluster / other clusters)."""

import numpy as np
import pandas as pd

from results_io import DATA_ROOT, save_object, save_table

SECTION = "citations"
# Citation file behind each reported year.
CITATION_FILES = {
    2003: DATA_ROOT / "raw" / "citation_network_1998_paper_level.csv",
    2023: DATA_ROOT / "raw" / "citation_network_2018_paper_level.csv",
}


def citation_zscores(df, stratum="cited_topic"):
    df = df.dropna(subset=["cited_country", "citing_country",
                           "citing_clust", "cited_clust"])

    # pool: one row per (citation, citing country)
    pool = (df.drop_duplicates(["citing", "cited", "citing_country"])
              [["citing", "cited", stratum, "citing_country",
                "citing_clust", "weight"]].copy())
    pool["y"] = (pool.groupby(["citing", "cited", "citing_clust"])["weight"]
                     .transform("sum"))               # cluster weight in the citation
    pool["yw"] = pool["y"] * pool["weight"]
    pool["w2"] = pool["weight"] ** 2

    # N_s: number of citations in the stratum (weights sum to 1 per citation)
    N = pool.groupby(stratum)["weight"].sum().rename("N").reset_index()

    # by cluster: K = sum y, Y2 = sum y^2 (once per citation-cluster)
    K = (pool.groupby([stratum, "citing_clust"])["weight"].sum()
             .rename("K").reset_index()
             .rename(columns={"citing_clust": "cited_clust"}))
    sc = pool.drop_duplicates(["citing", "cited", "citing_clust"]).copy()
    sc["y2"] = sc["y"] ** 2
    Y2 = (sc.groupby([stratum, "citing_clust"])["y2"].sum()
            .rename("Y2").reset_index()
            .rename(columns={"citing_clust": "cited_clust"}))

    # by country: S0 = sum w, Q0 = sum w^2, C = sum y*w
    P = (pool.groupby([stratum, "citing_country"])
             .agg(S0=("weight", "sum"), Q0=("w2", "sum"), C=("yw", "sum"))
             .reset_index().rename(columns={"citing_country": "cited_country"}))

    # observed (weighted) totals by cited country and level
    obs = (df.groupby([stratum, "cited_country", "cited_clust", "citation_level"])
             ["weight"].sum().unstack("citation_level", fill_value=0)
             .reindex(columns=[0, 1, 2], fill_value=0).reset_index())
    obs["n"] = obs[[0, 1, 2]].sum(axis=1)             # citations received in the stratum

    g = (obs.merge(N, on=stratum)
            .merge(P, on=[stratum, "cited_country"], how="left")
            .merge(K, on=[stratum, "cited_clust"], how="left")
            .merge(Y2, on=[stratum, "cited_clust"], how="left")
            .fillna({"S0": 0, "Q0": 0, "C": 0, "K": 0, "Y2": 0}))

    # sums and sums of squares for x_k values in the pool
    S = {0: g["S0"], 1: g["K"] - g["S0"], 2: g["N"] - g["K"]}
    Q = {0: g["Q0"],
         1: g["Y2"] - 2 * g["C"] + g["Q0"],
         2: g["N"] - 2 * g["K"] + g["Y2"]}
    fpc = np.where(g["N"] > 1, (g["N"] - g["n"]) / (g["N"] - 1), 0.0)

    for k in (0, 1, 2):
        mu = S[k] / g["N"]
        var_pop = (Q[k] / g["N"] - mu ** 2).clip(lower=0)
        g[f"E{k}"] = g["n"] * mu
        g[f"V{k}"] = g["n"] * var_pop * fpc

    agg = g.groupby("cited_country")[[0, 1, 2, "E0", "E1", "E2",
                                      "V0", "V1", "V2"]].sum()
    out = pd.DataFrame({f"zscore_{k}": (agg[k] - agg[f"E{k}"]) / np.sqrt(agg[f"V{k}"])
                        for k in (0, 1, 2)})
    return out.rename_axis("country").reset_index()

CITATION_CLUSTER_ZERO_BY_YEAR = {2023: 5, 2003: 0}   # fallback only: used when no cluster mapping is given
CLUSTER_MAPPING_FILE = DATA_ROOT / "df_mapping_2_to_2.csv"


def load_cluster_mapping(path=CLUSTER_MAPPING_FILE):
    """Country -> cluster table of the clustering section (columns country, year, dynamic_cluster)."""
    return pd.read_csv(path)


def dynamic_cluster_labels(countries, cluster_mapping, year):
    """Label of every country's *dynamic* cluster in ``year`` ("Cluster 1", ...; "No cluster" if none).

    The labels are the keys of ``plotting.style.CLUSTER_COLORS``, so colours match the clustering figure.
    """
    mapping = (cluster_mapping[cluster_mapping["year"] == year]
               .drop_duplicates("country").set_index("country")["dynamic_cluster"])
    ids = pd.Series(countries).map(mapping)
    return np.where(ids.notna(), "Cluster " + ids.fillna(-1).astype(int).astype(str), "No cluster")


def analyze_citations(year, source_file, stratum="cited_topic", cluster_zero_value=None, cluster_mapping=None):
    """Load one citation file and return its cleaned data and country-level results.

    With ``cluster_mapping`` the ``clust`` column holds each country's dynamic cluster of that year
    (the cluster numbers of the clustering section). Without it, the citation file's own 0 / 1 split is used.
    """
    if year not in CITATION_CLUSTER_ZERO_BY_YEAR:
        raise ValueError(f"Unsupported citation year: {year}")

    citations = pd.read_csv(source_file)
    if year == 2003:
        citations = citations.dropna(
            subset=["cited_country", "cited_clust", "citing_clust"]
        )

    if cluster_zero_value is None:
        cluster_zero_value = CITATION_CLUSTER_ZERO_BY_YEAR[year]

    cluster_by_country = dict(
        zip(citations["cited_country"], citations["cited_clust"])
    )
    z_scores = citation_zscores(citations, stratum=stratum)
    raw_clusters = z_scores["country"].map(cluster_by_country)
    if cluster_mapping is not None:
        z_scores["clust"] = dynamic_cluster_labels(z_scores["country"], cluster_mapping, year)
    else:
        z_scores["clust"] = np.where(
            raw_clusters == cluster_zero_value, "Cluster 0", "Cluster 1"
        )

    citation_weights_by_country = citations.groupby("cited_country")["weight"].sum()
    observed_totals = (
        citations.groupby(["cited_country", "citation_level"], as_index=False)["weight"]
        .sum()
    )

    return {
        "year": year,
        "source_file": source_file,
        "citations": citations,
        "cluster_by_country": cluster_by_country,
        "z_scores": z_scores,
        "weights_by_country": citation_weights_by_country,
        "observed_totals": observed_totals,
    }


def run(years=(2003, 2023)):
    """Run the citation analysis for each year, save the results; returns {year: result dict}."""
    analyses = {}
    cluster_mapping = load_cluster_mapping()
    for year in years:
        result = analyze_citations(year, str(CITATION_FILES[year]), cluster_mapping=cluster_mapping)
        result.pop("citations")                       # the paper-level table is too large to store
        analyses[year] = result
        save_table(result["z_scores"], SECTION, f"z_scores_{year}")
        save_table(result["weights_by_country"].rename("weight").to_frame(), SECTION,
                   f"weights_by_country_{year}", index=True)
        save_table(result["observed_totals"], SECTION, f"observed_totals_{year}")
        save_object(result["cluster_by_country"], SECTION, f"cluster_by_country_{year}")
    return analyses
