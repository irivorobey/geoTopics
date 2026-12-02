"""Section: dynamic country clusters (loads the clustering outputs and stores them with the results)."""

import numpy as np
import pandas as pd

from results_io import DATA_ROOT, save_object, save_table

from .common import load_country_metadata

SECTION = "clustering"


def load_clustering_inputs(data_root):
    """Load cluster mappings, statistics and interest metrics, plus the derived cluster lists."""
    mapping = pd.read_csv(data_root + "/df_mapping_2_to_2.csv")
    statistics = pd.read_csv(data_root + "/df_clustering_stats_2_to_2.csv", index_col=0)
    interest_metrics = pd.read_csv(data_root + "/df_interest_metric_2_to_2.csv", index_col=[0, 1])
    interest_metrics.columns = interest_metrics.columns.astype(int)
    sample_years = np.arange(2023, 1980, -5)
    all_clusters = mapping["dynamic_cluster"].sort_values().drop_duplicates().to_list()
    sampled_clusters = mapping.loc[mapping["year"].isin(sample_years), "dynamic_cluster"].sort_values().drop_duplicates().to_list()
    return {
        "mapping": mapping,
        "statistics": statistics,
        "interest_metrics": interest_metrics,
        "sample_years": sample_years,
        "all_clusters": all_clusters,
        "sampled_clusters": sampled_clusters,
    }


def run():
    """Load and save the clustering inputs; returns them as a dict."""
    inputs = load_clustering_inputs(str(DATA_ROOT))
    country_metadata = load_country_metadata(str(DATA_ROOT))[0]
    save_table(inputs["mapping"], SECTION, "mapping")
    save_table(inputs["statistics"], SECTION, "statistics", index=True)
    save_table(inputs["interest_metrics"], SECTION, "interest_metrics", index=True)
    save_table(country_metadata, SECTION, "country_metadata")
    for name in ("sample_years", "all_clusters", "sampled_clusters"):
        save_object(inputs[name], SECTION, name)
    return {**inputs, "country_metadata": country_metadata}
