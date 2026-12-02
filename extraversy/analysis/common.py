"""Loading helpers shared by every analysis section (no plotting code)."""

import networkx as nx
import pandas as pd

from results_io import DATA_ROOT

COUNTRY_YEAR_FILE = DATA_ROOT / "raw" / "country_year_mode_subfield_frac_contribution_total.csv"


def load_country_metadata(data_root):
    """Load country metadata and return commonly used country lookup maps."""
    metadata = pd.read_csv(data_root + "/raw/Floriana_country_info.csv")
    name_by_iso2 = dict(zip(metadata["alpha-2"], metadata["name"]))
    region_by_iso2 = dict(zip(metadata["alpha-2"], metadata["region"]))
    subregion_by_iso2 = dict(zip(metadata["alpha-2"], metadata["sub-region"]))
    name_by_iso2["XK"] = "Kosovo"
    region_by_iso2["XK"] = "Europe"
    subregion_by_iso2["XK"] = "Southern Europe"
    region_by_iso2["TW"] = "Asia"
    subregion_by_iso2["TW"] = "Eastern Asia"
    iso3_by_name = dict(zip(metadata["name"], metadata["alpha-3"]))
    iso3_by_name["Kosovo"] = "XKX"
    iso2_by_name = dict(zip(metadata["name"], metadata["alpha-2"]))
    return metadata, name_by_iso2, region_by_iso2, subregion_by_iso2, iso3_by_name, iso2_by_name


def load_topic_hierarchy(data_root):
    """Load topic metadata, lookup maps, hierarchy graph, and path lengths."""
    topics = pd.read_csv(data_root + "/df_topics.csv")
    topics["topic_id"] = topics["topic_id"].apply(lambda value: "T" + str(value))
    name_by_topic = dict(zip(topics["topic_id"], topics["topic_name"]))
    field_by_topic = dict(zip(topics["topic_id"], topics["field_name"]))
    subfield_by_topic = dict(zip(topics["topic_id"], topics["subfield_id"]))
    subfield_name_by_id = dict(zip(topics["subfield_id"], topics["subfield_name"]))
    hierarchy = nx.Graph()
    hierarchy.add_edges_from(zip(topics["subfield_id"], topics["field_id"]))
    hierarchy.add_edges_from(zip(topics["field_id"], topics["domain_id"]))
    for domain_id in topics["domain_id"].drop_duplicates():
        hierarchy.add_edge(domain_id, "ALL")
    distances = dict(nx.all_pairs_shortest_path_length(hierarchy))
    return topics, name_by_topic, field_by_topic, subfield_by_topic, subfield_name_by_id, hierarchy, distances


def prepare_country_year_metrics(source_file, minimum_total=500):
    """Build country-year publication totals and domestic-production shares."""
    contributions = pd.read_csv(source_file).fillna(0)
    contributions["totline"] = contributions.iloc[:, 3:].sum(axis=1)
    metrics = (contributions.pivot_table(
        index=["country", "year"], columns="mode", values="totline", aggfunc="sum"
    ).reset_index())
    metrics["Ntot"] = metrics["collaborative"] + metrics["individual"]
    metrics["frac_national"] = metrics["individual"] / metrics["Ntot"]
    metrics = metrics[["country", "year", "frac_national", "Ntot"]]
    metrics = metrics.loc[metrics["Ntot"] > minimum_total].copy()
    metrics["Ntot_smooth"] = metrics.groupby("country")["Ntot"].transform(
        lambda values: values.rolling(window=3, center=True, min_periods=1).mean()
    )
    metrics["growth_from_smooth"] = metrics.groupby("country")["Ntot_smooth"].transform(
        lambda values: values / values.shift(1)
    )
    return metrics


def load_country_year_metrics(minimum_total=100):
    """Country-year table (``Ntot``, ``frac_national``, ...) shared by several sections."""
    return prepare_country_year_metrics(COUNTRY_YEAR_FILE, minimum_total=minimum_total)
