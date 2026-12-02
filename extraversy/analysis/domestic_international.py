"""Section: domestic vs international production, country-level alpha exponents."""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from countries import NORTH, country_name
from results_io import DATA_ROOT, save_table

from .common import load_country_year_metrics

SECTION = "domestic_international"
DISTANCE_FILE = DATA_ROOT / "raw" / "df_dist_domestic_international_frac_contribution.csv"
QUANTILE_LEVELS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def load_international_distance_metrics(source_file):
    """Load country-level distances between domestic and international work."""
    return pd.read_csv(source_file)


def augment_country_year_metrics(country_year_data):
    """Add domestic/collaborative counts and North/South labels."""
    result = country_year_data.copy()
    result["Ndom"] = result["Ntot"] * result["frac_national"]
    result["Ncoll"] = result["Ntot"] * (1 - result["frac_national"])
    result["macroZoneName"] = np.where(
        result["country"].isin(NORTH), "Global North", "Global South"
    )
    return result


def prepare_country_alpha_data(country_year_data, cumulative=False):
    """Prepare annual or cumulative production columns and their log values."""
    data = country_year_data.copy()
    if "country" not in data.columns:
        data = data.reset_index()
    data = data.loc[:, ~data.columns.duplicated()].sort_values(["country", "year"])
    if "Ncoll" not in data.columns:
        data["Ncoll"] = data["Ntot"] * (1 - data["frac_national"])
    if "macroZoneName" not in data.columns:
        data["macroZoneName"] = np.where(
            data["country"].isin(NORTH), "Global North", "Global South"
        )

    if cumulative:
        data["Ntot_alpha"] = data.groupby("country")["Ntot"].cumsum()
        data["Ncoll_alpha"] = data.groupby("country")["Ncoll"].cumsum()
    else:
        data["Ntot_alpha"] = data["Ntot"]
        data["Ncoll_alpha"] = data["Ncoll"]
    with np.errstate(divide="ignore", invalid="ignore"):
        data["log_total"] = np.log10(data["Ntot_alpha"])
        data["log_collaborative"] = np.log10(data["Ncoll_alpha"])
    return data


def estimate_country_alpha_regressions(country_year_data, cumulative=False, min_observations=8):
    """Estimate country-level production exponents from annual or cumulative totals."""
    data = prepare_country_alpha_data(country_year_data, cumulative=cumulative)
    rows = []
    for (country, area), group in data.groupby(["country", "macroZoneName"]):
        group = group.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["log_collaborative", "log_total"]
        )
        if len(group) < min_observations or group["log_collaborative"].nunique() < 2:
            continue
        fit = stats.linregress(group["log_collaborative"], group["log_total"])
        if fit.stderr:
            t_stat = (fit.slope - 1) / fit.stderr
        else:
            t_stat = np.inf if fit.slope != 1 else 0
        rows.append({
            "country": country,
            "area": area,
            "alpha": fit.slope,
            "intercept": fit.intercept,
            "se": fit.stderr,
            "pvalue": fit.pvalue,
            "pvalue_alpha1": 2 * stats.t.sf(abs(t_stat), df=len(group) - 2),
            "r2": fit.rvalue**2,
            "n": len(group),
            "ntotfinal": 10 ** group["log_total"].iloc[-1],
        })

    results = pd.DataFrame(rows)
    if results.empty:
        return results
    results["log_ntotfinal"] = np.log10(results["ntotfinal"])
    results["qvalue_alpha1"] = multipletests(results["pvalue_alpha1"], method="fdr_bh")[1]
    results["group"] = np.where(results["country"].isin(NORTH), "Global North", "Global South")
    results["name"] = results["country"].map(country_name)
    return results.sort_values(["group", "alpha"], ascending=[True, False]).reset_index(drop=True)


def summarize_metric_by_year(data, value_column, quantile_levels):
    """Return yearly quantiles and observation counts for one metric."""
    yearly_quantiles = data.groupby("year")[value_column].quantile(quantile_levels).unstack()
    yearly_counts = data.groupby("year")[value_column].count()
    return {"quantiles": yearly_quantiles, "counts": yearly_counts}


def compare_country_values(data, value_column, first_year, last_year, volume_column=None):
    """Build matched country values for two years and attach plotting metadata."""
    clean_data = data.copy()
    if "country" not in clean_data.columns:
        clean_data = clean_data.reset_index()
    clean_data = clean_data.loc[:, ~clean_data.columns.duplicated()]
    clean_data["year"] = clean_data["year"].astype(int)
    first = clean_data[clean_data.year == first_year].drop_duplicates("country").set_index("country")
    last = clean_data[clean_data.year == last_year].drop_duplicates("country").set_index("country")
    comparison = pd.DataFrame({"first": first[value_column].astype(float),
                               "last": last[value_column].astype(float)}).dropna()
    if volume_column:
        comparison["volume"] = last[volume_column].reindex(comparison.index).astype(float)
    comparison["group"] = np.where(comparison.index.isin(NORTH), "Global North", "Global South")
    comparison["country_name"] = comparison.index.map(country_name)
    return comparison




def run(minimum_total=100, quantile_levels=QUANTILE_LEVELS):
    """Compute and save the domestic/international tables; returns them as a dict."""
    international_distance_metrics = load_international_distance_metrics(DISTANCE_FILE)
    country_year_metrics = augment_country_year_metrics(load_country_year_metrics(minimum_total))
    domestic = summarize_metric_by_year(country_year_metrics, "frac_national", quantile_levels)
    distance = summarize_metric_by_year(international_distance_metrics, "distance", quantile_levels)
    results = {
        "country_year_metrics": country_year_metrics,
        "international_distance_metrics": international_distance_metrics,
        "country_alpha_annual": estimate_country_alpha_regressions(country_year_metrics),
        "country_alpha_cumulative": estimate_country_alpha_regressions(country_year_metrics, cumulative=True),
        # cumulative series per country with its log columns: input of the power-law panels
        "country_alpha_data_cumulative": prepare_country_alpha_data(country_year_metrics, cumulative=True),
        "domestic_share_quantiles": domestic["quantiles"],
        "domestic_share_counts": domestic["counts"].rename("n").to_frame(),
        "distance_quantiles": distance["quantiles"],
        "distance_counts": distance["counts"].rename("n").to_frame(),
    }
    for name, table in results.items():
        save_table(table, SECTION, name, index=name.endswith(("quantiles", "counts")))
    return results
