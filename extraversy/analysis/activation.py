"""Section: number of countries that take part in science, and when each one appeared."""

from results_io import save_table

from .common import load_country_year_metrics

SECTION = "activation"


def prepare_country_participation(country_year_metrics):
    """Annual active-country counts and the first-observed year of every country."""
    active_countries = (
        country_year_metrics.groupby("year", as_index=False)["country"]
        .nunique()
        .rename(columns={"country": "n_countries"})
    )
    activation_year = country_year_metrics.groupby("country")["year"].min().rename("activation_year")
    return active_countries, activation_year


def run(minimum_total=100):
    """Compute and save the activation tables; returns them as a dict."""
    metrics = load_country_year_metrics(minimum_total)
    active_countries, activation_year = prepare_country_participation(metrics)
    results = {"active_countries_by_year": active_countries, "activation_year": activation_year.to_frame()}
    save_table(results["active_countries_by_year"], SECTION, "active_countries_by_year")
    save_table(results["activation_year"], SECTION, "activation_year", index=True)
    return results
