"""World-map loading and map-building helpers."""

import geopandas as gpd

WORLD_URL = "https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip"


def load_world_map(source_url=WORLD_URL):
    """Load the world boundaries and omit Antarctica."""
    world_map = gpd.read_file(source_url)
    return world_map.loc[world_map["CONTINENT"] != "Antarctica"].copy()


def build_activation_map(world, activation_year):
    """World map (Equal Earth) with the first-observed year of every country in column ``year``."""
    return world.merge(
        activation_year.rename("year"), left_on="ISO_A2_EH", right_index=True, how="left",
    ).to_crs("+proj=eqearth")
