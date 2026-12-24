import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt


# Read data
osm = gpd.read_file(".cache/osm_data.geojson")
dor = gpd.read_file(".cache/strategic_road_network.geojson")
matches = pd.read_csv(".cache/h3_match_results.csv")


# Keep only primary + trunk
osm = osm[osm["highway"].isin(["primary", "trunk"])].copy()


# Match the result back to OSM using the OSM id
matches = matches.rename(columns={"source_row_id": "id"})

osm["id"] = osm["id"].astype(str)
matches["id"] = matches["id"].astype(str)

osm = osm.merge(
    matches[["id", "road_refno", "confidence", "matched"]],
    on="id",
    how="left",
)


# Reproject to a metric CRS for plotting
dor = dor.to_crs(osm.crs)


# Plot
fig, ax = plt.subplots(figsize=(14, 14))

# DoR network
dor.plot(
    ax=ax,
    linewidth=1.5,
    alpha=0.5,
    label="DoR",
)

# Unmatched OSM
osm[~osm["matched"]].plot(
    ax=ax,
    linewidth=0.7,
    alpha=0.3,
    label="OSM unmatched",
)

# Matched OSM
osm[osm["matched"]].plot(
    ax=ax,
    column="road_refno",
    linewidth=1.2,
    alpha=0.8,
    legend=True,
    categorical=True,
    label="OSM matched",
)

ax.set_title("OSM → DoR H3 Road Matching")
ax.set_axis_off()

plt.tight_layout()

plt.savefig(
    ".cache/h3_matches_map.png",
    dpi=200,
    bbox_inches="tight",
)

print("Saved: .cache/h3_matches_map.png")