import geopandas as gpd

from roadconflate.matcher import match_roads_by_h3


# Read data
osm = gpd.read_file(".cache/osm_data.geojson")
dor = gpd.read_file(".cache/strategic_road_network.geojson")

print(f"OSM roads: {len(osm):,}")
print(f"DoR links: {len(dor):,}")

# Keep only trunk and primary
osm = osm[osm["highway"].isin(["trunk", "primary"])].copy()

print(f"OSM trunk + primary: {len(osm):,}")

# Run H3 matcher
results = match_roads_by_h3(
    source_roads=osm,
    dor_roads=dor,
    source_id_column="id",
    road_refno_column="road_refno",
    resolution=9,
    spacing_m=50.0,
    min_shared_cells=1,
    min_margin=0.20,
)

# Summary
print("\n=== MATCHING RESULTS ===")
print(f"Total OSM roads: {len(results):,}")
print(f"Matched: {results['matched'].sum():,}")
print(f"Unmatched: {(~results['matched']).sum():,}")
print(f"Match percentage: {results['matched'].mean() * 100:.2f}%")

print("\n=== CONFIDENCE ===")
print(results["confidence"].describe())

print("\n=== SAMPLE MATCHES ===")
print(
    results.loc[
        results["matched"],
        [
            "source_row_id",
            "road_refno",
            "shared_cells",
            "second_shared_cells",
            "confidence",
            "matched",
        ],
    ].head(20).to_string(index=False)
)

# Save
results.to_csv(".cache/h3_match_results.csv", index=False)

print("\nSaved: .cache/h3_match_results.csv")