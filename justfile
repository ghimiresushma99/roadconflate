set dotenv-load := true

# List all recipes
default:
    @just --list

# Install base dependencies
install:
    uv sync

# Install all optional dependencies (viz, stats, osmnx, folium examples)
install-all:
    uv sync --all-extras

# Open the Strategic Road Network EDA notebook.
# usage: just eda-notebook
eda-notebook:
    uv run --project notebooks jupyter lab notebooks/strategic_road_network_eda.ipynb

# Open the road reference to canonical name mapping notebook.
road-name-notebook:
    uv run --project notebooks jupyter lab notebooks/road_refno_name_mapping.ipynb

# Run the test suite
test:
    uv run pytest -v

# Run tests with coverage
test-cov:
    uv run pytest --cov=roadconflate --cov-report=term-missing

# Run a positional accuracy assessment
# usage: just assess ref.shp osm.geojson results.csv "1,2,5,10"
assess ref target out buffers="1,2,5,10":
    uv run roadconflate assess --ref {{ref}} --target {{target}} --buffers {{buffers}} --out {{out}}

# Generate a full Markdown report
# usage: just report ref.shp osm.geojson boundary.shp report.md
report ref target boundary out:
    uv run roadconflate report --ref {{ref}} --target {{target}} --boundary {{boundary}} --out {{out}}

# Download OSM road network for a boundary
# usage: just download boundary.shp osm_roads.geojson
download boundary out:
    uv run roadconflate download --boundary {{boundary}} --out {{out}}

# Download OSM roads for the Nepal strategic-road-network extent.
# Uses RoadNetwork.from_osm() (osmnx graph_from_polygon), which auto-splits
# large-area Overpass queries into a grid -- the CLI's `download` recipe
# above uses a single unsplit query and reliably fails at country scale.
nepal-osm-download:
    #!/usr/bin/env -S uv run python
    import logging
    import geopandas as gpd
    import osmnx as ox
    from roadconflate import RoadNetwork

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ox.settings.log_console = True
    ox.settings.log_level = logging.INFO

    boundary = gpd.read_file("data/processed/nepal_boundary.geojson")
    net = RoadNetwork.from_osm(boundary, network_type="drive")
    net.data.to_file("data/processed/osm_roads_nepal.geojson", driver="GeoJSON")
    print(f"Saved {len(net.data)} OSM road segments to data/processed/osm_roads_nepal.geojson")

# Download the Geofabrik Nepal .osm.pbf extract.
nepal-pbf-download:
    mkdir -p data/raw
    curl -L -o data/raw/nepal-latest.osm.pbf https://download.geofabrik.de/asia/nepal-latest.osm.pbf

# Extract the Nepal national boundary (admin_level=2 relation) from the
# local .osm.pbf via GDAL's OSM driver (run `just nepal-pbf-download` first).
# Uses ogr2ogr rather than pyrosm's get_boundaries(), which loads the whole
# pbf's nodes/ways/relations into memory before filtering and OOMs on
# country-scale extracts.
nepal-boundary-from-pbf:
    mkdir -p data/processed
    ogr2ogr -f GeoJSON data/processed/nepal_boundary.geojson data/raw/nepal-latest.osm.pbf multipolygons -where "boundary='administrative' AND admin_level='2'"

# Strip the Nepal .osm.pbf down to driving-network ways and their referenced
# nodes via pyosmium (`uv sync --extra pbf`). pyrosm's OSM() loads every node
# in the file into memory up front regardless of filters -- on the full
# country extract (mostly building/POI nodes, not roads) that OOMs this
# machine. Filtering with osmium first shrinks the file to just what the
# road network needs before pyrosm ever sees it.
nepal-filter-highways-pbf:
    #!/usr/bin/env -S uv run python
    import os
    import osmium

    SRC = "data/raw/nepal-latest.osm.pbf"
    DST = "data/raw/nepal-highways.osm.pbf"

    # Mirrors pyrosm's network_filters.driving exclusion list.
    EXCLUDE_HIGHWAY = {
        "abandoned", "construction", "no", "planned", "platform", "proposed",
        "raceway", "razed", "rest_area", "services", "bridleway",
        "bus_guideway", "corridor", "cycleway", "elevator", "escalator",
        "footway", "path", "pedestrian", "steps", "track", "service",
    }

    def is_driving_way(tags):
        highway = tags.get("highway")
        return highway is not None and highway not in EXCLUDE_HIGHWAY

    class NodeCollector(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.node_ids = set()

        def way(self, w):
            if is_driving_way(w.tags):
                self.node_ids.update(n.ref for n in w.nodes)

    class FilterWriter(osmium.SimpleHandler):
        def __init__(self, writer, node_ids):
            super().__init__()
            self.writer = writer
            self.node_ids = node_ids

        def node(self, n):
            if n.id in self.node_ids:
                self.writer.add_node(n)

        def way(self, w):
            if is_driving_way(w.tags):
                self.writer.add_way(w)

    print("[1/2] Pass 1: collecting node ids used by driving-network ways...")
    collector = NodeCollector()
    collector.apply_file(SRC)
    print(f"  {len(collector.node_ids):,} nodes to keep")

    print("[2/2] Pass 2: writing filtered pbf...")
    if os.path.exists(DST):
        os.remove(DST)
    writer = osmium.SimpleWriter(DST)
    try:
        FilterWriter(writer, collector.node_ids).apply_file(SRC)
    finally:
        writer.close()
    print(f"Saved {DST}")

# Build the OSM roads GeoDataFrame directly from the local .osm.pbf via pyrosm
# (`uv sync --extra pbf`) -- no Overpass call, and no giant intermediate XML
# file (an earlier pbf->XML->graph_from_xml approach expanded ~19x and filled
# the disk). Reads the highway-filtered pbf from `nepal-filter-highways-pbf`
# (run that first) so pyrosm only has to hold road-network nodes in memory.
nepal-osm-from-pbf:
    #!/usr/bin/env -S uv run python
    import geopandas as gpd
    from pyrosm import OSM
    from roadconflate import RoadNetwork

    print("[1/3] Parsing data/raw/nepal-highways.osm.pbf...")
    osm = OSM("data/raw/nepal-highways.osm.pbf")

    print("[2/3] Extracting driving network...")
    edges = osm.get_network(network_type="driving")
    edges = edges[["geometry"]].reset_index(drop=True)
    print(f"  {len(edges):,} road segments extracted")

    print("[3/3] Clipping to boundary and saving...")
    boundary = gpd.read_file("data/processed/nepal_boundary.geojson")
    net = RoadNetwork(data=edges, boundary=boundary, label="OSM (Geofabrik)")
    net.data.to_file("data/processed/osm_roads_nepal.geojson", driver="GeoJSON")
    print(f"Saved {len(net.data)} OSM road segments to data/processed/osm_roads_nepal.geojson")

# Compare the strategic road network vs OSM for Nepal, generate a Markdown report
nepal-report:
    #!/usr/bin/env -S uv run python
    import logging
    import geopandas as gpd
    from roadconflate import RoadComparator, RoadNetwork
    from roadconflate.io import generate_report

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("[1/5] Loading boundary...")
    boundary_gdf = gpd.read_file("data/processed/nepal_boundary.geojson")

    print("[2/5] Loading reference network (strategic_road_network.geojson)...")
    reference = RoadNetwork.from_file(
        "data/strategic_road_network.geojson", boundary=boundary_gdf, label="Reference",
    )

    print("[3/5] Loading target network (osm_roads_nepal.geojson)...")
    target = RoadNetwork.from_file(
        "data/processed/osm_roads_nepal.geojson", boundary=boundary_gdf, label="Target",
    )

    print("[4/5] Comparing networks (positional accuracy, omissions, grid)...")
    comparator = RoadComparator(reference, target, boundary=boundary_gdf)
    comparator.assess_positional_accuracy()
    omission_result = comparator.detect_omissions()
    comparator.create_grid()

    print("[5/5] Writing report...")
    report_path = generate_report(comparator, output_path="report.md")
    print(f"Report saved to: {report_path}")

    if not omission_result.omissions.empty:
        omissions_path = report_path.parent / "omissions.geojson"
        omission_result.omissions.to_file(omissions_path, driver="GeoJSON")
        print(f"Omission geometries saved to: {omissions_path}")

# End-to-end Nepal pipeline: relock -> sync pbf extras -> download the
# Geofabrik pbf -> extract the boundary -> filter to driving ways -> build
# OSM roads -> generate the comparison report. Requires
# data/strategic_road_network.geojson (the reference network) to already be
# in place -- that file isn't fetched by this pipeline.
# By default, each download/build step is skipped if its output file
# already exists. Pass force=true to redownload the pbf and rebuild
# everything derived from it regardless.
# usage: just nepal-pipeline           # reuse existing files
#        just nepal-pipeline force=true  # redownload and rebuild everything
nepal-pipeline force="false":
    #!/usr/bin/env bash
    set -euo pipefail
    uv lock
    uv sync --extra pbf

    if [ "{{force}}" = "true" ] || [ ! -f data/raw/nepal-latest.osm.pbf ]; then
        just nepal-pbf-download
    else
        echo "Reusing existing data/raw/nepal-latest.osm.pbf (force=true to redownload)"
    fi

    if [ "{{force}}" = "true" ] || [ ! -f data/processed/nepal_boundary.geojson ]; then
        just nepal-boundary-from-pbf
    else
        echo "Reusing existing data/processed/nepal_boundary.geojson (force=true to recreate)"
    fi

    if [ "{{force}}" = "true" ] || [ ! -f data/raw/nepal-highways.osm.pbf ]; then
        just nepal-filter-highways-pbf
    else
        echo "Reusing existing data/raw/nepal-highways.osm.pbf (force=true to recreate)"
    fi

    if [ "{{force}}" = "true" ] || [ ! -f data/processed/osm_roads_nepal.geojson ]; then
        just nepal-osm-from-pbf
    else
        echo "Reusing existing data/processed/osm_roads_nepal.geojson (force=true to recreate)"
    fi

    just nepal-report

# Open a Python shell with roadconflate importable
shell:
    uv run python

# Re-lock dependencies after editing pyproject.toml
lock:
    uv lock

# Remove caches and build artifacts
clean:
    find . -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} +
    rm -rf .pytest_cache
