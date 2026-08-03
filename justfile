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

# Build the OSM roads GeoDataFrame directly from the local .osm.pbf via pyrosm
# (`uv sync --extra pbf`) -- no Overpass call, and no giant intermediate XML
# file (an earlier pbf->XML->graph_from_xml approach expanded ~19x and filled
# the disk). pyrosm reads the pbf straight into a GeoDataFrame in memory.
nepal-osm-from-pbf:
    #!/usr/bin/env -S uv run python
    import geopandas as gpd
    from pyrosm import OSM
    from roadconflate import RoadNetwork

    print("[1/3] Parsing data/raw/nepal-latest.osm.pbf...")
    osm = OSM("data/raw/nepal-latest.osm.pbf")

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
