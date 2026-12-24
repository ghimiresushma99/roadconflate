import geopandas as gpd
import pandas as pd
import folium
import h3

from roadconflate.matcher import road_to_h3


# --------------------------------------------------
# Settings
# --------------------------------------------------

ROAD_REFNO = "NH65"
RESOLUTION = 9
SPACING_M = 50


# --------------------------------------------------
# Read data
# --------------------------------------------------

osm = gpd.read_file(".cache/osm_data.geojson")
dor = gpd.read_file(".cache/strategic_road_network.geojson")
matches = pd.read_csv(".cache/h3_match_results.csv")


# --------------------------------------------------
# Select DoR road and matched OSM roads
# --------------------------------------------------

dor_road = dor[
    dor["road_refno"].astype(str).str.strip() == ROAD_REFNO
].copy()

matched_ids = matches.loc[
    (matches["road_refno"].astype(str).str.strip() == ROAD_REFNO) &
    (matches["matched"] == True),
    "source_row_id",
]

osm_road = osm[
    osm["id"].astype(str).isin(matched_ids.astype(str))
].copy()


# --------------------------------------------------
# Critical checks
# --------------------------------------------------

if dor_road.empty:
    raise ValueError(f"No DoR road found: {ROAD_REFNO}")

if dor_road.crs is None:
    raise ValueError("DoR dataset must have a CRS")

if osm.crs is None:
    raise ValueError("OSM dataset must have a CRS")


print(f"DoR {ROAD_REFNO} features:", len(dor_road))
print(f"OSM matched features:", len(osm_road))

if osm_road.empty:
    print(f"No matched OSM roads found for {ROAD_REFNO}")
    print("Continuing with DoR road H3 visualization only.")


# --------------------------------------------------
# Create analysis CRS
# --------------------------------------------------

analysis_crs = osm.estimate_utm_crs()

if analysis_crs is None:
    raise ValueError("Could not determine a suitable UTM CRS")

print("Analysis CRS:", analysis_crs)


dor_road = dor_road.to_crs(analysis_crs)
osm_road = osm_road.to_crs(analysis_crs)


# --------------------------------------------------
# Create H3 cells along roads
# --------------------------------------------------

def get_h3_cells(roads):

    cells = set()

    for geometry in roads.geometry:

        if geometry is None or geometry.is_empty:
            continue

        cells.update(
            road_to_h3(
                geometry,
                crs=roads.crs,
                resolution=RESOLUTION,
                spacing_m=SPACING_M,
            )
        )

    return cells


# DoR H3 cells
dor_cells = get_h3_cells(dor_road)


# OSM H3 cells
# If there are no OSM roads, return an empty set
osm_cells = (
    get_h3_cells(osm_road)
    if not osm_road.empty
    else set()
)


# Shared cells
shared_cells = dor_cells & osm_cells


print(f"DoR H3 cells: {len(dor_cells)}")
print(f"OSM H3 cells: {len(osm_cells)}")
print(f"Shared H3 cells: {len(shared_cells)}")


# --------------------------------------------------
# Convert H3 cells to GeoJSON
# --------------------------------------------------

def cells_to_geojson(cells):

    features = []

    for cell in cells:

        boundary = h3.cell_to_boundary(cell)

        coordinates = [
            [lon, lat]
            for lat, lon in boundary
        ]

        # Close polygon ring
        coordinates.append(coordinates[0])

        features.append({
            "type": "Feature",
            "properties": {
                "h3_cell": cell
            },
            "geometry": {
                "type": "Polygon",
                "coordinates": [coordinates],
            },
        })

    return {
        "type": "FeatureCollection",
        "features": features,
    }


dor_h3 = cells_to_geojson(dor_cells)
osm_h3 = cells_to_geojson(osm_cells)
shared_h3 = cells_to_geojson(shared_cells)


# --------------------------------------------------
# Convert roads to WGS84
# --------------------------------------------------

dor_map = dor_road.to_crs("EPSG:4326")

if not osm_road.empty:
    osm_map = osm_road.to_crs("EPSG:4326")
else:
    osm_map = osm_road.copy()


# --------------------------------------------------
# Keep useful attributes
# --------------------------------------------------

dor_columns = [
    column
    for column in [
        "road_refno",
        "road_name",
        "link_code",
        "geometry",
    ]
    if column in dor_map.columns
]

dor_map = dor_map[dor_columns]


if not osm_map.empty:

    osm_columns = [
        column
        for column in [
            "id",
            "highway",
            "name",
            "geometry",
        ]
        if column in osm_map.columns
    ]

    osm_map = osm_map[osm_columns]


# --------------------------------------------------
# Create map
# --------------------------------------------------

center = dor_map.geometry.union_all().centroid

m = folium.Map(
    location=[
        center.y,
        center.x,
    ],
    tiles="OpenStreetMap",
)


# --------------------------------------------------
# DoR road layer
# --------------------------------------------------

dor_layer = folium.FeatureGroup(
    name=f"DoR {ROAD_REFNO}",
    show=True,
)


tooltip_fields = [
    field
    for field in [
        "road_refno",
        "road_name",
        "link_code",
    ]
    if field in dor_map.columns
]


folium.GeoJson(
    dor_map.to_json(),

    style_function=lambda feature: {
        "color": "red",
        "weight": 5,
    },

    tooltip=(
        folium.GeoJsonTooltip(
            fields=tooltip_fields
        )
        if tooltip_fields
        else None
    ),
).add_to(dor_layer)


dor_layer.add_to(m)


# --------------------------------------------------
# DoR H3 layer
# --------------------------------------------------

dor_h3_layer = folium.FeatureGroup(
    name=f"DoR {ROAD_REFNO} H3",
    show=True,
)


folium.GeoJson(
    dor_h3,

    style_function=lambda feature: {
        "color": "red",
        "weight": 1,
        "fillOpacity": 0.15,
    },

    tooltip=folium.GeoJsonTooltip(
        fields=["h3_cell"],
        aliases=["H3 Cell"],
    ),
).add_to(dor_h3_layer)


dor_h3_layer.add_to(m)


# --------------------------------------------------
# OSM matched roads
# --------------------------------------------------

if not osm_map.empty:

    osm_layer = folium.FeatureGroup(
        name=f"OSM matched to {ROAD_REFNO}",
        show=True,
    )

    osm_tooltip_fields = [
        field
        for field in [
            "id",
            "highway",
            "name",
        ]
        if field in osm_map.columns
    ]

    folium.GeoJson(
        osm_map.to_json(),

        style_function=lambda feature: {
            "color": "blue",
            "weight": 3,
        },

        tooltip=(
            folium.GeoJsonTooltip(
                fields=osm_tooltip_fields
            )
            if osm_tooltip_fields
            else None
        ),
    ).add_to(osm_layer)

    osm_layer.add_to(m)


# --------------------------------------------------
# OSM H3 layer
# --------------------------------------------------

if osm_cells:

    osm_h3_layer = folium.FeatureGroup(
        name=f"OSM {ROAD_REFNO} H3",
        show=False,
    )

    folium.GeoJson(
        osm_h3,

        style_function=lambda feature: {
            "color": "blue",
            "weight": 1,
            "fillOpacity": 0.1,
        },

        tooltip=folium.GeoJsonTooltip(
            fields=["h3_cell"],
            aliases=["H3 Cell"],
        ),
    ).add_to(osm_h3_layer)

    osm_h3_layer.add_to(m)


# --------------------------------------------------
# Shared H3 cells
# --------------------------------------------------

if shared_cells:

    shared_layer = folium.FeatureGroup(
        name="Shared H3 cells",
        show=False,
    )

    folium.GeoJson(
        shared_h3,

        style_function=lambda feature: {
            "color": "black",
            "weight": 1,
            "fillOpacity": 0.4,
        },

        tooltip=folium.GeoJsonTooltip(
            fields=["h3_cell"],
            aliases=["H3 Cell"],
        ),
    ).add_to(shared_layer)

    shared_layer.add_to(m)


# --------------------------------------------------
# Layer control
# --------------------------------------------------

folium.LayerControl(
    collapsed=False
).add_to(m)


# --------------------------------------------------
# Zoom to DoR road
# --------------------------------------------------

minx, miny, maxx, maxy = dor_map.total_bounds

m.fit_bounds([
    [miny, minx],
    [maxy, maxx],
])


# --------------------------------------------------
# Save
# --------------------------------------------------

output = f".cache/{ROAD_REFNO}_h3_folium.html"

m.save(output)

print()
print("========================================")
print(f"Road: {ROAD_REFNO}")
print(f"DoR features: {len(dor_road)}")
print(f"DoR H3 cells: {len(dor_cells)}")
print(f"OSM matched features: {len(osm_road)}")
print(f"OSM H3 cells: {len(osm_cells)}")
print(f"Shared H3 cells: {len(shared_cells)}")
print("========================================")
print()
print("Saved:", output)