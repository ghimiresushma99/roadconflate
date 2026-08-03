"""Shared fixtures for roadconflate tests."""

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Polygon


@pytest.fixture
def synthetic_roads():
    """Two road networks with a known 3 m offset for predictable match rates."""
    ref_lines = [
        LineString([(0, 0), (100, 0)]),
        LineString([(0, 20), (100, 20)]),
        LineString([(0, 40), (100, 40)]),
    ]
    ref = gpd.GeoDataFrame(geometry=ref_lines, crs="EPSG:32645")

    # OSM: shifted 3 m north; third road missing -> detected as omission
    osm_lines = [
        LineString([(0, 3), (100, 3)]),
        LineString([(0, 23), (100, 23)]),
    ]
    osm = gpd.GeoDataFrame(geometry=osm_lines, crs="EPSG:32645")

    return ref, osm


@pytest.fixture
def synthetic_boundary():
    """Boundary polygon encompassing the synthetic roads."""
    poly = Polygon([(-10, -10), (110, -10), (110, 50), (-10, 50)])
    return gpd.GeoDataFrame(geometry=[poly], crs="EPSG:32645")


@pytest.fixture
def geographic_roads():
    """Roads in EPSG:4326 for CRS auto-detection tests (Kathmandu area)."""
    ref_lines = [LineString([(85.3, 27.7), (85.31, 27.7)])]
    osm_lines = [LineString([(85.3, 27.7001), (85.31, 27.7001)])]
    ref = gpd.GeoDataFrame(geometry=ref_lines, crs="EPSG:4326")
    osm = gpd.GeoDataFrame(geometry=osm_lines, crs="EPSG:4326")
    return ref, osm
