"""Tests for roadconflate.utils."""

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, Polygon

from roadconflate.utils import clip_to_boundary, estimate_utm_crs, unify_crs, validate_geodata


class TestEstimateUtmCrs:
    def test_kathmandu_area(self, geographic_roads):
        ref, _ = geographic_roads
        crs = estimate_utm_crs(ref)
        # Kathmandu (85.3E, 27.7N) -> UTM zone 45N
        assert crs == "EPSG:32645"

    def test_projected_input(self, synthetic_roads):
        ref, _ = synthetic_roads
        # Should still return a valid EPSG string even from projected data
        crs = estimate_utm_crs(ref)
        assert crs.startswith("EPSG:")

    def test_southern_hemisphere(self):
        lines = [LineString([(28.0, -26.0), (28.1, -26.0)])]
        gdf = gpd.GeoDataFrame(geometry=lines, crs="EPSG:4326")
        crs = estimate_utm_crs(gdf)
        # Johannesburg area -> EPSG:327xx
        assert crs.startswith("EPSG:327")


class TestUnifyCrs:
    def test_auto_detect(self, geographic_roads):
        ref, _ = geographic_roads
        result = unify_crs(ref)
        assert result.crs.is_projected

    def test_explicit_crs(self, geographic_roads):
        ref, _ = geographic_roads
        result = unify_crs(ref, target_crs="EPSG:32645")
        assert str(result.crs) == "EPSG:32645"

    def test_already_in_target(self, synthetic_roads):
        ref, _ = synthetic_roads
        result = unify_crs(ref, target_crs="EPSG:32645")
        assert len(result) == len(ref)

    def test_missing_crs(self):
        lines = [LineString([(85.3, 27.7), (85.31, 27.7)])]
        gdf = gpd.GeoDataFrame(geometry=lines)
        gdf.crs = None
        with pytest.warns(UserWarning, match="CRS is undefined"):
            result = unify_crs(gdf, target_crs="EPSG:32645")
        assert result.crs is not None


class TestClipToBoundary:
    def test_basic_clip(self, synthetic_roads, synthetic_boundary):
        ref, _ = synthetic_roads
        clipped = clip_to_boundary(ref, synthetic_boundary)
        assert len(clipped) == len(ref)

    def test_crs_mismatch_raises(self, synthetic_roads):
        ref, _ = synthetic_roads
        boundary = gpd.GeoDataFrame(
            geometry=[Polygon([(-10, -10), (110, -10), (110, 50), (-10, 50)])],
            crs="EPSG:4326",
        )
        with pytest.raises(ValueError, match="CRS mismatch"):
            clip_to_boundary(ref, boundary)

    def test_non_polygon_boundary_raises(self, synthetic_roads):
        ref, _ = synthetic_roads
        boundary = gpd.GeoDataFrame(
            geometry=[Point(50, 25)],
            crs="EPSG:32645",
        )
        with pytest.raises(ValueError, match="Polygon"):
            clip_to_boundary(ref, boundary)


class TestValidateGeodata:
    def test_valid_data(self, synthetic_roads):
        ref, _ = synthetic_roads
        report = validate_geodata(ref, name="test")
        assert report["feature_count"] == 3
        assert report["invalid_geometries"] == 0

    def test_empty_raises(self):
        gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:32645")
        with pytest.raises(ValueError, match="empty"):
            validate_geodata(gdf)

    def test_wrong_geometry_type_raises(self):
        gdf = gpd.GeoDataFrame(
            geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
            crs="EPSG:32645",
        )
        with pytest.raises(ValueError, match="wrong geometry type"):
            validate_geodata(gdf)
