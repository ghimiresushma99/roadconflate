"""Tests for roadconflate.network.RoadNetwork."""

import pytest

from roadconflate import RoadNetwork


class TestRoadNetworkInit:
    def test_basic_init(self, synthetic_roads):
        ref_gdf, _ = synthetic_roads
        network = RoadNetwork(ref_gdf, crs="EPSG:32645", label="Test")

        assert network.label == "Test"
        assert network.crs == "EPSG:32645"
        assert network.feature_count == 3
        assert network.total_length_km > 0

    def test_auto_crs(self, geographic_roads):
        ref_gdf, _ = geographic_roads
        network = RoadNetwork(ref_gdf, label="Auto")

        assert "EPSG:32645" in network.crs  # UTM Zone 45N for Nepal

    def test_invalid_geometry_type_raises(self):
        import geopandas as gpd
        from shapely.geometry import Point

        points = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="EPSG:32645")

        with pytest.raises(ValueError, match="Invalid geometry types"):
            RoadNetwork(points)

    def test_from_file(self, tmp_path):
        import geopandas as gpd
        from shapely.geometry import LineString

        # Create test file
        lines = [LineString([(0, 0), (100, 0)])]
        gdf = gpd.GeoDataFrame(geometry=lines, crs="EPSG:32645")
        test_file = tmp_path / "test.geojson"
        gdf.to_file(test_file, driver="GeoJSON")

        # Load via from_file
        network = RoadNetwork.from_file(test_file, label="FromFile")

        assert network.label == "FromFile"
        assert network.feature_count == 1

    def test_from_file_missing_raises(self):
        with pytest.raises(FileNotFoundError):
            RoadNetwork.from_file("/nonexistent/path.geojson")
