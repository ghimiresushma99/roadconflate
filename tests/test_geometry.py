"""Tests for roadconflate.geometry."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString

from roadconflate.geometry import (
    calculate_accuracy_percentiles,
    calculate_buffer_match,
    classify_matched_unmatched,
    create_buffer_zones,
    create_study_grid,
    detect_omissions,
)


class TestCreateBufferZones:
    def test_basic(self, synthetic_roads):
        ref, _ = synthetic_roads
        zones = create_buffer_zones(ref, buffer_distances=[2, 5])
        assert set(zones.keys()) == {2, 5}
        assert len(zones[2]) == 1  # dissolved to single row
        assert len(zones[5]) == 1

    def test_geographic_crs_raises(self):
        lines = [LineString([(85.3, 27.7), (85.31, 27.7)])]
        gdf = gpd.GeoDataFrame(geometry=lines, crs="EPSG:4326")
        with pytest.raises(ValueError, match="projected"):
            create_buffer_zones(gdf)


class TestCalculateBufferMatch:
    def test_known_offset(self, synthetic_roads):
        ref, osm = synthetic_roads
        zones = create_buffer_zones(ref, buffer_distances=[2, 5])
        auth_km = ref.length.sum() / 1000
        results_df, filtered = calculate_buffer_match(osm, zones, auth_km)

        assert len(results_df) == 2
        # 3m offset: should NOT match at 2m, SHOULD match at 5m
        rate_2m = results_df[results_df["buffer_distance_m"] == 2]["match_rate_percent"].values[0]
        rate_5m = results_df[results_df["buffer_distance_m"] == 5]["match_rate_percent"].values[0]
        assert rate_2m < rate_5m
        assert rate_5m > 90  # 3m offset should be well within 5m buffer

    def test_filter_short_segments(self, synthetic_roads):
        ref, _ = synthetic_roads
        # Create a very short segment
        short_line = LineString([(0, 10), (0.5, 10)])
        osm = gpd.GeoDataFrame(geometry=[short_line], crs="EPSG:32645")
        zones = create_buffer_zones(ref, buffer_distances=[5])
        _, filtered = calculate_buffer_match(osm, zones, 0.3, min_segment_length=1.0)
        assert filtered == 1


class TestClassifyMatchedUnmatched:
    def test_basic(self, synthetic_roads):
        ref, osm = synthetic_roads
        zones = create_buffer_zones(ref, buffer_distances=[5])
        matched, unmatched = classify_matched_unmatched(osm, zones[5])
        assert len(matched) > 0


class TestDetectOmissions:
    def test_missing_road_detected(self, synthetic_roads):
        ref, osm = synthetic_roads
        # Third road (y=40) missing from OSM
        omissions = detect_omissions(ref, osm, tolerance_buffer=5.0)
        assert len(omissions) > 0
        assert "confidence_score" in omissions.columns
        # Total omission should be roughly 100m (the missing road)
        total_m = omissions.length.sum()
        assert total_m > 50  # at least 50m of the 100m road

    def test_no_omissions(self):
        ref_lines = [LineString([(0, 0), (100, 0)])]
        osm_lines = [LineString([(0, 0), (100, 0)])]
        ref = gpd.GeoDataFrame(geometry=ref_lines, crs="EPSG:32645")
        osm = gpd.GeoDataFrame(geometry=osm_lines, crs="EPSG:32645")
        omissions = detect_omissions(ref, osm, tolerance_buffer=5.0)
        assert len(omissions) == 0


class TestCalculateAccuracyPercentiles:
    def test_basic(self):
        df = pd.DataFrame({
            "buffer_distance_m": [1, 2, 5, 10],
            "match_rate_percent": [30, 50, 78, 85],
        })
        p = calculate_accuracy_percentiles(df)
        assert "median_accuracy_m" in p
        assert "percentile_80th_m" in p
        assert p["median_accuracy_m"] == 2.0  # 50% at 2m exactly


class TestCreateStudyGrid:
    def test_basic(self, synthetic_boundary):
        grid = create_study_grid(synthetic_boundary, cell_size=30)
        assert len(grid) > 0
        assert "cell_id" in grid.columns
        assert "centroid_x" in grid.columns

    def test_geographic_raises(self):
        from shapely.geometry import Polygon

        poly = Polygon([(85.3, 27.7), (85.4, 27.7), (85.4, 27.8), (85.3, 27.8)])
        gdf = gpd.GeoDataFrame(geometry=[poly], crs="EPSG:4326")
        with pytest.raises(ValueError, match="projected"):
            create_study_grid(gdf)
