"""Tests for roadconflate.comparator.RoadComparator."""

import pytest

from roadconflate import RoadComparator, RoadNetwork


class TestRoadComparatorInit:
    def test_basic_init(self, synthetic_roads):
        ref_gdf, target_gdf = synthetic_roads
        reference = RoadNetwork(ref_gdf, crs="EPSG:32645", label="Reference")
        target = RoadNetwork(target_gdf, crs="EPSG:32645", label="Target")

        comparator = RoadComparator(reference, target)

        assert comparator.reference.label == "Reference"
        assert comparator.target.label == "Target"
        assert comparator.reference.crs == "EPSG:32645"
        assert comparator.target.crs == "EPSG:32645"

    def test_crs_mismatch_raises(self, synthetic_roads):
        ref_gdf, target_gdf = synthetic_roads
        reference = RoadNetwork(ref_gdf, crs="EPSG:32645", label="Reference")
        target = RoadNetwork(target_gdf, crs="EPSG:32646", label="Target")

        with pytest.raises(ValueError, match="CRS mismatch"):
            RoadComparator(reference, target)


class TestRoadComparatorWorkflow:
    def test_full_pipeline(self, synthetic_roads, synthetic_boundary):
        ref_gdf, target_gdf = synthetic_roads
        reference = RoadNetwork(ref_gdf, crs="EPSG:32645", label="Reference")
        target = RoadNetwork(target_gdf, crs="EPSG:32645", label="Target")

        comparator = RoadComparator(reference, target, boundary=synthetic_boundary)

        # Positional accuracy
        result = comparator.assess_positional_accuracy(buffer_steps=[2, 5, 10])
        assert len(result.results_df) == 3
        assert "match_rate_percent" in result.results_df.columns

        # Percentiles
        percentiles = comparator.calculate_percentiles()
        assert percentiles.median_accuracy_m > 0

        # Omissions
        omissions = comparator.detect_omissions()
        assert omissions.total_omission_length_km > 0

        # Grid
        grid = comparator.create_grid(cell_size=50)
        assert len(grid.grid) > 0

        # Summary
        summary = comparator.summary()
        assert "reference" in summary
        assert "target" in summary
        assert "buffer_match_rates" in summary

    def test_percentiles_before_accuracy_raises(self, synthetic_roads):
        ref_gdf, target_gdf = synthetic_roads
        reference = RoadNetwork(ref_gdf, crs="EPSG:32645")
        target = RoadNetwork(target_gdf, crs="EPSG:32645")

        comparator = RoadComparator(reference, target)

        with pytest.raises(RuntimeError, match="assess_positional_accuracy"):
            comparator.calculate_percentiles()

    def test_grid_without_boundary_raises(self, synthetic_roads):
        ref_gdf, target_gdf = synthetic_roads
        reference = RoadNetwork(ref_gdf, crs="EPSG:32645")
        target = RoadNetwork(target_gdf, crs="EPSG:32645")

        comparator = RoadComparator(reference, target)

        with pytest.raises(ValueError, match="boundary"):
            comparator.create_grid()
