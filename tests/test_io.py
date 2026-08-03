"""Tests for roadconflate.io."""

import pandas as pd
import pytest

from roadconflate.io import export_buffer_report, generate_report, load_vector_data


class TestLoadVectorData:
    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_vector_data("/nonexistent/path.geojson")


class TestExportBufferReport:
    def test_basic_export(self, tmp_path):
        df = pd.DataFrame({
            "buffer_distance_m": [2, 5, 10],
            "osm_matched_length_km": [50, 80, 90],
            "osm_unmatched_length_km": [50, 20, 10],
            "osm_total_length_km": [100, 100, 100],
            "match_rate_percent": [50, 80, 90],
            "auth_total_length_km": [120, 120, 120],
        })
        path = export_buffer_report(df, filtered_count=3, output_dir=tmp_path)
        assert path.exists()
        assert path.suffix == ".csv"
        content = path.read_text()
        assert "Buffer Overlay" in content


class TestGenerateReport:
    def test_markdown_report(self, synthetic_roads, tmp_path):
        from roadconflate import RoadComparator, RoadNetwork

        ref, osm = synthetic_roads
        reference = RoadNetwork(ref, crs="EPSG:32645", label="Reference")
        target = RoadNetwork(osm, crs="EPSG:32645", label="Target")
        comparator = RoadComparator(reference, target)
        comparator.assess_positional_accuracy(buffer_steps=[2, 5, 10])
        comparator.detect_omissions()

        out = tmp_path / "report.md"
        path = generate_report(comparator, output_path=str(out))
        assert path.exists()
        content = path.read_text()
        assert "# Road Network Quality Report" in content
        assert "Positional Accuracy" in content
        assert "Omission Detection" in content

    def test_report_requires_analysis(self, synthetic_roads):
        from roadconflate import RoadComparator, RoadNetwork

        ref, osm = synthetic_roads
        reference = RoadNetwork(ref, crs="EPSG:32645")
        target = RoadNetwork(osm, crs="EPSG:32645")
        comparator = RoadComparator(reference, target)
        with pytest.raises(RuntimeError, match="No analysis results"):
            generate_report(comparator)
