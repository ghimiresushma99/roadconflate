"""Tests for roadconflate.cli."""

from pathlib import Path

from click.testing import CliRunner

from roadconflate.cli import main


class TestCli:
    def test_version(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output

    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "roadconflate" in result.output.lower() or "Road" in result.output

    def test_assess_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["assess", "--help"])
        assert result.exit_code == 0
        assert "--ref" in result.output
        assert "--target" in result.output

    def test_download_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["download", "--help"])
        assert result.exit_code == 0
        assert "--boundary" in result.output
        assert "--out" in result.output

    def test_report_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["report", "--help"])
        assert result.exit_code == 0
        assert "--ref" in result.output
        assert "--out" in result.output

    def test_report_writes_omissions_geojson(self, tmp_path, synthetic_roads):
        import geopandas as gpd

        ref, osm = synthetic_roads
        ref_path = tmp_path / "ref.geojson"
        osm_path = tmp_path / "osm.geojson"
        ref.to_file(ref_path, driver="GeoJSON")
        osm.to_file(osm_path, driver="GeoJSON")

        out_path = tmp_path / "report.md"
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["report", "--ref", str(ref_path), "--target", str(osm_path), "--out", str(out_path)],
        )

        assert result.exit_code == 0, result.output
        assert "Report saved to" in result.output

        omissions_path = out_path.parent / "omissions.geojson"
        assert "Omission geometries saved to" in result.output
        assert omissions_path.exists()

        omissions = gpd.read_file(omissions_path)
        assert not omissions.empty
        assert "confidence_score" in omissions.columns
