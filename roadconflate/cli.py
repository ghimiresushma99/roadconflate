"""Command-line interface for roadconflate."""

import logging
from pathlib import Path

import click

logger = logging.getLogger(__name__)


@click.group()
@click.version_option(package_name="roadconflate")
def main():
    """roadconflate: OSM Road Network Quality Assessment."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


@main.command()
@click.option("--ref", required=True, type=click.Path(exists=True), help="Reference road network file")
@click.option("--target", required=True, type=click.Path(exists=True), help="Target road network file to evaluate")
@click.option("--boundary", type=click.Path(exists=True), default=None, help="Study area boundary file")
@click.option("--crs", default=None, help="Target CRS (e.g. EPSG:32645). Auto-detects if omitted.")
@click.option("--buffers", default="1,2,5,10", help="Comma-separated buffer distances in meters")
@click.option("--out", default="report.csv", help="Output file path")
@click.option("--grid-size", default=250.0, type=float, help="Grid cell size in meters")
def assess(ref, target, boundary, crs, buffers, out, grid_size):
    """Run a full road network quality assessment."""
    from roadconflate import RoadComparator, RoadNetwork
    from roadconflate.io import export_buffer_report

    boundary_gdf = None
    if boundary:
        from roadconflate.io import load_vector_data
        boundary_gdf = load_vector_data(boundary)

    buffer_steps = [float(b.strip()) for b in buffers.split(",")]

    # Load networks
    reference = RoadNetwork.from_file(ref, crs=crs, boundary=boundary_gdf, label="Reference")
    target_net = RoadNetwork.from_file(target, crs=crs, boundary=boundary_gdf, label="Target")

    # Compare
    comparator = RoadComparator(reference, target_net, boundary=boundary_gdf)
    result = comparator.assess_positional_accuracy(buffer_steps=buffer_steps)
    omissions = comparator.detect_omissions()

    # Export
    out_path = Path(out)
    export_buffer_report(result.results_df, result.filtered_count, output_dir=out_path.parent)
    click.echo(f"CSV report saved to: {out_path.parent}")

    # Print results
    click.echo("")
    click.echo("=" * 60)
    click.echo("RESULTS")
    click.echo("=" * 60)
    for _, row in result.results_df.iterrows():
        click.echo(f"  {row['buffer_distance_m']:5.1f}m: {row['match_rate_percent']:5.1f}%")
    click.echo(f"\nOmissions: {omissions.total_omission_length_km:.2f} km")
    click.echo("=" * 60)


@main.command()
@click.option("--boundary", required=True, type=click.Path(exists=True), help="Boundary polygon file")
@click.option("--out", default="osm_roads.geojson", help="Output GeoJSON file path")
def download(boundary, out):
    """Download OSM road network for a boundary area."""
    from roadconflate.io import download_osm_roads, load_vector_data

    boundary_gdf = load_vector_data(boundary)
    download_osm_roads(boundary_gdf, output_path=out)
    click.echo(f"OSM roads saved to: {out}")


@main.command()
@click.option("--ref", required=True, type=click.Path(exists=True), help="Reference road network file")
@click.option("--target", required=True, type=click.Path(exists=True), help="Target road network file to evaluate")
@click.option("--boundary", type=click.Path(exists=True), default=None, help="Study area boundary file")
@click.option("--crs", default=None, help="Target CRS (e.g. EPSG:32645). Auto-detects if omitted.")
@click.option("--buffers", default="1,2,5,10", help="Comma-separated buffer distances in meters")
@click.option("--grid-size", default=250.0, type=float, help="Grid cell size in meters")
@click.option("--out", default=None, help="Output file path (Markdown)")
def report(ref, target, boundary, crs, buffers, grid_size, out):
    """Run full analysis and generate a Markdown summary report."""
    from roadconflate import RoadComparator, RoadNetwork
    from roadconflate.io import generate_report, load_vector_data

    boundary_gdf = load_vector_data(boundary) if boundary else None
    buffer_steps = [float(b.strip()) for b in buffers.split(",")]

    # Load networks
    reference = RoadNetwork.from_file(ref, crs=crs, boundary=boundary_gdf, label="Reference")
    target_net = RoadNetwork.from_file(target, crs=crs, boundary=boundary_gdf, label="Target")

    # Compare
    comparator = RoadComparator(reference, target_net, boundary=boundary_gdf)
    comparator.assess_positional_accuracy(buffer_steps=buffer_steps)
    omission_result = comparator.detect_omissions()

    if boundary_gdf is not None:
        comparator.create_grid(cell_size=grid_size)

    report_path = generate_report(comparator, output_path=out)
    click.echo(f"Report saved to: {report_path}")

    if not omission_result.omissions.empty:
        omissions_path = report_path.parent / "omissions.geojson"
        omission_result.omissions.to_file(omissions_path, driver="GeoJSON")
        click.echo(f"Omission geometries saved to: {omissions_path}")


if __name__ == "__main__":
    main()
