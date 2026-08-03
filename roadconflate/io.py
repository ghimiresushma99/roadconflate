"""File I/O, OSMnx conversion, and report export."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import geopandas as gpd
import pandas as pd

from roadconflate.utils import require_osmnx

if TYPE_CHECKING:
    from roadconflate.comparator import RoadComparator

logger = logging.getLogger(__name__)


def load_vector_data(file_path: str) -> gpd.GeoDataFrame:
    """
    Load vector data from file into a GeoDataFrame.

    Supports Shapefile (.shp), GeoPackage (.gpkg), and GeoJSON (.geojson).

    Parameters
    ----------
    file_path : str
        Path to the vector data file.

    Returns
    -------
    gpd.GeoDataFrame
        Loaded spatial data.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file has no valid geometry column.
    """
    logger.info(f"Loading vector data from: {file_path}")

    file_obj = Path(file_path)
    if not file_obj.exists():
        error_msg = f"File not found: {file_path}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)

    try:
        gdf = gpd.read_file(file_path)
    except Exception as e:
        error_msg = f"Failed to read file '{file_path}': {e}"
        logger.error(error_msg)
        raise Exception(error_msg) from e

    if gdf.geometry is None or gdf.geometry.empty:
        error_msg = f"File '{file_path}' does not contain valid geometry column"
        logger.error(error_msg)
        raise ValueError(error_msg)

    logger.info(f"  Loaded {len(gdf)} features, CRS: {gdf.crs}")
    return gdf


def export_buffer_report(
    results_df: pd.DataFrame,
    filtered_count: int,
    output_dir: Optional[Path] = None,
) -> Path:
    """
    Export buffer overlay results to a CSV report.

    Parameters
    ----------
    results_df : pd.DataFrame
        Buffer match results from :func:`~roadconflate.geometry.calculate_buffer_match`.
    filtered_count : int
        Number of short segments that were filtered.
    output_dir : Path, optional
        Directory for the CSV. Defaults to ``./output/tables``.

    Returns
    -------
    Path
        Path to the saved CSV file.
    """
    if output_dir is None:
        output_dir = Path.cwd() / "output" / "tables"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d")
    output_file = output_dir / f"buffer_overlay_results_{timestamp}.csv"

    logger.info(f"Exporting buffer overlay report to: {output_file}")

    with open(output_file, 'w') as f:
        f.write(f"# Buffer Overlay Positional Accuracy Analysis\n")
        f.write(f"# Date: {datetime.now().isoformat()}\n")
        f.write(f"# Filtered segments: {filtered_count}\n")
        f.write(f"# Buffer thresholds: {', '.join(str(d) + 'm' for d in sorted(results_df['buffer_distance_m'].unique()))}\n")
        f.write("#\n")

    results_df.to_csv(output_file, mode='a', index=False)
    logger.info(f"  Report saved: {output_file}")
    return output_file


def from_osmnx(G) -> gpd.GeoDataFrame:
    """
    Convert an OSMnx graph to a GeoDataFrame for use with :class:`~roadconflate.core.RoadAuditor`.

    Parameters
    ----------
    G : networkx.MultiDiGraph
        An OSMnx road network graph.

    Returns
    -------
    gpd.GeoDataFrame
        Road edges as a LineString GeoDataFrame.

    Raises
    ------
    ImportError
        If ``osmnx`` is not installed.
    ValueError
        If graph edges have no geometry column.
    """
    ox = require_osmnx("from_osmnx()")

    gdf = ox.graph_to_gdfs(G, nodes=False, edges=True)
    if 'geometry' not in gdf.columns:
        raise ValueError("OSMnx graph edges have no geometry column")

    logger.info(f"Converted OSMnx graph: {len(gdf)} edges")
    return gdf


def download_osm_roads(
    boundary: gpd.GeoDataFrame,
    output_path: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """
    Download OSM road network for a given boundary polygon.

    Parameters
    ----------
    boundary : gpd.GeoDataFrame
        Boundary polygon (any CRS — reprojected to EPSG:4326 internally).
    output_path : str, optional
        If provided, saves the result as GeoJSON.

    Returns
    -------
    gpd.GeoDataFrame
        OSM road features (LineString/MultiLineString only).

    Raises
    ------
    ImportError
        If ``osmnx`` is not installed.
    """
    ox = require_osmnx("download_osm_roads()")

    # Ensure WGS84 for Overpass API
    boundary_wgs84 = boundary.to_crs("EPSG:4326")
    boundary_geom = boundary_wgs84.geometry.iloc[0]

    logger.info("Downloading OSM road network from Overpass API...")
    osm_features = ox.features_from_polygon(boundary_geom, tags={'highway': True})
    logger.info(f"  Downloaded {len(osm_features)} OSM features")

    # Filter to line geometries
    osm_roads = osm_features[
        osm_features.geometry.geom_type.isin(['LineString', 'MultiLineString'])
    ].copy()
    logger.info(f"  Filtered to {len(osm_roads)} road features")

    if output_path is not None:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        osm_roads.to_file(output_path, driver='GeoJSON')
        logger.info(f"  Saved to: {output_path}")

    return osm_roads


def generate_report(
    comparator: "RoadComparator",
    output_path: Optional[str] = None,
) -> Path:
    """
    Generate a Markdown summary report from a completed :class:`~roadconflate.comparator.RoadComparator`.

    Call the desired analysis methods on the comparator
    (``assess_positional_accuracy``, ``detect_omissions``, ``create_grid``, etc.)
    **before** calling this function.

    Parameters
    ----------
    comparator : RoadComparator
        A comparator with at least ``assess_positional_accuracy()`` called.
    output_path : str, optional
        Output file path. Defaults to ``output/reports/quality_report.md``.

    Returns
    -------
    Path
        Path to the generated Markdown report file.

    Raises
    ------
    RuntimeError
        If no analysis results are available on the comparator.
    """
    summary = comparator.summary()
    if "buffer_match_rates" not in summary:
        raise RuntimeError(
            "No analysis results. Call assess_positional_accuracy() before generating a report."
        )

    timestamp = datetime.now().strftime("%Y-%m-%d")

    # Build Markdown content
    ref_summary = summary["reference"]
    target_summary = summary["target"]

    lines = [
        f"# Road Network Quality Report",
        f"",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
        f"**Reference:** {ref_summary['label']}  ",
        f"**Target:** {target_summary['label']}  ",
        f"**CRS:** {ref_summary['crs']}",
        f"",
        f"## Dataset Summary",
        f"",
        f"| Metric | Reference | Target |",
        f"|--------|-----------|--------|",
        f"| Features | {ref_summary['feature_count']} | {target_summary['feature_count']} |",
        f"| Length (km) | {ref_summary['total_length_km']} | {target_summary['total_length_km']} |",
        f"",
    ]

    # Buffer accuracy table
    lines.extend([
        f"## Positional Accuracy (Buffer Overlay)",
        f"",
        f"| Buffer (m) | Match Rate (%) | Matched (km) | Unmatched (km) |",
        f"|-----------|---------------|-------------|---------------|",
    ])
    for row in summary["buffer_match_rates"]:
        lines.append(
            f"| {row['buffer_distance_m']} "
            f"| {row['match_rate_percent']:.1f} "
            f"| {row['osm_matched_length_km']:.2f} "
            f"| {row['osm_unmatched_length_km']:.2f} |"
        )
    lines.append(f"")
    lines.append(f"Filtered segments (< min length): {summary['filtered_segments']}")
    lines.append(f"")

    # Omissions
    if "omission_length_km" in summary:
        lines.extend([
            f"## Omission Detection",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Omission segments | {summary['omission_segments']} |",
            f"| Total omission length | {summary['omission_length_km']} km |",
            f"",
        ])

    # Grid stats
    if "grid_cells" in summary:
        lines.extend([
            f"## Grid-Based Analysis",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Grid cells | {summary['grid_cells']} |",
            f"| Cell size | {summary['grid_cell_size_m']} m |",
            f"",
        ])

    md_content = "\n".join(lines)

    # Determine output path
    if output_path is None:
        out = Path("output") / "reports" / f"quality_report_{timestamp}.md"
    else:
        out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    out.write_text(md_content, encoding="utf-8")
    logger.info(f"  Markdown report saved: {out}")

    return out
