"""Buffer creation, match calculation, grid generation, and omission detection."""

import logging
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely.ops import unary_union
from tqdm import tqdm

from roadconflate.utils import require_projected_crs

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Buffer zones
# ------------------------------------------------------------------


def create_buffer_zones(
    reference_roads: gpd.GeoDataFrame,
    buffer_distances: Optional[List[float]] = None,
) -> Dict[float, gpd.GeoDataFrame]:
    """Create dissolved buffer zones around reference roads.

    Each buffer distance produces a single dissolved polygon that
    represents the area within *distance* metres of any reference road.

    Args:
        reference_roads: Reference road network (must be in a projected CRS).
        buffer_distances: Buffer distances in metres.
            Defaults to ``[2, 5, 10]``.

    Returns:
        Mapping of buffer distance to a single-row dissolved buffer
        GeoDataFrame.

    Raises:
        ValueError: If the CRS is not projected.
    """
    if buffer_distances is None:
        buffer_distances = [2, 5, 10]

    logger.info("Creating buffer zones around reference roads")

    require_projected_crs(
        reference_roads,
        f"CRS must be projected for metre-based buffers. "
        f"Current CRS: {reference_roads.crs}",
    )

    zones: Dict[float, gpd.GeoDataFrame] = {}
    for distance in buffer_distances:
        logger.info("  Creating %sm buffer...", distance)
        dissolved = unary_union(reference_roads.geometry.buffer(distance))
        zones[distance] = gpd.GeoDataFrame(
            {"buffer_distance_m": [distance]},
            geometry=[dissolved],
            crs=reference_roads.crs,
        )

    logger.info("  Created %d buffer zones", len(buffer_distances))
    return zones


# ------------------------------------------------------------------
# Buffer match rate
# ------------------------------------------------------------------


def calculate_buffer_match(
    osm_roads: gpd.GeoDataFrame,
    buffer_zones: Dict[float, gpd.GeoDataFrame],
    auth_total_length_km: float,
    min_segment_length: float = 1.0,
) -> Tuple[pd.DataFrame, int]:
    """Calculate how much of the OSM network falls within each buffer zone.

    Args:
        osm_roads: OSM road network to evaluate.
        buffer_zones: Buffer zones from :func:`create_buffer_zones`.
        auth_total_length_km: Total reference road length in km (for
            metadata columns).
        min_segment_length: Discard segments shorter than this many
            metres before analysis.

    Returns:
        A ``(results_df, filtered_count)`` tuple.  *results_df* contains
        columns ``buffer_distance_m``, ``osm_matched_length_km``,
        ``osm_unmatched_length_km``, ``osm_total_length_km``,
        ``match_rate_percent``, ``auth_total_length_km``.
    """
    logger.info("Calculating buffer match rates for OSM roads")

    long_enough = osm_roads.length >= min_segment_length
    osm_filtered = osm_roads[long_enough].copy()
    filtered_count = len(osm_roads) - len(osm_filtered)

    if filtered_count:
        logger.info("  Filtered %d segments <%sm", filtered_count, min_segment_length)

    osm_total_km = osm_filtered.length.sum() / 1000
    logger.info("  OSM total length (after filtering): %.2f km", osm_total_km)

    rows: List[Dict] = []
    for distance, buffer_gdf in sorted(buffer_zones.items()):
        logger.info("  Analysing %sm buffer...", distance)

        matched_segments = gpd.clip(osm_filtered, buffer_gdf)
        matched_km = matched_segments.length.sum() / 1000
        unmatched_km = osm_total_km - matched_km
        match_rate = (matched_km / osm_total_km * 100) if osm_total_km > 0 else 0.0

        logger.info("    Matched: %.2f km (%.1f%%)", matched_km, match_rate)

        rows.append({
            "buffer_distance_m": distance,
            "osm_matched_length_km": round(matched_km, 2),
            "osm_unmatched_length_km": round(unmatched_km, 2),
            "osm_total_length_km": round(osm_total_km, 2),
            "match_rate_percent": round(match_rate, 2),
            "auth_total_length_km": round(auth_total_length_km, 2),
        })

    return pd.DataFrame(rows), filtered_count


# ------------------------------------------------------------------
# Matched / unmatched classification
# ------------------------------------------------------------------


def classify_matched_unmatched(
    osm_roads: gpd.GeoDataFrame,
    buffer_gdf: gpd.GeoDataFrame,
    filter_short_segments: bool = True,
    min_segment_length: float = 1.0,
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Split OSM roads into matched and unmatched segments.

    Args:
        osm_roads: OSM road network.
        buffer_gdf: Dissolved buffer zone polygon.
        filter_short_segments: Whether to discard segments shorter than
            *min_segment_length*.
        min_segment_length: Minimum segment length in metres.

    Returns:
        ``(matched_roads, unmatched_roads)`` tuple.
    """
    logger.info("Classifying OSM roads into matched/unmatched segments")

    if filter_short_segments:
        osm_roads = osm_roads[osm_roads.length >= min_segment_length].copy()

    matched_roads = gpd.clip(osm_roads, buffer_gdf)
    unmatched_roads = gpd.overlay(osm_roads, buffer_gdf, how="difference")

    logger.info(
        "  Matched: %d segments (%.2f km), Unmatched: %d segments (%.2f km)",
        len(matched_roads), matched_roads.length.sum() / 1000,
        len(unmatched_roads), unmatched_roads.length.sum() / 1000,
    )
    return matched_roads, unmatched_roads


# ------------------------------------------------------------------
# Accuracy percentiles
# ------------------------------------------------------------------


def calculate_accuracy_percentiles(results_df: pd.DataFrame) -> Dict[str, float]:
    """Interpolate median and 80th-percentile positional accuracy.

    Uses linear interpolation between buffer thresholds to estimate
    the buffer distance at which a given percentage of OSM roads are
    matched.

    Args:
        results_df: Buffer match results with ``buffer_distance_m`` and
            ``match_rate_percent`` columns.

    Returns:
        ``{"median_accuracy_m": float, "percentile_80th_m": float}``
    """
    sorted_df = results_df.sort_values("buffer_distance_m").reset_index(drop=True)
    distances = sorted_df["buffer_distance_m"].values
    match_rates = sorted_df["match_rate_percent"].values

    median_accuracy = float(np.interp(50.0, match_rates, distances))
    percentile_80th = float(np.interp(80.0, match_rates, distances))

    logger.info(
        "  Median accuracy: %.2f m, 80th percentile: %.2f m",
        median_accuracy, percentile_80th,
    )
    return {
        "median_accuracy_m": round(median_accuracy, 2),
        "percentile_80th_m": round(percentile_80th, 2),
    }


# ------------------------------------------------------------------
# Omission detection
# ------------------------------------------------------------------


def detect_omissions(
    reference_roads: gpd.GeoDataFrame,
    osm_roads: gpd.GeoDataFrame,
    tolerance_buffer: float = 5.0,
    min_omission_length: float = 5.0,
    min_segment_length: float = 1.0,
) -> gpd.GeoDataFrame:
    """Find reference road segments that are missing from OSM.

    A buffer is created around the OSM network and subtracted from
    the reference roads via geometric difference.  Remaining segments
    are classified as omissions and scored by confidence.

    A ``confidence_score`` column (0.0–1.0) is added based on
    distance to the nearest OSM road — higher means more likely a
    true omission.

    Args:
        reference_roads: Authoritative reference road network.
        osm_roads: OSM road network.
        tolerance_buffer: Buffer around OSM roads (metres).
        min_omission_length: Discard omission segments shorter than
            this (metres).
        min_segment_length: Filter OSM segments shorter than this
            before buffering (metres).

    Returns:
        Omission segments with a ``confidence_score`` column.
    """
    logger.info("Detecting omissions (tolerance=%sm)...", tolerance_buffer)

    osm_filtered = osm_roads[osm_roads.length >= min_segment_length].copy()

    osm_buffer_dissolved = unary_union(
        osm_filtered.geometry.buffer(tolerance_buffer)
    )
    osm_buffer_gdf = gpd.GeoDataFrame(
        geometry=[osm_buffer_dissolved], crs=osm_filtered.crs,
    )

    omission_roads = gpd.overlay(reference_roads, osm_buffer_gdf, how="difference")

    if not omission_roads.empty:
        omission_roads = omission_roads[
            omission_roads.length > min_omission_length
        ].copy()

    omission_roads = _assign_confidence_scores(
        omission_roads, osm_filtered, tolerance_buffer, reference_roads.crs,
    )

    total_km = omission_roads.length.sum() / 1000 if not omission_roads.empty else 0.0
    logger.info("  Detected %d omission segments (%.2f km)", len(omission_roads), total_km)
    return omission_roads


def _assign_confidence_scores(
    omission_roads: gpd.GeoDataFrame,
    osm_filtered: gpd.GeoDataFrame,
    tolerance_buffer: float,
    fallback_crs: object,
) -> gpd.GeoDataFrame:
    """Score omission segments by distance to the nearest OSM road.

    Args:
        omission_roads: Candidate omission segments.
        osm_filtered: Filtered OSM network.
        tolerance_buffer: Tolerance that defined the omission
            detection.
        fallback_crs: CRS to assign when there are no omissions.

    Returns:
        The same GeoDataFrame with a ``confidence_score`` column.
    """
    if omission_roads.empty:
        return gpd.GeoDataFrame(
            columns=["geometry", "confidence_score"],
            crs=fallback_crs,
        )

    if osm_filtered.empty:
        omission_roads["confidence_score"] = 1.0
        return omission_roads

    osm_union = unary_union(osm_filtered.geometry)
    distances = omission_roads.geometry.centroid.distance(osm_union)

    max_distance = tolerance_buffer * 3
    normalised = (distances / max_distance).clip(upper=1.0)
    omission_roads["confidence_score"] = normalised.clip(lower=0.3).round(2)
    return omission_roads


# ------------------------------------------------------------------
# Study grid
# ------------------------------------------------------------------


def create_study_grid(
    boundary_gdf: gpd.GeoDataFrame,
    cell_size: float = 250.0,
) -> gpd.GeoDataFrame:
    """Generate a regular square grid covering the study area.

    Args:
        boundary_gdf: Municipal boundary (must be in a projected CRS).
        cell_size: Side length in metres.

    Returns:
        Grid cells with ``cell_id``, ``centroid_x``, ``centroid_y``
        columns.

    Raises:
        ValueError: If the CRS is not projected.
    """
    logger.info("Generating %sm grid mesh...", cell_size)

    require_projected_crs(boundary_gdf, "Boundary must be in a projected CRS (metres).")

    x_min, y_min, x_max, y_max = boundary_gdf.total_bounds

    col_edges = np.arange(x_min, x_max + cell_size, cell_size)
    row_edges = np.arange(y_min, y_max + cell_size, cell_size)

    cells = [
        Polygon([
            (x, y), (x + cell_size, y),
            (x + cell_size, y + cell_size), (x, y + cell_size),
        ])
        for x in col_edges[:-1]
        for y in row_edges[:-1]
    ]

    grid = gpd.GeoDataFrame({"geometry": cells}, crs=boundary_gdf.crs)
    grid = grid[grid.intersects(unary_union(boundary_gdf.geometry))].reset_index(drop=True)
    grid["cell_id"] = range(1, len(grid) + 1)
    grid["centroid_x"] = grid.geometry.centroid.x
    grid["centroid_y"] = grid.geometry.centroid.y

    logger.info("  Grid complete: %d cells", len(grid))
    return grid


# ------------------------------------------------------------------
# Per-cell quality scores
# ------------------------------------------------------------------


def calculate_grid_scores(
    grid_gdf: gpd.GeoDataFrame,
    osm_gdf: gpd.GeoDataFrame,
    auth_gdf: gpd.GeoDataFrame,
    accuracy_buffer: float = 5.0,
    omission_buffer: float = 10.0,
) -> gpd.GeoDataFrame:
    """Calculate per-cell positional accuracy and omission scores.

    Args:
        grid_gdf: Analysis grid from :func:`create_study_grid`.
        osm_gdf: OSM road network (projected).
        auth_gdf: Authoritative road network (projected).
        accuracy_buffer: Buffer for accuracy calculation (metres).
        omission_buffer: Buffer for omission calculation (metres).

    Returns:
        Grid with ``accuracy_score``, ``omission_score``, ``osm_km``,
        ``auth_km`` columns added.
    """
    logger.info("Calculating per-cell quality scores...")

    scores = [
        _score_single_cell(row.geometry, osm_gdf, auth_gdf, accuracy_buffer, omission_buffer)
        for _, row in tqdm(grid_gdf.iterrows(), total=len(grid_gdf), desc="Processing grid cells")
    ]

    accuracy, omission, osm_km, auth_km = zip(*scores) if scores else ((), (), (), ())

    result = grid_gdf.copy()
    result["accuracy_score"] = list(accuracy)
    result["omission_score"] = list(omission)
    result["osm_km"] = list(osm_km)
    result["auth_km"] = list(auth_km)

    logger.info("  Per-cell calculations complete.")
    return result


def _score_single_cell(
    cell_geom,
    osm_gdf: gpd.GeoDataFrame,
    auth_gdf: gpd.GeoDataFrame,
    accuracy_buffer: float,
    omission_buffer: float,
) -> Tuple[float, float, float, float]:
    """Compute accuracy and omission scores for one grid cell.

    Args:
        cell_geom: Cell polygon geometry.
        osm_gdf: Full OSM network.
        auth_gdf: Full authoritative network.
        accuracy_buffer: Buffer for accuracy (metres).
        omission_buffer: Buffer for omission (metres).

    Returns:
        ``(accuracy_score, omission_score, osm_km, auth_km)``
    """
    osm_in_cell = _clip_network_to_cell(osm_gdf, cell_geom)
    auth_in_cell = _clip_network_to_cell(auth_gdf, cell_geom)

    osm_length = osm_in_cell.length.sum() if not osm_in_cell.empty else 0.0
    auth_length = auth_in_cell.length.sum() if not auth_in_cell.empty else 0.0

    accuracy = _cell_accuracy_score(osm_in_cell, auth_in_cell, osm_length, accuracy_buffer)
    omission = _cell_omission_score(osm_in_cell, auth_in_cell, auth_length, omission_buffer)

    return accuracy, omission, osm_length / 1000, auth_length / 1000


def _clip_network_to_cell(
    network: gpd.GeoDataFrame,
    cell_geom,
) -> gpd.GeoDataFrame:
    """Clip a road network to a single grid cell geometry."""
    candidate_idx = network.sindex.query(cell_geom, predicate="intersects")
    in_cell = network.iloc[candidate_idx].copy()
    if in_cell.empty:
        return in_cell
    in_cell.geometry = in_cell.geometry.intersection(cell_geom)
    return in_cell[~in_cell.is_empty]


def _cell_accuracy_score(
    osm_in_cell: gpd.GeoDataFrame,
    auth_in_cell: gpd.GeoDataFrame,
    osm_length: float,
    accuracy_buffer: float,
) -> float:
    """Percentage of OSM road length within *accuracy_buffer* of auth roads."""
    if osm_length <= 0:
        return np.nan
    if auth_in_cell.empty:
        return 0.0

    auth_buffer_union = unary_union(auth_in_cell.geometry.buffer(accuracy_buffer))
    if auth_buffer_union is None or auth_buffer_union.is_empty:
        return 0.0

    matched_length = osm_in_cell.geometry.intersection(auth_buffer_union).length.sum()
    return (matched_length / osm_length) * 100


def _cell_omission_score(
    osm_in_cell: gpd.GeoDataFrame,
    auth_in_cell: gpd.GeoDataFrame,
    auth_length: float,
    omission_buffer: float,
) -> float:
    """Percentage of auth road length NOT covered by OSM roads."""
    if auth_length <= 0:
        return np.nan
    if osm_in_cell.empty:
        return 100.0

    osm_buffer_union = unary_union(osm_in_cell.geometry.buffer(omission_buffer))
    if osm_buffer_union is None or osm_buffer_union.is_empty:
        return 100.0

    missing_length = auth_in_cell.geometry.difference(osm_buffer_union).length.sum()
    return (missing_length / auth_length) * 100
