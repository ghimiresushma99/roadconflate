"""CRS helpers, geometry validation, and boundary-clipping utilities."""

import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import geopandas as gpd
import pandas as pd

logger = logging.getLogger(__name__)

_ALLOWED_ROAD_TYPES = {"LineString", "MultiLineString"}
_ALLOWED_BOUNDARY_TYPES = {"Polygon", "MultiPolygon"}


# ------------------------------------------------------------------
# CRS helpers
# ------------------------------------------------------------------


def estimate_utm_crs(source_data: gpd.GeoDataFrame) -> str:
    """Estimate the local UTM zone from a GeoDataFrame's centroid.

    Reprojects to EPSG:4326 internally when the input is already in a
    projected CRS, so the caller does not need to worry about the
    current coordinate system.

    Args:
        source_data: Spatial data in any CRS.

    Returns:
        An EPSG code string such as ``"EPSG:32645"``.
    """
    if source_data.crs and source_data.crs.is_projected:
        geographic_data = source_data.to_crs("EPSG:4326")
    elif source_data.crs is None:
        geographic_data = source_data.copy()
    else:
        geographic_data = source_data

    centroid_lon = geographic_data.geometry.centroid.x.mean()
    centroid_lat = geographic_data.geometry.centroid.y.mean()

    zone_number = int((centroid_lon + 180) / 6) + 1
    epsg_code = (32600 if centroid_lat >= 0 else 32700) + zone_number

    crs_string = f"EPSG:{epsg_code}"
    logger.info(
        "Estimated UTM CRS from centroid (%.2f, %.2f): %s",
        centroid_lat, centroid_lon, crs_string,
    )
    return crs_string


def unify_crs(
    source_data: gpd.GeoDataFrame,
    target_crs: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """Reproject a GeoDataFrame to a common analysis CRS.

    When *target_crs* is ``None``, the appropriate local UTM zone is
    auto-detected via :func:`estimate_utm_crs`.

    Args:
        source_data: Spatial data to reproject.
        target_crs: Target CRS (e.g. ``"EPSG:32645"``).  Auto-detects
            the local UTM zone when omitted.

    Returns:
        Reprojected GeoDataFrame.

    Raises:
        ValueError: If the transformation fails or produces invalid
            geometries.
    """
    original_crs = source_data.crs

    if original_crs is None:
        message = "CRS is undefined. Assuming EPSG:4326 (WGS84)"
        logger.warning(message)
        warnings.warn(message)
        source_data = source_data.set_crs("EPSG:4326")
        original_crs = source_data.crs

    if target_crs is None:
        target_crs = estimate_utm_crs(source_data)

    if source_data.crs == target_crs:
        logger.info("CRS already %s, skipping transformation", target_crs)
        return source_data

    logger.info("Transforming CRS: %s -> %s", original_crs, target_crs)

    try:
        reprojected = source_data.to_crs(target_crs)
    except Exception as exc:
        raise ValueError(f"CRS transformation failed: {exc}") from exc

    invalid_count = (~reprojected.is_valid).sum()
    if invalid_count:
        raise ValueError(
            f"CRS transformation produced {invalid_count} invalid geometries "
            f"({invalid_count / len(reprojected) * 100:.1f}%)"
        )

    logger.info("  Transformation successful: %d features", len(reprojected))
    return reprojected


def require_projected_crs(source_data: gpd.GeoDataFrame, message: str) -> None:
    """Raise ``ValueError(message)`` unless *source_data* has a projected CRS."""
    if not source_data.crs.is_projected:
        raise ValueError(message)


def require_osmnx(context: str):
    """Import and return the ``osmnx`` module, or raise a consistent ``ImportError``.

    Args:
        context: Short description of the caller (e.g. ``"OSM download"``,
            ``"from_osmnx()"``) used in the error message.

    Returns:
        The imported ``osmnx`` module.

    Raises:
        ImportError: If ``osmnx`` is not installed.
    """
    try:
        import osmnx as ox
    except ImportError:
        raise ImportError(
            f"osmnx is required for {context}. "
            "Install with: pip install roadconflate[osmnx]"
        )
    return ox


# ------------------------------------------------------------------
# Boundary clipping
# ------------------------------------------------------------------


def clip_to_boundary(
    source_data: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Clip spatial data to a boundary polygon.

    Roads crossing the boundary edge are split at the intersection.
    Any invalid geometries produced by clipping are auto-fixed with
    ``buffer(0)``.

    Args:
        source_data: Spatial data to clip.
        boundary: Boundary polygon (one Polygon / MultiPolygon feature).

    Returns:
        Clipped GeoDataFrame.

    Raises:
        ValueError: On CRS mismatch or non-polygon boundary.
    """
    logger.info("Clipping features to boundary...")

    if source_data.crs != boundary.crs:
        raise ValueError(
            f"CRS mismatch: data CRS is {source_data.crs}, "
            f"boundary CRS is {boundary.crs}. Use unify_crs() first."
        )

    boundary_geom_types = set(boundary.geometry.geom_type.unique())
    if not boundary_geom_types & _ALLOWED_BOUNDARY_TYPES:
        raise ValueError(
            f"Boundary must be Polygon or MultiPolygon geometry, "
            f"got: {boundary_geom_types}"
        )

    original_count = len(source_data)

    try:
        clipped = gpd.clip(source_data, boundary, keep_geom_type=True)
    except Exception as exc:
        raise RuntimeError(f"Clipping operation failed: {exc}") from exc

    clipped = _autofix_invalid_geometries(clipped, context="clipping")

    logger.info("  Clipped from %d to %d features", original_count, len(clipped))
    return clipped


def _autofix_invalid_geometries(
    geodata: gpd.GeoDataFrame,
    *,
    context: str = "",
) -> gpd.GeoDataFrame:
    """Fix invalid geometries in place using ``buffer(0)``.

    Args:
        geodata: GeoDataFrame to fix.
        context: Label for log messages (e.g. ``"clipping"``).

    Returns:
        The same GeoDataFrame with invalid geometries repaired.
    """
    invalid_mask = ~geodata.is_valid
    invalid_count = invalid_mask.sum()

    if not invalid_count:
        return geodata

    logger.warning(
        "Found %d invalid geometries after %s. Attempting auto-fix with buffer(0)...",
        invalid_count, context,
    )
    geodata["geometry"] = geodata.geometry.buffer(0)

    remaining = (~geodata.is_valid).sum()
    if remaining:
        logger.warning("%d geometries remain invalid after auto-fix.", remaining)
    else:
        logger.info("Auto-fix successful: all geometries now valid")

    return geodata


# ------------------------------------------------------------------
# Validation
# ------------------------------------------------------------------

_VALIDATION_FIELDS = (
    "dataset_name", "validation_date", "feature_count", "geometry_types",
    "crs", "null_geometries", "invalid_geometries", "duplicate_geometries",
    "short_segments", "long_segments", "total_length_km", "bounds",
    "critical_issues", "warnings",
)


def validate_geodata(
    source_data: gpd.GeoDataFrame,
    name: str = "dataset",
    save_report: bool = False,
    output_dir: Optional[Path] = None,
) -> Dict:
    """Run quality checks and return a validation report.

    Categorises problems as *critical* (raises immediately) or
    *warnings* (logged, but execution continues).

    Args:
        source_data: Spatial data to validate.
        name: Human-readable dataset label for log messages.
        save_report: Persist a CSV validation report.
        output_dir: Directory for the CSV.  Defaults to
            ``./output/tables`` when *save_report* is ``True``.

    Returns:
        Dictionary of quality metrics and issue lists.

    Raises:
        ValueError: On critical issues — empty data, wrong geometry
            type, >50 % invalid geometries, or missing CRS.
    """
    logger.info("Validating dataset: %s", name)

    report: Dict = _init_validation_report(name, source_data)

    _check_empty(source_data, name, report)
    _check_geometry_types(source_data, name, report)
    _check_null_geometries(source_data, report)
    _check_invalid_geometries(source_data, report)
    _check_missing_crs(source_data, name, report)
    _check_duplicates(source_data, report)
    _check_length_statistics(source_data, report)

    report["bounds"] = source_data.total_bounds.tolist()

    logger.info("  Features: %d, CRS: %s", report["feature_count"], report["crs"])
    if report["total_length_km"]:
        logger.info("  Total length: %s km", report["total_length_km"])

    if save_report:
        _save_validation_csv(report, name, output_dir)

    return report


# --- Private validation helpers -------------------------------------------


def _init_validation_report(
    name: str,
    source_data: gpd.GeoDataFrame,
) -> Dict:
    return {
        "dataset_name": name,
        "validation_date": datetime.now().isoformat(),
        "feature_count": len(source_data),
        "geometry_types": {},
        "crs": str(source_data.crs) if source_data.crs else None,
        "null_geometries": 0,
        "invalid_geometries": 0,
        "duplicate_geometries": 0,
        "short_segments": 0,
        "long_segments": 0,
        "total_length_km": None,
        "bounds": None,
        "critical_issues": [],
        "warnings": [],
    }


def _check_empty(
    source_data: gpd.GeoDataFrame,
    name: str,
    report: Dict,
) -> None:
    if source_data.empty:
        message = f"CRITICAL: Dataset '{name}' is empty (0 features)"
        logger.error(message)
        report["critical_issues"].append(message)
        raise ValueError(message)


def _check_geometry_types(
    source_data: gpd.GeoDataFrame,
    name: str,
    report: Dict,
) -> None:
    type_counts = source_data.geometry.geom_type.value_counts()
    report["geometry_types"] = type_counts.to_dict()

    if not any(gt in _ALLOWED_ROAD_TYPES for gt in type_counts.index):
        message = (
            f"CRITICAL: Dataset '{name}' has wrong geometry type. "
            f"Expected LineString/MultiLineString, got {list(type_counts.index)}"
        )
        logger.error(message)
        report["critical_issues"].append(message)
        raise ValueError(message)


def _check_null_geometries(
    source_data: gpd.GeoDataFrame,
    report: Dict,
) -> None:
    null_count = source_data.geometry.isna().sum()
    report["null_geometries"] = null_count

    if not null_count:
        return

    null_pct = (null_count / len(source_data)) * 100
    if null_pct < 5:
        warning = f"Warning: {null_count} null geometries ({null_pct:.1f}%)"
        logger.warning(warning)
        report["warnings"].append(warning)
    else:
        message = (
            f"CRITICAL: {null_count} null geometries ({null_pct:.1f}%) "
            f"exceeds threshold (5%)"
        )
        logger.error(message)
        report["critical_issues"].append(message)


def _check_invalid_geometries(
    source_data: gpd.GeoDataFrame,
    report: Dict,
) -> None:
    invalid_count = (~source_data.is_valid).sum()
    report["invalid_geometries"] = invalid_count

    if not invalid_count:
        return

    invalid_pct = (invalid_count / len(source_data)) * 100
    if invalid_pct > 50:
        message = (
            f"CRITICAL: {invalid_count} invalid geometries ({invalid_pct:.1f}%) "
            f"exceeds threshold (50%)"
        )
        logger.error(message)
        report["critical_issues"].append(message)
        raise ValueError(message)

    if invalid_pct < 10:
        warning = f"Warning: {invalid_count} invalid geometries ({invalid_pct:.1f}%)"
        logger.warning(warning)
        report["warnings"].append(warning)


def _check_missing_crs(
    source_data: gpd.GeoDataFrame,
    name: str,
    report: Dict,
) -> None:
    if source_data.crs is None:
        message = f"CRITICAL: Dataset '{name}' has no CRS defined"
        logger.error(message)
        report["critical_issues"].append(message)
        raise ValueError(message)


def _check_duplicates(
    source_data: gpd.GeoDataFrame,
    report: Dict,
) -> None:
    duplicate_count = source_data.geometry.duplicated().sum()
    report["duplicate_geometries"] = duplicate_count

    if duplicate_count:
        warning = f"Warning: {duplicate_count} duplicate geometries"
        logger.warning(warning)
        report["warnings"].append(warning)


def _check_length_statistics(
    source_data: gpd.GeoDataFrame,
    report: Dict,
) -> None:
    if not (source_data.crs and source_data.crs.is_projected):
        return

    lengths = source_data.length
    report["total_length_km"] = round(lengths.sum() / 1000, 2)

    short_count = (lengths < 1).sum()
    report["short_segments"] = short_count
    if short_count:
        warning = f"Warning: {short_count} very short segments (<1m)"
        logger.warning(warning)
        report["warnings"].append(warning)

    long_count = (lengths > 5000).sum()
    report["long_segments"] = long_count
    if long_count:
        warning = f"Warning: {long_count} very long segments (>5km)"
        logger.warning(warning)
        report["warnings"].append(warning)


def _save_validation_csv(
    report: Dict,
    name: str,
    output_dir: Optional[Path],
) -> None:
    if output_dir is None:
        output_dir = Path.cwd() / "output" / "tables"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d")
    report_file = output_dir / f"validation_report_{name.replace(' ', '_')}_{timestamp}.csv"
    pd.DataFrame([report]).to_csv(report_file, index=False)
    logger.info("Validation report saved to: %s", report_file)
