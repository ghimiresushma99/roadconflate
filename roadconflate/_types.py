"""Structured result types returned by roadconflate analysis methods."""

from dataclasses import dataclass
from typing import Dict

import geopandas as gpd
import pandas as pd


@dataclass
class BufferMatchResult:
    """Positional accuracy results from buffer overlay analysis.

    Attributes:
        results_df: Per-buffer statistics with columns ``buffer_distance_m``,
            ``osm_matched_length_km``, ``osm_unmatched_length_km``,
            ``osm_total_length_km``, ``match_rate_percent``,
            ``auth_total_length_km``.
        filtered_count: Segments excluded for being shorter than the
            minimum segment length.
        buffer_zones: Mapping of buffer distance (metres) to dissolved
            buffer GeoDataFrame.
    """

    results_df: pd.DataFrame
    filtered_count: int
    buffer_zones: Dict[float, gpd.GeoDataFrame]


@dataclass
class OmissionResult:
    """Road segments present in the reference data but absent from OSM.

    Attributes:
        omissions: GeoDataFrame of missing segments with a
            ``confidence_score`` column ranging 0.0–1.0.
        tolerance_m: Buffer tolerance used for detection (metres).
        total_omission_length_km: Aggregate omission length in kilometres.
    """

    omissions: gpd.GeoDataFrame
    tolerance_m: float
    total_omission_length_km: float


@dataclass
class GridResult:
    """Per-cell quality scores from grid-based heterogeneity analysis.

    Attributes:
        grid: Grid cells with ``accuracy_score``, ``omission_score``,
            ``osm_km``, and ``auth_km`` columns.
        cell_size_m: Side length of each grid cell in metres.
    """

    grid: gpd.GeoDataFrame
    cell_size_m: float


@dataclass
class AccuracyPercentiles:
    """Interpolated accuracy thresholds from the cumulative distribution.

    Attributes:
        median_accuracy_m: Buffer distance (metres) at which 50 % of
            OSM road length is matched.
        percentile_80th_m: Buffer distance (metres) at which 80 % of
            OSM road length is matched.
    """

    median_accuracy_m: float
    percentile_80th_m: float
