"""RoadComparator class for comparing two road networks."""

import logging
from pathlib import Path
from typing import List, Optional

import geopandas as gpd

from roadconflate._types import (
    AccuracyPercentiles,
    BufferMatchResult,
    GridResult,
    OmissionResult,
)
from roadconflate.geometry import (
    calculate_accuracy_percentiles,
    calculate_buffer_match,
    calculate_grid_scores,
    create_buffer_zones,
    create_study_grid,
    detect_omissions,
)
from roadconflate.network import RoadNetwork
from roadconflate.stats import run_hotspot_analysis
from roadconflate.utils import unify_crs

logger = logging.getLogger(__name__)


class RoadComparator:
    """
    Compare two road networks: reference (ground truth) vs target (to evaluate).

    This is a generic comparison engine that works with any two networks,
    regardless of source. Common use cases:
    - Authority data vs OpenStreetMap
    - Year 1 survey vs Year 2 survey
    - Two different OSM exports (temporal comparison)
    - LiDAR-derived roads vs GPS survey

    Parameters
    ----------
    reference : RoadNetwork
        The ground truth or authoritative network.
    target : RoadNetwork
        The network to evaluate against the reference.
    boundary : gpd.GeoDataFrame, optional
        Study area boundary for grid-based analysis.
    boundary_label : str
        Label for the boundary in visualizations (default: ``"Study Area"``).

    Attributes
    ----------
    reference : RoadNetwork
        Reference network.
    target : RoadNetwork
        Target network.
    boundary : gpd.GeoDataFrame or None
        Study area boundary.

    Examples
    --------
    >>> from roadconflate import RoadNetwork, RoadComparator
    >>> reference = RoadNetwork.from_file("official_roads.shp", label="Authority")
    >>> target = RoadNetwork.from_file("osm_roads.geojson", label="OSM")
    >>> comparator = RoadComparator(reference, target)
    >>> result = comparator.assess_positional_accuracy()
    >>> print(result.results_df)
    """

    def __init__(
        self,
        reference: RoadNetwork,
        target: RoadNetwork,
        boundary: Optional[gpd.GeoDataFrame] = None,
        boundary_label: str = "Study Area",
    ):
        # Validate CRS compatibility
        if reference.crs != target.crs:
            raise ValueError(
                f"CRS mismatch: reference='{reference.crs}', target='{target.crs}'. "
                f"Ensure both networks use the same CRS."
            )

        self.reference = reference
        self.target = target

        # Boundary handling
        self.boundary: Optional[gpd.GeoDataFrame] = None
        if boundary is not None:
            self.boundary = unify_crs(boundary, target_crs=reference.crs)

        logger.info(
            f"RoadComparator initialized: "
            f"reference=[{reference.label}, {reference.total_length_km:.1f} km], "
            f"target=[{target.label}, {target.total_length_km:.1f} km]"
        )

        # Results cache
        self._buffer_result: Optional[BufferMatchResult] = None
        self._omission_result: Optional[OmissionResult] = None
        self._grid_result: Optional[GridResult] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assess_positional_accuracy(
        self,
        buffer_steps: Optional[List[float]] = None,
    ) -> BufferMatchResult:
        """
        Assess positional accuracy using the buffer overlay method.

        Creates incremental buffers around reference roads and calculates
        what percentage of target roads fall within each buffer distance.

        Parameters
        ----------
        buffer_steps : list of float
            Buffer distances in meters (default: ``[1, 2, 5, 10]``).

        Returns
        -------
        BufferMatchResult
            Contains results DataFrame, filtered count, and buffer zones.
        """
        if buffer_steps is None:
            buffer_steps = [1, 2, 5, 10]

        buffer_zones = create_buffer_zones(
            self.reference.data, buffer_distances=buffer_steps
        )
        results_df, filtered_count = calculate_buffer_match(
            self.target.data,
            buffer_zones,
            self.reference.total_length_km,
            min_segment_length=self.target.min_segment_length,
        )

        self._buffer_result = BufferMatchResult(
            results_df=results_df,
            filtered_count=filtered_count,
            buffer_zones=buffer_zones,
        )
        return self._buffer_result

    def detect_omissions(
        self,
        tolerance_buffer: float = 5.0,
        min_omission_length: float = 5.0,
    ) -> OmissionResult:
        """
        Detect reference roads missing from the target network.

        Parameters
        ----------
        tolerance_buffer : float
            Buffer around target roads in meters (default: 5.0).
        min_omission_length : float
            Minimum omission segment length in meters (default: 5.0).

        Returns
        -------
        OmissionResult
            Contains omission segments, tolerance, and total omission length.
        """
        omissions = detect_omissions(
            reference_roads=self.reference.data,
            osm_roads=self.target.data,
            tolerance_buffer=tolerance_buffer,
            min_omission_length=min_omission_length,
            min_segment_length=self.target.min_segment_length,
        )

        total_km = omissions.length.sum() / 1000 if len(omissions) > 0 else 0.0

        self._omission_result = OmissionResult(
            omissions=omissions,
            tolerance_m=tolerance_buffer,
            total_omission_length_km=total_km,
        )
        return self._omission_result

    def calculate_percentiles(self) -> AccuracyPercentiles:
        """
        Calculate median and 80th-percentile accuracy.

        Requires :meth:`assess_positional_accuracy` to have been called first.

        Returns
        -------
        AccuracyPercentiles
            Median and 80th percentile accuracy values.

        Raises
        ------
        RuntimeError
            If positional accuracy has not been assessed yet.
        """
        if self._buffer_result is None:
            raise RuntimeError("Call assess_positional_accuracy() first.")

        p = calculate_accuracy_percentiles(self._buffer_result.results_df)
        return AccuracyPercentiles(
            median_accuracy_m=p["median_accuracy_m"],
            percentile_80th_m=p["percentile_80th_m"],
        )

    def create_grid(
        self,
        cell_size: float = 250.0,
        accuracy_buffer: float = 5.0,
        omission_buffer: float = 10.0,
    ) -> GridResult:
        """
        Create an analysis grid and calculate per-cell quality scores.

        Parameters
        ----------
        cell_size : float
            Grid cell size in meters (default: 250.0).
        accuracy_buffer : float
            Buffer for accuracy scoring (default: 5.0).
        omission_buffer : float
            Buffer for omission scoring (default: 10.0).

        Returns
        -------
        GridResult
            Grid with per-cell scores.

        Raises
        ------
        ValueError
            If no boundary was provided to the constructor.
        """
        if self.boundary is None:
            raise ValueError(
                "Grid analysis requires a boundary. "
                "Pass boundary= to RoadComparator()."
            )

        grid = create_study_grid(self.boundary, cell_size=cell_size)
        grid = calculate_grid_scores(
            grid,
            self.target.data,
            self.reference.data,
            accuracy_buffer=accuracy_buffer,
            omission_buffer=omission_buffer,
        )

        self._grid_result = GridResult(grid=grid, cell_size_m=cell_size)
        return self._grid_result

    def run_hotspot_analysis(
        self,
        metric: str = "omission_score",
    ) -> gpd.GeoDataFrame:
        """
        Run LISA hotspot analysis on the grid.

        Requires :meth:`create_grid` to have been called first.

        Parameters
        ----------
        metric : str
            Grid column to analyse (default: ``"omission_score"``).

        Returns
        -------
        gpd.GeoDataFrame
            Grid with LISA columns (``gi_z``, ``gi_p``, ``moran_q``, ``moran_p``).

        Raises
        ------
        RuntimeError
            If grid has not been created yet.
        """
        if self._grid_result is None:
            raise RuntimeError("Call create_grid() first.")

        result = run_hotspot_analysis(self._grid_result.grid, metric=metric)
        self._grid_result.grid = result
        return result

    def plot_results(
        self,
        output_path: Optional[Path] = None,
    ) -> Path:
        """
        Generate a CDF plot of positional accuracy results.

        Parameters
        ----------
        output_path : Path, optional
            Output PNG file path.

        Returns
        -------
        Path
            Path to the generated file.

        Raises
        ------
        RuntimeError
            If positional accuracy has not been assessed yet.
        """
        if self._buffer_result is None:
            raise RuntimeError("Call assess_positional_accuracy() first.")

        from roadconflate.viz import plot_accuracy_cdf

        return plot_accuracy_cdf(
            results_df=self._buffer_result.results_df,
            output_path=output_path,
        )

    def summary(self) -> dict:
        """Return a summary dictionary of all computed results."""
        result = {
            "reference": self.reference.summary(),
            "target": self.target.summary(),
        }

        if self._buffer_result:
            result["buffer_match_rates"] = self._buffer_result.results_df.to_dict(
                "records"
            )
            result["filtered_segments"] = self._buffer_result.filtered_count

        if self._omission_result:
            result["omission_length_km"] = round(
                self._omission_result.total_omission_length_km, 2
            )
            result["omission_segments"] = len(self._omission_result.omissions)

        if self._grid_result:
            result["grid_cells"] = len(self._grid_result.grid)
            result["grid_cell_size_m"] = self._grid_result.cell_size_m

        return result

    def __repr__(self) -> str:
        return (
            f"RoadComparator("
            f"reference={self.reference.label}, "
            f"target={self.target.label})"
        )
