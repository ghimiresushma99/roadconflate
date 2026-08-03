"""RoadNetwork class for wrapping and managing road network datasets."""

import logging
from pathlib import Path
from typing import Optional, Union

import geopandas as gpd

from roadconflate.utils import (
    clip_to_boundary,
    estimate_utm_crs,
    require_osmnx,
    unify_crs,
    validate_geodata,
)

logger = logging.getLogger(__name__)


class RoadNetwork:
    """
    A wrapper for a single road network dataset.

    This class encapsulates data ingestion, CRS management, spatial indexing,
    and validation for road network data from any source.

    Parameters
    ----------
    data : gpd.GeoDataFrame
        Road network data (LineString or MultiLineString geometries).
    crs : str, optional
        Target projected CRS (e.g., ``"EPSG:32645"``). If ``None``, the
        local UTM zone is auto-detected.
    boundary : gpd.GeoDataFrame, optional
        Study area boundary polygon for clipping.
    label : str
        Descriptive label for this network (e.g., "OSM", "Reference", "Survey 2023").
    clean_data : bool
        Fix invalid geometries via ``buffer(0)`` (default: ``True``).
    min_segment_length : float
        Minimum segment length in meters (default: 1.0).
    validate : bool
        Run validation checks on the data (default: ``True``).

    Attributes
    ----------
    data : gpd.GeoDataFrame
        Road network data (reprojected, optionally clipped).
    crs : str
        Target CRS of the network.
    label : str
        Descriptive label for this network.
    total_length_km : float
        Total network length in kilometers.
    feature_count : int
        Number of features in the network.

    Examples
    --------
    >>> from roadconflate import RoadNetwork
    >>> network = RoadNetwork.from_file("roads.shp", label="OSM")
    >>> print(f"{network.label}: {network.total_length_km:.1f} km")
    """

    def __init__(
        self,
        data: gpd.GeoDataFrame,
        crs: Optional[str] = None,
        boundary: Optional[gpd.GeoDataFrame] = None,
        label: str = "Road Network",
        clean_data: bool = True,
        min_segment_length: float = 1.0,
        validate: bool = True,
    ):
        self.label = label
        self.min_segment_length = min_segment_length

        # Validate geometry types
        self._validate_geometry_types(data)

        # CRS normalisation
        if crs is None:
            crs = estimate_utm_crs(data)
            logger.info(f"[{label}] Auto-detected CRS: {crs}")

        self.crs = crs

        # Reproject
        self.data = unify_crs(data, target_crs=crs)

        # Clip to boundary if provided
        if boundary is not None:
            boundary_projected = unify_crs(boundary, target_crs=crs)
            self.data = clip_to_boundary(self.data, boundary_projected)

        # Clean invalid geometries
        if clean_data:
            self._clean_geometries()

        # Build spatial index
        self.data.sindex

        # Validate
        if validate:
            validate_geodata(self.data, name=label, save_report=False)

        # Compute summary statistics
        self.total_length_km = self.data.length.sum() / 1000
        self.feature_count = len(self.data)

        logger.info(
            f"[{label}] Loaded: {self.feature_count} features, "
            f"{self.total_length_km:.1f} km, CRS={self.crs}"
        )

    @classmethod
    def from_file(
        cls,
        file_path: Union[str, Path],
        crs: Optional[str] = None,
        boundary: Optional[gpd.GeoDataFrame] = None,
        label: Optional[str] = None,
        clean_data: bool = True,
        min_segment_length: float = 1.0,
        validate: bool = True,
    ) -> "RoadNetwork":
        """
        Load a road network from a local file.

        Args:
            file_path: Path to vector file (Shapefile, GeoJSON, GeoPackage, etc.).
            crs: Target projected CRS. Auto-detects if ``None``.
            boundary: Optional boundary for clipping.
            label: Network label. Defaults to filename stem.
            clean_data: Fix invalid geometries.
            min_segment_length: Minimum segment length in meters.
            validate: Run validation checks.

        Returns:
            RoadNetwork instance.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if label is None:
            label = file_path.stem

        logger.info(f"Loading road network from: {file_path}")
        data = gpd.read_file(file_path)

        return cls._from_data(
            data, crs, boundary, label, clean_data, min_segment_length, validate,
        )

    @classmethod
    def from_osm(
        cls,
        boundary: gpd.GeoDataFrame,
        network_type: str = "drive",
        crs: Optional[str] = None,
        label: str = "OSM",
        clean_data: bool = True,
        min_segment_length: float = 1.0,
        validate: bool = True,
    ) -> "RoadNetwork":
        """
        Download road network from OpenStreetMap via OSMnx.

        Args:
            boundary: Boundary polygon defining the area to download.
            network_type: OSMnx network type (default: ``"drive"``).
                Options: ``"all"``, ``"bike"``, ``"drive"``, ``"walk"``.
            crs: Target projected CRS. Auto-detects if ``None``.
            label: Network label (default: ``"OSM"``).
            clean_data: Fix invalid geometries.
            min_segment_length: Minimum segment length in meters.
            validate: Run validation checks.

        Returns:
            RoadNetwork instance.

        Raises:
            ImportError: If osmnx is not installed.
            ValueError: If boundary is not in WGS84.
        """
        ox = require_osmnx("OSM download")

        logger.info(f"Downloading OSM road network (type: {network_type})...")

        # Ensure boundary is in WGS84
        if boundary.crs is None:
            raise ValueError("Boundary must have a defined CRS")

        from shapely.ops import unary_union

        boundary_wgs84 = boundary.to_crs("EPSG:4326")
        polygon = unary_union(boundary_wgs84.geometry)

        # Download OSM data
        graph = ox.graph_from_polygon(
            polygon,
            network_type=network_type,
            simplify=True,
            retain_all=False,
        )

        # Convert to GeoDataFrame
        data = ox.graph_to_gdfs(graph, nodes=False, edges=True)

        # Keep only geometry
        data = data[["geometry"]].reset_index(drop=True)

        logger.info(f"Downloaded {len(data)} OSM road segments")

        return cls._from_data(
            data, crs, boundary, label, clean_data, min_segment_length, validate,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @classmethod
    def _from_data(
        cls,
        data: gpd.GeoDataFrame,
        crs: Optional[str],
        boundary: Optional[gpd.GeoDataFrame],
        label: str,
        clean_data: bool,
        min_segment_length: float,
        validate: bool,
    ) -> "RoadNetwork":
        """Shared constructor call for :meth:`from_file` and :meth:`from_osm`."""
        return cls(
            data=data,
            crs=crs,
            boundary=boundary,
            label=label,
            clean_data=clean_data,
            min_segment_length=min_segment_length,
            validate=validate,
        )

    @staticmethod
    def _validate_geometry_types(gdf: gpd.GeoDataFrame) -> None:
        """Ensure only LineString or MultiLineString geometries are present."""
        allowed = {"LineString", "MultiLineString"}
        actual_types = set(gdf.geometry.geom_type.unique())
        if not actual_types.issubset(allowed):
            invalid = actual_types - allowed
            raise ValueError(
                f"Invalid geometry types: {invalid}. "
                f"Expected LineString or MultiLineString only."
            )

    def _clean_geometries(self) -> None:
        """Fix invalid geometries using buffer(0)."""
        invalid_mask = ~self.data.is_valid
        count = invalid_mask.sum()
        if count > 0:
            logger.warning(f"[{self.label}] Fixing {count} invalid geometries")
            self.data.loc[invalid_mask, "geometry"] = (
                self.data.loc[invalid_mask].geometry.buffer(0)
            )

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"RoadNetwork(label='{self.label}', "
            f"features={self.feature_count}, "
            f"length={self.total_length_km:.1f} km, "
            f"crs='{self.crs}')"
        )

    def summary(self) -> dict:
        """Return a summary dictionary of network properties."""
        return {
            "label": self.label,
            "feature_count": self.feature_count,
            "total_length_km": round(self.total_length_km, 2),
            "crs": self.crs,
            "min_segment_length": self.min_segment_length,
        }
