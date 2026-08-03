"""Spatial statistics wrappers (PySAL LISA analysis)."""

import logging

import geopandas as gpd

logger = logging.getLogger(__name__)

PYSAL_AVAILABLE = False
try:
    from esda.getisord import G_Local
    from esda.moran import Moran_Local
    from libpysal import weights

    PYSAL_AVAILABLE = True
except ImportError:
    pass


def perform_lisa_analysis(
    grid_gdf: gpd.GeoDataFrame,
    variable: str = "omission_score",
) -> gpd.GeoDataFrame:
    """
    Perform LISA analysis (Getis-Ord Gi* and Local Moran's I) on a grid variable.

    Parameters
    ----------
    grid_gdf : gpd.GeoDataFrame
        Grid with score columns (e.g., from
        :func:`~roadconflate.geometry.calculate_grid_scores`).
    variable : str
        Column name to analyse (default: ``"omission_score"``).

    Returns
    -------
    gpd.GeoDataFrame
        Grid with added columns: ``gi_z``, ``gi_p``, ``moran_q``, ``moran_p``.

    Raises
    ------
    ImportError
        If PySAL (``libpysal``, ``esda``) is not installed.
    """
    if not PYSAL_AVAILABLE:
        raise ImportError(
            "PySAL is required for LISA analysis. "
            "Install with: pip install roadconflate[stats]"
        )

    analysis_df = grid_gdf.dropna(subset=[variable]).copy()

    if len(analysis_df) < 5:
        logger.warning(f"Not enough data points for LISA analysis ({len(analysis_df)}).")
        return grid_gdf

    logger.info(f"Performing LISA analysis for '{variable}'...")

    # Spatial weights (Queen contiguity)
    w = weights.Queen.from_dataframe(analysis_df)
    w.transform = "r"

    # Getis-Ord Gi*
    gstar = G_Local(analysis_df[variable], w, star=True)
    analysis_df["gi_z"] = gstar.Zs
    analysis_df["gi_p"] = gstar.p_sim

    # Local Moran's I
    lisa = Moran_Local(analysis_df[variable], w)
    analysis_df["moran_q"] = lisa.q  # 1: HH, 2: LH, 3: LL, 4: HL
    analysis_df["moran_p"] = lisa.p_sim

    # Merge back
    result_gdf = grid_gdf.merge(
        analysis_df[["cell_id", "gi_z", "gi_p", "moran_q", "moran_p"]],
        on="cell_id",
        how="left",
    )

    logger.info("  LISA analysis complete.")
    return result_gdf


def run_hotspot_analysis(
    grid_gdf: gpd.GeoDataFrame,
    metric: str = "omission_score",
) -> gpd.GeoDataFrame:
    """
    Convenience wrapper for :func:`perform_lisa_analysis`.

    Parameters
    ----------
    grid_gdf : gpd.GeoDataFrame
        Grid with score columns.
    metric : str
        Column name to analyse (default: ``"omission_score"``).

    Returns
    -------
    gpd.GeoDataFrame
        Grid with LISA columns added.
    """
    return perform_lisa_analysis(grid_gdf, variable=metric)
