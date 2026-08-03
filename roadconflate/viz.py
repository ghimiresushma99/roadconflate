"""Matplotlib static visualization functions."""

import logging
from pathlib import Path
from typing import Dict, Optional

import geopandas as gpd
import pandas as pd

logger = logging.getLogger(__name__)


def plot_accuracy_cdf(
    results_df: pd.DataFrame,
    output_path: Optional[Path] = None,
    title: str = "Positional Accuracy Cumulative Distribution Function (CDF)",
    reference_threshold: float = 5.0,
) -> Optional[Path]:
    """Generate a CDF plot of positional accuracy vs buffer distance.

    Args:
        results_df: Buffer match results with ``buffer_distance_m`` and
            ``match_rate_percent`` columns.
        output_path: If provided, saves the figure as PNG.
        title: Plot title.
        reference_threshold: Buffer distance to mark with a reference line (default: 5.0 m).

    Returns:
        Path to saved figure, or ``None`` if *output_path* was not given.

    Raises:
        ImportError: If matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for static plots. "
            "Install with: pip install roadconflate[viz]"
        )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        results_df["buffer_distance_m"],
        results_df["match_rate_percent"],
        marker="o",
        linestyle="-",
        linewidth=2,
        color="#2c7bb6",
        label="OSM Road Network",
    )
    ax.fill_between(
        results_df["buffer_distance_m"],
        results_df["match_rate_percent"],
        color="#2c7bb6",
        alpha=0.1,
    )

    for _, row in results_df.iterrows():
        ax.annotate(
            f"{row['match_rate_percent']:.1f}%",
            (row["buffer_distance_m"], row["match_rate_percent"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
        )

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Buffer Distance / Tolerance (meters)", fontsize=12)
    ax.set_ylabel("Cumulative % of OSM Length Matched", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.set_ylim(0, 105)
    ax.set_xlim(0, results_df["buffer_distance_m"].max() + 1)
    ax.set_xticks(results_df["buffer_distance_m"].tolist())

    ax.axvline(x=reference_threshold, color="red", linestyle="--", alpha=0.5, label=f"{reference_threshold}m Threshold")
    ax.legend(loc="lower right")

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
        logger.info(f"  CDF plot saved: {output_path}")
        plt.close(fig)
        return output_path

    plt.close(fig)
    return None


def plot_buffer_comparison(
    auth_roads: gpd.GeoDataFrame,
    osm_roads: gpd.GeoDataFrame,
    buffer_zones: Dict[float, gpd.GeoDataFrame],
    output_path: Optional[Path] = None,
    zoom_center: Optional[tuple] = None,
    zoom_size: float = 500,
) -> Optional[Path]:
    """Side-by-side Matplotlib visualization of buffer analysis.

    Args:
        auth_roads: Reference roads.
        osm_roads: OSM roads.
        buffer_zones: Buffer zones from :func:`~roadconflate.geometry.create_buffer_zones`.
        output_path: Output PNG path.
        zoom_center: ``(x, y)`` centre in projected CRS. Auto-detected if ``None``.
        zoom_size: Zoom window size in meters (default: 500).

    Returns:
        Path to saved figure, or ``None`` if *output_path* was not given.

    Raises:
        ImportError: If matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from shapely.geometry import box
    except ImportError:
        raise ImportError(
            "matplotlib is required for static plots. "
            "Install with: pip install roadconflate[viz]"
        )

    from roadconflate.geometry import classify_matched_unmatched

    if zoom_center is None:
        zoom_center = (
            auth_roads.geometry.centroid.x.mean(),
            auth_roads.geometry.centroid.y.mean(),
        )

    x, y = zoom_center
    zoom_box = box(x - zoom_size / 2, y - zoom_size / 2, x + zoom_size / 2, y + zoom_size / 2)
    auth_clip = auth_roads.clip(zoom_box)
    osm_clip = osm_roads.clip(zoom_box)

    if auth_clip.empty or osm_clip.empty:
        logger.warning("No roads found in the zoom area.")
        return None

    distances = sorted(buffer_zones.keys())
    colors = {d: plt.cm.Reds(0.3 + 0.7 * i / max(len(distances) - 1, 1)) for i, d in enumerate(distances)}

    fig, axes = plt.subplots(1, len(distances), figsize=(8 * len(distances), 8), sharex=True, sharey=True)
    if len(distances) == 1:
        axes = [axes]

    fig.suptitle("Positional Accuracy Buffer Analysis", fontsize=20)

    from roadconflate.geometry import create_buffer_zones as _create_buf

    local_buffers = _create_buf(auth_clip, buffer_distances=distances)
    osm_clip_filtered = osm_clip[osm_clip.length >= 1.0].copy()

    for i, dist in enumerate(distances):
        ax = axes[i]
        local_buffers[dist].plot(ax=ax, color=colors[dist], alpha=0.4)
        auth_clip.plot(ax=ax, color="black", linewidth=2, zorder=5)

        matched, unmatched = classify_matched_unmatched(
            osm_clip_filtered, local_buffers[dist], filter_short_segments=False,
        )
        if not matched.empty:
            matched.plot(ax=ax, color="green", linewidth=1.5, zorder=10)
        if not unmatched.empty:
            unmatched.plot(ax=ax, color="red", linewidth=1.5, ls="--", zorder=10)

        ax.set_title(f"{dist}m Buffer", fontsize=15)
        ax.set_aspect("equal")

        if i == 0:
            custom_lines = [
                Line2D([0], [0], color="black", lw=2),
                Line2D([0], [0], color="green", lw=1.5),
                Line2D([0], [0], color="red", lw=1.5, ls="--"),
            ]
            ax.legend(custom_lines, ["Auth Road", "OSM Matched", "OSM Unmatched"], loc="upper left")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
        logger.info(f"  Buffer comparison saved: {output_path}")
        plt.close(fig)
        return output_path

    plt.close(fig)
    return None
