import geopandas as gpd
import pandas as pd
import h3

from shapely.geometry import LineString, MultiLineString, Point


# --------------------------------------------------
# 1. Sample points along a road
# --------------------------------------------------

def sample_line(geometry, spacing_m):
    """Return points along a road at approximately equal spacing."""

    if geometry is None or geometry.is_empty:
        return []

    if isinstance(geometry, MultiLineString):
        points = []

        for line in geometry.geoms:
            points.extend(sample_line(line, spacing_m))

        return points

    if not isinstance(geometry, LineString):
        return []

    length = geometry.length

    if length == 0:
        return [geometry.interpolate(0)]

    distances = list(
        range(0, int(length), max(1, int(spacing_m)))
    )

    # Always include the end of the road.
    distances.append(length)

    return [
        geometry.interpolate(distance)
        for distance in distances
    ]


# --------------------------------------------------
# 2. Convert points to H3 cells
# --------------------------------------------------

def points_to_h3(points, crs, resolution):
    """Convert points to H3 cell IDs."""

    if not points:
        return set()

    points_gdf = gpd.GeoDataFrame(
        geometry=points,
        crs=crs,
    ).to_crs("EPSG:4326")

    cells = set()

    for point in points_gdf.geometry:
        cell = h3.latlng_to_cell(
            point.y,
            point.x,
            resolution,
        )

        cells.add(cell)

    return cells


# --------------------------------------------------
# 3. Convert one road to H3
# --------------------------------------------------

def road_to_h3(
    geometry,
    crs,
    resolution=9,
    spacing_m=50.0,
):
    """Convert one road geometry into H3 cells."""

    # Critical checks
    if crs is None:
        raise ValueError("Road geometry must have a CRS")

    if spacing_m <= 0:
        raise ValueError("spacing_m must be greater than 0")

    if not 0 <= resolution <= 15:
        raise ValueError(
            "H3 resolution must be between 0 and 15"
        )

    points = sample_line(
        geometry,
        spacing_m,
    )

    return points_to_h3(
        points,
        crs,
        resolution,
    )


# --------------------------------------------------
# 4. Build H3 index for source roads
# --------------------------------------------------

def build_h3_index(
    roads,
    resolution=9,
    spacing_m=50.0,
    row_id_column="_source_row_id",
):
    """Create a table linking each road to its H3 cells."""

    # Critical checks
    if roads.crs is None:
        raise ValueError("Road data must have a CRS")

    if row_id_column not in roads.columns:
        raise ValueError(
            f"Missing required column: {row_id_column}"
        )

    records = []

    for _, row in roads.iterrows():

        cells = road_to_h3(
            row.geometry,
            roads.crs,
            resolution,
            spacing_m,
        )

        for cell in cells:
            records.append({
                "source_row_id": row[row_id_column],
                "h3_cell": cell,
            })

    result = pd.DataFrame(records)

    if result.empty:
        return pd.DataFrame(
            columns=[
                "source_row_id",
                "h3_cell",
            ]
        )

    return result.drop_duplicates()


# --------------------------------------------------
# 5. Build H3 index for DoR roads
# --------------------------------------------------

def build_dor_h3_index(
    dor_roads,
    road_refno_column="road_refno",
    resolution=9,
    spacing_m=50.0,
):
    """Create an H3 index grouped by DoR road_refno."""

    # Critical check
    if road_refno_column not in dor_roads.columns:
        raise ValueError(
            f"Missing required column: {road_refno_column}"
        )

    dor = dor_roads.copy()

    # Give every DoR geometry a temporary ID.
    dor["_dor_row_id"] = range(len(dor))

    h3_index = build_h3_index(
        dor,
        resolution,
        spacing_m,
        "_dor_row_id",
    )

    if h3_index.empty:
        return pd.DataFrame(
            columns=[
                "road_refno",
                "h3_cell",
            ]
        )

    # Connect each H3 cell back to its road_refno.
    lookup = dor[
        ["_dor_row_id", road_refno_column]
    ]

    h3_index = h3_index.merge(
        lookup,
        left_on="source_row_id",
        right_on="_dor_row_id",
        how="left",
    )

    return h3_index[
        [road_refno_column, "h3_cell"]
    ].drop_duplicates().rename(
        columns={
            road_refno_column: "road_refno"
        }
    )


# --------------------------------------------------
# 6. Match source roads to DoR roads
# --------------------------------------------------

def match_roads_by_h3(
    source_roads,
    dor_roads,
    source_id_column=None,
    road_refno_column="road_refno",
    resolution=9,
    spacing_m=50.0,
    min_shared_cells=1,
    min_margin=0.20,
):
    """
    Match source roads to DoR road_refno using shared H3 cells.

    Returns:
        source_row_id
        road_refno
        shared_cells
        second_shared_cells
        confidence
        matched
    """

    # --------------------------------------------------
    # Critical checks
    # --------------------------------------------------

    if source_roads.crs is None:
        raise ValueError("Source roads must have a CRS")

    if dor_roads.crs is None:
        raise ValueError("DoR roads must have a CRS")

    if road_refno_column not in dor_roads.columns:
        raise ValueError(
            f"Missing required column: {road_refno_column}"
        )

    if source_id_column is None:
        source = source_roads.copy()
        source["_source_row_id"] = source.index
        source_id_column = "_source_row_id"

    else:
        if source_id_column not in source_roads.columns:
            raise ValueError(
                f"Missing required column: {source_id_column}"
            )

        source = source_roads.copy()

    # --------------------------------------------------
    # Use one projected CRS for metre-based sampling
    # --------------------------------------------------

    analysis_crs = source.estimate_utm_crs()

    if analysis_crs is None:
        raise ValueError(
            "Could not determine a projected CRS"
        )

    source = source.to_crs(analysis_crs)
    dor = dor_roads.to_crs(analysis_crs)

    # --------------------------------------------------
    # Build H3 indexes
    # --------------------------------------------------

    source_h3 = build_h3_index(
        source,
        resolution,
        spacing_m,
        source_id_column,
    )

    dor_h3 = build_dor_h3_index(
        dor,
        road_refno_column,
        resolution,
        spacing_m,
    )

    # --------------------------------------------------
    # No H3 cells = no matches
    # --------------------------------------------------

    if source_h3.empty or dor_h3.empty:
        return empty_match_results(
            source[source_id_column].tolist()
        )

    # --------------------------------------------------
    # Find H3 cells shared by source and DoR
    # --------------------------------------------------

    shared = source_h3.merge(
        dor_h3,
        on="h3_cell",
        how="inner",
    )

    if shared.empty:
        return empty_match_results(
            source[source_id_column].tolist()
        )

    # --------------------------------------------------
    # Count shared H3 cells
    # --------------------------------------------------

    scores = (
        shared
        .groupby(
            ["source_row_id", "road_refno"],
            as_index=False,
        )
        .size()
        .rename(
            columns={
                "size": "shared_cells"
            }
        )
    )

    # --------------------------------------------------
    # Select the best DoR road for each source road
    # --------------------------------------------------

    results = []

    for source_id in source[source_id_column]:

        candidates = scores[
            scores["source_row_id"] == source_id
        ].sort_values(
            "shared_cells",
            ascending=False,
        )

        # No candidate
        if candidates.empty:

            results.append({
                "source_row_id": source_id,
                "road_refno": None,
                "shared_cells": 0,
                "second_shared_cells": 0,
                "confidence": 0.0,
                "matched": False,
            })

            continue

        # Best candidate
        best = candidates.iloc[0]

        best_score = int(
            best["shared_cells"]
        )

        # Second-best candidate
        if len(candidates) > 1:
            second_score = int(
                candidates.iloc[1]["shared_cells"]
            )
        else:
            second_score = 0

        # --------------------------------------------------
        # Confidence
        # --------------------------------------------------

        if second_score == 0:
            confidence = 1.0
        else:
            confidence = (
                best_score - second_score
            ) / best_score

        # --------------------------------------------------
        # Final decision
        # --------------------------------------------------

        matched = (
            best_score >= min_shared_cells
            and confidence >= min_margin
        )

        results.append({
            "source_row_id": source_id,
            "road_refno": (
                best["road_refno"]
                if matched
                else None
            ),
            "shared_cells": best_score,
            "second_shared_cells": second_score,
            "confidence": confidence,
            "matched": matched,
        })

    return pd.DataFrame(results)


# --------------------------------------------------
# 7. Return unmatched results
# --------------------------------------------------

def empty_match_results(source_ids):
    """Return an unmatched result for every source road."""

    return pd.DataFrame([
        {
            "source_row_id": source_id,
            "road_refno": None,
            "shared_cells": 0,
            "second_shared_cells": 0,
            "confidence": 0.0,
            "matched": False,
        }
        for source_id in source_ids
    ])