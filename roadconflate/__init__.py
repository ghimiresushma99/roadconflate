"""roadconflate - Road Network Quality Assessment Library.

A Python toolkit for comparing road networks from any source using
buffer overlay methodology and spatial analysis.

Example
-------
>>> from roadconflate import RoadNetwork, RoadComparator
>>> reference = RoadNetwork.from_file("official_roads.shp", label="Authority")
>>> target = RoadNetwork.from_file("osm_roads.geojson", label="OSM")
>>> comparator = RoadComparator(reference, target)
>>> result = comparator.assess_positional_accuracy()
"""

__version__ = "0.1.0"

from roadconflate.comparator import RoadComparator
from roadconflate.io import download_osm_roads, from_osmnx, generate_report, load_vector_data
from roadconflate.network import RoadNetwork

__all__ = [
    "RoadNetwork",
    "RoadComparator",
    "load_vector_data",
    "from_osmnx",
    "download_osm_roads",
    "generate_report",
    "__version__",
]
