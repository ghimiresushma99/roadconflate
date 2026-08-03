# roadconflate

[![Tests](https://img.shields.io/badge/tests-45%20passed-success)](tests/)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

```bash
just install
just install-all

just test
just test-cov

just assess ref.shp osm.geojson results.csv "1,2,5,10"
just report ref.shp osm.geojson boundary.shp report.md
just download boundary.shp osm_roads.geojson

just nepal-pbf-download
just nepal-osm-from-pbf
just nepal-osm-download
just nepal-report

just shell
just lock
just clean
```
