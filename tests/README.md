# tests/

Unit tests for all analysis modules.

## Structure

- `test_data_ingestion.py` - Tests for data loading and preprocessing
- `test_accuracy_analysis.py` - Tests for buffer overlay methods
- `test_grid_analysis.py` - Tests for grid generation and scoring
- `test_spatial_stats.py` - Tests for LISA statistics
- `fixtures/` - Test data and mock files

## Running Tests

Run all tests:
```bash
poetry run pytest
```

Run with coverage:
```bash
poetry run pytest --cov=code --cov-report=html
```
