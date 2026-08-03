"""Tests for roadconflate.stats."""

import numpy as np
import pytest

from roadconflate.geometry import create_study_grid


class TestLisaAnalysis:
    def test_import_check(self):
        from roadconflate.stats import PYSAL_AVAILABLE
        # Should be True in this environment since pysal is installed
        assert isinstance(PYSAL_AVAILABLE, bool)

    def test_perform_lisa(self, synthetic_boundary):
        from roadconflate.stats import PYSAL_AVAILABLE, perform_lisa_analysis

        if not PYSAL_AVAILABLE:
            pytest.skip("PySAL not installed")

        grid = create_study_grid(synthetic_boundary, cell_size=20)
        # Add fake omission scores with spatial pattern
        rng = np.random.default_rng(42)
        grid["omission_score"] = rng.uniform(0, 100, size=len(grid))

        result = perform_lisa_analysis(grid, variable="omission_score")
        assert "gi_z" in result.columns
        assert "moran_q" in result.columns
