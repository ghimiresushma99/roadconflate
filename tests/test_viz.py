"""Smoke tests for roadconflate.viz."""

import pandas as pd
import pytest

from roadconflate.viz import plot_accuracy_cdf


class TestPlotAccuracyCdf:
    def test_basic(self, tmp_path):
        df = pd.DataFrame({
            "buffer_distance_m": [1, 2, 5, 10],
            "match_rate_percent": [30, 50, 78, 85],
        })
        out = tmp_path / "cdf.png"
        result = plot_accuracy_cdf(df, output_path=out)
        assert result is not None
        assert out.exists()
        assert out.stat().st_size > 0
