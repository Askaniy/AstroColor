"""
Tests for spectral resampling.
"""

import numpy as np
import pytest

from astrocolor.errors import DuplicateWavelengthsError
from astrocolor.resampling import spectral_binning, spectral_binning_operator

# === Resampling Tests ===


class TestSpectralBinning:

    def test_spectral_binning(self):
        x_len = 100
        rng = np.random.default_rng(42)
        x = np.sort(
            np.linspace(402, 650, x_len) + rng.normal(0, 5, x_len)
        )
        y = x / 100
        step = 5  # nm
        x_new = np.arange(400, 700, step)
        x_diff = np.diff(x)
        y_new, _ = spectral_binning(x, y, None, x_new, step, x_diff)
        np.testing.assert_allclose(y_new, x_new / 100, rtol=0.1)

    def test_duplicate_x_is_rejected(self):
        x = np.array([400., 400., 405.])
        y = np.array([1., 2., 3.])
        x_new = np.array([400., 405.])
        x_diff = np.diff(x)
        with pytest.raises(DuplicateWavelengthsError, match='spectral binning'):
            _ = spectral_binning(x, y, None, x_new, 5., x_diff)

    def test_partial_segments_are_integrated_exactly(self):
        x = np.array([0., 10.])
        x_new = np.array([0, 5])
        values = np.array([0., 10.])
        x_diff = np.diff(x)

        y_new, _ = spectral_binning(x, values, None, x_new, 5., x_diff)

        operator = spectral_binning_operator(x, x_new, 5., x_diff)
        np.testing.assert_allclose(y_new, x_new)
        np.testing.assert_allclose(operator @ values, x_new)
        np.testing.assert_allclose(operator @ np.ones(2), np.ones(2))

    def test_gap_is_filled_by_the_linear_bridge(self):
        x = np.array([400., 401., 410., 411.])
        x_new = np.arange(400, 415, 5)
        values = x / 100.
        x_diff = np.diff(x)

        y_new, _ = spectral_binning(x, values, None, x_new, 5., x_diff)

        np.testing.assert_allclose(y_new, x_new / 100.)

    def test_flux_is_conserved_by_the_piecewise_linear_model(self):
        # The input nodes include both outer bin edges, so the output bins
        # cover the whole piecewise-linear model without extrapolation.
        x = np.array([397.5, 398., 399., 410., 420., 422.5])
        values = np.array([0.3, 1.2, 0.7, 2.0, 0.5, 0.8])
        x_new = np.arange(400, 421, 5)
        step = 5.
        x_diff = np.diff(x)

        y_new, _ = spectral_binning(x, values, None, x_new, step, x_diff)

        expected_flux = float(
            np.sum(0.5 * (values[:-1] + values[1:]) * x_diff)
        )
        assert float(np.sum(y_new)) * step == pytest.approx(expected_flux)

    def test_spectral_binning_keeps_spatial_axes(self):
        x = np.array([400., 401., 410., 411.])
        x_new = np.arange(400, 415, 5)
        values = np.repeat((x / 100.)[:, np.newaxis], 2, axis=1)

        y_new, _ = spectral_binning(x, values, None, x_new, 5., np.diff(x))

        assert y_new.shape == (x_new.size, 2)
        expected = np.repeat((x_new / 100.)[:, np.newaxis], 2, axis=1)
        np.testing.assert_allclose(y_new, expected)
