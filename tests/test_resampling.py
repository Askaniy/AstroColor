"""
Tests for spectral resampling.
"""

from typing import cast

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
        left = np.maximum(x_new - 0.5 * step, cast(float, x[0]))
        right = np.minimum(x_new + 0.5 * step, cast(float, x[-1]))
        width = np.maximum(right - left, 0.)
        expected = np.where(width > 0., 0.5 * (left + right) / 100., 0.)
        np.testing.assert_allclose(y_new, expected)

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
        expected = np.array([1.25, 5.])
        np.testing.assert_allclose(y_new, expected)
        np.testing.assert_allclose(operator @ values, expected)
        np.testing.assert_allclose(operator @ np.ones(2), np.ones(2))

    def test_zero_coverage_bins_are_empty_and_partial_edges_are_normalized(self):
        x = np.array([0., 10.])
        x_new = np.arange(-10., 25., 5.)
        values = x.copy()
        std = np.array([0.3, 0.4])
        x_diff = np.diff(x)

        y_new, y_std_new = spectral_binning(
            x, values, std, x_new, 5., x_diff
        )
        operator = spectral_binning_operator(x, x_new, 5., x_diff)

        expected = np.array([0., 0., 1.25, 5., 8.75, 0., 0.])
        np.testing.assert_allclose(y_new, expected)
        np.testing.assert_allclose(operator @ values, expected)
        np.testing.assert_allclose(
            operator @ np.ones(2), [0., 0., 1., 1., 1., 0., 0.]
        )
        variance = operator.multiply(operator) @ (std**2)
        assert y_std_new is not None
        np.testing.assert_allclose(y_std_new, np.sqrt(variance))

    def test_gap_is_filled_by_the_linear_bridge(self):
        x = np.array([400., 401., 410., 411.])
        x_new = np.arange(400, 415, 5)
        values = x / 100.
        x_diff = np.diff(x)

        y_new, _ = spectral_binning(x, values, None, x_new, 5., x_diff)

        np.testing.assert_allclose(y_new, [4.0125, 4.05, 4.0925])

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
        expected = np.repeat(
            np.array([4.0125, 4.05, 4.0925])[:, np.newaxis], 2, axis=1
        )
        np.testing.assert_allclose(y_new, expected)
