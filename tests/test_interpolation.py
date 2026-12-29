"""
Tests for piecewise-linear and log-log interpolation.
"""

import numpy as np
import numpy.typing as npt
import pytest

from astrocolor.errors import DuplicateWavelengthsError
from astrocolor.interpolation import (
    interpolate,
    interpolate_linear,
    interpolation_weights,
)

# === Interpolation Tests ===


class TestInterpolateLinear:

    # Basic 1D interpolation (no extrapolation)
    def test_basic_1d_interpolation(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 4.0, 9.0])
        x_new = np.array([0.5, 1.5, 2.5])
        y_new = interpolate_linear(x, y, x_new)
        expected = np.array([0.5, 2.5, 6.5])
        np.testing.assert_allclose(y_new, expected)
        # Compare with np.interp() for the same region
        np.testing.assert_allclose(y_new, np.interp(x_new, x, y))

    def test_scalar_x_new(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 4.0, 9.0])
        y_new = interpolate_linear(x, y, 1.5)
        assert y_new.shape == (1,)
        np.testing.assert_allclose(y_new, [2.5])

    # Extrapolation mode='nearest' (constant)
    def test_extrapolation_nearest(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 4.0, 9.0])
        x_ext = np.array([-1.0, 0.5, 3.5])
        y_const = interpolate_linear(x, y, x_ext, extrap_mode='nearest')
        np.testing.assert_allclose(y_const[0], y[0])    # left extrapolation  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_const[1], 0.5)      # interior point  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_const[2], y[-1])   # right extrapolation  # pyright: ignore[reportAny]

    # Extrapolation mode='linear'
    def test_extrapolation_linear(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 4.0, 9.0])
        x_ext = np.array([-1.0, 0.5, 3.5])
        y_lin = interpolate_linear(x, y, x_ext, extrap_mode='linear')
        slope_first = (y[1] - y[0]) / (x[1] - x[0])     # pyright: ignore[reportAny]
        slope_last = (y[-1] - y[-2]) / (x[-1] - x[-2])  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_lin[0], y[0] + slope_first * (-1.0 - x[0]))  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_lin[2], y[-1] + slope_last * (3.5 - x[-1]))  # pyright: ignore[reportAny]

    def test_linear_extrapolation_unsigned_wavelengths(self) -> None:
        """ The offset below the first wavelength must stay negative. """
        x = np.array([500, 600], dtype=np.uint16)
        y = np.array([1., 2.])
        x_new = np.array([450, 550, 650], dtype=np.uint16)

        np.testing.assert_allclose(interpolate_linear(x, y, x_new), [0.5, 1.5, 2.5])

    # Multidimensional y: 2D array with nearest extrapolation
    def test_multidim_2d_nearest(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 4.0, 9.0])
        y_2d = np.column_stack([y, y * 2, y * 3])
        x_multi = np.array([0.5, 1.5, -0.5, 3.5])
        y_multi_const = interpolate_linear(x, y_2d, x_multi, extrap_mode='nearest')
        np.testing.assert_allclose(y_multi_const[2], y_2d[0])   # left ext  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_multi_const[3], y_2d[-1])  # right ext  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_multi_const[0, 0], 0.5)     # interior  # pyright: ignore[reportAny]

    # Multidimensional y: 3D array with linear extrapolation
    def test_multidim_3d_linear(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y_3d = np.ones((4, 2, 3)) * np.arange(4)[:, None, None]
        x_multi = np.array([0.5, 1.5, -0.5, 3.5])
        y_3d_lin = interpolate_linear(x, y_3d, x_multi, extrap_mode='linear')
        np.testing.assert_allclose(y_3d_lin[2], -0.5)   # left ext  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_3d_lin[3], 3.5)    # right ext  # pyright: ignore[reportAny]

    # Edge cases
    def test_edge_two_point_x0(self):
        x = np.array([0.0, 2.0])
        y = np.array([10.0, 20.0])
        x_new = np.array([0.0, 1.0, 2.0, -1.0, 3.0])
        y_lin = interpolate_linear(x, y, x_new, extrap_mode='linear')
        slope = (20 - 10) / (2 - 0)
        np.testing.assert_allclose(y_lin[0], 10.0)  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_lin[1], 15.0)  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_lin[3], 10.0 + slope * (-1.0 - 0.0))  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_lin[4], 20.0 + slope * (3.0 - 2.0))   # pyright: ignore[reportAny]

    def test_edge_all_points_outside(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 4.0, 9.0])
        x_ext = np.array([-0.5, 3.5])
        slope_first = (y[1] - y[0]) / (x[1] - x[0])     # pyright: ignore[reportAny]
        slope_last = (y[-1] - y[-2]) / (x[-1] - x[-2])  # pyright: ignore[reportAny]
        y_out = interpolate_linear(x, y, x_ext, extrap_mode='linear')
        assert y_out.shape == (2,)
        np.testing.assert_allclose(y_out[0], y[0] + slope_first * (-0.5 - x[0]))  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_out[1], y[-1] + slope_last * (3.5 - x[-1]))  # pyright: ignore[reportAny]

    def test_edge_empty_x1(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 4.0, 9.0])
        y_empty = interpolate_linear(x, y, np.array([]))
        assert y_empty.size == 0

    def test_edge_single_interior_point(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 4.0, 9.0])
        x_single = np.array([0.5])
        y_single = interpolate_linear(x, y, x_single)
        assert y_single.shape == (1,)
        np.testing.assert_allclose(y_single[0], 0.5)  # pyright: ignore[reportAny]

    def test_edge_exact_grid_points(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 4.0, 9.0])
        x_exact = np.array([0.0, 2.0])
        y_exact = interpolate_linear(x, y, x_exact)
        np.testing.assert_allclose(y_exact, [0.0, 4.0])

    def test_edge_multidim_all_extrapolation(self):
        x = np.array([10.0, 20.0, 30.0])
        y = np.ones((3, 4, 5)) * np.arange(3)[:, None, None]
        x_ext = np.array([5.0, 35.0])
        slope_left = (y[1] - y[0]) / (20 - 10)  # pyright: ignore[reportAny]
        slope_right = (y[2] - y[1]) / (30 - 20)  # pyright: ignore[reportAny]
        y_lin = interpolate_linear(x, y, x_ext, extrap_mode='linear')
        np.testing.assert_allclose(y_lin[0], y[0] + slope_left * (5 - 10))  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_lin[1], y[2] + slope_right * (35 - 30))  # pyright: ignore[reportAny]

    def test_edge_high_dim_singular(self):
        x = np.linspace(0, 4, 5)
        y = np.random.default_rng(42).random((5, 1, 2, 1, 3))
        x_test = np.array([-0.5, 2.5, 4.5])
        y_const = interpolate_linear(x, y, x_test, extrap_mode='nearest')
        assert y_const.shape == (3, 1, 2, 1, 3)
        np.testing.assert_allclose(y_const[0], y[0])  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_const[2], y[-1])  # pyright: ignore[reportAny]

    @pytest.mark.parametrize('x_new', [
        np.array([390., 400., 450., 500.]),
        np.array([500.]),
    ])
    def test_duplicate_x_is_rejected_by_interpolate_linear(
        self, x_new: npt.NDArray[np.floating]
    ) -> None:
        x = np.array([400., 400., 500.])
        y = np.array([1., 2., 4.])
        with pytest.raises(DuplicateWavelengthsError, match='interpolation'):
            _ = interpolate_linear(x, y, x_new)

    def test_duplicate_x_is_rejected_by_interpolation_weights(self):
        x = np.array([400., 500., 500.])
        y = np.array([1., 2., 4.])
        with pytest.raises(DuplicateWavelengthsError, match='interpolation'):
            _ = interpolation_weights(x, y, np.array([390., 500.]))

    def test_duplicate_x_is_rejected_by_interpolate(self):
        x = np.array([400., 400., 500.])
        y = np.array([-1., 2., 4.])
        with pytest.raises(DuplicateWavelengthsError, match='interpolation'):
            _ = interpolate(x, y, np.array([390., 400., 450., 500.]))

    def test_mixed_positive_and_zero_pixels(self):
        """ A zero pixel must not force positive pixels through the weight path. """
        x = np.array([400., 500., 600.])
        y = np.column_stack((
            np.array([1., 2., 4.]),
            np.array([1., 0., 4.]),
        ))
        x_new = np.array([450., 550.])

        result = interpolate(x, y, x_new)
        expected_positive = interpolate(x, y[:, 0], x_new)
        expected = np.column_stack((expected_positive, np.array([0.5, 2.])))

        np.testing.assert_allclose(result, expected)

    # Existing test: full-range interpolation with both modes
    def test_full_range_interpolation(self):
        x = np.array([3, 5, 8, 9, 11])
        y = np.array([3, 4, 7, 0, 2])
        x_new = np.arange(0, 15, 0.5)
        y_nearest = interpolate_linear(x, y, x_new, extrap_mode='nearest')
        y_linear = interpolate_linear(x, y, x_new, extrap_mode='linear')
        expected_nearest = [
            3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.25, 3.5, 3.75,
            4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 3.5, 0.0, 0.5,
            1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
        ]
        expected_linear = [
            1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75,
            4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 3.5, 0.0, 0.5,
            1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5,
        ]
        np.testing.assert_allclose(y_nearest, expected_nearest, rtol=1e-5)
        np.testing.assert_allclose(y_linear, expected_linear, rtol=1e-5)
