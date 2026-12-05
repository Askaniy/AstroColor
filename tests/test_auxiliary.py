import warnings
from math import log, sqrt
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import pytest

from astrocolor.auxiliary import (
    _robust_log_slope,  # pyright: ignore[reportPrivateUsage]
    color_index_splitter,
    color_indices_parser,
    get_extremal_grid_endpoints,
    grid_endpoints_preprocessing,
    interpolation_values,
    interpolation_weights,
    is_diagonal,
    linear_interp,
    mag2irradiance,
    parse_value_std,
    repr_generator,
    repr_generator_1D,
    repr_generator_2D,
    spectral_binning,
    spectral_binning_operator,
    uniform_grid,
)
from astrocolor.core import nm_step, wavelength_nm_dtype

# === Auxiliary Utilities Tests ===


class TestWavelengthGrids:

    # (start, end, expected_first, expected_last)
    CASES: tuple[tuple[float, float, int, int], ...] = (
        # Integer inputs
        (0, 10, 0, 10),
        (0, 9, 0, 10),
        (1, 10, 0, 10),
        (1, 9, 0, 10),
        (2, 13, 0, 15),
        (3, 17, 0, 20),
        (0, 5, 0, 5),
        (5, 5, 5, 5),
        (115, 200000, 115, 200000),
        # Float inputs
        (0.0, 10.0, 0, 10),
        (0.0, 9.0, 0, 10),
        (1.0, 10.0, 0, 10),
        (1.0, 9.0, 0, 10),
        (2.0, 13.0, 0, 15),
        (3.0, 17.0, 0, 20),
        (0.0, 5.0, 0, 5),
        (5.0, 5.0, 5, 5),
        (2.5, 12.5, 0, 15),
        (0.5, 9.5, 0, 10),
        (0.1, 10.1, 0, 15),
        (115.5, 199999.5, 115, 200000),
        (115.5, 200000.0, 115, 200000),
    )

    @pytest.mark.parametrize(
        'start, end, expected_first, expected_last',
        CASES,
    )
    def test_grid_endpoints(
        self,
        start: float,
        end: float,
        expected_first: int,
        expected_last: int,
    ):
        actual = grid_endpoints_preprocessing(start, end, nm_step)
        assert actual == (expected_first, expected_last)

    def test_grid_reversibility(self):
        old_grid = uniform_grid(400, 600, nm_step, wavelength_nm_dtype)
        nm_min, nm_max = get_extremal_grid_endpoints(old_grid)
        new_grid = uniform_grid(nm_min, nm_max, nm_step, wavelength_nm_dtype)
        np.testing.assert_equal(old_grid, new_grid)


class TestParsing:

    def test_sd_scalar(self):
        np.testing.assert_equal(parse_value_std(0.202), (0.202, None))

    def test_sd_two_values(self):
        np.testing.assert_equal(
            parse_value_std([0.202, 0.0665]), (0.202, 0.0665)
        )

    def test_sd_three_positive(self):
        np.testing.assert_equal(
            parse_value_std([0.202, 0.084, 0.049]), (0.202, 0.0665)
        )

    def test_sd_mixed_sign(self):
        np.testing.assert_equal(
            parse_value_std([0.202, +0.084, -0.049]), (0.202, 0.0665)
        )


class TestColorIndices:
    """ Tests for parsing database-style color indices and their uncertainties. """

    @staticmethod
    def _mag_std(
        std: npt.NDArray[np.floating],
        irradiance: npt.NDArray[np.floating],
    ) -> npt.NDArray[np.floating]:
        """ Converts irradiance standard deviations back to magnitude ones. """
        scale = 0.4 * log(10) * irradiance
        return np.asarray(std / scale, dtype=np.float64)

    def test_1_index(self):
        # (120347) Salacia by Stansberry et al. 2012
        filters, irradiance, std = color_indices_parser({'V-I': 0.87})
        assert filters == ('V', 'I')
        np.testing.assert_allclose(irradiance, mag2irradiance(np.array((0., -0.87))))
        assert std is None

    def test_3_indices(self):
        # (120347) Salacia from MBOSS
        filters, irradiance, std = color_indices_parser(
            {'B-V': 0.664, 'V-R': 0.403, 'R-I': 0.433}
        )
        assert filters == ('B', 'V', 'R', 'I')
        np.testing.assert_allclose(
            irradiance,
            mag2irradiance(np.array((
                0.,
                -0.664,
                -0.664 - 0.403,
                -0.664 - 0.403 - 0.433,
            ))),
        )
        assert std is None

    def test_1_index_std(self):
        # (120347) Salacia by Stansberry et al. 2012
        filters, irradiance, std = color_indices_parser({'V-I': [0.87, 0.01]})
        assert filters == ('V', 'I')
        np.testing.assert_allclose(irradiance, mag2irradiance(np.array((0., -0.87))))
        assert std is not None
        mag_std = self._mag_std(std, irradiance)
        # The one-dimensional family is centered: both filters get half the variance.
        np.testing.assert_allclose(mag_std, np.full(2, 0.01 / sqrt(2)))
        assert cast(float, mag_std[0])**2 + cast(float, mag_std[1])**2 == pytest.approx(0.01**2)

    def test_3_indices_std(self):
        # (120347) Salacia from MBOSS
        indices = {'B-V': [0.664, 0.098], 'V-R': [0.403, 0.061], 'R-I': [0.433, 0.118]}
        filters, irradiance, std = color_indices_parser(indices)
        assert filters == ('B', 'V', 'R', 'I')
        np.testing.assert_allclose(
            irradiance,
            mag2irradiance(np.array((
                0.,
                -0.664,
                -0.664 - 0.403,
                -0.664 - 0.403 - 0.433,
            ))),
        )
        assert std is not None
        mag_std = self._mag_std(std, irradiance)
        # Analytic maximin solution for the three color variances.
        s1, s2, s3 = 0.098**2, 0.061**2, 0.118**2
        t = 0.5 * ((s1 - s2) + s1)
        expected_variances = np.array((t, s1 - t, s2 - s1 + t, s3 - s2 + s1 - t))
        np.testing.assert_allclose(mag_std**2, expected_variances)

    @pytest.mark.parametrize(
        'indices',
        (
            {'V-I': [0.87, 0.01]},
            {'B-V': [0.664, 0.098], 'V-R': [0.403, 0.061], 'R-I': [0.433, 0.118]},
            {'B-V': [0.5, 0.1], 'B-R': [0.2, 0.05]},
            {'V-R': [0.5, 0.1], 'B-V': [0.3, 0.05]},
            {'B-V': [1.0, 0.1], 'V-R': [0.5, 0.02]},
        ),
    )
    def test_std_reproduces_color_variances(
        self,
        indices: dict[str, float | list[float]],
    ) -> None:
        filters, irradiance, std = color_indices_parser(indices)
        assert std is not None
        mag_std = self._mag_std(std, irradiance)
        for key, value in indices.items():
            bluer_filter, redder_filter = color_index_splitter(key)
            color_std = parse_value_std(value)[1]
            assert color_std is not None
            color_var = (
                cast(float, mag_std[filters.index(bluer_filter)])**2
                + cast(float, mag_std[filters.index(redder_filter)])**2
            )
            assert color_var == pytest.approx(color_std**2, rel=1e-12)

    def test_maximin_variance_choice(self):
        # s1 = 0.01, s2 = 0.0004. The feasible root variance is t in [0.0096, 0.01].
        # The midpoint t=0.0098 maximizes the minimum band variance (0.0002).
        _, irradiance, std = color_indices_parser({'B-V': [1.0, 0.1], 'V-R': [0.5, 0.02]})
        assert std is not None
        mag_std = self._mag_std(std, irradiance)
        np.testing.assert_allclose(mag_std**2, (0.0098, 0.0002, 0.0002))
        assert float((mag_std**2).min()) == pytest.approx(0.0002)

    def test_branching_tree(self):
        filters, irradiance, std = color_indices_parser(
            {'B-V': [0.5, 0.1], 'B-R': [0.2, 0.05]}
        )
        assert filters == ('B', 'V', 'R')
        np.testing.assert_allclose(
            irradiance,
            mag2irradiance(np.array((0., -0.5, -0.2))),
        )
        assert std is not None
        np.testing.assert_allclose(
            self._mag_std(std, irradiance)**2,
            (0.00125, 0.00875, 0.00125),
        )

    def test_backwards_chain(self):
        filters, irradiance, std = color_indices_parser(
            {'V-R': [0.5, 0.1], 'B-V': [0.3, 0.05]}
        )
        assert filters == ('V', 'R', 'B')
        np.testing.assert_allclose(
            irradiance,
            mag2irradiance(np.array((0., -0.5, 0.3))),
        )
        assert std is not None
        np.testing.assert_allclose(
            self._mag_std(std, irradiance)**2,
            (0.00125, 0.00875, 0.00125),
        )

    @pytest.mark.parametrize(
        'indices',
        (
            {'B-V': [0.5, 0.1], 'V-R': 0.2},
            {'B-V': 0.5, 'V-R': [0.2, 0.05]},
        ),
    )
    def test_missing_std_returns_none(
        self,
        indices: dict[str, float | list[float]],
    ) -> None:
        _, _, std = color_indices_parser(indices)
        assert std is None

    def test_zero_std(self):
        _, irradiance, std = color_indices_parser({'B-V': [0.5, 0.0]})
        assert std is not None
        np.testing.assert_array_equal(std, np.zeros_like(irradiance))

    def test_inconsistent_std_returns_none(self):
        # The variances 0.01, 0.04, 0.01 cannot be edge sums of nonnegative
        # band variances: v_V + v_R <= 0.02, but the middle color needs 0.04.
        _, _, std = color_indices_parser({
            'B-V': [0.1, 0.1],
            'V-R': [1.0, 0.2],
            'R-I': [0.1, 0.1],
        })
        assert std is None

    def test_std_scales_linearly(self):
        _, _, std = color_indices_parser({'B-V': [1.0, 0.1], 'V-R': [0.5, 0.02]})
        _, _, doubled_std = color_indices_parser({'B-V': [1.0, 0.2], 'V-R': [0.5, 0.04]})
        assert std is not None
        assert doubled_std is not None
        np.testing.assert_allclose(doubled_std, 2 * std)

    def test_std_is_independent_of_traversal_order(self):
        forward = {'B-V': [0.664, 0.098], 'V-R': [0.403, 0.061], 'R-I': [0.433, 0.118]}
        reordered = {'R-I': [0.433, 0.118], 'V-R': [0.403, 0.061], 'B-V': [0.664, 0.098]}
        filters_f, irradiance_f, std_f = color_indices_parser(forward)
        filters_r, irradiance_r, std_r = color_indices_parser(reordered)
        assert std_f is not None
        assert std_r is not None
        mag_std_f_values = self._mag_std(std_f, irradiance_f)
        mag_std_r_values = self._mag_std(std_r, irradiance_r)
        mag_std_f = {
            filter_name: cast(float, mag_std_f_values[index])
            for index, filter_name in enumerate(filters_f)
        }
        mag_std_r = {
            filter_name: cast(float, mag_std_r_values[index])
            for index, filter_name in enumerate(filters_r)
        }
        for filter_name, value in mag_std_f.items():
            assert mag_std_r[filter_name] == pytest.approx(value)

    def test_empty_indices_rejected(self):
        with pytest.raises(ValueError, match='At least one'):
            _ = color_indices_parser({})

    def test_disconnected_indices_rejected(self):
        with pytest.raises(ValueError, match='not connected'):
            _ = color_indices_parser({'B-V': [0.5, 0.1], 'R-I': [0.2, 0.05]})

    def test_cycle_rejected(self):
        with pytest.raises(ValueError, match='cycle'):
            _ = color_indices_parser({
                'B-V': [0.5, 0.1],
                'V-R': [0.2, 0.05],
                'B-R': [0.7, 0.1],
            })

    def test_filter_names_with_dashes(self):
        filters, irradiance, std = color_indices_parser({
            'Generic/Bessell.B-Generic/Bessell.V': [0.5, 0.1],
            'Generic/Bessell.V-Generic/Bessell.R': [0.2, 0.05],
        })
        assert filters == (
            'Generic/Bessell.B',
            'Generic/Bessell.V',
            'Generic/Bessell.R',
        )
        np.testing.assert_allclose(
            irradiance,
            mag2irradiance(np.array((0., -0.5, -0.7))),
        )
        assert std is not None


# TODO: add test for the spectrum generator from the slope
# (120347) Salacia by Pinilla-Alonso et al. 2008
# input = {'start': 520, 'stop': 860, 'percent_per_100nm': [12.6, 2.0]}


class TestSpectralBinning:

    def test_spectral_binning(self):
        nm0_len = 100
        rng = np.random.default_rng(42)
        nm0 = np.sort(
            np.linspace(402, 650, nm0_len) + rng.normal(0, 5, nm0_len)
        )
        br0 = nm0 / 100
        step = 5  # nm
        nm1 = np.arange(400, 700, step)
        nm0_diff = np.diff(nm0)
        br1, _ = spectral_binning(nm0, br0, None, nm1, step, nm0_diff)
        np.testing.assert_allclose(br1, nm1 / 100, rtol=0.1)

    def test_partial_segments_are_integrated_exactly(self):
        nm0 = np.array([0., 10.])
        nm1 = np.array([0, 5])
        values = np.array([0., 10.])
        nm0_diff = np.diff(nm0)

        br1, _ = spectral_binning(nm0, values, None, nm1, 5., nm0_diff)

        operator = spectral_binning_operator(nm0, nm1, 5., nm0_diff)
        np.testing.assert_allclose(br1, nm1)
        np.testing.assert_allclose(operator @ values, nm1)
        np.testing.assert_allclose(operator @ np.ones(2), np.ones(2))

    def test_gap_is_filled_by_the_linear_bridge(self):
        nm0 = np.array([400., 401., 410., 411.])
        nm1 = np.arange(400, 415, 5)
        values = nm0 / 100.
        nm0_diff = np.diff(nm0)

        br1, _ = spectral_binning(nm0, values, None, nm1, 5., nm0_diff)

        np.testing.assert_allclose(br1, nm1 / 100.)

    def test_flux_is_conserved_by_the_piecewise_linear_model(self):
        # The input nodes include both outer bin edges, so the output bins
        # cover the whole piecewise-linear model without extrapolation.
        nm0 = np.array([397.5, 398., 399., 410., 420., 422.5])
        values = np.array([0.3, 1.2, 0.7, 2.0, 0.5, 0.8])
        nm1 = np.arange(400, 421, 5)
        step = 5.
        nm0_diff = np.diff(nm0)

        br1, _ = spectral_binning(nm0, values, None, nm1, step, nm0_diff)

        expected_flux = float(
            np.sum(0.5 * (values[:-1] + values[1:]) * nm0_diff)
        )
        assert float(np.sum(br1)) * step == pytest.approx(expected_flux)

    def test_spectral_binning_keeps_spatial_axes(self):
        nm0 = np.array([400., 401., 410., 411.])
        nm1 = np.arange(400, 415, 5)
        values = np.repeat((nm0 / 100.)[:, np.newaxis], 2, axis=1)

        br1, _ = spectral_binning(nm0, values, None, nm1, 5., np.diff(nm0))

        assert br1.shape == (nm1.size, 2)
        expected = np.repeat((nm1 / 100.)[:, np.newaxis], 2, axis=1)
        np.testing.assert_allclose(br1, expected)


class TestLinearInterp:

    # Basic 1D interpolation (no extrapolation)
    def test_basic_1d_interpolation(self):
        x0 = np.array([0.0, 1.0, 2.0, 3.0])
        y0 = np.array([0.0, 1.0, 4.0, 9.0])
        x1 = np.array([0.5, 1.5, 2.5])
        y1 = linear_interp(x0, y0, x1)
        expected = np.array([0.5, 2.5, 6.5])
        np.testing.assert_allclose(y1, expected)
        # Compare with np.interp() for the same region
        np.testing.assert_allclose(y1, np.interp(x1, x0, y0))

    # Extrapolation mode='nearest' (constant)
    def test_extrapolation_nearest(self):
        x0 = np.array([0.0, 1.0, 2.0, 3.0])
        y0 = np.array([0.0, 1.0, 4.0, 9.0])
        x_ext = np.array([-1.0, 0.5, 3.5])
        y_const = linear_interp(x0, y0, x_ext, extrap_mode='nearest')
        np.testing.assert_allclose(y_const[0], y0[0])    # left extrapolation  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_const[1], 0.5)      # interior point  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_const[2], y0[-1])   # right extrapolation  # pyright: ignore[reportAny]

    # Extrapolation mode='linear'
    def test_extrapolation_linear(self):
        x0 = np.array([0.0, 1.0, 2.0, 3.0])
        y0 = np.array([0.0, 1.0, 4.0, 9.0])
        x_ext = np.array([-1.0, 0.5, 3.5])
        y_lin = linear_interp(x0, y0, x_ext, extrap_mode='linear')
        slope_first = (y0[1] - y0[0]) / (x0[1] - x0[0])     # pyright: ignore[reportAny]
        slope_last = (y0[-1] - y0[-2]) / (x0[-1] - x0[-2])  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_lin[0], y0[0] + slope_first * (-1.0 - x0[0]))  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_lin[2], y0[-1] + slope_last * (3.5 - x0[-1]))  # pyright: ignore[reportAny]

    # Multidimensional y0: 2D array with nearest extrapolation
    def test_multidim_2d_nearest(self):
        x0 = np.array([0.0, 1.0, 2.0, 3.0])
        y0 = np.array([0.0, 1.0, 4.0, 9.0])
        y0_2d = np.column_stack([y0, y0 * 2, y0 * 3])
        x_multi = np.array([0.5, 1.5, -0.5, 3.5])
        y_multi_const = linear_interp(x0, y0_2d, x_multi, extrap_mode='nearest')
        np.testing.assert_allclose(y_multi_const[2], y0_2d[0])   # left ext  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_multi_const[3], y0_2d[-1])  # right ext  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_multi_const[0, 0], 0.5)     # interior  # pyright: ignore[reportAny]

    # Multidimensional y0: 3D array with linear extrapolation
    def test_multidim_3d_linear(self):
        x0 = np.array([0.0, 1.0, 2.0, 3.0])
        y0_3d = np.ones((4, 2, 3)) * np.arange(4)[:, None, None]
        x_multi = np.array([0.5, 1.5, -0.5, 3.5])
        y_3d_lin = linear_interp(x0, y0_3d, x_multi, extrap_mode='linear')
        np.testing.assert_allclose(y_3d_lin[2], -0.5)   # left ext  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_3d_lin[3], 3.5)    # right ext  # pyright: ignore[reportAny]

    # Edge cases
    def test_edge_two_point_x0(self):
        x0 = np.array([0.0, 2.0])
        y0 = np.array([10.0, 20.0])
        x1 = np.array([0.0, 1.0, 2.0, -1.0, 3.0])
        y_lin = linear_interp(x0, y0, x1, extrap_mode='linear')
        slope = (20 - 10) / (2 - 0)
        np.testing.assert_allclose(y_lin[0], 10.0)  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_lin[1], 15.0)  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_lin[3], 10.0 + slope * (-1.0 - 0.0))  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_lin[4], 20.0 + slope * (3.0 - 2.0))   # pyright: ignore[reportAny]

    def test_edge_all_points_outside(self):
        x0 = np.array([0.0, 1.0, 2.0, 3.0])
        y0 = np.array([0.0, 1.0, 4.0, 9.0])
        x_ext = np.array([-0.5, 3.5])
        slope_first = (y0[1] - y0[0]) / (x0[1] - x0[0])     # pyright: ignore[reportAny]
        slope_last = (y0[-1] - y0[-2]) / (x0[-1] - x0[-2])  # pyright: ignore[reportAny]
        y_out = linear_interp(x0, y0, x_ext, extrap_mode='linear')
        assert y_out.shape == (2,)
        np.testing.assert_allclose(y_out[0], y0[0] + slope_first * (-0.5 - x0[0]))  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_out[1], y0[-1] + slope_last * (3.5 - x0[-1]))  # pyright: ignore[reportAny]

    def test_edge_empty_x1(self):
        x0 = np.array([0.0, 1.0, 2.0, 3.0])
        y0 = np.array([0.0, 1.0, 4.0, 9.0])
        y_empty = linear_interp(x0, y0, np.array([]))
        assert y_empty.size == 0

    def test_edge_single_interior_point(self):
        x0 = np.array([0.0, 1.0, 2.0, 3.0])
        y0 = np.array([0.0, 1.0, 4.0, 9.0])
        x_single = np.array([0.5])
        y_single = linear_interp(x0, y0, x_single)
        assert y_single.shape == (1,)
        np.testing.assert_allclose(y_single[0], 0.5)  # pyright: ignore[reportAny]

    def test_edge_exact_grid_points(self):
        x0 = np.array([0.0, 1.0, 2.0, 3.0])
        y0 = np.array([0.0, 1.0, 4.0, 9.0])
        x_exact = np.array([0.0, 2.0])
        y_exact = linear_interp(x0, y0, x_exact)
        np.testing.assert_allclose(y_exact, [0.0, 4.0])

    def test_edge_multidim_all_extrapolation(self):
        x0 = np.array([10.0, 20.0, 30.0])
        y0 = np.ones((3, 4, 5)) * np.arange(3)[:, None, None]
        x_ext = np.array([5.0, 35.0])
        slope_left = (y0[1] - y0[0]) / (20 - 10)  # pyright: ignore[reportAny]
        slope_right = (y0[2] - y0[1]) / (30 - 20)  # pyright: ignore[reportAny]
        y_lin = linear_interp(x0, y0, x_ext, extrap_mode='linear')
        np.testing.assert_allclose(y_lin[0], y0[0] + slope_left * (5 - 10))  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_lin[1], y0[2] + slope_right * (35 - 30))  # pyright: ignore[reportAny]

    def test_edge_high_dim_singular(self):
        x0 = np.linspace(0, 4, 5)
        y0 = np.random.default_rng(42).random((5, 1, 2, 1, 3))
        x_test = np.array([-0.5, 2.5, 4.5])
        y_const = linear_interp(x0, y0, x_test, extrap_mode='nearest')
        assert y_const.shape == (3, 1, 2, 1, 3)
        np.testing.assert_allclose(y_const[0], y0[0])  # pyright: ignore[reportAny]
        np.testing.assert_allclose(y_const[2], y0[-1])  # pyright: ignore[reportAny]

    def test_duplicate_x0_zero_dx_uses_the_left_segment(self):
        # A duplicate pair has dx == 0. The interpolation fraction is defined
        # as zero there, so the value stays at the right corner of that pair
        # instead of producing inf/nan from a zero denominator.
        x0 = np.array([400., 400., 500.])
        y0 = np.array([1., 2., 4.])
        x1 = np.array([390., 400., 450., 500.])
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            left, right, weight_left, weight_right = interpolation_weights(x0, y0, x1)
            values = cast(
                npt.NDArray[np.floating],
                weight_left * y0[left] + weight_right * y0[right],
            )
        np.testing.assert_array_equal(left, [0, 1, 1, 1])
        np.testing.assert_array_equal(right, [1, 2, 2, 2])
        np.testing.assert_allclose(values, [1., 2., 2.88352847, 4.])

    def test_duplicate_x0_with_non_positive_values_uses_the_zero_dx_guard(self):
        x0 = np.array([400., 400., 500.])
        y0 = np.array([-1., 2., 4.])
        x1 = np.array([390., 400., 450., 500.])
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            values = interpolation_values(x0, y0, x1)
        np.testing.assert_allclose(values, [-1., 2., 2.88352847, 4.])

    # Existing test: full-range interpolation with both modes
    def test_full_range_interpolation(self):
        x0 = np.array([3, 5, 8, 9, 11])
        y0 = np.array([3, 4, 7, 0, 2])
        x1 = np.arange(0, 15, 0.5)
        y_nearest = linear_interp(x0, y0, x1, extrap_mode='nearest')
        y_linear = linear_interp(x0, y0, x1, extrap_mode='linear')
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


class TestRobustLogSlope:
    """ The optimized slope estimator must match the masked-array reference. """

    @staticmethod
    def _reference(
        x: npt.NDArray[np.floating],
        y: npt.NDArray[np.floating],
        side: Literal['left', 'right'],
        window: int = 7,
    ) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        size = min(window, x.size)
        if size < 2 or not np.any(x > 0):
            raise ValueError('The reference requires at least two positive points')
        x_edge = x[:size] if side == 'left' else x[-size:]
        y_edge = y[:size] if side == 'left' else y[-size:]
        positive_x = x_edge > 0
        ln_x = np.log(np.where(positive_x, x_edge, 1.))
        first, second = np.triu_indices(size, 1)
        extra = (1,) * (y.ndim - 1)
        y_first = y_edge[first]
        y_second = y_edge[second]
        d_ln_x = cast(
            npt.NDArray[np.floating],
            (ln_x[second] - ln_x[first]).reshape((-1, *extra)),
        )
        valid = cast(
            npt.NDArray[np.bool_],
            (y_first > 0)
            & (y_second > 0)
            & positive_x[first].reshape((-1, *extra))
            & positive_x[second].reshape((-1, *extra))
            & (d_ln_x != 0),
        )
        d_ln_y = (
            np.log(np.where(y_second > 0, y_second, 1.))
            - np.log(np.where(y_first > 0, y_first, 1.))
        )
        slopes = cast(
            npt.NDArray[np.floating],
            np.where(valid, d_ln_y / np.where(d_ln_x != 0, d_ln_x, 1.), np.nan),  # pyright: ignore[reportAny]
        )
        with np.errstate(invalid='ignore'):
            median = np.nanmedian(slopes, axis=0)
            mad = cast(
                npt.NDArray[np.floating],
                np.nanmedian(np.abs(slopes - median[np.newaxis, ...]), axis=0),
            )
        count = cast(npt.NDArray[np.integer], np.sum(valid, axis=0))
        slope_std = 1.858 * mad / np.sqrt(np.maximum(count, 1))
        slope_std = cast(
            npt.NDArray[np.floating],
            np.where(count > 1, slope_std, np.nan),
        )
        return median, slope_std

    @pytest.mark.parametrize('side', ['left', 'right'])
    def test_all_positive_matches_reference(
        self, side: Literal['left', 'right']
    ) -> None:
        rng = np.random.default_rng(7)
        x = np.arange(400., 701., 5.)
        y = rng.random((61, 20, 30)) + 0.1
        result = _robust_log_slope(x, y, side)
        assert result is not None
        slope, slope_std = result
        assert slope_std is not None
        expected_slope, expected_std = self._reference(x, y, side)
        np.testing.assert_allclose(slope, expected_slope, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(slope_std, expected_std, rtol=1e-12, equal_nan=True)

    @pytest.mark.parametrize('side', ['left', 'right'])
    def test_mixed_pixels_match_reference(
        self, side: Literal['left', 'right']
    ) -> None:
        rng = np.random.default_rng(8)
        x = np.arange(400., 701., 5.)
        y = np.where(rng.random((61, 20, 30)) > 0.2, rng.random((61, 20, 30)) + 0.1, 0.)
        result = _robust_log_slope(x, y, side)
        assert result is not None
        slope, slope_std = result
        assert slope_std is not None
        expected_slope, expected_std = self._reference(x, y, side)
        np.testing.assert_allclose(slope, expected_slope, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(slope_std, expected_std, rtol=1e-12, equal_nan=True)

    def test_repeated_wavelength_uses_the_valid_pairs(self) -> None:
        rng = np.random.default_rng(10)
        x = np.array([400., 400., 420., 450., 490., 530., 580.])
        y = rng.random((7, 20, 30)) + 0.1
        result = _robust_log_slope(x, y, 'left')
        assert result is not None
        slope, slope_std = result
        assert slope_std is not None
        expected_slope, expected_std = self._reference(x, y, 'left')
        np.testing.assert_allclose(slope, expected_slope, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(slope_std, expected_std, rtol=1e-12, equal_nan=True)

    @pytest.mark.parametrize('side', ['left', 'right'])
    def test_slope_does_not_depend_on_error_request(
        self, side: Literal['left', 'right']
    ) -> None:
        rng = np.random.default_rng(9)
        x = np.arange(400., 701., 5.)
        y = rng.random((61, 20, 30)) + 0.1
        with_error = _robust_log_slope(x, y, side)
        without_error = _robust_log_slope(x, y, side, with_error=False)
        assert with_error is not None and without_error is not None
        np.testing.assert_array_equal(with_error[0], without_error[0])
        assert without_error[1] is None


class TestReprGenerator1D:
    """ Tests for the repr_generator_1D function. """

    def test_int(self):
        arr = np.array([42])
        result = repr_generator_1D(arr)
        assert result == '[42]'

    def test_float(self):
        arr = np.array([42.])
        assert repr_generator_1D(arr) == '[42.000]'

    def test_two_elements(self):
        arr = np.array([0.5, 3.7])
        result = repr_generator_1D(arr)
        expected = '[0.500, 3.700]'
        assert result == expected

    def test_three_elements(self):
        arr = np.array([1.23456, -0.98765, 0.0])
        assert repr_generator_1D(arr) == '[1.235, -0.988, 0.000]'

    def test_four_elements(self):
        arr = np.array([42.7, -99.3, 55.1, 8])
        result = repr_generator_1D(arr)
        expected = '[42.700, -99.300, ..., 8.000]'
        assert result == expected

    def test_int_many_elements(self):
        arr = np.array([1, -2, 3, 4, -5])
        result = repr_generator_1D(arr)
        expected = '[1, -2, ..., -5]'
        assert result == expected

    def test_dimensional_error(self):
        arr_2d = np.array([[1, 2], [3, 4]])
        with pytest.raises(ValueError, match='must be 1D'):
            _ = repr_generator_1D(arr_2d)


class TestReprGenerator2D:
    """ Tests for the repr_generator_2D function. """

    def test_single_row(self):
        arr = np.array([[1, 2, 3]])
        result = repr_generator_2D(arr)
        assert result == '[\n\t[1, 2, 3]\n]'

    def test_two_rows(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0]])
        result = repr_generator_2D(arr)
        expected = '[\n\t[1.000, 2.000],\n\t[3.000, 4.000]\n]'
        assert result == expected

    def test_three_rows(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        result = repr_generator_2D(arr)
        expected = '[\n\t[1.000, 2.000],\n\t[3.000, 4.000],\n\t[5.000, 6.000]\n]'
        assert result == expected

    def test_four_rows(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
        result = repr_generator_2D(arr)
        expected = '[\n\t[1.000, 2.000],\n\t[3.000, 4.000],\n\t...\n\t[7.000, 8.000]\n]'
        assert result == expected

    def test_dimensional_error(self):
        arr_1d = np.array([1, 2, 3])
        with pytest.raises(ValueError, match='must be 2D'):
            _ = repr_generator_2D(arr_1d)


class TestReprGenerator:
    """ Tests for the main repr_generator dispatching function. """

    def test_dispatches_to_1d(self):
        arr = np.array([0.5, 1.5])
        assert repr_generator(arr) == '[0.500, 1.500]'

    def test_dispatches_to_2d(self):
        arr = np.array([[0.5, 1.5], [2.5, 3.5]])
        assert repr_generator(arr) == '[\n\t[0.500, 1.500],\n\t[2.500, 3.500]\n]'

    def test_other_dimensions_returns_generic(self):
        arr_3d = np.ones((2, 3, 4))
        result = repr_generator(arr_3d)
        assert '[3-dimensional array]' == result

    def test_empty_1d_array(self):
        arr = np.array([])
        result = repr_generator(arr)
        assert result == '[]'

    def test_single_element_2d(self):
        arr = np.array([[42]])
        result = repr_generator(arr)
        expected = '[\n\t[42]\n]'
        assert result == expected


class TestIsDiagonal:
    """ Tests for the relative-tolerance diagonal check. """

    def test_diagonal_matrix(self):
        assert is_diagonal(np.diag([1.0, 2.0, 3.0]))

    def test_correlated_matrix(self):
        assert not is_diagonal(np.array([[1.0, 0.5], [0.5, 1.0]]))

    def test_small_scale_correlations_are_not_ignored(self):
        covariance = 1e-12 * np.array([[1.0, 0.5], [0.5, 1.0]])
        assert not is_diagonal(covariance)

    def test_small_scale_diagonal_matrix(self):
        assert is_diagonal(np.diag([1e-12, 4e-12]))

    def test_small_scale_roundoff_is_ignored(self):
        covariance = np.diag([1e-12, 4e-12])
        covariance[0, 1] = covariance[1, 0] = 1e-30
        assert is_diagonal(covariance)

    def test_mixed_scales_are_compared_locally(self):
        # A global scale would treat 1e-10 as negligible next to 1.0 and miss
        # the real correlation between the two small-variance entries.
        covariance = np.array([[1.0, 1e-10], [1e-10, 1e-12]])
        assert not is_diagonal(covariance)

    def test_zero_variance_with_nonzero_covariance(self):
        covariance = np.array([[0.0, 1e-12], [1e-12, 0.0]])
        assert not is_diagonal(covariance)

    def test_all_zero_matrix(self):
        assert is_diagonal(np.zeros((3, 3)))

    def test_1d_input(self):
        assert not is_diagonal(np.array([1.0, 2.0]))

    def test_spatial_axes_are_checked_independently(self):
        covariance = np.zeros((2, 2, 3))
        covariance[0, 0] = 1.0
        covariance[1, 1] = 1.0
        assert is_diagonal(covariance)
        covariance[0, 1, 1] = covariance[1, 0, 1] = 0.5
        assert not is_diagonal(covariance)

    def test_rectangular_input(self):
        assert is_diagonal(np.zeros((2, 3)))
        covariance = np.zeros((3, 2))
        covariance[2, 0] = 1.0
        assert not is_diagonal(covariance)
