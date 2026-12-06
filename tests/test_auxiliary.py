from math import log, sqrt
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

from astrocolor.auxiliary import (
    color_index_splitter,
    color_indices_parser,
    get_extremal_grid_endpoints,
    grid_endpoints_preprocessing,
    is_diagonal,
    mag2irradiance,
    parse_value_std,
    repr_generator,
    repr_generator_1D,
    repr_generator_2D,
    uniform_grid,
)
from astrocolor.core import nm_red_limit, nm_step, wavelength_nm_dtype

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

    def test_uniform_grid_rejects_inverted_bounds(self):
        with pytest.raises(ValueError, match='must not exceed'):
            _ = uniform_grid(600, 400, nm_step, wavelength_nm_dtype)

    def test_extremal_grid_rejects_empty_request(self):
        with pytest.raises(ValueError, match='at least one'):
            _ = get_extremal_grid_endpoints([])

    def test_extremal_grid_rejects_non_finite_request(self):
        with pytest.raises(ValueError, match='finite'):
            _ = get_extremal_grid_endpoints([np.nan])

    def test_extremal_grid_rejects_range_outside_the_upper_limit(self):
        with pytest.raises(ValueError, match='empty after applying'):
            _ = get_extremal_grid_endpoints([4e9], upper_limit=nm_red_limit)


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
