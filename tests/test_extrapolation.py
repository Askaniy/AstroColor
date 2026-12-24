"""
Tests for robust log-log extrapolation.
"""

from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import pytest

from astrocolor import Config, SpectralSet, Spectrum, get_spectrometry
from astrocolor.extrapolation import (
    _extrapolation_std,  # pyright: ignore[reportPrivateUsage]
    _power_law_tail,  # pyright: ignore[reportPrivateUsage]
    _robust_log_slope,  # pyright: ignore[reportPrivateUsage]
    extrapolate,
)

# === Extrapolation Tests ===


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


def _edge_slope(
    x: npt.NDArray[np.integer],
    y: npt.NDArray[np.floating],
    x1: int,
    x2: int,
) -> float:
    index1 = int(np.where(x == x1)[0][0])  # pyright: ignore[reportAny]
    index2 = int(np.where(x == x2)[0][0])  # pyright: ignore[reportAny]
    return float(np.log(y[index2] / y[index1]) / np.log(x2 / x1))  # pyright: ignore[reportAny]


class TestSlopeBounds:
    """ Clipping the robust log-log slope to optional physical bounds. """

    @pytest.mark.parametrize('side', ['left', 'right'])
    @pytest.mark.parametrize(('power', 'expected'), [(30., 10.), (-20., -5.)])
    def test_clips_slope(
        self, side: Literal['left', 'right'], power: float, expected: float
    ) -> None:
        nm = np.arange(480, 601, 5, dtype=np.int64)
        values = (nm / 480.) ** power
        if side == 'left':
            requested = np.array([355, 480], dtype=np.int64)
            x1, x2 = 355, 475
        else:
            requested = np.array([480, 720], dtype=np.int64)
            x1, x2 = 605, 720
        x, y, _ = extrapolate(
            nm, values, None, requested, 5, slope_bounds=(-5., 10.)
        )
        assert _edge_slope(x, y, x1, x2) == pytest.approx(expected, rel=1e-12)

    def test_slope_error_is_measured_around_unclipped_median(self) -> None:
        rng = np.random.default_rng(11)
        x = np.arange(480., 601., 5.)
        y = (x[:, np.newaxis] / 480.) ** 20. * (
            1. + 0.05 * rng.standard_normal((x.size, 8))
        )
        tail_x = np.array([400., 460.])
        unbounded_values, unbounded_std, _ = _power_law_tail(
            x, y, tail_x, 'left'
        )
        bounded_values, bounded_std, _ = _power_law_tail(
            x, y, tail_x, 'left', resolved_slope_bounds=(0., 5.)
        )
        assert unbounded_std is not None and bounded_std is not None
        assert not np.allclose(bounded_values, unbounded_values)
        np.testing.assert_allclose(bounded_std, unbounded_std)
        assert np.all(bounded_std > 0.)

    def test_slope_bounds_precedence(self) -> None:
        original = Config.extrapolation_slope_bounds
        nm = np.arange(480, 601, 5, dtype=np.int64)
        values = (nm / 480.) ** 30.
        requested = np.array([355, 480], dtype=np.int64)
        with Config.override(extrapolation_slope_bounds=(-5., 10.)):
            x_config, y_config, _ = extrapolate(nm, values, None, requested, 5)
            x_none, y_none, _ = extrapolate(
                nm, values, None, requested, 5, slope_bounds=None
            )
            x_explicit, y_explicit, _ = extrapolate(
                nm, values, None, requested, 5, slope_bounds=(0., 2.)
            )
            x_unbounded, y_unbounded, _ = extrapolate(
                nm, values, None, requested, 5, slope_bounds=(-np.inf, np.inf)
            )
        assert Config.extrapolation_slope_bounds == original
        x_default, y_default, _ = extrapolate(nm, values, None, requested, 5)
        assert _edge_slope(x_config, y_config, 355, 475) == pytest.approx(10., rel=1e-12)
        assert _edge_slope(x_none, y_none, 355, 475) == pytest.approx(10., rel=1e-12)
        assert _edge_slope(x_explicit, y_explicit, 355, 475) == pytest.approx(2., rel=1e-12)
        assert _edge_slope(x_unbounded, y_unbounded, 355, 475) == pytest.approx(30., rel=1e-12)
        assert _edge_slope(x_default, y_default, 355, 475) == pytest.approx(30., rel=1e-12)

    def test_one_sided_infinite_bounds(self) -> None:
        nm = np.arange(480, 601, 5, dtype=np.int64)
        values = (nm / 480.) ** 30.
        requested = np.array([355, 480], dtype=np.int64)
        x_upper, y_upper, _ = extrapolate(
            nm, values, None, requested, 5, slope_bounds=(-np.inf, 10.)
        )
        x_lower, y_lower, _ = extrapolate(
            nm, values, None, requested, 5, slope_bounds=(20., np.inf)
        )
        assert _edge_slope(x_upper, y_upper, 355, 475) == pytest.approx(10., rel=1e-12)
        assert _edge_slope(x_lower, y_lower, 355, 475) == pytest.approx(30., rel=1e-12)

    def test_config_bounds_apply_to_public_extrapolation(self) -> None:
        nm = np.arange(480, 601, 5, dtype=np.int64)
        spectrum = Spectrum(nm, (nm / 480.) ** 30.)
        requested = np.array([355, 480], dtype=np.int64)
        unbounded = get_spectrometry(
            spectrum, requested, clip=True, overlap='extrapolate'
        )
        with Config.override(extrapolation_slope_bounds=(-5., 10.)):
            bounded = get_spectrometry(
                spectrum, requested, clip=True, overlap='extrapolate'
            )
        assert not np.allclose(bounded.spectral_dist, unbounded.spectral_dist)
        x_expected, y_expected, _ = extrapolate(
            nm, (nm / 480.) ** 30., None, requested, 5, slope_bounds=(-5., 10.)
        )
        tail = x_expected <= 480
        np.testing.assert_allclose(bounded.spectral_dist, y_expected[tail])

    @pytest.mark.parametrize('side', ['left', 'right'])
    @pytest.mark.parametrize('bounds', [None, (-5., 10.)])
    def test_positive_edge_without_slope_is_constant(
        self,
        side: Literal['left', 'right'],
        bounds: tuple[float, float] | None,
    ) -> None:
        nm = np.arange(480, 601, 5, dtype=np.int64)
        values = np.zeros(nm.size, dtype=np.float64)
        if side == 'left':
            values[0] = 10.
            requested = np.array([355, 480], dtype=np.int64)
        else:
            values[-1] = 10.
            requested = np.array([480, 720], dtype=np.int64)
        x, y, _ = extrapolate(
            nm, values, None, requested, 5, slope_bounds=bounds
        )
        tail = x < 480 if side == 'left' else x > 600
        np.testing.assert_allclose(y[tail], 10.)

    @pytest.mark.parametrize('spatial_shape', [(3,), (2, 2)])
    def test_bounds_apply_per_pixel_and_keep_non_positive_edges(
        self, spatial_shape: tuple[int, ...]
    ) -> None:
        nm = np.arange(480, 601, 5, dtype=np.int64)
        values = np.zeros((nm.size, *spatial_shape), dtype=np.float64)
        flat = values.reshape(nm.size, -1)
        flat[:, 0] = (nm / 480.) ** 30.
        flat[:, 1] = -2.
        requested = np.array([355, 480], dtype=np.int64)
        x, y, _ = extrapolate(
            nm, values, None, requested, 5, slope_bounds=(-5., 10.)
        )
        tail = x < 480
        tail_values = y[tail].reshape(int(np.sum(tail)), -1)
        assert _edge_slope(x[tail], tail_values[:, 0], 355, 475) == pytest.approx(10., rel=1e-12)
        np.testing.assert_allclose(tail_values[:, 1], -2.)
        np.testing.assert_allclose(tail_values[:, 2:], 0.)

    @pytest.mark.parametrize(
        'bounds',
        [
            (10., -5.),
            (float('nan'), 10.),
            (float('inf'), 10.),
            (float('inf'), float('inf')),
            (float('-inf'), float('-inf')),
            (10., float('-inf')),
            (1.,),
            (1., 2., 3.),
            ('a', 'b'),
            (None, 1.),
        ],
    )
    def test_invalid_slope_bounds_raise(self, bounds: object) -> None:
        nm = np.arange(480, 601, 5, dtype=np.int64)
        values = np.ones(nm.size, dtype=np.float64)
        requested = np.array([355, 480], dtype=np.int64)
        with pytest.raises(ValueError):
            _ = extrapolate(
                nm, values, None, requested, 5,
                slope_bounds=cast(tuple[float, float], bounds),
            )

    def test_invalid_config_slope_bounds_raise(self) -> None:
        original = Config.extrapolation_slope_bounds
        nm = np.arange(480, 601, 5, dtype=np.int64)
        values = np.ones(nm.size, dtype=np.float64)
        requested = np.array([355, 480], dtype=np.int64)
        with (
            Config.override(extrapolation_slope_bounds=(10., -5.)),
            pytest.raises(ValueError),
        ):
            _ = extrapolate(nm, values, None, requested, 5)
        assert Config.extrapolation_slope_bounds == original


def test_negative_edge_keeps_its_uncertainty() -> None:
    """ A constant tail from a negative edge must keep sigma_edge, not scale it. """
    spectrum = Spectrum(
        [500., 505., 510.], [-2., -2., -2.], [0.1, 0.1, 0.1]
    )
    requested = np.array([490., 495., 500., 505., 510., 515., 520.])
    result = spectrum.determine_at_trusted_wavelengths(requested)
    assert result.standard_deviation is not None
    np.testing.assert_allclose(result.standard_deviation, np.full(requested.size, 0.1))


def test_non_positive_tail_skips_the_slope_estimator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ A zero-edged filter tail has no positive anchor and needs no slope. """
    from astrocolor import extrapolation

    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError('The slope estimator must not run for a non-positive edge')

    monkeypatch.setattr(extrapolation, '_robust_log_slope', fail)
    spectrum = Spectrum([500., 505., 510.], [0., 1., 0.])
    requested = np.array([490., 495., 500., 505., 510., 515., 520.])

    result = spectrum.determine_at_trusted_wavelengths(requested)

    np.testing.assert_array_equal(
        result.spectral_dist,
        np.array([0., 0., 0., 1., 0., 0., 0.]),
    )


def test_mixed_positive_and_negative_edges_keep_uncertainty() -> None:
    """ Positive and negative pixels in one set must not share the scaling bug. """
    nm = np.array([500., 505., 510.])
    values = np.column_stack((np.full(nm.size, 2.), np.full(nm.size, -2.)))
    std = np.full(values.shape, 0.1)
    spectral_set = SpectralSet(nm, values, std)
    requested = np.array([490., 495., 500., 505., 510., 515., 520.])
    result = spectral_set.determine_at_trusted_wavelengths(requested)
    assert result.standard_deviation is not None
    assert result.standard_deviation.shape == (requested.size, 2)
    np.testing.assert_allclose(
        result.standard_deviation, np.full((requested.size, 2), 0.1)
    )


def test_non_positive_edge_ignores_slope_uncertainty() -> None:
    """ A constant negative edge must not receive the power-law slope term. """
    result = _extrapolation_std(
        np.array([0.1]),
        np.array([-2.]),
        np.full((3, 1), -2.),
        500.,
        np.array([490., 500., 510.]),
        slope_std=np.array([0.5]),
    )
    np.testing.assert_allclose(result, np.full((3, 1), 0.1))


def test_zero_std_keeps_model_slope_uncertainty() -> None:
    """ Zero measurement error does not make a non-power-law tail exact. """
    spectrum = Spectrum([500., 505., 510.], [1., 2., 3.], [0., 0., 0.])
    requested = np.array([490., 495., 500., 505., 510., 515., 520.])
    result = spectrum.determine_at_trusted_wavelengths(requested)
    assert result.uncertainty is not None
    assert result.standard_deviation is not None
    tail_std = result.standard_deviation[[0, 1, 5, 6]]
    assert np.all(tail_std > 0.)


def test_zero_std_exact_tail_keeps_a_zero_uncertainty_object() -> None:
    """ A zero std array stays an uncertainty object, even when the tail is exact. """
    spectrum = Spectrum([500., 505., 510.], [2., 2., 2.], [0., 0., 0.])
    requested = np.array([490., 495., 500., 505., 510., 515., 520.])
    result = spectrum.determine_at_trusted_wavelengths(requested)
    assert result.uncertainty is not None
    assert result.standard_deviation is not None
    np.testing.assert_array_equal(result.standard_deviation, np.zeros(requested.size))


def test_none_std_still_means_no_uncertainty() -> None:
    spectrum = Spectrum([500., 505., 510.], [1., 2., 3.])
    requested = np.array([490., 495., 500., 505., 510., 515., 520.])
    assert spectrum.determine_at_trusted_wavelengths(requested).uncertainty is None


def test_extrapolation_starts_from_the_fitted_edge_level() -> None:
    """ A low last sample must not set the level of the extrapolated tail. """
    nm = np.arange(500., 550., 5.)
    values = np.array([0.5, 1., 1., 1., 1., 1., 1., 1., 1., 0.5])
    spectrum = Spectrum(nm, values)
    requested = np.arange(500, 561, 5, dtype=int)

    result = spectrum.determine_at_trusted_wavelengths(requested)
    extrapolated = result.spectral_dist[result.wavelength_nm > nm[-1]]

    np.testing.assert_allclose(extrapolated, np.ones(extrapolated.size))


def test_extrapolation_fits_the_whole_edge_window() -> None:
    """ An outlier at the edge must not anchor the power-law tail. """
    nm = np.arange(500., 536., 5.)
    values = (nm / 500.) ** -2
    values[-1] = 0.1
    spectrum = Spectrum(nm, values)
    requested = np.arange(500, 561, 5, dtype=int)

    result = spectrum.determine_at_trusted_wavelengths(requested)
    extrapolated = cast(
        npt.NDArray[np.bool_], result.wavelength_nm > nm[-1]
    )
    expected = (result.wavelength_nm[extrapolated] / 500.) ** -2

    np.testing.assert_allclose(result.spectral_dist[extrapolated], expected, rtol=1e-12)
