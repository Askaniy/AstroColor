"""
Tests for robust log-log extrapolation.
"""

from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import pytest

from astrocolor import SpectralSet, Spectrum
from astrocolor.extrapolation import (
    _extrapolation_std,  # pyright: ignore[reportPrivateUsage]
    _robust_log_slope,  # pyright: ignore[reportPrivateUsage]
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
