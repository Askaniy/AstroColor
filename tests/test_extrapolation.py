"""
Tests for robust log-log extrapolation.
"""

from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import pytest

from astrocolor.extrapolation import _robust_log_slope  # pyright: ignore[reportPrivateUsage]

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
