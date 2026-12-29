"""
Piecewise-linear and log-log interpolation of spectral data.
"""

from typing import Literal, cast

import numpy as np
import numpy.typing as npt

from .errors import DuplicateWavelengthsError


def _reject_duplicate_x(x: npt.NDArray[np.integer | np.floating]) -> None:
    """ Rejects duplicate wavelengths before interpolation. """
    duplicates = cast(npt.NDArray[np.bool_], x[1:] == x[:-1])
    if np.any(duplicates):
        raise DuplicateWavelengthsError('interpolation')


def interpolate_linear(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    x_new: npt.ArrayLike,
    extrap_mode: Literal['linear', 'nearest'] = 'linear'
) -> npt.NDArray[np.floating]:
    """
    Multivariate linear interpolation with optional extrapolation.
    Equivalent to the `np.interp(x_new, x, y)`, but also works for sets and cubes.
    Allows two extrapolation modes: `linear` and `nearest` (with constant).
    `x` must be sorted and strictly increasing; duplicate wavelengths are
    rejected because they make the interpolation segment ambiguous.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y)
    x_new = np.atleast_1d(np.asarray(x_new, dtype=np.float64))
    len_x = x.size
    if len_x < 2:
        raise ValueError('x must contain at least 2 elements for interpolation')
    _reject_duplicate_x(x)
    idx_all = np.searchsorted(x, x_new, side='right')
    on_right = cast(bool, x_new == x[-1])
    if np.any(on_right):
        idx_all[on_right] = len_x - 1
    interior_mask = (idx_all > 0) & (idx_all < len_x)
    idx_interior = idx_all[interior_mask]
    extra_dims = (1,) * (y.ndim - 1)  # empty tuple for 1D y
    # Interior interpolation
    if np.any(interior_mask):
        x_left = x[idx_interior - 1]
        y_left = y[idx_interior - 1]
        delta_x = x[idx_interior] - x_left
        delta_y = y[idx_interior] - y_left
        slopes = delta_y / delta_x.reshape(-1, *extra_dims)
        x_interp = x_new[interior_mask]
        diff_x = (x_interp - x_left).reshape(-1, *extra_dims)
        y_interp = y_left + slopes * diff_x
    else:
        y_interp = np.empty((0, *y.shape[1:]))
    if np.all(interior_mask):
        # All points are interior, no extrapolation needed
        return y_interp
    # Prepare output array
    y_new = np.empty((x_new.size, *y.shape[1:]))
    y_new[interior_mask] = y_interp
    # Slopes for extrapolation
    slope_L = slope_R = 0.
    if extrap_mode == 'linear':
        slope_L = cast(npt.NDArray[np.floating], (y[1] - y[0]) / (x[1] - x[0]))
        slope_R = cast(npt.NDArray[np.floating], (y[-1] - y[-2]) / (x[-1] - x[-2]))
    # Fill extrapolation points
    exterior_mask_L = cast(bool, idx_all == 0)
    exterior_mask_R = cast(bool, idx_all == len_x)
    y_new[exterior_mask_L] = (
        y[0] + slope_L * cast(npt.NDArray[np.integer | np.floating], x_new[exterior_mask_L] - x[0]).reshape(-1, *extra_dims)
    )
    y_new[exterior_mask_R] = (
        y[-1] + slope_R * cast(npt.NDArray[np.integer | np.floating], x_new[exterior_mask_R] - x[-1]).reshape(-1, *extra_dims)
    )
    return y_new

def _interpolation_geometry(
    x: npt.NDArray[np.integer | np.floating],
    x_new: npt.NDArray[np.integer | np.floating]
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.integer],
    npt.NDArray[np.integer],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.bool_],
]:
    """
    Returns normalized axes, bracketing segments and both interpolation
    fractions: linear in `x` and linear in `log(x)`.

    The normalized float axes are returned so callers do not repeat the
    `asarray`/`atleast_1d` conversions.
    """
    x_f = np.asarray(x, dtype=np.float64)
    x_new_f = np.atleast_1d(np.asarray(x_new, dtype=np.float64))
    n = x_f.size
    if n < 2:
        raise ValueError('x must contain at least 2 elements for interpolation')
    _reject_duplicate_x(x_f)
    segment = np.searchsorted(x_f, x_new_f, side='right')
    left = np.clip(segment - 1, 0, n - 2)
    right = left + 1
    x_left = x_f[left]
    x_right = x_f[right]
    x_diff = x_right - x_left
    t_linear = np.zeros_like(x_new_f, dtype=np.float64)
    _ = np.divide(
        x_new_f - x_left,
        x_diff,
        out=t_linear,
        where=cast(npt.NDArray[np.bool_], x_diff != 0),
    )
    positive_x = (x_left > 0) & (x_right > 0) & (x_new_f > 0)
    safe_x_new = np.where(positive_x, x_new_f, 1.)
    safe_left = np.where(positive_x, x_left, 1.)
    safe_right = np.where(positive_x, x_right, 1.)
    d_ln_x = np.log(safe_right) - np.log(safe_left)
    t_log = np.zeros_like(x_new_f, dtype=np.float64)
    _ = np.divide(
        np.log(safe_x_new) - np.log(safe_left),
        d_ln_x,
        out=t_log,
        where=cast(npt.NDArray[np.bool_], positive_x & (d_ln_x != 0)),
    )
    return x_f, x_new_f, left, right, t_linear, t_log, positive_x

def interpolation_weights(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    x_new: npt.NDArray[np.integer | np.floating]
) -> tuple[
    npt.NDArray[np.integer],
    npt.NDArray[np.integer],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
]:
    """
    Returns the source indices and interpolation weights for piecewise log-log
    interpolation.

    For every output point the result contains the two source indices and the
    weights `(1-t)`/`t` in the log domain. The weights also reproduce the
    interpolated value directly:
    `y_new = w_left * y[left] + w_right * y[right]`.
    This lets values and covariance use exactly the same linearization.

    A segment with non-positive `y` falls back to linear interpolation. An
    exterior point next to a zero or negative corner stays at that corner.
    `x` must be sorted and strictly increasing; duplicate wavelengths are
    rejected before any index or weight is computed.
    """
    y_f = np.asarray(y, dtype=np.float64)
    x_f, x_new_f, left, right, t_linear, t_log, positive_x = (
        _interpolation_geometry(x, x_new)
    )
    extra = (1,) * (y_f.ndim - 1)
    t_linear_b = t_linear.reshape((-1, *extra))
    t_log_b = t_log.reshape((-1, *extra))
    positive_x_b = positive_x.reshape((-1, *extra))
    y_left = cast(npt.NDArray[np.floating], y_f[left])
    y_right = cast(npt.NDArray[np.floating], y_f[right])
    positive_y = (y_left > 0) & (y_right > 0)
    use_log = positive_x_b & positive_y
    safe_left = np.where(positive_y, y_left, 1.)
    safe_right = np.where(positive_y, y_right, 1.)
    ln_left = np.log(safe_left)
    ln_right = np.log(safe_right)
    value_log = np.exp(ln_left + t_log_b * (ln_right - ln_left))
    weight_left_log = (1. - t_log_b) * value_log / safe_left
    weight_right_log = t_log_b * value_log / safe_right
    weight_left = cast(
        npt.NDArray[np.floating],
        np.where(use_log, weight_left_log, 1. - t_linear_b),
    )
    weight_right = cast(
        npt.NDArray[np.floating],
        np.where(use_log, weight_right_log, t_linear_b),
    )
    # Outside the data, a non-positive corner is a boundary rather than a
    # point to continue linearly; zero filter edges stay zero.
    lower_override = cast(
        npt.NDArray[np.bool_],
        (x_new_f < x_f[0]).reshape((-1, *extra)) & (y_left <= 0),  # pyright: ignore[reportAny]
    )
    upper_override = cast(
        npt.NDArray[np.bool_],
        (x_new_f > x_f[-1]).reshape((-1, *extra)) & (y_right <= 0),  # pyright: ignore[reportAny]
    )
    weight_left = cast(npt.NDArray[np.floating], np.where(lower_override, 1., weight_left))
    weight_right = cast(npt.NDArray[np.floating], np.where(lower_override, 0., weight_right))
    weight_left = cast(npt.NDArray[np.floating], np.where(upper_override, 0., weight_left))
    weight_right = cast(npt.NDArray[np.floating], np.where(upper_override, 1., weight_right))
    return left, right, weight_left, weight_right

def _interpolate_positive(
    x_f: npt.NDArray[np.floating],
    y_f: npt.NDArray[np.floating],
    x_new_f: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """ Interpolates strictly positive data through the compact log-log path. """
    return cast(
        npt.NDArray[np.floating],
        np.exp(
            interpolate_linear(
                np.log(x_f), np.log(y_f), np.log(x_new_f), extrap_mode='linear'
            )
        )
    )


def _interpolate_with_weights(
    x_f: npt.NDArray[np.floating],
    y_f: npt.NDArray[np.floating],
    x_new_f: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """ Interpolates mixed-sign data through explicit per-pixel weights. """
    left, right, weight_left, weight_right = interpolation_weights(x_f, y_f, x_new_f)
    return weight_left * y_f[left] + weight_right * y_f[right]


def interpolate(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    x_new: npt.NDArray[np.integer | np.floating]
) -> npt.NDArray[np.floating]:
    """
    Piecewise linear interpolation in log-log coordinates.

    On every segment `y_new = y_left * (x_new / x_left) ** b`, where `x_left`
    and `y_left` are the left endpoint of the bracketing segment. Positive data
    stay positive and the shape of a power-law SED is preserved. Values outside
    `x` are continued through the first or last segment. A segment with
    non-positive `x` or `y` falls back to linear interpolation; an exterior
    point next to a non-positive corner stays at that corner (in particular,
    zero edges remain zero).

    Fully positive data use the compact `interpolate_linear(log x, log y,
    log x_new)` path and do not materialize the interpolation weights. Mixed-sign
    data use `interpolation_weights()`, where the per-pixel linear/log switch
    is handled, and combine the two source values with the returned weights.
    Both paths share the same piecewise linearization.

    `x` must be sorted, strictly increasing and contain at least two points.
    Duplicate wavelengths are rejected; merge them before interpolation. Works
    for 1D, 2D and 3D brightness arrays; the spectral axis is the first one.
    """
    x_f = np.asarray(x, dtype=np.float64)
    y_f = np.asarray(y, dtype=np.float64)
    x_new_f = np.atleast_1d(np.asarray(x_new, dtype=np.float64))
    if x_f.size < 2:
        raise ValueError('x must contain at least 2 elements for interpolation')
    positive_x = np.min(x_f) > 0 and np.all(x_new_f > 0)
    if not positive_x:
        return _interpolate_with_weights(x_f, y_f, x_new_f)

    # Perf: positive pixel columns use the compact log-log path; non-positive
    # ones need the per-pixel linear/log switch. Splitting columns avoids sending
    # a whole cube through the slower weight path when a single pixel is zero.
    spatial_shape = y_f.shape[1:]
    if not spatial_shape:
        if np.min(y_f) > 0:
            return _interpolate_positive(x_f, y_f, x_new_f)
        return _interpolate_with_weights(x_f, y_f, x_new_f)
    flat = y_f.reshape(cast(int, y_f.shape[0]), -1)
    if flat.shape[1] == 0:
        return _interpolate_positive(x_f, y_f, x_new_f)
    positive_pixels = np.min(flat, axis=0) > 0
    if np.all(positive_pixels):
        return _interpolate_positive(x_f, y_f, x_new_f)
    if not np.any(positive_pixels):
        return _interpolate_with_weights(x_f, y_f, x_new_f)
    result = np.empty((x_new_f.size, flat.shape[1]), dtype=np.float64)
    positive = flat[:, positive_pixels]
    result[:, positive_pixels] = _interpolate_positive(x_f, positive, x_new_f)
    negative = flat[:, ~positive_pixels]
    result[:, ~positive_pixels] = _interpolate_with_weights(
        x_f, negative, x_new_f
    )
    return result.reshape((x_new_f.size, *spatial_shape))
