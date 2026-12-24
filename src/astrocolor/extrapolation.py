"""
Robust log-log extrapolation of spectral edges.
"""

from math import inf, isfinite
from typing import Literal, cast, overload

import numpy as np
import numpy.typing as npt

from .config import Config
from .interpolation import interpolate

SlopeBounds = tuple[float, float]


def _validate_slope_bounds(
    slope_bounds: SlopeBounds | None,
) -> SlopeBounds | None:
    """
    Validate and normalize optional physical bounds for a log-log slope.

    `-inf` as the minimum leaves the lower side unbounded and `+inf` as the
    maximum leaves the upper side unbounded. A fully unbounded pair
    `(-inf, inf)` normalizes to `None`, so clipping can be skipped entirely.
    """
    if slope_bounds is None:
        return None
    try:
        lower, upper = slope_bounds
        lower_f = float(lower)
        upper_f = float(upper)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f'invalid slope_bounds: {slope_bounds!r}; expected a (min, max) pair'
        ) from error
    if (
        (not isfinite(lower_f) and lower_f != -inf)
        or (not isfinite(upper_f) and upper_f != inf)
        or lower_f > upper_f
    ):
        raise ValueError(
            f'invalid slope_bounds: {slope_bounds!r}; expected min <= max with only outer -inf/+inf allowed'
        )
    if lower_f == -inf and upper_f == inf:
        return None
    return lower_f, upper_f


def _median_ignoring_nan(
    sorted_values: npt.NDArray[np.floating],
    count: npt.NDArray[np.integer],
) -> npt.NDArray[np.floating]:
    """
    Returns the median of each column of `sorted_values`.

    Invalid entries are `nan`, which `np.sort()` places at the end, so the
    first `count` entries of every column are the valid ones. Taking the two
    middle values directly avoids the masked-array machinery of
    `np.ma.median()`; the result is the same even-count average.
    """
    lower = np.maximum((count - 1) // 2, 0)
    upper = np.maximum(count // 2, 0)
    lower_values = cast(
        npt.NDArray[np.floating],
        np.take_along_axis(sorted_values, lower[np.newaxis, ...], axis=0)[0],
    )
    upper_values = cast(
        npt.NDArray[np.floating],
        np.take_along_axis(sorted_values, upper[np.newaxis, ...], axis=0)[0],
    )
    median = 0.5 * (lower_values + upper_values)
    return cast(npt.NDArray[np.floating], np.where(count > 0, median, np.nan))

def _median_all_valid(
    values: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """
    Returns the median along axis 0 of an all-valid `values` array.

    Perf: `ndarray.partition()` selects the middle value in place, avoiding the
    copy and full sort of `np.median()`. Together with the vectorized pairwise
    slopes this keeps the whole estimator around 5 ms per 61 x 100 x 100 cube
    tail instead of the tens of milliseconds spent in masked-array sorting.
    """
    count = cast(int, values.shape[0])
    lower = (count - 1) // 2
    upper = count // 2
    if lower == upper:
        _ = values.partition(upper, axis=0)
        return cast(npt.NDArray[np.floating], values[upper]).copy()
    _ = values.partition([lower, upper], axis=0)
    return cast(npt.NDArray[np.floating], 0.5 * (values[lower] + values[upper]))

def _robust_log_slope(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    side: Literal['left', 'right'],
    window: int = 7,
    with_error: bool = True,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating] | None] | None:
    """
    Returns the median pairwise log-log slope and, optionally, its robust
    standard error.

    The median of all pairwise slopes makes one noisy or nearly coincident
    pair harmless while keeping the slope tied to the overall edge trend.
    The slope has one value per spatial pixel and is `nan` where no positive
    pair exists. The error is omitted when the caller does not need it, which
    skips the second median pass.
    """
    x_f = np.asarray(x, dtype=np.float64)
    y_f = np.asarray(y, dtype=np.float64)
    size = min(window, x_f.size)
    if size < 2:
        return None
    if side == 'left':
        x_edge = x_f[:size]
        y_edge = y_f[:size]
    else:
        x_edge = x_f[-size:]
        y_edge = y_f[-size:]
    positive_x = x_edge > 0
    if not np.any(positive_x):
        return None
    ln_x = np.log(np.where(positive_x, x_edge, 1.))
    first, second = np.triu_indices(size, 1)
    pair_count = first.size
    spatial_shape = y_f.shape[1:]
    d_ln_x = cast(npt.NDArray[np.floating], ln_x[second] - ln_x[first])
    positive_y = y_edge > 0
    ln_y = np.log(np.where(positive_y, y_edge, 1.))
    slopes = np.empty((pair_count, *spatial_shape), dtype=np.float64)

    # Perf: fill the at most 21 pair columns with contiguous views instead of
    # fancy-indexing all pairs at once. The common cube edge is entirely
    # positive, so validity masks are skipped and the median is selected in
    # place.
    if (
        np.all(positive_y)
        and np.all(positive_x)
        and np.all(cast(npt.NDArray[np.bool_], d_ln_x != 0))
    ):
        count = pair_count
        for index in range(pair_count):
            denominator = cast(float, d_ln_x[index])
            slopes[index] = (ln_y[second[index]] - ln_y[first[index]]) / denominator
        median = _median_all_valid(slopes)
        if not with_error:
            return median, None
        deviations = np.abs(slopes - median[np.newaxis, ...])
        mad = _median_all_valid(deviations)
    else:
        valid = np.empty((pair_count, *spatial_shape), dtype=bool)
        for index in range(pair_count):
            denominator = cast(float, d_ln_x[index])
            pair_valid = (
                positive_y[first[index]]
                & positive_y[second[index]]
                & positive_x[first[index]]
                & positive_x[second[index]]
                & (denominator != 0.)
            )
            valid[index] = pair_valid
            safe_denominator = denominator if denominator != 0. else 1.
            slopes[index] = np.where(
                pair_valid,
                (ln_y[second[index]] - ln_y[first[index]]) / safe_denominator,
                np.nan,
            )
        count = np.sum(valid, axis=0)
        sorted_slopes = np.sort(slopes, axis=0)
        median = _median_ignoring_nan(sorted_slopes, count)
        if not with_error:
            return median, None
        sorted_deviation = np.sort(
            np.abs(sorted_slopes - median[np.newaxis, ...]), axis=0
        )
        mad = _median_ignoring_nan(sorted_deviation, count)

    # For normal data sigma ~= 1.4826*MAD and the median standard error is
    # ~= 1.253*sigma/sqrt(n), hence ~= 1.858*MAD/sqrt(n).
    slope_std = 1.858 * mad / np.sqrt(np.maximum(count, 1))
    slope_std = np.where(count > 1, slope_std, np.nan)
    return (
        median,
        cast(npt.NDArray[np.floating], slope_std),
    )

def _power_law_tail(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    x_new: npt.NDArray[np.integer | np.floating],
    side: Literal['left', 'right'],
    with_error: bool = True,
    resolved_slope_bounds: SlopeBounds | None = None,
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating] | None,
    npt.NDArray[np.floating],
]:
    """
    Continues a positive edge with a robust log-log line fitted to the edge
    window.

    Returns the tail values, the optional per-point robust slope error, and the
    fitted line evaluated at the data edge. A positive edge without a usable
    positive slope pair continues as a constant at its raw edge value.
    Non-positive edges keep the local `interpolate()` behavior (constant or
    linear fallback) and their raw edge value. `resolved_slope_bounds` must
    already be validated and clips the fitted slope without changing either
    fallback. The slope error is still measured around the unclipped median:
    the bounds are a physical prior on the point estimate, not a replacement
    for the robust estimator's uncertainty.
    """
    y_f = np.asarray(y, dtype=np.float64)
    x_new_f = np.atleast_1d(np.asarray(x_new, dtype=np.float64))

    edge_index = -1 if side == 'right' else 0
    edge_x = float(np.asarray(x, dtype=np.float64)[edge_index])  # pyright: ignore[reportAny]
    edge_y = cast(npt.NDArray[np.floating], y_f[edge_index])

    # Perf: a non-positive anchor or a tail without any positive edge pixel
    # cannot use the power law, so skip the robust slope estimate entirely.
    # This is a common case for filter profiles.
    if edge_x <= 0 or not np.any(edge_y > 0):
        return interpolate(x, y_f, x_new_f), None, edge_y
    statistics = _robust_log_slope(x, y_f, side, with_error=with_error)
    if statistics is None:
        return interpolate(x, y_f, x_new_f), None, edge_y
    slope, slope_std = statistics
    if resolved_slope_bounds is not None:
        # Prior on the point estimate only: slope_std keeps describing the
        # unclipped robust estimator around its measured median.
        slope = np.clip(slope, *resolved_slope_bounds)
    positive = edge_y > 0
    has_slope = np.isfinite(slope)

    # Anchor the tail at the robust level of the edge window instead of the
    # last sample, so one outlying point cannot set the whole tail.
    extra = (1,) * (y_f.ndim - 1)
    size = min(7, len(x))
    if side == 'left':
        x_window = np.asarray(x, dtype=np.float64)[:size]
        y_window = y_f[:size]
    else:
        x_window = np.asarray(x, dtype=np.float64)[-size:]
        y_window = y_f[-size:]
    positive_window = (y_window > 0) & (x_window > 0).reshape((-1, *extra))
    if np.all(positive_window) and np.all(has_slope):
        # The median commutes with the monotonic log, so the linear median
        # gives the same line as the median log-value without logging the
        # whole window. The copy keeps the partition from touching the input.
        y_level = _median_all_valid(y_window.copy())
        log_x_level = float(cast(float, np.median(np.log(x_window))))
        log_ratio = cast(
            npt.NDArray[np.floating],
            slope * (np.log(edge_x) - log_x_level),
        )
        model_edge = y_level * np.exp(log_ratio)
    else:
        with np.errstate(over='ignore', invalid='ignore'):
            edge_ratio = (edge_x / x_window).reshape((-1, *extra))
            adjusted = y_window * edge_ratio ** slope[np.newaxis, ...]
        adjusted = np.where(positive_window, adjusted, np.nan)
        count = np.sum(positive_window, axis=0)
        model_edge = _median_ignoring_nan(np.sort(adjusted, axis=0), count)
    # Without a usable slope, keep the raw edge level.
    model_edge = cast(
        npt.NDArray[np.floating],
        np.where(
            positive & has_slope & np.isfinite(model_edge) & (model_edge > 0),
            model_edge,
            edge_y,
        ),
    )
    effective_slope = cast(
        npt.NDArray[np.floating],
        np.where(has_slope, slope, 0.),
    )
    usable = positive & (model_edge > 0)
    positive_target = x_new_f > 0

    # Perf: when every pixel and target is usable, evaluate the tail directly
    # and skip the per-pixel masks, safe replacements and the local fallback.
    # This is the common positive cube case; the code below is only needed for
    # mixed zero/negative pixels.
    if np.all(usable) and np.all(positive_target):
        delta = cast(
            npt.NDArray[np.floating],
            np.log(x_new_f / edge_x).reshape((-1, *extra)),
        )
        with np.errstate(over='ignore', invalid='ignore'):
            values = model_edge[np.newaxis, ...] * np.exp(effective_slope[np.newaxis, ...] * delta)
        if np.all(np.isfinite(values)):
            if slope_std is None:
                return values, None, model_edge
            slope_std_b = np.broadcast_to(slope_std[np.newaxis, ...], values.shape)
            return values, slope_std_b, model_edge

    safe_edge = cast(npt.NDArray[np.floating], np.where(positive, model_edge, 1.))
    safe_x_new = np.where(positive_target, x_new_f, edge_x)
    delta = cast(npt.NDArray[np.floating], np.log(safe_x_new / edge_x).reshape((-1, *extra)))
    with np.errstate(over='ignore', invalid='ignore'):
        values = safe_edge * np.exp(effective_slope[np.newaxis, ...] * delta)

    # Overflowed values and non-positive targets are not physical tail points.
    valid = usable[np.newaxis, ...] & positive_target.reshape((-1, *extra))
    valid &= np.isfinite(values)

    # Perf: the all-valid case returned through the fast path above, so only
    # rows with at least one invalid pixel need the local interpolation.
    # Computing it on demand avoids a full log-log pass over every tail point
    # (about 13 ms on a 61 x 100 x 100 cube).
    invalid = ~valid
    spatial_axes = tuple(range(1, invalid.ndim))
    if spatial_axes:
        invalid_rows = np.flatnonzero(np.any(invalid, axis=spatial_axes))
    else:
        invalid_rows = np.flatnonzero(invalid)
    if invalid_rows.size:
        fallback = interpolate(x, y_f, x_new_f[invalid_rows])
        values[invalid_rows] = np.where(
            invalid[invalid_rows], fallback, values[invalid_rows]
        )
    if slope_std is None:
        return values, None, model_edge

    # Broadcast the slope error to the output shape; pixels on the fallback
    # path carry no power-law slope error.
    slope_std_b = np.broadcast_to(slope_std[np.newaxis, ...], values.shape)
    slope_std_b = np.where(valid, slope_std_b, np.nan)
    return values, cast(npt.NDArray[np.floating], slope_std_b), model_edge

def _extrapolation_std(
    y_std_edge: npt.NDArray[np.floating],
    y_edge: npt.NDArray[np.floating],
    y_new: npt.NDArray[np.floating],
    x_edge: float,
    x_new: npt.NDArray[np.integer | np.floating],
    slope_std: npt.NDArray[np.floating] | None = None,
) -> npt.NDArray[np.floating]:
    """
    Adds the edge-value and slope terms of the log-log tail uncertainty.

    The edge value contributes `sigma_edge * y_new / y_edge`; an uncertain
    slope adds `y_new * log(x_new/x_edge) * sigma_slope`. `y_edge` is the
    fitted edge value for a power-law tail and the raw edge for a fallback. The
    slope term is model uncertainty: it is independent of `y_std_edge` and is
    not masked by a zero measurement error. A zero edge stays exactly zero with
    zero uncertainty; a non-positive edge is continued as a constant and keeps
    its uncertainty.
    """
    positive_edge = y_edge > 0
    ratio = np.ones_like(y_new, dtype=np.float64)
    _ = np.divide(y_new, y_edge, out=ratio, where=positive_edge)
    variance = (y_std_edge * ratio)**2
    if slope_std is not None:
        extra = (1,) * (y_new.ndim - 1)
        safe_x = np.where(np.asarray(x_new) > 0, x_new, x_edge)
        delta = np.log(safe_x / x_edge).reshape((-1, *extra))
        safe_slope_std = np.where(np.isfinite(slope_std), slope_std, 0.)
        slope_variance = (y_new * delta * safe_slope_std)**2
        variance += np.where(positive_edge, slope_variance, 0.)
    result = np.sqrt(variance)
    return np.where(y_edge == 0, 0., result)  # pyright: ignore[reportAny]


@overload
def extrapolate(
    x: npt.NDArray[np.integer],
    y: npt.NDArray[np.floating],
    y_std: npt.NDArray[np.floating] | None,
    x_new: npt.NDArray[np.integer | np.floating],
    step: int,
    *,
    slope_bounds: SlopeBounds | None = None
) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    ...

@overload
def extrapolate(
    x: npt.NDArray[np.floating],
    y: npt.NDArray[np.floating],
    y_std: npt.NDArray[np.floating] | None,
    x_new: npt.NDArray[np.integer | np.floating],
    step: int,
    *,
    slope_bounds: SlopeBounds | None = None
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    ...

@overload
def extrapolate(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    y_std: npt.NDArray[np.floating] | None,
    x_new: npt.NDArray[np.integer | np.floating],
    step: int,
    *,
    slope_bounds: SlopeBounds | None = None
) -> tuple[npt.NDArray[np.integer | np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    ...

def extrapolate(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    y_std: npt.NDArray[np.floating] | None,
    x_new: npt.NDArray[np.integer | np.floating],
    step: int,
    *,
    slope_bounds: SlopeBounds | None = None
) -> tuple[npt.NDArray[np.integer | np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    """
    Extends a curve to cover `x_new` with a log-log power law on each positive
    edge. The result is the union of the original grid and the requested range;
    only the parts outside the existing grid are synthesized. A single input
    point is continued as a constant.

    A zero edge pixel stays zero with zero uncertainty (most likely it is a
    filter profile). A non-positive edge keeps the local `interpolate()`
    fallback. For a positive edge, the tail follows a robust log-log line
    fitted to the edge window and its uncertainty includes the relative edge
    error and the slope term. The line is evaluated at the data edge, so one
    outlying edge sample does not set the starting level of the tail.

    A positive edge without a usable positive slope pair is continued as a
    constant at the edge value.

    The slope term is a model uncertainty of the power-law tail, not a
    measurement error: it is added even when the input standard deviation is
    zero. A zero `y_std` array therefore stays a valid `Uncertainty` object; it
    is never silently replaced with `None`. Only an input `y_std` of `None`
    means that no uncertainty is tracked at all.

    `slope_bounds` optionally clips the robust log-log edge slope to a
    `(minimum, maximum)` range. `None` (the default) uses the process-wide
    `Config.extrapolation_slope_bounds` setting; a tuple overrides it for this
    call. The endpoints may be infinite: a `-inf` minimum or `+inf` maximum
    leaves that side unbounded, so `(-inf, inf)` explicitly disables bounds
    for a call even when `Config.extrapolation_slope_bounds` is set. Bounds
    clip only the fitted slope and do not change the fallback for an edge
    without a usable positive slope. They act as a physical prior on the point
    estimate: the reported slope uncertainty remains that of the unclipped
    estimator.

    Bounds target noisy positive edges where a slope is estimated: on a 5 nm
    grid the optical samples differ by only about 1% in wavelength, so low-SNR
    or background-subtracted data can produce extreme pairwise slopes. They are
    most useful for dark-field and weak-source cubes (for example `(-5., 10.)`
    for optical data); smooth high-SNR spectra and exact power laws rarely
    reach the bounds, so the default `None` is usually sufficient. A positive
    edge without a usable positive slope pair already falls back to a constant
    and is unaffected by the bounds.
    """
    resolved_bounds = _validate_slope_bounds(
        Config.extrapolation_slope_bounds if slope_bounds is None else slope_bounds
    )
    x = np.asarray(x)
    y = np.asarray(y)
    spatial_shape = y.shape[1:]  # (,) for 1D; (n,) for 2D; (w, h) for 3D
    x_first = cast(float, x[0])
    x_last = cast(float, x[-1])
    x_new_first = cast(float, x_new[0])
    x_new_last = cast(float, x_new[-1])
    if len(x) == 1:  # one point: constant continuation
        x_tail = np.arange(min(x_new_first, x_first), max(x_new_last, x_first) + step, step, dtype=x.dtype)
        y_edge = cast(npt.NDArray[np.floating], np.asarray(y[0]))  # pyright: ignore[reportAny]
        y_tail = np.broadcast_to(y_edge, (x_tail.size, *spatial_shape)).copy()
        y_std_tail = None
        if y_std is not None:
            y_std_edge = cast(npt.NDArray[np.floating], np.asarray(y_std[0]))  # pyright: ignore[reportAny]
            y_std_tail = np.broadcast_to(y_std_edge, (x_tail.size, *spatial_shape)).copy()
        return x_tail, y_tail, y_std_tail
    # Perf: concatenate blocks once instead of repeated np.append copies.
    x_blocks: list[npt.NDArray[np.integer | np.floating]] = []
    y_blocks: list[npt.NDArray[np.floating]] = []
    y_std_blocks: list[npt.NDArray[np.floating]] = []

    def add_tail(
        side: Literal['left', 'right'],
        x_tail: npt.NDArray[np.integer | np.floating],
    ) -> None:
        """ Appends one extrapolated edge block and its uncertainty. """
        y_tail, slope_std, model_edge = _power_law_tail(
            x, y, x_tail, side,
            with_error=y_std is not None,
            resolved_slope_bounds=resolved_bounds,
        )
        x_blocks.append(x_tail)
        y_blocks.append(y_tail)
        if y_std is None:
            return
        edge = 0 if side == 'left' else -1
        y_std_blocks.append(_extrapolation_std(
            cast(npt.NDArray[np.floating], np.asarray(y_std[edge])),  # pyright: ignore[reportAny]
            model_edge,
            y_tail, x_first if side == 'left' else x_last, x_tail, slope_std,
        ))

    if x_first > x_new_first:
        # Extrapolation to blue
        x_tail = np.arange(x_new_first, x_first, step, dtype=x.dtype)
        if x_tail.size:
            add_tail('left', x_tail)
    x_blocks.append(x)
    y_blocks.append(y)
    if y_std is not None:
        y_std_blocks.append(y_std)
    if x_last < x_new_last:
        # Extrapolation to red
        x_tail = np.arange(x_last, x_new_last, step, dtype=x.dtype) + step
        if x_tail.size:
            add_tail('right', x_tail)
    x_out = np.concatenate(x_blocks)
    y_out = np.concatenate(y_blocks, axis=0)
    y_std_out = None
    if y_std is not None:
        y_std_out = np.concatenate(y_std_blocks, axis=0)
    return x_out, y_out, y_std_out
