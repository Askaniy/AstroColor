"""
Low-level numerical and parsing helpers for spectral data.

Includes uniform grids, integration, interpolation and extrapolation,
resampling, redshift conversions, and database value parsing.
"""

import heapq
from collections.abc import Iterable, Mapping, Sequence
from math import ceil, sqrt
from typing import Literal, NamedTuple, cast, overload

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

# ------------ Core Section ------------

def get_extremal_grid_endpoints(
    requested_grid: npt.ArrayLike,
    lower_limit: float | None = 0,
    upper_limit: float | None = np.inf
) -> tuple[int | float, int | float]:
    """
    Grid generation pipeline.
    Getting the minimum and maximum values of an untrusted array.

    Args:
    - requested_grid: Array-like object.
    - lower_limit: Minimum clipping threshold.
    - upper_limit: Maximum clipping threshold.

    Returns:
    - Tuple of (v_min, v_max) clamped to [0, upper_limit].
    """
    grid = np.asarray(requested_grid, dtype=np.float64)
    v_min = float(np.min(grid))
    v_max = float(np.max(grid))
    if lower_limit is not None:
        v_min = max(v_min, lower_limit)
    if upper_limit is not None:
        v_max = min(v_max, upper_limit)
    return v_min, v_max

def grid_endpoints_preprocessing(
    start: float,
    end: float,
    step: int
) -> tuple[int, int]:
    """
    Expand [start, end] outward to the enclosing multiples of the grid step (endpoints included).

    Args:
    - start: Start value.
    - end: End value.

    Returns:
    - Tuple of integer values (start, end) on a uniform grid.
    """
    first = int(cast(float, np.floor(start / step) * step))
    last = int(cast(float, np.ceil(end / step) * step))
    return first, last

def uniform_grid(
    start: float,
    end: float,
    step: int,
    dtype: npt.DTypeLike
) -> npt.NDArray[np.integer]:
    """
    Creates a uniform grid array with the points being multiples of the grid step (endpoints included).

    Args:
    - start: Start value.
    - end: End value.

    Returns:
    - Array of integer values on a uniform grid.
    """
    start, end = grid_endpoints_preprocessing(start, end, step)
    return np.arange(start, end + step, step, dtype=dtype)

def integrate(
    array: npt.NDArray[np.floating],
    step: float,
    precisely: bool = False
) -> float | npt.NDArray[np.floating]:
    """
    Integration along the spectral axis.
    Uses the rectangle method by default and the trapezoidal rule in the "precise" mode.

    It is the inaccurate method that is most often used. Not because of speed, but because
    it is equivalent to matrix multiplication, which is used in spectrum reconstruction.
    In practice, the difference between the methods gives an accuracy gain of less than
    one hundredth of a factor.
    """
    if precisely:
        sum = 0.5 * cast(float | npt.NDArray[np.floating], np.sum(array[:-1] + array[1:], axis=0)) # Trapezoidal rule
    else:
        sum = cast(float | npt.NDArray[np.floating], np.sum(array, axis=0)) # rectangle method
    return sum * step

def _spectral_binning_edges(
    nm0: npt.NDArray[np.integer | np.floating],
    nm1: npt.NDArray[np.integer | np.floating],
    step: float,
    nm0_diff: npt.NDArray[np.integer | np.floating]
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.integer], npt.NDArray[np.floating]]:
    """
    Returns the bin edges and their positions inside the input grid.

    `intervals[k]` is the input segment containing edge `k`, and `fractions[k]`
    is its relative position inside that segment. Values outside the input
    range are linearly extrapolated through the first or last segment.
    """
    nm0 = np.asarray(nm0, dtype=np.float64)
    nm1 = np.asarray(nm1, dtype=np.float64)
    nm0_diff = np.asarray(nm0_diff, dtype=np.float64)
    n = nm0.size
    if n < 2:
        raise ValueError('nm0 must contain at least 2 elements for binning')
    if nm0_diff.size != n - 1:
        raise ValueError(
            f'nm0_diff must contain {n - 1} intervals, not {nm0_diff.size}'
        )
    edges = np.empty(nm1.size + 1, dtype=np.float64)
    edges[:-1] = nm1 - 0.5 * step
    edges[-1] = nm1[-1] + 0.5 * step
    # `side='right'` maps an edge exactly on a node to the next segment with a
    # zero fraction, so adjacent bins share the node without counting it twice.
    indices = np.searchsorted(nm0, edges, side='right')
    intervals = np.clip(indices - 1, 0, n - 2)
    fractions = (edges - nm0[intervals]) / nm0_diff[intervals]
    return (
        edges,
        cast(npt.NDArray[np.integer], intervals),
        cast(npt.NDArray[np.floating], fractions),
    )


def _partial_bin_coefficients(
    dx: float,
    step: float,
    start_fraction: float,
    end_fraction: float
) -> tuple[float, float] | None:
    """
    Returns the two endpoint weights for a partially covered input segment.

    The overlap is `[start_fraction, end_fraction]` of a segment with length
    `dx`; the weights are normalized by the output bin width `step`. The
    integral of the linear interpolant over the overlap is a trapezoid, so each
    endpoint receives half of the overlap length plus its triangular part.
    Returns `None` for an empty overlap.
    """
    if end_fraction <= start_fraction:
        return None
    width = dx * (end_fraction - start_fraction)
    return (
        0.5 * width * ((1. - start_fraction) + (1. - end_fraction)) / step,
        0.5 * width * (start_fraction + end_fraction) / step,
    )


def spectral_binning_operator(
    nm0: npt.NDArray[np.integer | np.floating],
    nm1: npt.NDArray[np.integer | np.floating],
    step: float,
    nm0_diff: npt.NDArray[np.integer | np.floating]
) -> csr_matrix:
    """
    Builds the binning operator `A` such that `br1 = A @ br0` as a sparse matrix.

    The operator integrates the piecewise-linear interpolant through the input
    samples over every output bin. Each output bin touches only the input
    segments that cross its two edges, so the operator has O(n + m) non-zero
    elements instead of an `n x n` identity matrix. Empty bins are filled by the
    same interpolant, which makes the operator suitable for dense grids with
    gaps.
    """
    _, intervals, fractions = _spectral_binning_edges(nm0, nm1, step, nm0_diff)
    diffs = np.asarray(nm0_diff, dtype=np.float64)
    output_size = np.asarray(nm1).size
    partial_rows: list[int] = []
    partial_columns: list[int] = []
    partial_values: list[float] = []
    full_intervals: list[npt.NDArray[np.integer]] = []
    full_rows: list[npt.NDArray[np.integer]] = []

    for output_index in range(output_size):
        left_interval = cast(int, intervals[output_index])
        right_interval = cast(int, intervals[output_index + 1])
        left_fraction = cast(float, fractions[output_index])
        right_fraction = cast(float, fractions[output_index + 1])
        partials: tuple[tuple[int, float, float], ...]
        if left_interval == right_interval:
            partials = ((left_interval, left_fraction, right_fraction),)
        else:
            partials = (
                (left_interval, left_fraction, 1.),
                (right_interval, 0., right_fraction),
            )
            if right_interval > left_interval + 1:
                # Perf: fully covered segments are assembled with NumPy slices
                # instead of one Python call per segment.
                interior = np.arange(
                    left_interval + 1, right_interval, dtype=np.intp
                )
                full_intervals.append(interior)
                full_rows.append(
                    np.full(interior.size, output_index, dtype=np.intp)
                )
        for interval, start_fraction, end_fraction in partials:
            coefficients = _partial_bin_coefficients(
                cast(float, diffs[interval]),
                step,
                start_fraction,
                end_fraction,
            )
            if coefficients is None:
                continue
            left_coefficient, right_coefficient = coefficients
            partial_rows.extend((output_index, output_index))
            partial_columns.extend((interval, interval + 1))
            partial_values.extend((left_coefficient, right_coefficient))

    rows = np.asarray(partial_rows, dtype=np.intp)
    columns = np.asarray(partial_columns, dtype=np.intp)
    values = np.asarray(partial_values, dtype=np.float64)
    if full_intervals:
        interior_intervals = np.concatenate(full_intervals)
        interior_rows = np.concatenate(full_rows)
        interior_values = 0.5 * diffs[interior_intervals] / step
        rows = np.concatenate((rows, interior_rows, interior_rows))
        columns = np.concatenate(
            (columns, interior_intervals, interior_intervals + 1)
        )
        values = np.concatenate(
            (values, interior_values, interior_values)
        )
    if values.size == 0:
        return csr_matrix((output_size, diffs.size + 1), dtype=np.float64)
    operator = csr_matrix(
        (values, (rows, columns)),
        shape=(output_size, diffs.size + 1),
    )
    operator.sum_duplicates()
    return operator


def spectral_binning_matrix(
    nm0: npt.NDArray[np.integer | np.floating],
    nm1: npt.NDArray[np.integer | np.floating],
    step: float,
    nm0_diff: npt.NDArray[np.integer | np.floating],
    n: int
) -> npt.NDArray[np.floating]:
    """
    Builds the dense form of `spectral_binning_operator()`: `br1 = A @ br0`.
    The operator does not depend on the spatial axes.

    The operator is assembled directly from input segments, without an
    intermediate `n x n` identity matrix. Use `spectral_binning_operator()`
    when only the action of the operator is needed.
    """
    del n  # kept in the signature for backward compatibility
    return cast(
        npt.NDArray[np.floating],
        spectral_binning_operator(nm0, nm1, step, nm0_diff).toarray(),
    )


def spectral_binning(
    nm0: npt.NDArray[np.integer | np.floating],
    br0: npt.NDArray[np.floating],
    std0: npt.NDArray[np.floating] | None,
    nm1: npt.NDArray[np.integer | np.floating],
    step: float,
    nm0_diff: npt.NDArray[np.integer | np.floating]
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    """
    Bins a spectrum onto a uniform grid using cumulative integrals. O(n + m)
    for values, vectorized, and does not materialize an `n x n` operator.

    The value path integrates the same piecewise-linear interpolant as
    `spectral_binning_operator()`. Empty bins are filled by that interpolant,
    so a dense grid with gaps is supported: a bin inside a gap receives the
    linear bridge between the samples surrounding the gap.

    Standard deviations are propagated through the same linear operator as the
    values, so independent errors are combined by their variances rather than
    by the standard deviations themselves.
    """
    n = cast(int, br0.shape[0])
    spatial_shape = br0.shape[1:]
    _, intervals, fractions = _spectral_binning_edges(nm0, nm1, step, nm0_diff)
    diffs = np.asarray(nm0_diff, dtype=np.float64)
    # Cumulative trapezoidal integral at the input nodes.
    cdf = np.empty((n, *spatial_shape), dtype=np.float64)
    cdf[0] = 0.
    increments = 0.5 * (br0[:-1] + br0[1:])
    increments *= diffs.reshape((-1, *((1,) * len(spatial_shape))))
    _ = np.cumsum(increments, axis=0, out=cdf[1:])
    # CDF is quadratic inside a segment, not linear: evaluate it through the
    # segment-local quadratic to make the value path exact for linear input.
    # Perf: this avoids building the sparse operator when only values are needed.
    extra = (1,) * len(spatial_shape)
    fraction = fractions.reshape((-1, *extra))
    interval_diff = diffs[intervals].reshape((-1, *extra))
    left_values = br0[intervals]
    right_values = br0[intervals + 1]
    edge_cdf = cdf[intervals] + interval_diff * (
        left_values * fraction
        + 0.5 * (right_values - left_values) * fraction**2
    )
    br1 = np.diff(edge_cdf, axis=0) / step
    std1 = None
    if std0 is not None:
        operator = spectral_binning_operator(nm0, nm1, step, nm0_diff)
        variance0 = np.asarray(std0, dtype=np.float64)**2
        variance1 = operator.multiply(operator) @ variance0.reshape(n, -1)
        std1 = cast(
            npt.NDArray[np.floating],
            np.sqrt(np.maximum(variance1, 0)).reshape((np.asarray(nm1).size, *spatial_shape)),
        )
    return br1, std1

def linear_interp(
    x0: npt.NDArray[np.integer | np.floating],
    y0: npt.NDArray[np.floating],
    x1: npt.NDArray[np.integer | np.floating],
    extrap_mode: Literal['linear', 'nearest'] = 'linear'
) -> npt.NDArray[np.floating]:
    """
    Multivariate linear interpolation with optional extrapolation.
    Equivalent to the `np.interp(x1, x0, y0)`, but also works for sets and cubes.
    Allows two extrapolation modes: `linear` and `nearest` (with constant).
    `x0` must be sorted!
    """
    len_x0 = len(x0)
    if len_x0 < 2:
        raise ValueError('x0 must contain at least 2 elements for interpolation')
    idx_all = np.searchsorted(x0, x1, side='right')
    on_right = cast(bool, x1 == x0[-1])
    if np.any(on_right):
        idx_all[on_right] = len_x0 - 1
    interior_mask = (idx_all > 0) & (idx_all < len_x0)
    idx_interior = idx_all[interior_mask]
    extra_dims = (1,) * (y0.ndim - 1)  # empty tuple for 1D y0
    # Interior interpolation
    if np.any(interior_mask):
        x_left = x0[idx_interior - 1]
        y_left = y0[idx_interior - 1]
        delta_x = x0[idx_interior] - x_left
        delta_y = y0[idx_interior] - y_left
        slopes = delta_y / delta_x.reshape(-1, *extra_dims)
        interp_x = x1[interior_mask]
        diff_x = (interp_x - x_left).reshape(-1, *extra_dims)
        interp_y = y_left + slopes * diff_x
    else:
        interp_y = np.empty((0, *y0.shape[1:]))
    if np.all(interior_mask):
        # All points are interior, no extrapolation needed
        return interp_y
    # Prepare output array
    y1 = np.empty((x1.size, *y0.shape[1:]))
    y1[interior_mask] = interp_y
    # Slopes for extrapolation
    slope_L = slope_R = 0.
    if extrap_mode == 'linear':
        slope_L = cast(npt.NDArray[np.floating], (y0[1] - y0[0]) / (x0[1] - x0[0]))
        slope_R = cast(npt.NDArray[np.floating], (y0[-1] - y0[-2]) / (x0[-1] - x0[-2]))
    # Fill extrapolation points
    exterior_mask_L = cast(bool, idx_all == 0)
    exterior_mask_R = cast(bool, idx_all == len_x0)
    y1[exterior_mask_L] = (
        y0[0] + slope_L * cast(npt.NDArray[np.integer | np.floating], x1[exterior_mask_L] - x0[0]).reshape(-1, *extra_dims)
    )
    y1[exterior_mask_R] = (
        y0[-1] + slope_R * cast(npt.NDArray[np.integer | np.floating], x1[exterior_mask_R] - x0[-1]).reshape(-1, *extra_dims)
    )
    return y1

def spatial_downscaling(
    spectral_dist: npt.NDArray[np.floating],
    covariance_matrix: npt.NDArray[np.floating] | None,
    pixels_limit: int
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    """ Brings the spatial resolution of the cube to approximately match the number of pixels """
    # TODO: averaging like in https://stackoverflow.com/questions/10685654/reduce-resolution-of-array-through-summation
    _, x, y = cast(tuple[int, ...], spectral_dist.shape)
    factor = ceil(sqrt(x * y / pixels_limit))
    if covariance_matrix is None:
        return spectral_dist[:,::factor,::factor], None
    else:
        return spectral_dist[:,::factor,::factor], covariance_matrix[:,:,::factor,::factor]


# Relative tolerance for comparing covariance entries with the covariance scale.
# It distinguishes floating-point roundoff from a physically invalid covariance:
# entries much smaller than this fraction of the local variance scale are
# treated as numerical noise. A fixed absolute tolerance would depend on the units
# of the data and would behave differently for small spectra.
COVARIANCE_RTOL = 1e-8


def is_diagonal(
    arr: npt.NDArray[np.floating],
    rtol: float = COVARIANCE_RTOL,
) -> bool:
    """
    Checks if an array is diagonal along the first two axes.

    Off-diagonal elements are compared with the local covariance scale
    `sqrt(|C_ii * C_jj|)`, falling back to the largest diagonal entry when a
    variance is zero. A fixed absolute tolerance would classify matrices whose
    variances are much smaller than one (for example, spectra in physical flux
    units) as diagonal and silently discard real correlations.
    """
    if arr.ndim < 2:
        return False
    axis0 = cast(int, arr.shape[0])
    axis1 = cast(int, arr.shape[1])
    mask = ~np.eye(axis0, axis1, dtype=bool)  # a mask for non-diagonal elements
    off_diagonal = arr[mask]
    if off_diagonal.size == 0:
        return True
    # np.diagonal() puts the diagonal on the last axis, so move it to the front
    # to match the shape of the off-diagonal elements.
    diagonal = np.moveaxis(np.diagonal(arr, axis1=0, axis2=1), -1, 0)
    max_variance = np.max(np.abs(diagonal), axis=0)
    row, col = cast(
        tuple[npt.NDArray[np.integer], npt.NDArray[np.integer]],
        np.nonzero(mask),
    )
    local_scale = np.zeros(off_diagonal.shape, dtype=np.float64)
    diagonal_size = cast(int, diagonal.shape[0])
    within = (row < diagonal_size) & (col < diagonal_size)
    if np.any(within):
        local_scale[within] = np.sqrt(
            np.abs(diagonal[row[within]] * diagonal[col[within]])
        )
    scale = np.where(local_scale > 0, local_scale, max_variance)
    return bool(np.all(np.abs(off_diagonal) <= rtol * scale))

def smoothness_matrix(
    n: int,
    order: int = 1,
    step: int = 1
) -> np.ndarray:
    """
    Generates a smoothness operator matrix of the specified size n.
    Supported options:
    - identity matrix (n x n), for hight restriction
    - first-order difference operator (n-1 x n), for height change restriction
    - second-order difference operator (n-2 x n), for curvature restriction
    """
    if order == 0:
        # Hight restriction
        return np.eye(n, dtype=np.uint8)
    else:
        m = max(0, n - order)
        matrix = np.zeros((m, n), dtype='float64')
        match order:
            # Note: numpy doesn't make it faster
            # tested: diag = np.eye(m, dtype='int8'); L[:,:-1] = diag; L[:,1:] -= diag
            case 1:
                # Height change restriction
                for i in range(m):
                    matrix[i, i] = 1
                    matrix[i, i+1] = -1
                matrix /= step
            case 2:
                # Curvature restriction
                for i in range(m):
                    matrix[i, i] = 1
                    matrix[i, i+1] = -2
                    matrix[i, i+2] = 1
                matrix /= step**2
            case _:
                raise ValueError(f'Order {order} of smoothness matrix is not supported.')
    return matrix

class AgglomeratedGrid(NamedTuple):
    """ A grid after adjacent short segments have been merged. """

    wavelength_nm: npt.NDArray[np.floating]
    spectral_dist: npt.NDArray[np.floating]
    group_mass: npt.NDArray[np.floating]
    merge_matrix: csr_matrix | None


def trapezoid_weights(x: npt.NDArray[np.integer | np.floating]) -> npt.NDArray[np.floating]:
    """ Returns composite-trapezoid quadrature weights for the samples `x`. """
    x_f = np.asarray(x, dtype=np.float64)
    if x_f.size < 2:
        raise ValueError('At least two points are needed for trapezoid weights')
    weights = np.empty(x_f.size, dtype=np.float64)
    weights[0] = 0.5 * (x_f[1] - x_f[0])
    weights[-1] = 0.5 * (x_f[-1] - x_f[-2])
    if x_f.size > 2:
        weights[1:-1] = 0.5 * (x_f[2:] - x_f[:-2])
    return weights


def agglomerate(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    threshold: float,
    with_matrix: bool = True,
) -> AgglomeratedGrid:
    """
    Merges the shortest adjacent pairs until every gap reaches `threshold`,
    or until only two nodes remain.

    A merge preserves the quadrature mass and the first moment of the
    wavelength grid:

        W = w_left + w_right
        x_new = (w_left*x_left + w_right*x_right) / W
        y_new = (w_left*y_left + w_right*y_right) / W

    `x` must be sorted. The merge is defined by wavelengths only, so one
    sparse matrix applies to every spatial pixel:
    `merged_y = merge_matrix @ y`. Each row contains the original quadrature
    weights normalized by the final group weight. The matrix has exactly one
    non-zero per original point.
    """
    if threshold <= 0:
        raise ValueError('Agglomeration threshold must be positive')

    # Work on private copies: x_f is also used as mutable linked-list storage.
    x_f = np.array(x, dtype=np.float64, copy=True)
    y_f = np.array(y, dtype=np.float64, copy=True)
    n = x_f.size
    if n < 2:
        return AgglomeratedGrid(x_f, y_f, np.ones(n), None)

    # Perf: grids without short segments return before the heap and linked-list
    # structures are built; this is the common path for clean loose grids.
    weights = trapezoid_weights(x_f)
    if np.all(np.diff(x_f) >= threshold):
        return AgglomeratedGrid(x_f, y_f, weights, None)

    # Perf: active groups are contiguous intervals of the original samples.
    # Storing their bounds is enough for the merge matrix: the final matrix
    # has exactly n non-zeros, so cube construction does not allocate n x n.
    base_weights = weights.copy() if with_matrix else None
    group_start = np.arange(n)
    group_end = np.arange(n) + 1

    # Perf: a heap finds the shortest gap in O(log n), while the linked arrays
    # make unlinking and neighbor updates O(1). Each heap entry carries the
    # node versions so stale distances are rejected instead of merged.
    previous = np.arange(n) - 1
    following = np.arange(n) + 1
    previous[0] = -1
    following[-1] = -1
    alive = np.ones(n, dtype=bool)
    versions = np.zeros(n, dtype=np.intp)
    remaining = n
    heap: list[tuple[float, int, int, int, int]] = [
        (
            float(cast(float, x_f[index + 1] - x_f[index])),
            index, index + 1, 0, 0,
        )
        for index in range(n - 1)
    ]
    heapq.heapify(heap)

    while heap and remaining > 2:
        distance, left, right, left_version, right_version = heapq.heappop(heap)

        # A node changes only when it absorbs a neighbor. Matching versions
        # and links prove that this entry still describes the current pair.
        if (
            not alive[left]
            or not alive[right]
            or following[left] != right
            or versions[left] != left_version
            or versions[right] != right_version
        ):
            continue
        if distance >= threshold:
            break

        # Merge right into left, preserving quadrature mass and the x centroid.
        left_weight = cast(float, weights[left])
        right_weight = cast(float, weights[right])
        total_weight = left_weight + right_weight
        x_f[left] = (left_weight * x_f[left] + right_weight * x_f[right]) / total_weight
        y_f[left] = (left_weight * y_f[left] + right_weight * y_f[right]) / total_weight
        weights[left] = total_weight

        # The absorbed group extends the left group's contiguous interval.
        group_end[left] = group_end[right]
        versions[left] += 1

        # Unlink right and push the two gaps that now touch left.
        alive[right] = False
        remaining -= 1
        after = int(cast(int, following[right]))
        following[left] = after
        if after != -1:
            previous[after] = left
        before = int(cast(int, previous[left]))
        if before != -1:
            heapq.heappush(heap, (
                float(cast(float, x_f[left] - x_f[before])),
                before, left, versions[before], versions[left],
            ))
        if after != -1:
            heapq.heappush(heap, (
                float(cast(float, x_f[after] - x_f[left])),
                left, after, versions[left], versions[after],
            ))

    keep = np.flatnonzero(alive)

    # Perf: emit one CSR row per merged group, containing only that group's
    # original samples. Memory stays O(n), not O(n^2), even for spectral cubes.
    matrix = None
    if base_weights is not None and keep.size != n:
        lengths = group_end[keep] - group_start[keep]
        group_id = np.repeat(np.arange(keep.size), lengths)
        group_mass = weights[keep]
        data = base_weights / np.asarray(group_mass[group_id], dtype=np.float64)
        matrix = csr_matrix(
            (data, (group_id, np.arange(n))),
            shape=(keep.size, n),
        )

    return AgglomeratedGrid(x_f[keep], y_f[keep], weights[keep], matrix)


def _interpolation_geometry(
    x0: npt.NDArray[np.integer | np.floating],
    x1: npt.NDArray[np.integer | np.floating]
) -> tuple[
    npt.NDArray[np.integer],
    npt.NDArray[np.integer],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.bool_],
]:
    """
    Returns the bracketing segment of every `x1` point and both interpolation
    fractions: linear in `x` and linear in `log(x)`.
    """
    x0_f = np.asarray(x0, dtype=np.float64)
    x1_f = np.atleast_1d(np.asarray(x1, dtype=np.float64))
    n = x0_f.size
    if n < 2:
        raise ValueError('x0 must contain at least 2 elements for interpolation')
    segment = np.searchsorted(x0_f, x1_f, side='right')
    left = np.clip(segment - 1, 0, n - 2)
    right = left + 1
    x_left = x0_f[left]
    x_right = x0_f[right]
    dx = x_right - x_left
    t_linear = np.zeros_like(x1_f, dtype=np.float64)
    _ = np.divide(
        x1_f - x_left,
        dx,
        out=t_linear,
        where=cast(npt.NDArray[np.bool_], dx != 0),
    )
    positive_x = (x_left > 0) & (x_right > 0) & (x1_f > 0)
    safe_x1 = np.where(positive_x, x1_f, 1.)
    safe_left = np.where(positive_x, x_left, 1.)
    safe_right = np.where(positive_x, x_right, 1.)
    d_ln_x = np.log(safe_right) - np.log(safe_left)
    t_log = np.zeros_like(x1_f, dtype=np.float64)
    _ = np.divide(
        np.log(safe_x1) - np.log(safe_left),
        d_ln_x,
        out=t_log,
        where=cast(npt.NDArray[np.bool_], positive_x & (d_ln_x != 0)),
    )
    return left, right, t_linear, t_log, positive_x


def interpolation_weights(
    x0: npt.NDArray[np.integer | np.floating],
    y0: npt.NDArray[np.floating],
    x1: npt.NDArray[np.integer | np.floating]
) -> tuple[
    npt.NDArray[np.integer],
    npt.NDArray[np.integer],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
]:
    """
    Returns the Jacobian of piecewise log-log interpolation.

    For every output point the result contains the two source indices and the
    weights `(1-t)`/`t` in the log domain. The weights also reproduce the
    interpolated value directly: `y = w_left * y0[left] + w_right * y0[right]`.
    This lets values and covariance use exactly the same linearization.

    A segment with non-positive `y` falls back to linear interpolation. An
    exterior point next to a zero or negative corner stays at that corner.
    """
    y0_f = np.asarray(y0, dtype=np.float64)
    left, right, t_linear, t_log, positive_x = _interpolation_geometry(x0, x1)
    extra = (1,) * (y0_f.ndim - 1)
    t_linear_b = t_linear.reshape((-1, *extra))
    t_log_b = t_log.reshape((-1, *extra))
    positive_x_b = positive_x.reshape((-1, *extra))
    y_left = cast(npt.NDArray[np.floating], y0_f[left])
    y_right = cast(npt.NDArray[np.floating], y0_f[right])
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
    x0_f = np.asarray(x0, dtype=np.float64)
    x1_f = np.atleast_1d(np.asarray(x1, dtype=np.float64))
    lower_override = cast(
        npt.NDArray[np.bool_],
        (x1_f < x0_f[0]).reshape((-1, *extra)) & (y_left <= 0),  # pyright: ignore[reportAny]
    )
    upper_override = cast(
        npt.NDArray[np.bool_],
        (x1_f > x0_f[-1]).reshape((-1, *extra)) & (y_right <= 0),  # pyright: ignore[reportAny]
    )
    weight_left = cast(npt.NDArray[np.floating], np.where(lower_override, 1., weight_left))
    weight_right = cast(npt.NDArray[np.floating], np.where(lower_override, 0., weight_right))
    weight_left = cast(npt.NDArray[np.floating], np.where(upper_override, 0., weight_left))
    weight_right = cast(npt.NDArray[np.floating], np.where(upper_override, 1., weight_right))
    return left, right, weight_left, weight_right


def interpolation_values(
    x0: npt.NDArray[np.integer | np.floating],
    y0: npt.NDArray[np.floating],
    x1: npt.NDArray[np.integer | np.floating]
) -> npt.NDArray[np.floating]:
    """
    Returns interpolated values without building the Jacobian.

    Fully positive data use the compact `linear_interp(log x0, log y0, log x1)`
    path. Mixed-sign data fall back to `interpolation_weights()`, where the
    per-pixel linear/log switch is handled.
    """
    x0_f = np.asarray(x0, dtype=np.float64)
    y0_f = np.asarray(y0, dtype=np.float64)
    x1_f = np.atleast_1d(np.asarray(x1, dtype=np.float64))
    if (
        np.all(x0_f > 0)
        and np.all(x1_f > 0)
        and np.all(y0_f > 0)
    ):
        return cast(
            npt.NDArray[np.floating],
            np.exp(linear_interp(np.log(x0_f), np.log(y0_f), np.log(x1_f), extrap_mode='linear')),
        )
    left, right, weight_left, weight_right = interpolation_weights(x0_f, y0_f, x1_f)
    return weight_left * y0_f[left] + weight_right * y0_f[right]


def interpolate(
    x0: npt.NDArray[np.integer | np.floating],
    y0: npt.NDArray[np.floating],
    x1: npt.NDArray[np.integer | np.floating]
) -> npt.NDArray[np.floating]:
    """
    Piecewise linear interpolation in log-log coordinates.

    `y = y0 * (x / x0) ** b` on every segment, so positive data stay positive
    and the shape of a power-law SED is preserved. Values outside `x0` are
    continued through the first or last segment. A segment with non-positive
    `x` or `y` falls back to linear interpolation; an exterior point next to a
    non-positive corner stays at that corner (in particular, zero edges remain
    zero).

    `x0` must be sorted and contain at least two points. Works for 1D, 2D and
    3D brightness arrays; the spectral axis is the first one.
    """
    return interpolation_values(x0, y0, x1)


@overload
def stretch(
    arr: npt.NDArray[np.integer],
    times: int | tuple[int, ...],
    copy: bool = False
) -> npt.NDArray[np.integer]:
    ...

@overload
def stretch(
    arr: npt.NDArray[np.floating],
    times: int | tuple[int, ...],
    copy: bool = False
) -> npt.NDArray[np.floating]:
    ...

@overload
def stretch(
    arr: npt.NDArray[np.integer | np.floating],
    times: int | tuple[int, ...],
    copy: bool = False
) -> npt.NDArray[np.integer | np.floating]:
    ...

def stretch(
    arr: npt.NDArray[np.integer | np.floating],
    times: int | tuple[int, ...],
    copy: bool = False
) -> npt.NDArray[np.integer | np.floating]:
    """
    Adds dimensions to the array at the end and repeats it there.
    Uses broadcast by default for memory-efficiency. Uses np.tile() for copying.
    """
    if isinstance(times, int):
        times = (times,)
    new_axes = len(times) * (np.newaxis,)
    if copy:
        return np.tile(arr[..., *new_axes], (*((1,) * len(arr.shape)), *times))
    else:
        return np.broadcast_to(arr[..., *new_axes], (*arr.shape, *times))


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
            denominator = cast(float, d_ln_x[index]) if d_ln_x[index] != 0. else 1.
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


def _loglog_tail(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    x1: npt.NDArray[np.integer | np.floating],
    side: Literal['left', 'right'],
    with_error: bool = True,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    """
    Continues a positive edge with a robust log-log power law.

    Returns the tail values and, when `with_error` is set, the per-point robust
    slope error. Pixels without a usable positive slope, and non-positive
    edges, keep the local `interpolate()` behavior (constant or linear
    fallback).
    """
    y_f = np.asarray(y, dtype=np.float64)
    x1_f = np.atleast_1d(np.asarray(x1, dtype=np.float64))

    # Use the first or last sample as the power-law anchor.
    edge_index = -1 if side == 'right' else 0
    edge_x = float(np.asarray(x, dtype=np.float64)[edge_index])  # pyright: ignore[reportAny]
    edge_y = cast(npt.NDArray[np.floating], y_f[edge_index])

    # A robust slope is estimated from the edge window. Without a positive
    # anchor or a usable slope, keep the local fallback for the whole tail.
    statistics = _robust_log_slope(x, y_f, side, with_error=with_error)
    if statistics is None or edge_x <= 0:
        return interpolate(x, y_f, x1_f), None
    slope, slope_std = statistics

    # Evaluate the power law only where it is well-defined: positive anchor,
    # finite slope, and positive target wavelength.
    extra = (1,) * (y_f.ndim - 1)
    positive = edge_y > 0
    usable = positive & np.isfinite(slope)
    positive_target = x1_f > 0

    # Perf: when every pixel and target is usable, evaluate the tail directly
    # and skip the per-pixel masks, safe replacements and the local fallback.
    # This is the common positive cube case; the code below is only needed for
    # mixed zero/negative pixels.
    if np.all(usable) and np.all(positive_target):
        delta = cast(
            npt.NDArray[np.floating],
            np.log(x1_f / edge_x).reshape((-1, *extra)),
        )
        with np.errstate(over='ignore', invalid='ignore'):
            values = edge_y * np.exp(slope[np.newaxis, ...] * delta)
        if np.all(np.isfinite(values)):
            if slope_std is None:
                return values, None
            slope_std_b = np.broadcast_to(slope_std[np.newaxis, ...], values.shape)
            return values, slope_std_b

    safe_edge = cast(npt.NDArray[np.floating], np.where(positive, edge_y, 1.))
    safe_slope = cast(npt.NDArray[np.floating], np.where(np.isfinite(slope), slope, 0.))
    safe_x1 = np.where(positive_target, x1_f, edge_x)
    delta = cast(npt.NDArray[np.floating], np.log(safe_x1 / edge_x).reshape((-1, *extra)))
    with np.errstate(over='ignore', invalid='ignore'):
        values = safe_edge * np.exp(safe_slope[np.newaxis, ...] * delta)

    # Overflowed values and non-positive targets are not physical tail points.
    valid = usable[np.newaxis, ...] & positive_target.reshape((-1, *extra))
    valid &= np.isfinite(values)

    # The all-valid case returned through the fast path above, so only invalid
    # pixels need the local interpolation. Computing it on demand avoids a full
    # log-log pass over every tail point (about 13 ms on a 61 x 100 x 100 cube).
    fallback = interpolate(x, y_f, x1_f)
    values = cast(npt.NDArray[np.floating], np.where(valid, values, fallback))
    if slope_std is None:
        return values, None

    # Broadcast the slope error to the output shape; pixels on the fallback
    # path carry no power-law slope error.
    slope_std_b = np.broadcast_to(slope_std[np.newaxis, ...], values.shape)
    slope_std_b = np.where(valid, slope_std_b, np.nan)
    return values, cast(npt.NDArray[np.floating], slope_std_b)


def _extrapolation_std(
    std_edge: npt.NDArray[np.floating],
    y_edge: npt.NDArray[np.floating],
    y_new: npt.NDArray[np.floating],
    x_edge: float,
    x_new: npt.NDArray[np.integer | np.floating],
    slope_std: npt.NDArray[np.floating] | None = None,
) -> npt.NDArray[np.floating]:
    """
    Adds the edge-value and slope terms of the log-log tail uncertainty.

    The edge value contributes `sigma_edge * y_new / y_edge`; an uncertain
    slope adds `y_new * log(x_new/x_edge) * sigma_slope`. A zero edge stays
    exactly zero with zero uncertainty; a non-positive edge is continued as a
    constant and keeps its uncertainty.
    """
    ratio = y_new / np.where(y_edge > 0, y_edge, 1.)
    variance = (std_edge * ratio)**2
    if slope_std is not None:
        extra = (1,) * (y_new.ndim - 1)
        safe_x = np.where(np.asarray(x_new) > 0, x_new, x_edge)
        delta = np.log(safe_x / x_edge).reshape((-1, *extra))
        safe_slope_std = np.where(np.isfinite(slope_std), slope_std, 0.)
        variance += (y_new * delta * safe_slope_std)**2
    result = np.sqrt(variance)
    return np.where(y_edge == 0, 0., result)  # pyright: ignore[reportAny]


@overload
def extrapolating(
    x: npt.NDArray[np.integer],
    y: npt.NDArray[np.floating],
    std: npt.NDArray[np.floating] | None,
    x_arr: npt.NDArray[np.integer | np.floating],
    step: int
) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    ...

@overload
def extrapolating(
    x: npt.NDArray[np.floating],
    y: npt.NDArray[np.floating],
    std: npt.NDArray[np.floating] | None,
    x_arr: npt.NDArray[np.integer | np.floating],
    step: int
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    ...

@overload
def extrapolating(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    std: npt.NDArray[np.floating] | None,
    x_arr: npt.NDArray[np.integer | np.floating],
    step: int
) -> tuple[npt.NDArray[np.integer | np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    ...

def extrapolating(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    std: npt.NDArray[np.floating] | None,
    x_arr: npt.NDArray[np.integer | np.floating],
    step: int
) -> tuple[npt.NDArray[np.integer | np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    """
    Extends a curve to `x_arr` with a log-log power law on each positive
    edge. Only the parts outside the existing grid are added.

    A zero edge pixel stays zero with zero uncertainty (most likely it is a
    filter profile). A non-positive edge is continued as a constant. For a
    positive edge, the tail follows the robust edge slope and its uncertainty
    includes the relative edge error and the slope term.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    spatial_shape = y.shape[1:]  # (,) for 1D; (n,) for 2D; (w, h) for 3D
    x_0 = cast(float, x[0])
    x_1 = cast(float, x[-1])
    x_arr_0 = cast(float, x_arr[0])
    x_arr_1 = cast(float, x_arr[-1])
    if len(x) == 1:  # one point: constant continuation
        x1 = np.arange(min(x_arr_0, x_0), max(x_arr_1, x_0) + step, step, dtype=x.dtype)
        y_edge = cast(npt.NDArray[np.floating], np.asarray(y[0]))  # pyright: ignore[reportAny]
        y1 = np.broadcast_to(y_edge, (x1.size, *spatial_shape)).copy()
        std1 = None
        if std is not None:
            std_edge = cast(npt.NDArray[np.floating], np.asarray(std[0]))  # pyright: ignore[reportAny]
            std1 = np.broadcast_to(std_edge, (x1.size, *spatial_shape)).copy()
            if std1.sum() == 0:
                std1 = None
        return x1, y1, std1
    # Perf: concatenate blocks once instead of repeated np.append copies.
    x_blocks: list[npt.NDArray[np.integer | np.floating]] = []
    y_blocks: list[npt.NDArray[np.floating]] = []
    std_blocks: list[npt.NDArray[np.floating]] = []

    def add_tail(
        side: Literal['left', 'right'],
        x1: npt.NDArray[np.integer | np.floating],
    ) -> None:
        """ Appends one extrapolated edge block and its uncertainty. """
        y1, slope_std = _loglog_tail(x, y, x1, side, with_error=std is not None)
        x_blocks.append(x1)
        y_blocks.append(y1)
        if std is None:
            return
        edge = 0 if side == 'left' else -1
        std_blocks.append(_extrapolation_std(
            cast(npt.NDArray[np.floating], np.asarray(std[edge])),  # pyright: ignore[reportAny]
            cast(npt.NDArray[np.floating], np.asarray(y[edge])),  # pyright: ignore[reportAny]
            y1, x_0 if side == 'left' else x_1, x1, slope_std,
        ))

    if x_0 > x_arr_0:
        # Extrapolation to blue
        x1 = np.arange(x_arr_0, x_0, step, dtype=x.dtype)
        if x1.size:
            add_tail('left', x1)
    x_blocks.append(x)
    y_blocks.append(y)
    if std is not None:
        std_blocks.append(std)
    if x_1 < x_arr_1:
        # Extrapolation to red
        x1 = np.arange(x_1, x_arr_1, step, dtype=x.dtype) + step
        if x1.size:
            add_tail('right', x1)
    x = np.concatenate(x_blocks)
    y = np.concatenate(y_blocks, axis=0)
    if std is not None:
        std = np.concatenate(std_blocks, axis=0)
    if std is not None and std.sum() == 0:
        std = None
    return x, y, std


# ------------ Database Processing Section ------------

def parse_value_std(
    data: float | Sequence[float] | npt.NDArray[np.floating]
) -> tuple[float, float | None]:
    """
    Guarantees the output of the value and its standard deviation.

    Supported input types:
    - value
    - [value, std]
    - [value, +std1, -std2]
    - [value, -std1, +std2]
    """
    if isinstance(data, int | float):
        # no standard deviation
        return float(data), None
    else:
        match len(data):
            case 2:
                # regular standard deviation
                return cast(tuple[float, float], tuple(data))
            case 3:
                # asymmetric standard deviation
                value, std1, std2 = data
                std = 0.5 * (abs(std1) + abs(std2)) # reduced to regular
                return value, std
            case _:
                pass
    raise ValueError(f'Invalid data input: {data}. Must be a numeric value or a [value, std] list.')

def parse_value_std_list(
    arr: Iterable[float | Sequence[float]]
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    """ Splits the values and standard deviations into two arrays """
    values: list[float] = []
    stds: list[float | None] = []
    try:
        arr = np.array(arr, dtype=np.float64) # ValueError here means inhomogeneous shape
    except ValueError:
        # Inhomogeneous standard deviation input
        for data in arr:
            value, _ = parse_value_std(data)
            values.append(value)
        return np.array(values, dtype=np.float64), None
    try:
        # No standard deviation
        if arr.ndim == 0:
            arr = np.atleast_1d(arr)
        elif arr.ndim > 1:
            raise ValueError # means std is there
        return arr, None
    except ValueError:
        # Standard deviations are present
        for data in arr:  # pyright: ignore[reportAny]
            value, std = parse_value_std(cast(Sequence[float], data))
            values.append(value)
            stds.append(std)
        return np.array(values, dtype=np.float64), np.array(stds, dtype=np.float64)

def repeat_if_value(
    data: float | npt.ArrayLike,
    arr_len: int
) -> npt.NDArray[np.floating]:
    """ If the input consists of a single number, stretches to 1D array """
    arr = np.array(data, dtype=np.float64)
    if arr.ndim == 0:
        # A single number
        return np.repeat(arr, arr_len)
    else:
        return arr

def mag2irradiance(
    mag: float | npt.NDArray[np.floating],
    zero_point: float = 1.0
) -> int | float | npt.NDArray[np.floating]:
    """ Converts magnitudes to irradiance (by default in Vega units) """
    return zero_point * 10**(-0.4 * mag)

def std_mag2std_irradiance(
    std_mag: float | npt.NDArray[np.floating],
    irradiance: float | npt.NDArray[np.floating]
) -> int | float | npt.NDArray[np.floating]:
    """
    Converts standard deviation of the magnitude to a irradiance standard deviation.

    The formula is derived from the error propagation equation:
    I(mag) = zero_point ∙ 10^(-0.4 mag)
    std_I² = (d I / d mag)² ∙ std_mag²
    I' = zero_point∙(10^(-0.4 mag))' = zero_point∙10^(-0.4 mag)∙ln(10^(-0.4)) = I∙(-0.4) ln(10)
    std_I = |I'| ∙ std_mag = 0.4 ln(10) ∙ I ∙ std_mag
    """
    return 0.4 * cast(float, np.log(10)) * irradiance * std_mag

def color_index_splitter(
    index: str
) -> tuple[str, str]:
    """
    Dashes in filter names are allowed in the SVO Filter Profile Service.
    This function should fix all or most of the problems caused.
    """
    try:
        filter1, filter2 = index.split('-')
    except ValueError:
        dotpart1, dotpart2, dotpart3 = index.split('.') # one dot per full filter name
        dashpart1, dashpart2 = dotpart2.split('-', 1)
        filter1 = f'{dotpart1}.{dashpart1}'
        filter2 = f'{dashpart2}.{dotpart3}'
    return filter1, filter2

def color_indices_parser(
    indices: Mapping[str, float | Sequence[float]]
) -> tuple[tuple[str, ...], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    """
    Converts color indices to linear brightness, assuming mag=0 in the first filter.

    Each new color index must connect to a previously specified filter, so the
    indices form a tree rooted at the first filter. The output order follows the
    order in which filters are discovered; it is not necessarily sorted by
    wavelength. This can be corrected outside the function by using the filter
    profiles.

    Values are propagated as magnitude differences:

        m_red = m_blue - (blue - red)
        m_blue = m_red + (blue - red)

    For uncertainties, independent per-filter magnitude errors are assumed, so
    the variance of a color index is the sum of the variances of its filters:

        var(blue - red) = var(m_blue) + var(m_red)

    Colors constrain only magnitude differences, so the absolute variance zero
    point is free. On a tree, all solutions form a one-parameter family:

        var(filter) = offset(filter) + sign(filter) * t

    where `sign` alternates between the two sides of the tree. Nonnegativity of
    the variances defines an interval of admissible `t`. The midpoint of this
    interval is chosen: it is the maximin (Chebyshev-center) solution that
    maximizes the smallest per-filter variance. This choice is analytic, avoids
    an arbitrary endpoint (and thus an arbitrary zero uncertainty), and does not
    privilege one filter over another.

    If the admissible interval is empty, the supplied uncertainties cannot be
    produced by independent per-filter errors, and `None` is returned instead
    of uncertainties.
    """
    if not indices:
        raise ValueError('At least one color index is required.')

    first_color_index = next(iter(indices))
    filter0, _ = color_index_splitter(first_color_index)

    # Magnitude calculation and tree construction
    magnitudes: dict[str, float] = {filter0: 0.}  # mag=0 for the first point (arbitrarily)
    edges: list[tuple[str, str, float]] = []
    uncertainty_flag = True
    for key, value in indices.items():
        bluer_filter, redder_filter = color_index_splitter(key)
        mag, color_std = parse_value_std(value)
        if bluer_filter in magnitudes and redder_filter not in magnitudes:
            magnitudes[redder_filter] = magnitudes[bluer_filter] - mag
            parent, child = bluer_filter, redder_filter
        elif redder_filter in magnitudes and bluer_filter not in magnitudes:
            magnitudes[bluer_filter] = magnitudes[redder_filter] + mag
            parent, child = redder_filter, bluer_filter
        elif bluer_filter in magnitudes and redder_filter in magnitudes:
            raise ValueError(
                f'Color index "{key}" closes a cycle; color indices must form a tree.'
            )
        else:
            raise ValueError(
                f'Color index "{key}" is not connected to a previously specified filter.'
            )
        if color_std is None:
            uncertainty_flag = False
        else:
            edges.append((parent, child, color_std**2))

    filter_names = tuple(magnitudes.keys())
    irradiance = cast(
        npt.NDArray[np.floating],
        mag2irradiance(np.array(tuple(magnitudes.values()), dtype=np.float64)),
    )

    # Uncertainty calculation
    std: npt.NDArray[np.floating] | None = None
    if uncertainty_flag:
        # var(filter) = offset + sign * t; the root fixes offset=0, sign=+1.
        offsets: dict[str, float] = {filter0: 0.}
        signs: dict[str, int] = {filter0: 1}
        for parent, child, variance in edges:
            offsets[child] = variance - offsets[parent]
            signs[child] = -signs[parent]

        # Admissible interval from var(filter) >= 0.
        t_min = 0.0
        t_max = np.inf
        for filter_name in filter_names:
            offset = offsets[filter_name]
            if signs[filter_name] > 0:
                t_min = max(t_min, -offset)
            else:
                t_max = min(t_max, offset)

        # Midpoint = maximin solution; tiny overshoots are treated as a single point.
        scale = max(1.0, abs(t_min), abs(t_max))
        if t_min <= t_max + 1e-12 * scale:
            t = 0.5 * (t_min + t_max)
            variance = np.array(
                [offsets[name] + signs[name] * t for name in filter_names],
                dtype=np.float64,
            )
            # Clamp tiny negative values caused by floating-point rounding.
            mag_std = np.sqrt(np.maximum(variance, 0.))
            std = cast(
                npt.NDArray[np.floating],
                std_mag2std_irradiance(mag_std, irradiance),
            )
    return filter_names, irradiance, std



c_kms = 299792.458 # Speed of light in km/s

def cosmological_redshift(
    wave: float | npt.NDArray[np.floating],
    z: float
) -> int | float | npt.NDArray[np.floating]:
    """ Applies the redshift correction to the wavelength array (1+z = λ_obs/λ_emit) """
    return wave / (1 + z)

def calc_redshift_sqrt(
    vel: float
) -> float:
    """ Calculates the redshift from the velocity in km/s """
    v = vel / c_kms
    return cast(float, np.sqrt((1 + v) / (1 - v))) - 1

def calc_redshift_exp(
    vel: float
) -> float:
    """ Calculates the redshift from the velocity in km/s """
    v = vel / c_kms
    return cast(float, np.exp(v)) - 1


# === String representation functions ===

def repr_value(value: float, is_int: bool):
    """ Helper function to format numpy elements for string representation """
    return str(int(value)) if is_int else f'{value:.3f}'

def repr_generator_1D(
    arr: npt.NDArray[np.integer | np.floating]
) -> str:
    """ Generates a string representation for a 1-dimensional array. """
    if arr.ndim != 1:
        raise ValueError(f'The input array must be 1D, not {arr.ndim}D')
    output = ''
    shape = len(arr)
    is_int = np.issubdtype(arr.dtype, np.integer)
    if 1 <= shape <= 3:
        output = ', '.join([repr_value(v, is_int) for v in arr])  # pyright: ignore[reportAny]
    elif shape >= 4:
        first_val = repr_value(cast(float, arr[0]), is_int)
        second_val = repr_value(cast(float, arr[1]), is_int)
        last_val = repr_value(cast(float, arr[-1]), is_int)
        output = f'{first_val}, {second_val}, ..., {last_val}'
    return '[' + output + ']'

def repr_generator_2D(
    arr: npt.NDArray[np.integer | np.floating]
) -> str:
    """ Generates a string representation for a 2-dimensional array. """
    if arr.ndim != 2:
        raise ValueError(f'The input array must be 2D, not {arr.ndim}D')
    shape = cast(int, arr.shape[0])
    output = ''
    if 1 <= shape <= 3:
        output = '\t' + ',\n\t'.join([repr_generator_1D(arr[i,:]) for i in range(shape)])
    elif shape >= 4:
        first_row = repr_generator_1D(arr[0,:])
        second_row = repr_generator_1D(arr[1,:])
        last_row = repr_generator_1D(arr[-1,:])
        output = f'\t{first_row},\n\t{second_row},\n\t...\n\t{last_row}'
    return '[\n' + output + '\n]'

def repr_generator(
    arr: npt.NDArray[np.integer | np.floating]
) -> str:
    """ Generates string representations of arrays for display purposes. """
    match arr.ndim:
        case 1:
            return repr_generator_1D(arr)
        case 2:
            return repr_generator_2D(arr)
        case _:
            return f'[{arr.ndim}-dimensional array]'
