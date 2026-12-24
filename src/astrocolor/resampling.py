"""
Spectral resampling: flux-conserving binning and adaptive agglomeration.
"""

import heapq
from typing import NamedTuple, cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

from .errors import DuplicateWavelengthsError


def dense_binning_grid(
    x: npt.NDArray[np.integer | np.floating],
    step: int,
) -> npt.NDArray[np.integer]:
    """
    Builds the output grid for dense binning of the input range.

    Candidate bins are centered on multiples of `step`. An edge bin is kept
    only when its overlap with the input range is strictly larger than half
    the bin width; otherwise the grid boundary moves to the next interior bin.
    """
    x_f = np.asarray(x, dtype=np.float64)
    x_min = cast(float, x_f[0])
    x_max = cast(float, x_f[-1])
    half = 0.5 * step
    first = cast(int, np.floor(x_min / step))
    last = cast(int, np.ceil(x_max / step))
    centers = np.arange(first, last + 1, dtype=np.int64) * step
    overlap = (
        np.minimum(centers + half, x_max)
        - np.maximum(centers - half, x_min)
    )
    return cast(npt.NDArray[np.integer], centers[overlap > half])

def _spectral_binning_edges(
    x: npt.NDArray[np.integer | np.floating],
    x_new: npt.NDArray[np.integer | np.floating],
    step: float,
    x_diff: npt.NDArray[np.integer | np.floating]
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.integer],
    npt.NDArray[np.floating],
]:
    """
    Returns the covered bin widths and edge positions in the input grid.

    `intervals[k]` is the input segment containing edge `k`, and `fractions[k]`
    is its relative position inside that segment. Edges are clipped to the
    input range, so missing parts of edge bins are neither extrapolated nor
    counted in their width. `x` must be sorted and strictly increasing;
    duplicate wavelengths are rejected because they create zero-width intervals.
    """
    x = np.asarray(x, dtype=np.float64)
    x_new = np.asarray(x_new, dtype=np.float64)
    x_diff = np.asarray(x_diff, dtype=np.float64)
    n = x.size
    if n < 2:
        raise ValueError('x must contain at least 2 elements for binning')
    if x_diff.size != n - 1:
        raise ValueError(
            f'x_diff must contain {n - 1} intervals, not {x_diff.size}'
        )
    duplicates = cast(npt.NDArray[np.bool_], x[1:] == x[:-1])
    if np.any(duplicates):
        raise DuplicateWavelengthsError('spectral binning')
    edges = np.empty(x_new.size + 1, dtype=np.float64)
    edges[:-1] = x_new - 0.5 * step
    edges[-1] = x_new[-1] + 0.5 * step
    _ = np.clip(edges, cast(float, x[0]), cast(float, x[-1]), out=edges)
    widths = np.diff(edges)
    # `side='right'` maps an edge exactly on a node to the next segment with a
    # zero fraction, so adjacent bins share the node without counting it twice.
    indices = np.searchsorted(x, edges, side='right')
    intervals = np.clip(indices - 1, 0, n - 2)
    fractions = (edges - x[intervals]) / x_diff[intervals]
    return (
        cast(npt.NDArray[np.floating], widths),
        cast(npt.NDArray[np.integer], intervals),
        cast(npt.NDArray[np.floating], fractions),
    )

def _partial_bin_coefficients(
    x_diff: float,
    bin_width: float,
    start_fraction: float,
    end_fraction: float
) -> tuple[float, float] | None:
    """
    Returns the two endpoint weights for a partially covered input segment.

    The overlap is `[start_fraction, end_fraction]` of a segment with length
    `x_diff`; the weights are normalized by the covered output bin width
    `bin_width`. The integral of the linear interpolant over the overlap is a
    trapezoid, so each endpoint receives half of the overlap length plus its
    triangular part. Returns `None` for an empty overlap.
    """
    if end_fraction <= start_fraction:
        return None
    width = x_diff * (end_fraction - start_fraction)
    return (
        0.5 * width * ((1. - start_fraction) + (1. - end_fraction)) / bin_width,
        0.5 * width * (start_fraction + end_fraction) / bin_width,
    )

def spectral_binning_operator(
    x: npt.NDArray[np.integer | np.floating],
    x_new: npt.NDArray[np.integer | np.floating],
    step: float,
    x_diff: npt.NDArray[np.integer | np.floating]
) -> csr_matrix:
    """
    Builds the binning operator `A` such that `y_new = A @ y` as a sparse matrix.

    The operator integrates the piecewise-linear interpolant through the input
    samples over every output bin. Edge bins are clipped to the input range and
    normalized by their covered width, so missing edge parts are not
    extrapolated. Each output bin touches only the input segments that cross its
    two edges, so the operator has O(n + m) non-zero elements instead of an
    `n x n` identity matrix. Empty bins inside gaps are filled by the same
    interpolant, which makes the operator suitable for dense grids with gaps.
    """
    widths, intervals, fractions = _spectral_binning_edges(
        x, x_new, step, x_diff
    )
    x_diff_f = np.asarray(x_diff, dtype=np.float64)
    width_f = np.asarray(widths, dtype=np.float64)
    output_size = np.asarray(x_new).size
    partial_rows: list[int] = []
    partial_columns: list[int] = []
    partial_values: list[float] = []
    full_intervals: list[npt.NDArray[np.integer]] = []
    full_rows: list[npt.NDArray[np.integer]] = []

    for output_index in range(output_size):
        bin_width = cast(float, width_f[output_index])
        if bin_width <= 0.:
            continue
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
                cast(float, x_diff_f[interval]),
                bin_width,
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
        interior_values = (
            0.5 * x_diff_f[interior_intervals] / width_f[interior_rows]
        )
        rows = np.concatenate((rows, interior_rows, interior_rows))
        columns = np.concatenate(
            (columns, interior_intervals, interior_intervals + 1)
        )
        values = np.concatenate(
            (values, interior_values, interior_values)
        )
    if values.size == 0:
        return csr_matrix((output_size, x_diff_f.size + 1), dtype=np.float64)
    operator = csr_matrix(
        (values, (rows, columns)),
        shape=(output_size, x_diff_f.size + 1),
    )
    operator.sum_duplicates()
    return operator

def spectral_binning_matrix(
    x: npt.NDArray[np.integer | np.floating],
    x_new: npt.NDArray[np.integer | np.floating],
    step: float,
    x_diff: npt.NDArray[np.integer | np.floating]
) -> npt.NDArray[np.floating]:
    """
    Builds the dense form of `spectral_binning_operator()`: `y_new = A @ y`.
    The operator does not depend on the spatial axes.

    The operator is assembled directly from input segments, without an
    intermediate `n x n` identity matrix. Use `spectral_binning_operator()`
    when only the action of the operator is needed.
    """
    return cast(
        npt.NDArray[np.floating],
        spectral_binning_operator(x, x_new, step, x_diff).toarray(),
    )

def spectral_binning(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    y_std: npt.NDArray[np.floating] | None,
    x_new: npt.NDArray[np.integer | np.floating],
    step: float,
    x_diff: npt.NDArray[np.integer | np.floating]
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    """
    Bins a spectrum onto a uniform grid using cumulative integrals. O(n + m)
    for values, vectorized, and does not materialize an `n x n` operator.

    The value path integrates the same piecewise-linear interpolant as
    `spectral_binning_operator()`. Edge bins are clipped to the input range and
    normalized by their covered width, so missing edge parts are not
    extrapolated. Empty bins inside gaps are filled by that interpolant, so a
    dense grid with gaps is supported: a bin inside a gap receives the linear
    bridge between the samples surrounding the gap.

    Standard deviations are propagated through the same linear operator as the
    values, so independent errors are combined by their variances rather than
    by the standard deviations themselves.
    """
    n = cast(int, y.shape[0])
    spatial_shape = y.shape[1:]
    widths, intervals, fractions = _spectral_binning_edges(
        x, x_new, step, x_diff
    )
    x_diff_f = np.asarray(x_diff, dtype=np.float64)
    # Cumulative trapezoidal integral at the input nodes.
    cdf = np.empty((n, *spatial_shape), dtype=np.float64)
    cdf[0] = 0.
    increments = 0.5 * (y[:-1] + y[1:])
    increments *= x_diff_f.reshape((-1, *((1,) * len(spatial_shape))))
    _ = np.cumsum(increments, axis=0, out=cdf[1:])
    # CDF is quadratic inside a segment, not linear: evaluate it through the
    # segment-local quadratic to make the value path exact for linear input.
    # Perf: this avoids building the sparse operator when only values are needed.
    extra = (1,) * len(spatial_shape)
    fraction = fractions.reshape((-1, *extra))
    interval_diff = x_diff_f[intervals].reshape((-1, *extra))
    left_values = y[intervals]
    right_values = y[intervals + 1]
    edge_cdf = cdf[intervals] + interval_diff * (
        left_values * fraction
        + 0.5 * (right_values - left_values) * fraction**2
    )
    bin_widths = np.asarray(widths).reshape((-1, *extra))
    y_new = np.divide(
        np.diff(edge_cdf, axis=0),
        bin_widths,
        out=np.zeros_like(edge_cdf[:-1]),
        where=bin_widths > 0.,
    )
    y_std_new = None
    if y_std is not None:
        operator = spectral_binning_operator(x, x_new, step, x_diff)
        y_std_sq = np.asarray(y_std, dtype=np.float64)**2
        y_std_new_sq = operator.multiply(operator) @ y_std_sq.reshape(n, -1)
        y_std_new = cast(
            npt.NDArray[np.floating],
            np.sqrt(np.maximum(y_std_new_sq, 0)).reshape((np.asarray(x_new).size, *spatial_shape)),
        )
    return y_new, y_std_new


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

    When no merge occurs, `spectral_dist` may be a view of `y`; callers must
    not mutate it through the returned object.
    """
    if threshold <= 0:
        raise ValueError('Agglomeration threshold must be positive')

    # Perf: the wavelength copy is small and x_f is also used as mutable
    # linked-list storage. The brightness copy is deferred until a merge is
    # actually needed, so the common already-clean path does not duplicate a
    # whole cube.
    x_f = np.array(x, dtype=np.float64, copy=True)
    y_f = np.asarray(y, dtype=np.float64)
    n = x_f.size
    if n < 2:
        return AgglomeratedGrid(x_f, np.array(y_f, copy=True), np.ones(n), None)

    # Perf: grids without short segments return before the heap, linked-list
    # structures and the brightness copy; this is the common path for clean
    # loose grids. `spectral_dist` may be a view of the input in this case.
    weights = trapezoid_weights(x_f)
    if np.all(np.diff(x_f) >= threshold):
        return AgglomeratedGrid(x_f, y_f, weights, None)
    y_f = np.array(y_f, copy=True)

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
