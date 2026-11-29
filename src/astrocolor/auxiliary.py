"""
Low-level numerical and parsing helpers for spectral data.

Includes uniform grids, integration, interpolation and extrapolation,
resampling, redshift conversions, and database value parsing.
"""

from collections.abc import Iterable, Mapping, Sequence
from math import ceil, sqrt
from typing import Literal, cast, overload

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

from .errors import UnsupportedDimensionError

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

def is_smooth(array: npt.NDArray[np.floating]) -> bool:
    """ Checks that the second derivative keeps a constant sign, a simple smoothness criterion. """
    diff2 = np.diff(np.diff(array, axis=0), axis=0)
    return bool(np.all(diff2 <= 0) | np.all(diff2 >= 0))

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
    # zero fraction, matching `linear_interp()`.
    indices = np.searchsorted(nm0, edges, side='right')
    intervals = np.clip(indices - 1, 0, n - 2)
    fractions = (edges - nm0[intervals]) / nm0_diff[intervals]
    return (
        edges,
        cast(npt.NDArray[np.integer], intervals),
        cast(npt.NDArray[np.floating], fractions),
    )


def spectral_binning_operator(
    nm0: npt.NDArray[np.integer | np.floating],
    nm1: npt.NDArray[np.integer | np.floating],
    step: float,
    nm0_diff: npt.NDArray[np.integer | np.floating]
) -> csr_matrix:
    """
    Builds the binning operator `A` such that `br1 = A @ br0` as a sparse matrix.

    Each output bin touches only the input segments that cross its two edges,
    so the operator has O(n + m) non-zero elements instead of an `n x n`
    identity matrix. This is the fast path used for dense non-uniform grids.
    """
    _, intervals, fractions = _spectral_binning_edges(nm0, nm1, step, nm0_diff)
    diffs = np.asarray(nm0_diff, dtype=np.float64)
    output_size = np.asarray(nm1).size
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for output_index in range(output_size):
        left_interval = cast(int, intervals[output_index])
        right_interval = cast(int, intervals[output_index + 1])
        left_fraction = cast(float, fractions[output_index])
        right_fraction = cast(float, fractions[output_index + 1])
        if left_interval == right_interval:
            contributions: tuple[tuple[int, float], ...] = (
                (left_interval, right_fraction - left_fraction),
            )
        else:
            contributions = (
                (left_interval, 1. - left_fraction),
                *((interval, 1.) for interval in range(left_interval + 1, right_interval)),
                (right_interval, right_fraction),
            )
        for interval, weight in contributions:
            if weight == 0.:
                continue
            coefficient = 0.5 * cast(float, diffs[interval]) * weight / step
            rows.extend((output_index, output_index))
            columns.extend((interval, interval + 1))
            values.extend((coefficient, coefficient))
    if not values:
        return csr_matrix((output_size, diffs.size + 1), dtype=np.float64)
    return csr_matrix(
        (np.asarray(values, dtype=np.float64), (rows, columns)),
        shape=(output_size, diffs.size + 1),
    )


def spectral_binning_matrix(
    nm0: npt.NDArray[np.integer | np.floating],
    nm1: npt.NDArray[np.integer | np.floating],
    step: float,
    nm0_diff: npt.NDArray[np.integer | np.floating],
    n: int
) -> npt.NDArray[np.floating]:
    """
    Builds the linear operator of the cumulative-integral binning:
    `br1 = A @ br0`. The operator does not depend on the spatial axes.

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
    Cumulative-integral binning method for a uniform grid. O(n + m) for values,
    vectorized, and does not materialize an `n x n` operator.
    Requires at least one measurement per bin; otherwise use `spectral_downscaling()`.

    Standard deviations are propagated through the same linear operator as the
    values, so independent errors are combined by their variances rather than
    by the standard deviations themselves.
    """
    n = cast(int, br0.shape[0])
    spatial_shape = br0.shape[1:]
    edges, _, _ = _spectral_binning_edges(nm0, nm1, step, nm0_diff)
    diffs = np.asarray(nm0_diff, dtype=np.float64)
    # Cumulative trapezoidal integral at the input nodes.
    cdf = np.empty((n, *spatial_shape), dtype=np.float64)
    cdf[0] = 0.
    increments = 0.5 * (br0[:-1] + br0[1:])
    increments *= diffs.reshape((-1, *((1,) * len(spatial_shape))))
    _ = np.cumsum(increments, axis=0, out=cdf[1:])
    edge_cdf = linear_interp(nm0, cdf, edges, extrap_mode='linear')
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

fwhm_factor = cast(float, np.sqrt(8 * cast(float, np.log(2))))

def gaussian_width(
    current_resolution: npt.NDArray[np.floating],
    target_resolution: float
) -> npt.NDArray[np.floating]:
    return np.sqrt(np.abs(target_resolution**2 - current_resolution**2)) / fwhm_factor

def gaussian_convolution(
    nm0: npt.NDArray[np.integer | np.floating],
    br0: npt.NDArray[np.floating],
    nm1: npt.NDArray[np.integer | np.floating],
    step: float
) -> npt.NDArray[np.floating]:
    """
    Applies Gaussian convolution to a non-uniform sparse mesh. Eliminates holes and noise from spectral axis.

    Args
    - nm0: original spectral axis
    - br0: original spectrum
    - nm1: required uniform grid
    - step: standard deviation of the Gaussian
    """
    factor = -0.5 / step**2 # Gaussian exponent multiplier
    br1 = np.empty_like(nm1, dtype=br0.dtype)
    for i in range(len(nm1)):
        br0_convolved = br0 * np.exp(factor * (nm0 - cast(float, nm1[i]))**2)
        br1[i] = np.average(br0, weights=br0_convolved)
    return br1

def spectral_downscaling(
    nm0: npt.NDArray[np.integer | np.floating],
    br0: npt.NDArray[np.floating],
    std0: npt.NDArray[np.floating] | None,
    nm1: npt.NDArray[np.integer],
    step: float
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    """
    Returns spectrum brightness values with decreased resolution.
    Incoming graphs or point clouds may have gaps and areas of varying resolution.

    Args
    - nm0: original spectral axis
    - br0: original spectrum, spectral set or spectral cube
    - std0: their standard deviations
    - nm1: required uniform grid
    - step: resolution of the required uniform grid

    It is known that the Gaussian standard deviation, without any assumptions, must correspond to the grid step.
    Knowing the required "blur" and the local "blur", the missing degree of "blur" can be calculated from
    the error propagation equation.

    The idea is inspired by https://gist.github.com/keflavich/37a2705fb4add9a2491caf2dfa195efd
    """
    cube_flag = br0.ndim == 3 # spectral cube processing
    finite = np.isfinite(br0)
    nm0 = nm0[finite]
    br0 = br0[finite]
    if std0 is not None:
        std0 = std0[finite]
    if br0.size and br0.min() < 0:
        br0 = np.clip(br0, cast(float, np.nextafter(0, 1)), None) # strange NumPy errors with weights without it
    # Obtaining a graph of standard deviations for a Gaussian
    nm_diff = np.diff(nm0)
    nm_mid = (nm0[1:] + nm0[:-1]) * 0.5
    # Calculates the continuous (smoothed by gaussian) density of the original spectral grid
    std_local = gaussian_width(gaussian_convolution(nm_mid, nm_diff, nm1, step*2), step) # missing "blur"
    # Gaussian exponent multipliers (0.001 is a small value to prevent zero division error like with 203 Pompeja)
    factors = -0.5 / np.clip(std_local, 0.001, None)**2
    # Convolution with Gaussian of variable standard deviation
    br1 = np.empty_like(nm1, dtype=br0.dtype)
    if cube_flag:
        br1 = stretch(br1, br0.shape[1:3])
    if std0 is None:
        std1 = None
        uncertainty_weights = np.ones_like(nm0)
    else:
        std1 = np.empty_like(br1)
        uncertainty_weights = std0**(-2)
    for i in range(len(nm1)):
        # Variable convolution kernel
        gaussian_weights = np.exp(cast(float, factors[i]) * (nm0 - cast(float, nm1[i]))**2)
        weights = uncertainty_weights * gaussian_weights
        if cube_flag:
            weights = stretch(weights, br0.shape[1:3])
        try:
            br1[i] = np.average(br0, weights=weights, axis=0)
            if std1 is not None:
                # Assumed formula, not proved (Problem 3)
                std1[i] = np.sum(weights, axis=0)**(-0.5)
                # If we had normal binning (on a limited interval), the formula would be
                # np.sum(uncertainty_weights[i])**(-0.5),
                # and at the limit, it would give σ1 = σ0 / sqrt(N)
                # Taking advantage of the fact that gaussian_weights take values from 1
                # at the center to 0 at infinity, I use them for summation of uncertainty_weights
        except ZeroDivisionError:
            br1[i] = np.average(br0, axis=0)
            if std1 is not None:
                std1[i] = 0
    return br1, std1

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

def subdivide2x(
    array0: npt.NDArray[np.integer | np.floating]
) -> npt.NDArray[np.floating]:
    """ Expands the array along the first axis by half """
    new_length = 2 * cast(int, array0.shape[0]) - 1
    new_dtype = np.float64 if np.issubdtype(array0.dtype, np.integer) else array0.dtype
    match array0.ndim:
        case 1:
            array1 = np.empty(new_length, dtype=new_dtype)
        case 2: # spectral set processing
            array1 = np.empty((new_length, array0.shape[1]), dtype=new_dtype)
        case 3: # spectral cube processing
            array1 = np.empty((new_length, array0.shape[1], array0.shape[2]), dtype=new_dtype)
        case _:
            raise UnsupportedDimensionError(array0.ndim)
    array1[0::2] = array0.astype(new_dtype)
    array1[1::2] = (array0[:-1] + array0[1:]) * 0.5
    return array1

def custom_interp(
    array0: npt.NDArray[np.floating],
    k: int = 16
) -> npt.NDArray[np.floating]:
    """
    Returns curve or cube values with twice the resolution. Can be used in a loop.
    Optimal in terms of speed to quality ratio: around 2 times faster than splines in scipy.

    Args:
    - `array0` (NDArray): values to be interpolated in shape (2, N)
    - `k` (int): lower -> more chaotic, higher -> more linear, best results around 10-20
    """
    array1 = subdivide2x(array0)
    match array0.ndim:
        case 1:
            zero = np.zeros((1,))
        case 2: # spectral set processing
            zero = np.zeros((1, array0.shape[1]))
        case 3: # spectral cube processing
            zero = np.zeros((1, array0.shape[1], array0.shape[2]))
        case _:
            raise UnsupportedDimensionError(array0.ndim)
    delta_left = np.concatenate((zero, array0[1:-1] - array0[:-2]))
    delta_right = np.concatenate((array0[2:] - array0[1:-1], zero))
    array1[1::2] += (delta_left - delta_right) / k
    return array1

def interpolate(
    x0: npt.NDArray[np.integer | np.floating],
    y0: npt.NDArray[np.floating],
    x1: npt.NDArray[np.integer | np.floating],
    step: float
) -> npt.NDArray[np.floating]:
    """
    Returns interpolated `y0` values on a uniform grid `x0`. Uses enhanced linear interpolation.
    Combination of `custom_interp` (which returns an uneven mesh) and linear interpolation after it.
    The chaotic-linearity parameter increases with each iteration to reduce the disadvantages of custom_interp.
    """
    for i in range(int(cast(float, np.log2(cast(float, np.diff(x0).max()) / step)))):
        x0 = subdivide2x(x0)
        y0 = custom_interp(y0, k=11+i)
    return linear_interp(x0, y0, x1)


def interpolation_matrix(
    x0: npt.NDArray[np.integer | np.floating],
    x1: npt.NDArray[np.integer | np.floating],
    step: float
) -> npt.NDArray[np.floating]:
    """
    Returns the linear operator `A` such that `interpolate(x0, y0, x1, step)`
    is equal to `A @ y0` for one-dimensional `y0`.
    """
    n = len(x0)
    return interpolate(x0, np.eye(n, dtype=np.float64), x1, step)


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


def custom_extrap(
    grid: npt.NDArray[np.integer | np.floating],
    derivative: float | npt.NDArray[np.floating],
    corner_x: float,
    corner_y: npt.NDArray[np.floating]
) -> npt.NDArray[np.floating]:
    """
    Returns an intuitive continuation of the function on the grid using information about the last point.
    Extrapolation bases on function f(x) = exp( (1-x²)/2 ): f' has extrema of ±1 in (-1, 1) and (1, 1).
    Therefore, it scales to complement the spectrum more easily than similar functions.
    """
    grid = np.asarray(grid)
    corner_y = np.asarray(corner_y)
    if np.all(derivative == 0): # extrapolation by constant
        return np.broadcast_to(
            corner_y[np.newaxis, ...],
            (grid.size, *corner_y.shape),
        ).copy()
    else:
        grid = stretch(grid, corner_y.shape)
        # In-place kernel: for 2D/3D data `result` is large, and the equivalent
        # one-liner would allocate several full-sized temporaries.
        # Microbenchmark on a (100, 100) corner: ~2.3 ms -> ~2.0 ms.
        result = np.abs(derivative) * (grid - corner_x)
        result /= corner_y
        result -= np.sign(derivative)
        result = np.square(result, out=result)
        result *= -0.5
        result += 0.5
        result = np.exp(result, out=result)
        result *= corner_y
        return result

def extrap_std(
    corner_y: float | npt.NDArray[np.floating],
    x_arr: npt.NDArray[np.integer | np.floating]
) -> npt.NDArray[np.floating]:
    """ The exponential growth of uncertainty is completely arbitrary and needs to be investigated """
    return np.multiply.outer(0.05 * (1.01**x_arr - 1), corner_y)


weights_center_of_mass = 1 - 1 / cast(float, np.sqrt(2))

@overload
def extrapolating(
    x: npt.NDArray[np.integer],
    y: npt.NDArray[np.floating],
    std: npt.NDArray[np.floating] | None,
    x_arr: npt.NDArray[np.integer | np.floating],
    step: int,
    avg_steps: int = 20
) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    ...

@overload
def extrapolating(
    x: npt.NDArray[np.floating],
    y: npt.NDArray[np.floating],
    std: npt.NDArray[np.floating] | None,
    x_arr: npt.NDArray[np.integer | np.floating],
    step: int,
    avg_steps: int = 20
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    ...

@overload
def extrapolating(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    std: npt.NDArray[np.floating] | None,
    x_arr: npt.NDArray[np.integer | np.floating],
    step: int,
    avg_steps: int = 20
) -> tuple[npt.NDArray[np.integer | np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    ...

def extrapolating(
    x: npt.NDArray[np.integer | np.floating],
    y: npt.NDArray[np.floating],
    std: npt.NDArray[np.floating] | None,
    x_arr: npt.NDArray[np.integer | np.floating],
    step: int,
    avg_steps: int = 20
) -> tuple[npt.NDArray[np.integer | np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    """
    Defines a (multi-dimensional) curve an intuitive continuation on the `x_arr`, if needed.
    `avg_steps` is a number of corner curve points to be averaged if the curve is not smooth.
    Averaging weights on this range grow linearly closer to the edge (from 0 to 1).
    A zero corner pixel is not extrapolated: independently of the other pixels, it
    stays zero (most likely it is a filter profile) with zero uncertainty.
    The exponential growth of uncertainty is completely arbitrary and needs to be investigated.
    """
    spatial_shape = y.shape[1:] # (,) for 1D; (n,) for 2D; (w, h) for 3D
    std_left = std_right = 0.
    if std is not None:
        std_left = cast(npt.NDArray[np.floating], std[0])
        std_right = cast(npt.NDArray[np.floating], std[-1])
    x_0 = cast(float, x[0])
    x_1 = cast(float, x[-1])
    y_0 = cast(npt.NDArray[np.floating], y[0])
    y_1 = cast(npt.NDArray[np.floating], y[-1])
    x_arr_0 = cast(float, x_arr[0])
    x_arr_1 = cast(float, x_arr[-1])
    if len(x) == 1: # filling with equal-energy spectrum
        x1 = np.arange(min(x_arr_0, x_0), max(x_arr_1, x_0) + step, step)
        y1 = np.moveaxis(stretch(cast(npt.NDArray[np.floating], y[0]), x1.size), -1, 0)
        if std is not None:
            std = extrap_std(cast(npt.NDArray[np.floating], std[0]), np.abs(x1 - x_0))
        x = x1
        y = y1
    else:
        # Perf: concatenate blocks once instead of repeated np.append copies.
        # Extrapolating a 61 x 100 x 100 cube: 19.05 -> 6.47 ms.
        x_blocks: list[npt.NDArray[np.integer | np.floating]] = []
        y_blocks: list[npt.NDArray[np.floating]] = []
        std_blocks: list[npt.NDArray[np.floating]] = []
        if x_0 > x_arr_0:
            # Extrapolation to blue
            std1 = np.empty(0)
            x1 = np.arange(x_arr_0, x_0, step)
            zero_corner = cast(npt.NDArray[np.bool_], y_0 == 0)
            if zero_corner.all():
                # Corner point is zero -> no extrapolation needed: most likely it's a filter profile
                y1 = np.zeros((x1.size, *spatial_shape))
                if std is not None:
                    std1 = np.zeros((x1.size, *spatial_shape))
            else:
                y_arr = y[:avg_steps]
                if is_smooth(y_arr):
                    diff = cast(npt.NDArray[np.floating], y[1] - y_0)
                    corner_y = y_0
                else:
                    # Linear weights. Could be more complicated, but there is no need
                    avg_weights = stretch(np.arange(-avg_steps, 0)[avg_steps-y_arr.shape[0]:], spatial_shape)
                    diff = np.average(np.diff(y_arr, axis=0), weights=avg_weights[:-1], axis=0)
                    corner_y = np.average(y_arr, weights=avg_weights, axis=0) - diff * avg_steps * weights_center_of_mass
                # Zero corner pixels would divide by zero in the kernel. Extrapolate
                # them from a dummy corner and mask the result afterwards, so a mixed
                # set or cube has no NaN and no raw RuntimeWarning.
                safe_corner_y = np.where(zero_corner, 1., corner_y)
                y1 = custom_extrap(x1, diff/step, x_0, safe_corner_y)
                if zero_corner.any():
                    y1[..., zero_corner] = 0.
                if std is not None:
                    std1 = std_left + extrap_std(corner_y, np.arange(x_0-x_arr_0, 0, -step) - step)
                    if zero_corner.any():
                        std1 = np.where(zero_corner, 0., std1)
            x_blocks.append(x1)
            y_blocks.append(y1)
            if std is not None:
                std_blocks.append(std1)
        x_blocks.append(x)
        y_blocks.append(y)
        if std is not None:
            std_blocks.append(std)
        if x_1 < x_arr_1:
            # Extrapolation to red
            std1 = np.empty(0)
            x1 = np.arange(x_1, x_arr_1, step) + step
            zero_corner = cast(npt.NDArray[np.bool_], y_1 == 0)
            if zero_corner.all():
                # Corner point is zero -> no extrapolation needed: most likely it's a filter profile
                y1 = np.zeros((x1.size, *spatial_shape))
                if std is not None:
                    std1 = np.zeros((x1.size, *spatial_shape))
            else:
                y_arr = y[-avg_steps:]
                if is_smooth(y_arr):
                    diff = cast(npt.NDArray[np.floating], y_1 - y[-2])
                    corner_y = y_1
                else:
                    avg_weights = stretch(np.arange(avg_steps)[:y_arr.shape[0]] + 1, spatial_shape)
                    diff = np.average(np.diff(y_arr, axis=0), weights=avg_weights[1:], axis=0)
                    corner_y = np.average(y_arr, weights=avg_weights, axis=0) + diff * avg_steps * weights_center_of_mass
                safe_corner_y = np.where(zero_corner, 1., corner_y)
                y1 = custom_extrap(x1, diff/step, x_1, safe_corner_y)
                if zero_corner.any():
                    y1[..., zero_corner] = 0.
                if std is not None:
                    std1 = std_right + extrap_std(corner_y, np.arange(0, x_arr_1-x_1, step))
                    if zero_corner.any():
                        std1 = np.where(zero_corner, 0., std1)
            x_blocks.append(x1)
            y_blocks.append(y1)
            if std is not None:
                std_blocks.append(std1)
        if len(x_blocks) > 1:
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
