"""
General low-level numerical and parsing helpers for spectral data.

Includes uniform grids, integration, covariance diagnostics, array shaping,
input parsing, photometric conversions, redshift and string representation.
"""

from collections.abc import Iterable, Mapping, Sequence
from math import ceil, sqrt
from typing import cast, overload

import numpy as np
import numpy.typing as npt

# Relative tolerance for comparing covariance entries with the covariance scale.
# It distinguishes floating-point roundoff from a physically invalid covariance:
# entries much smaller than this fraction of the local variance scale are
# treated as numerical noise. A fixed absolute tolerance would depend on the units
# of the data and would behave differently for small spectra.
COVARIANCE_RTOL = 1e-8

# Speed of light in km/s
c_kms = 299792.458


# --- Grids and integration ---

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
    if grid.size == 0:
        raise ValueError('The requested grid must contain at least one value')
    if not np.all(np.isfinite(grid)):
        raise ValueError('The requested grid must contain only finite values')
    v_min = float(np.min(grid))
    v_max = float(np.max(grid))
    if lower_limit is not None:
        v_min = max(v_min, lower_limit)
    if upper_limit is not None:
        v_max = min(v_max, upper_limit)
    if v_min > v_max:
        raise ValueError(
            f'The requested range is empty after applying the limits [{v_min}, {v_max}]'
        )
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
    if start > end:
        raise ValueError(f'start ({start}) must not exceed end ({end})')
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


# --- Covariance and regularization ---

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


# --- Array shape and spatial reduction ---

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


# --- Input parsing and photometric conversions ---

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


# --- Redshift ---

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


# --- String representation ---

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
