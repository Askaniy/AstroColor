"""
Synthetic photometry, spectrometry and photometric scaling.

`get_photometry()` integrates (photo)spectral data through filters and returns
a value with its 1σ uncertainty (or a photospectral object for a filter set),
`get_spectrometry()` reconstructs or resamples spectra, and
`scale_to_match_value()` applies a brightness constraint at a filter or
wavelength.
"""

from collections.abc import Sequence
from copy import copy, deepcopy
from typing import Literal, cast, overload

import numpy as np
import numpy.typing as npt

from astrocolor.errors import (
    InconsistentAxesError,
    InsufficientOverlapError,
    NegativeStandardDeviationError,
    UnsupportedDimensionError,
    low_overlap_warning,
)

from .auxiliary import parse_value_std
from .filter_objects import Filter, FilterObject, FilterSet
from .photospectral_objects import (
    PhotospectralCube,
    PhotospectralObject,
    PhotospectralSet,
    Photospectrum,
)
from .physical_models import PhysicalModel
from .spectral_objects import SpectralCube, SpectralObject, SpectralSet, Spectrum
from .uncertainty import Uncertainty

# How to handle a requested spectral range that is not covered by the source data.
# `warn` extrapolates and emits `LowOverlapWarning`, `error` raises
# `InsufficientOverlapError`, and `extrapolate` does the same silently.
OverlapPolicy = Literal['warn', 'error', 'extrapolate']
_OVERLAP_POLICIES: tuple[OverlapPolicy, ...] = ('warn', 'error', 'extrapolate')

# Fraction of the requested interval (spectrometry) or transmission integral
# (photometry) that may fall outside the source data before the overlap policy
# reacts. Zero edges of filter profiles are already excluded by the
# transmission weighting, so this tolerance covers genuinely missing support.
_OVERLAP_TOLERANCE = 0.01


def _validate_overlap(overlap: str) -> None:
    """ Rejects an unknown overlap policy before any data work starts. """
    if overlap not in _OVERLAP_POLICIES:
        choices = ', '.join(repr(policy) for policy in _OVERLAP_POLICIES)
        raise ValueError(f'overlap must be one of {choices}, not {overlap!r}')


def _source_bounds(
    target: SpectralObject | PhotospectralObject,
) -> tuple[float, float]:
    """ Returns the first and last source wavelengths. """
    wavelengths = (
        target.filter_set.wavelength_nm
        if isinstance(target, PhotospectralObject)
        else target.wavelength_nm
    )
    return float(cast(int, wavelengths[0])), float(cast(int, wavelengths[-1]))


def _interval_coverage(
    target: SpectralObject,
    requested_min: float,
    requested_max: float,
) -> float:
    """
    Returns the fraction of the requested wavelength interval that is defined
    in the source data, from 0 to 1.
    """
    source_min, source_max = _source_bounds(target)
    width = requested_max - requested_min
    if width <= 0:
        return 1.0 if source_min <= requested_min <= source_max else 0.0
    covered = min(requested_max, source_max) - max(requested_min, source_min)
    return max(0.0, covered) / width


def _filter_names(bandpass: FilterSet) -> list[object]:
    """ Returns one name per band, falling back to positional labels. """
    return [
        name if (name := bandpass._name_at(index)) is not None else f'band {index}'  # pyright: ignore[reportPrivateUsage]
        for index in range(len(bandpass))
    ]


def _band_coverages(
    target: SpectralObject | PhotospectralObject,
    bandpass: Filter | FilterSet,
) -> list[tuple[object, float]]:
    """
    Returns the transmission-weighted coverage of every band by the source
    data, with the band name.

    Coverage is measured from the transmission profile itself, not from the
    filter grid: the zero edges of a normalized profile carry no weight and
    must not count as missing data. Absolute weights also keep the metric
    meaningful for profiles with negative values.

    For photospectral data the source is the support of the input filter set,
    not a continuous range: reconstruction cannot recover a band that lies in a
    gap between the input filters.
    """
    if isinstance(target, PhotospectralObject):
        filter_set = target.filter_set
        profiles: npt.NDArray[np.floating] = filter_set.spectral_dist
        support = np.any(profiles, axis=1)
        inside = np.isin(bandpass.wavelength_nm, filter_set.wavelength_nm[support])
    else:
        source_min, source_max = _source_bounds(target)
        inside = (bandpass.wavelength_nm >= source_min) & (
            bandpass.wavelength_nm <= source_max
        )
    if isinstance(bandpass, Filter):
        weights = cast(
            npt.NDArray[np.floating],
            np.abs(bandpass.spectral_dist.reshape(1, -1)),
        )
        names: list[object] = [
            bandpass.name if bandpass.name is not None else 'band 0'
        ]
    else:
        weights = cast(npt.NDArray[np.floating], np.abs(bandpass.spectral_dist.T))
        names = _filter_names(bandpass)
    totals = weights.sum(axis=1)
    # A zero-total profile is a stub or another degenerate result. It carries
    # no transmission weight, so treat it as covered instead of dividing by zero.
    fractions = np.ones_like(totals)
    nonzero = cast(npt.NDArray[np.bool_], totals != 0)
    _ = np.divide(
        weights[:, inside].sum(axis=1), totals, out=fractions, where=nonzero
    )
    return [
        (names[index], float(cast(float, fractions[index])))
        for index in range(len(names))
    ]


def _report_overlap(
    coverage: float,
    subject: str,
    target: SpectralObject | PhotospectralObject,
    overlap: OverlapPolicy,
    also: str = '',
    source: str | None = None,
) -> None:
    """ Raises or warns according to the configured overlap policy. """
    source_min, source_max = _source_bounds(target)
    if overlap == 'error':
        raise InsufficientOverlapError(
            coverage, source_min, source_max, subject, target.name, also,
            source=source,
        )
    low_overlap_warning(
        coverage, source_min, source_max, subject, target.name, also,
        source=source,
    )


def _check_spectrometry_overlap(
    target: SpectralObject | PhotospectralObject | PhysicalModel,
    requested_min: float,
    requested_max: float,
    overlap: OverlapPolicy,
) -> None:
    """
    Checks that the requested interval is defined in the source data.

    Analytic physical models are defined everywhere, filter profiles are
    extended with zeros by design, and photospectral data are reconstructed
    rather than extrapolated on the chosen grid, so none of them has a coverage
    limit here. `_check_photometry_overlap()` checks photospectral output bands
    against the input filter support separately.
    """
    if overlap == 'extrapolate' or isinstance(
        target, (FilterObject, PhotospectralObject, PhysicalModel)
    ):
        return
    coverage = _interval_coverage(target, requested_min, requested_max)
    if coverage >= 1. - _OVERLAP_TOLERANCE:
        return
    subject = f'the requested grid {requested_min:.0f}..{requested_max:.0f} nm'
    _report_overlap(coverage, subject, target, overlap)


def _check_photometry_overlap(
    target: SpectralObject | PhotospectralObject,
    bandpass: Filter | FilterSet,
    overlap: OverlapPolicy,
) -> None:
    """
    Checks that every band is defined in the source data.

    The coverage is transmission-weighted, so the zero edges of a filter do not
    count as missing data. Filters are checked individually because a filter set
    may mix covered and uncovered bands. Photospectral data are checked against
    the support of their input filter set rather than against a reconstructed
    wavelength range.
    """
    if overlap == 'extrapolate' or isinstance(target, FilterObject):
        return
    insufficient = [
        item for item in _band_coverages(target, bandpass)
        if item[1] < 1. - _OVERLAP_TOLERANCE
    ]
    if not insufficient:
        return
    insufficient.sort(key=lambda item: item[1])
    worst_name, worst_coverage = insufficient[0]
    also = ', '.join(
        f'"{band_name}" ({coverage:.1%})'
        for band_name, coverage in insufficient[1:]
    )
    subject = f'the "{worst_name}" filter'
    source = (
        'The input filter set'
        if isinstance(target, PhotospectralObject)
        else None
    )
    _report_overlap(worst_coverage, subject, target, overlap, also, source=source)


def _clip_spectral_object(
    target: SpectralObject,
    start: float,
    end: float,
    requested_wavelengths: npt.NDArray[np.integer],
) -> SpectralObject:
    """
    Clips an already-covering object to the requested grid.

    Used when the requested range lies inside the source grid: a shallow copy
    plus a slice avoids the full `spectral_dist.copy()` that
    `determine_at_trusted_wavelengths()` performs before clipping. The caller
    limits this helper to exact `Spectrum`, `SpectralSet` and `SpectralCube`;
    subclasses keep their own `determine_at_trusted_wavelengths()`.
    """
    output = copy(target)
    output.spectral_dist = target.get_spectral_dist_at_wavelengths(start, end)
    output.uncertainty = target.get_uncertainty_at_wavelengths(start, end)
    output.wavelength_nm = requested_wavelengths
    return output


@overload
def get_spectrometry(
    target: Filter,
    requested_wavelengths: npt.ArrayLike,
    clip: bool = False,
    overlap: OverlapPolicy = 'warn'
) -> Filter:
    ...

@overload
def get_spectrometry(
    target: FilterSet,
    requested_wavelengths: npt.ArrayLike,
    clip: bool = False,
    overlap: OverlapPolicy = 'warn'
) -> FilterSet:
    ...

@overload
def get_spectrometry(
    target: Spectrum | PhysicalModel,
    requested_wavelengths: npt.ArrayLike,
    clip: bool = False,
    overlap: OverlapPolicy = 'warn'
) -> Spectrum:
    ...

@overload
def get_spectrometry(
    target: SpectralSet,
    requested_wavelengths: npt.ArrayLike,
    clip: bool = False,
    overlap: OverlapPolicy = 'warn'
) -> SpectralSet:
    ...

@overload
def get_spectrometry(
    target: SpectralCube,
    requested_wavelengths: npt.ArrayLike,
    clip: bool = False,
    overlap: OverlapPolicy = 'warn'
) -> SpectralCube:
    ...

@overload
def get_spectrometry(
    target: Photospectrum,
    requested_wavelengths: npt.ArrayLike,
    clip: bool = False,
    overlap: OverlapPolicy = 'warn'
) -> Spectrum:
    ...

@overload
def get_spectrometry(
    target: PhotospectralSet,
    requested_wavelengths: npt.ArrayLike,
    clip: bool = False,
    overlap: OverlapPolicy = 'warn'
) -> SpectralSet:
    ...

@overload
def get_spectrometry(
    target: PhotospectralCube,
    requested_wavelengths: npt.ArrayLike,
    clip: bool = False,
    overlap: OverlapPolicy = 'warn'
) -> SpectralCube:
    ...

@overload
def get_spectrometry(
    target: PhotospectralObject,
    requested_wavelengths: npt.ArrayLike,
    clip: bool = False,
    overlap: OverlapPolicy = 'warn'
) -> SpectralObject:
    ...

@overload
def get_spectrometry(
    target: SpectralObject,
    requested_wavelengths: npt.ArrayLike,
    clip: bool = False,
    overlap: OverlapPolicy = 'warn'
) -> SpectralObject:
    ...

def get_spectrometry(
    target: SpectralObject | PhotospectralObject | PhysicalModel,
    requested_wavelengths: npt.ArrayLike,
    clip: bool = False,
    overlap: OverlapPolicy = 'warn'
) -> SpectralObject:
    """
    Returns a new `Spectrum`/`SpectralSet`/`SpectralCube` object, guaranteeing that
    the specified wavelength range has been determined or reconstructed for it.
    Only the minimum and maximum wavelengths are extracted from the specified range,
    based on which a uniform grid is constructed.

    If the source does not cover the requested range, the missing part is
    extrapolated with a robust log-log tail; `Config.extrapolation_slope_bounds`,
    when set, clips the fitted log-log slope of that tail. The
    `overlap` policy controls whether that is reported. The independent `clip`
    flag controls only the returned wavelength grid: whether the result is
    finally limited to the requested grid or keeps the grid produced by the
    source.

    Args:
    - requested_wavelengths: Wavelength values to determine at.
    - clip: If True, the result is defined exactly on the requested uniform
      grid. If False (default), no final clipping is applied; the grid produced
      by the source is kept, which may be wider than the request or extended.
    - overlap: Reaction to a requested range that is not fully covered by the
      source data. `'warn'` (default) extrapolates and emits
      `LowOverlapWarning`, `'error'` raises `InsufficientOverlapError`, and
      `'extrapolate'` extrapolates silently. A range is treated as covered when
      at least 99% of its length lies inside the source data. Analytic physical
      models, filter profiles, and photospectral data are exempt: the first are
      defined everywhere, the second are extended with zeros by design, and the
      third are reconstructed rather than extrapolated on the chosen grid.
      `get_photometry()` checks photospectral output bands against the input
      filter support separately.

    Returns:
    - A new object with data determined at the specified wavelengths.

    Example:
    ```
    >>> spectrum = get_spectrometry(photospectrum, [400, 700])
    ```
    """
    _validate_overlap(overlap)
    nm_min, nm_max = target.get_extremal_grid_endpoints(requested_wavelengths)
    requested_wavelengths = target.uniform_grid(nm_min, nm_max)
    # The uniform grid is wider than the raw request, so checking the raw
    # endpoints would miss extrapolation at the rounded grid edges.
    _check_spectrometry_overlap(
        target,
        float(cast(int, requested_wavelengths[0])),
        float(cast(int, requested_wavelengths[-1])),
        overlap,
    )
    # Perf: when the request is already inside the source, slicing is enough;
    # determine_at_trusted_wavelengths() would copy the whole array first.
    if (
        clip
        and isinstance(target, SpectralObject)
        and type(target) in (Spectrum, SpectralSet, SpectralCube)
        and requested_wavelengths[0] >= target.wavelength_nm[0]
        and requested_wavelengths[-1] <= target.wavelength_nm[-1]
        and not np.array_equal(target.wavelength_nm, requested_wavelengths)
    ):
        spectral_obj = _clip_spectral_object(
            target, nm_min, nm_max, requested_wavelengths
        )
    else:
        spectral_obj = target.determine_at_trusted_wavelengths(requested_wavelengths)
        # Spectral range clipping
        if clip and not np.array_equal(spectral_obj.wavelength_nm, requested_wavelengths):
            spectral_obj.spectral_dist = spectral_obj.get_spectral_dist_at_wavelengths(nm_min, nm_max)
            spectral_obj.uncertainty = spectral_obj.get_uncertainty_at_wavelengths(nm_min, nm_max)
            spectral_obj.wavelength_nm = requested_wavelengths
    # Sanity checks
    if (len_nm := spectral_obj.wavelength_nm.size) != (len_values := len(spectral_obj.spectral_dist)):
        raise InconsistentAxesError(len_nm, len_values, spectral_obj.name)
    if spectral_obj.uncertainty is not None:
        spectral_obj.uncertainty.validate(spectral_obj.spectral_dist.shape, spectral_obj.name)
    return spectral_obj


def _aligned_spectral_data(
    target: SpectralObject | PhotospectralObject,
    bandpass: Filter | FilterSet
) -> tuple[npt.NDArray[np.floating], Uncertainty | None] | None:
    """
    Returns target data sampled exactly on `bandpass.wavelength_nm`, when no
    reconstruction or extrapolation is needed. Avoids copying the whole object.
    """
    # Perf: avoid get_spectrometry() deepcopy when the band grid is already
    # present. Single-filter photometry on a 61 x 100 x 100 cube: 1.88 -> 0.44 ms.
    if not isinstance(target, SpectralObject):
        return None
    wavelengths = np.asarray(bandpass.wavelength_nm)
    if wavelengths.size == 0:
        return None
    indices = np.searchsorted(target.wavelength_nm, wavelengths)
    if np.any(indices >= target.spectral_size):
        return None
    if not np.array_equal(target.wavelength_nm[indices], wavelengths):
        return None
    uncertainty = None if target.uncertainty is None else target.uncertainty.select(indices)
    return target.spectral_dist[indices], uncertainty


@overload
def get_photometry(
    target: Spectrum | Photospectrum,
    bandpass: Filter,
    overlap: OverlapPolicy = 'warn'
) -> tuple[float, float | None]:
    ...

@overload
def get_photometry(
    target: SpectralSet | PhotospectralSet | SpectralCube | PhotospectralCube,
    bandpass: Filter,
    overlap: OverlapPolicy = 'warn'
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating] | None]:
    ...

@overload
def get_photometry(
    target: SpectralObject | PhotospectralObject,
    bandpass: Filter,
    overlap: OverlapPolicy = 'warn'
) -> tuple[float | npt.NDArray[np.floating], float | npt.NDArray[np.floating] | None]:
    ...

@overload
def get_photometry(
    target: Spectrum | Photospectrum,
    bandpass: FilterSet,
    overlap: OverlapPolicy = 'warn'
) -> Photospectrum:
    ...

@overload
def get_photometry(
    target: SpectralSet | PhotospectralSet,
    bandpass: FilterSet,
    overlap: OverlapPolicy = 'warn'
) -> PhotospectralSet:
    ...

@overload
def get_photometry(
    target: SpectralCube | PhotospectralCube,
    bandpass: FilterSet,
    overlap: OverlapPolicy = 'warn'
) -> PhotospectralCube:
    ...

@overload
def get_photometry(
    target: SpectralObject | PhotospectralObject,
    bandpass: FilterSet,
    overlap: OverlapPolicy = 'warn'
) -> Photospectrum | PhotospectralSet | PhotospectralCube:
    ...

def get_photometry(
    target: SpectralObject | PhotospectralObject,
    bandpass: Filter | FilterSet,
    overlap: OverlapPolicy = 'warn'
) -> tuple[float | npt.NDArray[np.floating], float | npt.NDArray[np.floating] | None] | PhotospectralObject:
    """
    Implementation of convolution between a (photo)spectral object and a filter or a filter set.
    Ignores the uncertainty of filter profiles.

    With a single `Filter`, returns a `(value, standard_deviation)` pair: scalars
    for 1D data, arrays over the spatial axes for sets and cubes. The second
    item is the 1σ uncertainty, in the same units as the value, or `None` when
    the input has no uncertainty. With a `FilterSet`, returns the corresponding
    `PhotospectralObject`, whose `standard_deviation` has the same meaning.

    When the source data do not cover a band, the missing part is extrapolated
    before integration. The `overlap` policy controls whether that is reported:
    `'warn'` (default) emits `LowOverlapWarning`, `'error'` raises
    `InsufficientOverlapError`, and `'extrapolate'` stays silent. A band is
    treated as covered when at least 99% of its transmission integral lies
    inside the source data range, so the zero edges of a filter do not count as
    missing. For photospectral data the source range is the support of the input
    filter set: reconstruction cannot add information outside it, and a gap
    between input filters is not covered. Filter profiles are exempt because
    they are zero-filled by design.

    Args:
    - target: (Photo)spectral data to measure.
    - bandpass: Filter or filter set to integrate through.
    - overlap: Reaction to a band that is not fully covered by `target`.

    Returns:
    - `(value, standard_deviation)` for a single `Filter`; the second item is
      `None` when the target has no uncertainty.
    - A `PhotospectralObject` for a `FilterSet`.
    """
    _validate_overlap(overlap)
    if isinstance(target, PhotospectralObject) and isinstance(bandpass, FilterSet) and target.filter_set == bandpass:
        # The data is already measured in these filters: do not lose it to a reconstruction round trip.
        output = deepcopy(target)
        output.filter_set = bandpass
        return output
    aligned = _aligned_spectral_data(target, bandpass)
    if aligned is None:
        _check_photometry_overlap(target, bandpass, overlap)
        # Coverage was already checked per band above. Suppress the interval
        # check inside get_spectrometry so one call emits at most one warning.
        target = get_spectrometry(
            target, bandpass.wavelength_nm, clip=True, overlap='extrapolate'
        )
        sd = target.spectral_dist
        uncertainty = target.uncertainty
    else:
        sd, uncertainty = aligned
    ndim = target.ndim
    spatial_shape = target.spatial_shape
    n = cast(int, sd.shape[0])
    match bandpass:
        case Filter():
            # Perf: one BLAS dot instead of element-wise product plus sum.
            # 61 x 100 x 100 cube: 0.67 -> 0.04 ms.
            value_array = (bandpass.spectral_dist @ sd.reshape(n, -1)).reshape(spatial_shape) * target.nm_step
            value = float(value_array) if value_array.ndim == 0 else value_array
            error = None
            if uncertainty is not None:
                variance = np.asarray(
                    uncertainty.integrate(bandpass.spectral_dist, target.nm_step),
                    dtype=np.float64,
                )
                # `Uncertainty.integrate()` returns variance; the public result
                # is 1σ. Projected variances can be slightly negative after
                # roundoff, like diagonal variances, so clamp them to zero.
                error = np.sqrt(np.maximum(variance, 0.))
                if np.ndim(error) == 0:
                    error = float(error)
            return value, error
        case FilterSet():
            # Perf: BLAS matmul instead of einsum over spatial axes.
            # 3 filters on 61 x 100 x 100: 0.77 -> 0.18 ms.
            value = cast(
                npt.NDArray[np.floating],
                (bandpass.matrix @ sd.reshape(n, -1)).reshape(
                    (len(bandpass), *spatial_shape)
                ),
            )
            error = None if uncertainty is None else uncertainty.propagate(bandpass.matrix)
            match ndim:
                case 1:
                    return Photospectrum(bandpass, value, error, name=target.name)
                case 2:
                    return PhotospectralSet(bandpass, value, error, name=target.name)
                case 3:
                    return PhotospectralCube(bandpass, value, error, name=target.name)
                case _:
                    raise UnsupportedDimensionError(ndim, name=target.name)


def scale_to_match_value(
    spectral_data: Spectrum | Photospectrum,
    filter_or_nm: Filter | str | float,
    requested_value: float | Sequence[float | None] = 1,
    overlap: OverlapPolicy = 'warn',
) -> Spectrum | Photospectrum:
    """
    Returns a new object that matches the query brightness value (1 by default)
    at the specified filter or wavelength.

    If the requested value contains a standard deviation, it is propagated as a
    fully correlated (rank-one) covariance component, i.e. a common
    multiplicative error of the scaled spectrum. Such an error cancels in
    scale-invariant quantities, including color indices, but contributes to
    absolute brightness.

    `overlap` is forwarded to `get_photometry()`: if the band is not covered by
    the data, the reference value itself would be an extrapolation. The default
    warns; `'error'` refuses to scale, and `'extrapolate'` stays silent.
    """
    # Input data preparation
    bandpass = None
    match filter_or_nm:
        case Filter():
            bandpass = filter_or_nm
        case str():
            bandpass = Filter.get(filter_or_nm)
        case int() | float():
            bandpass = Filter.monochromatic(filter_or_nm)
    if not isinstance(bandpass, Filter):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError('The input cannot be used to set a filter object!')
    if isinstance(requested_value, int | float):
        value, value_std = float(requested_value), None
    else:
        value, value_std = parse_value_std(
            cast(Sequence[float], requested_value)
        )
    if value_std is not None:
        if not np.isfinite(value_std):
            raise ValueError(
                f'Requested standard deviation must be finite, not {value_std}'
            )
        if value_std < 0:
            raise NegativeStandardDeviationError(spectral_data.name)
    # Synthetic measurement
    current_value, _ = get_photometry(spectral_data, bandpass, overlap=overlap)
    if current_value <= 0:
        # Prevents errors of dividing by zero and inversion
        return spectral_data
    output = spectral_data * (value / current_value)
    if value_std is not None and value_std > 0:
        # A common multiplicative error: all spectral points are scaled by the
        # same random factor, so the covariance is rank-one.
        shape = cast(
            npt.NDArray[np.floating],
            np.asarray(spectral_data.spectral_dist, dtype=np.float64),
        ) / current_value
        amplitude = value_std * shape
        scale_covariance = np.outer(amplitude, amplitude)
        if output.uncertainty is None:
            output.uncertainty = Uncertainty.from_covariance(
                scale_covariance, output.spectral_dist.shape, output.name
            )
        else:
            covariance = output.uncertainty.covariance_matrix + scale_covariance
            output.uncertainty = Uncertainty.from_covariance(
                covariance, output.spectral_dist.shape, output.name
            )
    return output
