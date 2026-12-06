"""
Library exceptions and warning helpers.

The exceptions describe invalid dimensions, axes, uncertainties, filter
lookups and insufficient spectral coverage; the helpers emit warnings for
recoverable data problems.
"""

import os
import warnings


def _name_suffix(name: object, *, prefix: str = ' for') -> str:
    """ Formats an optional object name as a message suffix. """
    if name is None:
        return ''
    return f'{prefix} "{name}"'


# Attribute every warning to the first frame outside the package. Hard-coded
# `stacklevel` values cannot do this reliably: the number of internal frames
# depends on whether a subclass calls `super().__init__()` or a helper is
# reached through another private method. Keep the raw `__file__` spelling so
# the prefix matches the sibling modules' `co_filename` even when the package
# is imported through a relative or symlinked path. `skip_file_prefixes`
# requires Python 3.12, which is the minimum supported version.
_WARNING_SKIP_PREFIXES = (os.path.dirname(__file__) + os.sep,)

def _warn(message: str, category: type[Warning]) -> None:
    """ Emits a warning attributed to the first frame outside the package. """
    warnings.warn(message, category, skip_file_prefixes=_WARNING_SKIP_PREFIXES)


# Errors

class AstroColorError(Exception):
    pass

class UnsupportedDimensionError(AstroColorError, ValueError):
    def __init__(self, ndim_received: int, name: object = None):
        subject = 'data array' + _name_suffix(name, prefix=' of')
        super().__init__(f'The {subject} must have a dimension of 1, 2, or 3, not {ndim_received}.')

class InvalidColorChannelsError(AstroColorError, ValueError):
    def __init__(self, shape: tuple[int, ...], name: object = None):
        msg = f'Color data must have exactly three channels along the first axis, not shape {shape}'
        super().__init__(msg + _name_suffix(name) + '.')

class InconsistentDimensionError(AstroColorError, ValueError):
    def __init__(self, ndim_expected: int, ndim_received: int, name: object = None):
        msg = f'The received array dimension ({ndim_received}) differs from the expected one ({ndim_expected})'
        super().__init__(msg + _name_suffix(name) + '.')

class InconsistentAxesError(AstroColorError, ValueError):
    def __init__(self, len_nm: int, len_values: int, name: object = None):
        msg = f'The spectral axis size does not match the spectral distribution size ({len_nm} vs {len_values})'
        super().__init__(msg + _name_suffix(name) + '.')

class DuplicateWavelengthsError(AstroColorError, ValueError):
    def __init__(self, operation: str, name: object = None):
        msg = f'Duplicate wavelengths are not allowed for {operation}; merge them first'
        super().__init__(msg + _name_suffix(name) + '.')

class SpectralAxisDimensionError(AstroColorError, ValueError):
    def __init__(self, ndim_received: int, name: object = None):
        msg = f'The wavelength axis must be one-dimensional, not {ndim_received}D'
        super().__init__(msg + _name_suffix(name) + '.')

class InconsistentUncertaintySizeError(AstroColorError, ValueError):
    def __init__(self, len_error: int, len_values: int, name: object = None):
        msg = f'The uncertainty array size does not match the spectral distribution size ({len_error} vs {len_values})'
        super().__init__(msg + _name_suffix(name) + '.')

class InconsistentUncertaintyShapeError(AstroColorError, ValueError):
    def __init__(self, shape_error: object, shape_values: object, name: object = None):
        msg = f'Uncertainty shape {shape_error} does not match the data shape {shape_values}'
        super().__init__(msg + _name_suffix(name) + '. It cannot be a standard deviation or a covariance matrix.')

class InconsistentDerivativeShapeError(AstroColorError, ValueError):
    def __init__(self, shape_derivative: object, shape_values: object, name: object = None):
        msg = f'Derivative shape {shape_derivative} does not match the data shape {shape_values}'
        super().__init__(msg + _name_suffix(name) + '.')

class NegativeVarianceError(AstroColorError, ValueError):
    def __init__(self, name: object = None):
        super().__init__(f'Covariance matrix contains negative variances{_name_suffix(name)}.')

class NegativeStandardDeviationError(AstroColorError, ValueError):
    def __init__(self, name: object = None):
        super().__init__(f'Standard deviations contain negative values{_name_suffix(name)}.')

class NonFiniteCovarianceError(AstroColorError, ValueError):
    def __init__(self, name: object = None):
        super().__init__(f'Covariance matrix contains non-finite values{_name_suffix(name)}.')

class AsymmetricCovarianceError(AstroColorError, ValueError):
    def __init__(self, name: object = None):
        super().__init__(f'Covariance matrix is not symmetric{_name_suffix(name)}.')

class IndefiniteCovarianceError(AstroColorError, ValueError):
    def __init__(self, name: object = None):
        super().__init__(f'Covariance matrix is not positive semidefinite{_name_suffix(name)}.')

class UncertaintyOverflowError(AstroColorError, ValueError):
    """ An uncertainty operation produced a non-finite variance or covariance. """

class NonFiniteFilterProfileError(AstroColorError, ValueError):
    def __init__(self, name: object = None):
        super().__init__(f'Filter profile contains non-finite values{_name_suffix(name)}.')

class NonFiniteFilterWavelengthError(AstroColorError, ValueError):
    def __init__(self, name: object = None):
        super().__init__(f'Filter wavelength axis contains non-finite values{_name_suffix(name)}.')

class NonPositiveFilterIntegralError(AstroColorError, ValueError):
    def __init__(self, integral: object = None, name: object = None):
        detail = '' if integral is None else f' (integral {integral})'
        msg = f'Filter profile integral must be finite and positive{detail}'
        super().__init__(msg + _name_suffix(name) + '.')

class FilterNotFoundError(AstroColorError):
    def __init__(self, filter_id: str):
        super().__init__(f'Filter "{filter_id}" not available locally or online.')

class FilterNetworkError(AstroColorError):
    def __init__(self, filter_id: str, reason: object = None):
        msg = f'Failed to fetch filter "{filter_id}" from SVO FPS'
        if reason:
            msg += f': {reason}'
        super().__init__(msg)

def _overlap_message(
    coverage: float,
    source_min: float,
    source_max: float,
    subject: str,
    also: str,
    *,
    extrapolated: bool,
    source: str | None = None,
) -> str:
    """ Formats the shared body of the overlap error and warning. """
    tail = 'is extrapolated' if extrapolated else 'would be extrapolated'
    source_text = (
        f'The data range {source_min:.0f}..{source_max:.0f} nm'
        if source is None
        else source
    )
    message = (
        f'{source_text} covers only '
        f'{coverage:.1%} of {subject}; the rest {tail}'
    )
    if also:
        message += f' (other bands below the tolerance: {also})'
    return message

class InsufficientOverlapError(AstroColorError, ValueError):
    """ The source data do not cover the requested spectral range and extrapolation is forbidden. """

    def __init__(
        self,
        coverage: float,
        source_min: float,
        source_max: float,
        subject: str,
        name: object = None,
        also: str = '',
        *,
        source: str | None = None,
    ):
        message = _overlap_message(
            coverage, source_min, source_max, subject, also,
            extrapolated=False, source=source,
        )
        hint = 'Use overlap="extrapolate" to allow extrapolation.'
        super().__init__(message + _name_suffix(name) + '. ' + hint)


# Warnings

class ErasingCorrelationsWarning(UserWarning):
    """ The full covariance matrix was reduced to its diagonal. """

def erasing_correlations_warning(name: object = None) -> None:
    msg = 'The full covariance matrix is not supported here. The diagonal is used to estimate errors'
    _warn(msg + _name_suffix(name) + '.', ErasingCorrelationsWarning)

class NonFiniteValuesWarning(UserWarning):
    """ Non-finite input values were replaced or removed. """

def non_finite_values_warning(
    input: str,
    name: object = None,
    action: str = 'replaced with zeros'
) -> None:
    msg = f'Non-finite values detected in the {input} input have been {action}'
    _warn(msg + _name_suffix(name) + '.', NonFiniteValuesWarning)

class NonFiniteScaleWarning(UserWarning):
    """ Display scaling produced non-finite values or uncertainty. """

def non_finite_scale_warning(name: object = None) -> None:
    msg = 'Display scaling produced non-finite values or uncertainty'
    _warn(msg + _name_suffix(name) + '.', NonFiniteScaleWarning)

class MissingDerivativeWarning(UserWarning):
    """ A transfer function has no analytic derivative, so display uncertainty is unavailable. """

def missing_derivative_warning(function: str, name: object = None) -> None:
    msg = f'{function} does not provide an analytic derivative; the display uncertainty is unavailable'
    _warn(msg + _name_suffix(name) + '.', MissingDerivativeWarning)

class UncertaintyLossWarning(UserWarning):
    """ The uncertainty was dropped or degraded by an operation. """

def uncertainty_loss_warning(operation: str, name: object = None) -> None:
    msg = f'The uncertainty is not propagated through {operation}; the result has incomplete or no uncertainty'
    _warn(msg + _name_suffix(name) + '.', UncertaintyLossWarning)

class CubeUncertaintyIgnoredWarning(UncertaintyLossWarning):
    """ A user-provided cube uncertainty was discarded because of `Config`. """

def cube_uncertainty_ignored_warning(name: object = None) -> None:
    msg = (
        'The uncertainty of a cube is discarded because '
        'Config.ignore_uncertainty_for_cubes is True; '
        'use Config.override(ignore_uncertainty_for_cubes=False) to keep it'
    )
    _warn(msg + _name_suffix(name) + '.', CubeUncertaintyIgnoredWarning)

class GamutClippingWarning(UncertaintyLossWarning):
    """ Color values were desaturated, but the uncertainty is still pre-clipping. """

def gamut_clipping_warning(color_system: str, name: object = None) -> None:
    msg = (
        f'Color values were desaturated to fit the {color_system} gamut; '
        'the uncertainty still describes the pre-desaturation values '
        'and was not recomputed'
    )
    _warn(msg + _name_suffix(name) + '.', GamutClippingWarning)

class SpatialAxisWarning(UserWarning):
    """ The spatial (brightness) axis is empty or degenerate. """

def empty_spatial_axis_warning(name: object = None) -> None:
    msg = f'No spectral distribution data{_name_suffix(name)}. The spatial axis is empty.'
    _warn(msg, SpatialAxisWarning)

def zero_brightness_warning(name: object = None) -> None:
    msg = 'A division-by-zero error occurred in the calculations due to the zero brightness'
    _warn(msg + _name_suffix(name, prefix=' of object') + '.', SpatialAxisWarning)

class SpectralAxisWarning(UserWarning):
    """ The spectral axis is unsorted, duplicated, empty, or does not overlap the requested range. """

def unsorted_wavelengths_warning(name: object = None) -> None:
    msg = 'Wavelengths are not strictly increasing; the spectral axis was sorted before resampling'
    _warn(msg + _name_suffix(name) + '.', SpectralAxisWarning)

def duplicate_wavelengths_warning(name: object = None) -> None:
    msg = 'Duplicate wavelengths detected; the corresponding samples were merged'
    _warn(msg + _name_suffix(name) + '.', SpectralAxisWarning)

def empty_spectral_axis_warning(name: object = None) -> None:
    msg = f'No wavelength data{_name_suffix(name)}. The spectral axis is empty.'
    _warn(msg, SpectralAxisWarning)

def red_limit_wavelengths_warning(count: int, limit: int, name: object = None) -> None:
    noun = 'point' if count == 1 else 'points'
    verb = 'was' if count == 1 else 'were'
    msg = f'{count} wavelength {noun} above the red limit ({limit} nm) {verb} removed'
    _warn(msg + _name_suffix(name) + '.', SpectralAxisWarning)

def empty_spectral_intersection_warning(
    nm0: int,
    nm1: int,
    start: int,
    end: int,
    name: object = None
) -> None:
    msg = f'The requested wavelength range [{start} ... {end}] lies outside the range [{nm0} ... {nm1}]! An empty result returned'
    _warn(msg + _name_suffix(name) + '.', SpectralAxisWarning)

def empty_spectral_intersection_operator_warning(
    operation_name: str,
    start: int,
    end: int,
    name1: object = None,
    name2: object = None
) -> None:
    if name1 is None:
        name1 = 'the first one'
    if name2 is None:
        name2 = 'the second one'
    _warn(
        f'''
        There is no intersection between the spectra for the element-wise operation "{operation_name}":
        "{name1}" ends on {end} nm and "{name2}" starts on {start} nm. Stub object was created.
        ''',
        SpectralAxisWarning,
    )

class PhaseFunctionWarning(UserWarning):
    """ A phase function was invalid or unsupported. """

def invalid_phase_function_warning(count: int, name: object = None) -> None:
    msg = f'Invalid number of `phase_function` arguments: {count} (should be 2 or 3)'
    _warn(msg + _name_suffix(name) + '.', PhaseFunctionWarning)

def unsupported_phase_function_warning(model_name: str, name: object = None) -> None:
    msg = f'Phase function model "{model_name}" is not supported'
    _warn(msg + _name_suffix(name) + '.', PhaseFunctionWarning)

class LowOverlapWarning(UserWarning):
    """ The source data do not cover the requested spectral range; the rest is extrapolated. """

def low_overlap_warning(
    coverage: float,
    source_min: float,
    source_max: float,
    subject: str,
    name: object = None,
    also: str = '',
    *,
    source: str | None = None,
) -> None:
    message = _overlap_message(
        coverage, source_min, source_max, subject, also,
        extrapolated=True, source=source,
    )
    _warn(message + _name_suffix(name) + '.', LowOverlapWarning)
