"""
Color containers and the display pipeline.

`ColorObject` stores linear color values together with their `ColorSystem` and
optional `Uncertainty`. The first axis always contains the three color
channels; the remaining spatial axes distinguish `ColorPoint`, `ColorLine` and
`ColorImage`. Objects are created from linear data, from a spectrum via
`from_spectral_data()`, or with `get_color()`.

`DisplaySettings` describes presentation rather than stored data: target color
system, transfer function, brightness normalization and scaling. `render()`
returns display values together with their uncertainty, and `to_html()` renders
a hexadecimal string; neither modifies the object, so the same linear color can
be displayed in several ways. `to_color_system()` changes the stored color
system.

`spectral_dist` is always linear. Pass `gamma_corrected=True` to the constructor
when the input values are transfer-encoded; they are decoded immediately.

Non-finite values carry no color information. They are replaced with zeros and
reported with `NonFiniteValuesWarning`, matching the behavior of spectral
objects; the uncertainty is validated independently.
"""

from copy import copy, deepcopy
from dataclasses import dataclass
from time import monotonic
from typing import ClassVar, Self, TypeVar, cast, overload, override

import numpy as np
import numpy.typing as npt

from .auxiliary import spatial_downscaling
from .color_standards import (
    ColorSystem,
    apply_color_matrix,
    default_color_system,
    get_xyz_cmf,
    xyz_color_system,
)
from .config import Config
from .core import DimensionalObject
from .errors import (
    InconsistentDimensionError,
    InvalidColorChannelsError,
    UncertaintyOverflowError,
    gamut_clipping_warning,
    missing_derivative_warning,
    non_finite_scale_warning,
    non_finite_values_warning,
)
from .measurements import get_photometry
from .photospectral_objects import (
    PhotospectralCube,
    PhotospectralObject,
    PhotospectralSet,
    Photospectrum,
)
from .spectral_objects import SpectralCube, SpectralObject, SpectralSet, Spectrum
from .uncertainty import Uncertainty


@dataclass(frozen=True)
class DisplaySettings:
    """
    Settings for converting linear color data into display-ready values.

    Attributes:
    - `color_system`: target color system. The default is the recommended
      sRGB color space with a chromatic adaptation to illuminant E white point.
    - `gamma_correction`: apply the transfer function of the target color
      space. Each color space uses its own curve (sRGB, gamma 2.2, ProPhoto,
      Rec. 709, etc.); linear spaces use the identity.
    - `maximize_brightness`: normalize the output to its brightest value. The
      maximum is treated as an exact display scale, not as a random variable;
      see `ColorObject.render()` for the uncertainty contract.
    - `scale_factor`: multiply the output by a non-negative constant.
    """

    color_system: ColorSystem = default_color_system
    gamma_correction: bool = True
    maximize_brightness: bool = True
    scale_factor: float = 1.

    def __post_init__(self) -> None:
        factor = float(self.scale_factor)
        if not np.isfinite(factor) or factor < 0:
            raise ValueError('DisplaySettings.scale_factor must be a finite non-negative number.')
        object.__setattr__(self, 'scale_factor', factor)


# Recommended display configuration:
# - sRGB color space
# - chromatic adaptation to illuminant E white point
# - sRGB transfer function
# - full brightness
DEFAULT_SETTINGS = DisplaySettings()
LINEAR_SETTINGS = DisplaySettings(gamma_correction=False, maximize_brightness=False)


def _replace_non_finite_values(
    values: npt.NDArray[np.floating],
    name: object,
) -> npt.NDArray[np.floating]:
    """ Returns an array with non-finite values replaced by zeros, warning once. """
    # Perf: a finite input (the common case, including large ColorImage
    # arrays) is returned as is, so construction does not duplicate it;
    # measured ~5 µs saved on a 3×100×100 image (41 -> 36 µs).
    finite = np.isfinite(values)
    if finite.all():
        return values
    output = values.copy()
    output[~finite] = 0.
    non_finite_values_warning('spectral_dist', name)
    return output


# For type checkers, this type specifies that each color class
# can only store hyperspectral objects of its own dimension.
DimensionallyCorrectType = TypeVar('DimensionallyCorrectType', bound='SpectralObject | PhotospectralObject')

class ColorObject[DimensionallyCorrectType: SpectralObject | PhotospectralObject](DimensionalObject):
    """
    This class stores a linear color brightness array (`self.spectral_dist`),
    its `uncertainty`, the corresponding color system, and provides conversion
    and display methods.

    The brightness array is required to be of length 3 along the first axis.
    The indices correspond to the three channels of `color_system` (RGB, XYZ,
    or another supported system). The remaining axes are spatial, so the
    dimensional metrics are shared with the spectral families: `ndim` is 1, 2
    or 3, `spectral_size` is 3 and `spatial_shape` describes the pixels.

    `spectral_dist` is always linear, including when the constructor receives
    gamma-corrected values. Use `render()` or `to_html()` for display output.
    `color_system` is a frozen attribute, change it with `to_color_system()`.
    `name` is an optional label used in error and warning messages.
    """

    def __init__(
        self,
        spectral_dist: npt.ArrayLike,
        uncertainty: npt.ArrayLike | Uncertainty | None = None,
        color_system: ColorSystem = xyz_color_system,
        *,
        gamma_corrected: bool = False,
        name: object = None,
    ) -> None:
        """
        ColorObject requires a brightness array and corresponding color system.
        Default color space is CIE 1931 XYZ. Uncertainty is optional.

        `spectral_dist` is always stored linear. Set `gamma_corrected=True`
        when the input is display-encoded in `color_system`; it is decoded
        immediately. The uncertainty is propagated through that nonlinear step
        by first-order linearization. If a custom transfer function does not
        provide `decode_derivative()`, a warning is emitted and the uncertainty
        is omitted.

        `name` is an optional label for diagnostics; it is not used by the
        color calculations.

        Non-finite values in `spectral_dist` are replaced with zeros after a
        `NonFiniteValuesWarning`; they cannot participate in color
        calculations. The uncertainty is validated independently and is kept
        as reported.

        Raises:
        - `InvalidColorChannelsError`: if the first axis does not contain
          exactly three color channels.
        - `InconsistentDimensionError`: if the stored data does not match the
          dimension declared by the concrete class.
        - `InconsistentUncertaintySizeError`, `InconsistentUncertaintyShapeError`,
          `NegativeStandardDeviationError`, `NegativeVarianceError`,
          `NonFiniteCovarianceError`: if the uncertainty input is invalid.
        """
        values = np.array(spectral_dist, dtype=np.float64)
        if values.ndim == 0 or values.shape[0] != 3:
            raise InvalidColorChannelsError(values.shape, name)
        # Non-finite inputs are treated like in `SpectralObject`: warn and
        # replace them, so NaN does not leak into color conversion or display.
        values = _replace_non_finite_values(values, name)
        uncertainty_obj = (
            None if uncertainty is None
            else Uncertainty.from_input(uncertainty, values.shape, name)
        )
        # `spectral_dist` is stored linear, so encoded input is decoded here.
        if gamma_corrected:
            if uncertainty_obj is not None:
                # The derivative is taken at the encoded values, before decoding.
                try:
                    derivative = color_system.decode_derivative(values)
                except NotImplementedError:
                    missing_derivative_warning(
                        type(color_system.transfer_function).__name__,
                        name,
                    )
                    uncertainty_obj = None
                else:
                    uncertainty_obj = uncertainty_obj.apply_pointwise(
                        derivative, name
                    )
            values = color_system.decode(values)
            # A custom curve can map finite encoded values to non-finite ones.
            values = _replace_non_finite_values(values, name)

        self.spectral_dist: npt.NDArray[np.floating] = values
        self.uncertainty: Uncertainty | None = uncertainty_obj
        self.name: object = name
        self._color_system: ColorSystem = color_system
        self._normalize_dimensions()

    def _normalize_dimensions(self) -> None:
        """
        Promotes lower-dimensional input and validates the class dimension.

        Missing spatial axes are appended as singleton dimensions, so a point
        becomes a line or an image with the channel axis still first, and a
        line becomes an image with a singleton spatial axis. Appending keeps
        the result a view. `np.atleast_2d`/`np.atleast_3d` would instead put
        the channel axis of a `(3,)` point second (`(1, 3)` and `(1, 3, 1)`).

        The dimension is validated before the uncertainty is reshaped, so an
        input with the wrong dimension fails before that extra work.
        Subclasses may override this method only for a different promotion
        rule.
        """
        ndim = self.ndim
        values = self.spectral_dist
        if ndim is not NotImplemented and values.ndim != ndim:
            if values.ndim > ndim:
                raise InconsistentDimensionError(ndim, values.ndim, self.name)
            values = values[(...,) + (np.newaxis,) * (ndim - values.ndim)]
            self.spectral_dist = values
        if (
            self.uncertainty is not None
            and self.uncertainty.spatial_shape != values.shape[1:]
        ):
            # Perf: skip `reshape_spatial` when promotion did not change the
            # spatial shape (the common ColorLine/ColorImage case). This avoids
            # a new `Uncertainty` wrapper; ColorLine with std: 19.0 -> 15.7 µs.
            self.uncertainty = self.uncertainty.reshape_spatial(values.shape[1:])

    @override
    def _repr_data_config(self) -> dict[str, str]:
        """ Adds the color system to the common string representation. """
        return {'color_system': repr(self.color_system)} | super()._repr_data_config()

    @classmethod
    def from_spectral_data(cls, data: DimensionallyCorrectType) -> Self:
        """ Convolves a (photo)spectral object with the CIE 1931 XYZ color matching functions """
        photometry = get_photometry(data, get_xyz_cmf())
        return cls(
            photometry.spectral_dist,
            photometry.uncertainty,
            xyz_color_system,
            name=data.name,
        )

    def to_color_system(self, new_color_system: ColorSystem) -> Self:
        """
        Return a new ColorObject with changed color system.

        `spectral_dist` is linear, so only the RGB <-> XYZ matrices are applied;
        transfer functions are not involved. If the target system defines the
        same transform as the current one, no matrix conversion is performed.

        Gamut handling is a display approximation. If the converted values
        contain negative channels, each affected point or pixel is shifted by
        the same offset so that its minimum becomes zero (desaturation):
        `spectral_dist -= min(spectral_dist, 0)`. `uncertainty` is propagated
        through the linear color-system matrix only and is not recomputed after
        this nonlinear step; it describes the values before desaturation. An
        error on a channel that desaturation sets to zero is therefore
        retained, and the returned values and uncertainty refer to slightly
        different quantities. Recomputing the covariance after gamut clipping
        is a separate operation and is not performed here.

        This also means that conversion is not reversible for saturated colors:
        the offset removed by desaturation is not stored.

        When desaturation actually happens and the object has an uncertainty,
        `GamutClippingWarning` is emitted: the uncertainty is not recomputed
        after clipping.
        """
        return self._to_color_system(new_color_system, warn_on_gamut_clipping=True)

    def _to_color_system(
        self,
        new_color_system: ColorSystem,
        *,
        warn_on_gamut_clipping: bool,
    ) -> Self:
        """ Implements `to_color_system()`; `grayscale()` suppresses the warning. """
        source_system = self._color_system
        # Perf: `deepcopy` walked the whole `ColorSystem` (color space,
        # primaries, matrices) for every conversion, although only
        # `spectral_dist`, `uncertainty` and `_color_system` change. A shallow
        # copy keeps those shared objects intact (measured ~95 -> ~2 µs).
        output = copy(self)
        output._color_system = new_color_system
        if new_color_system == source_system:
            return output

        # Perf: both steps are linear, so one combined matrix replaces
        # `source.matrix @ values` followed by `target.inv_matrix @ values`.
        # That halves the matrix work and lets the uncertainty be propagated
        # exactly once: `C = M @ C @ M.T` (measured ~97 -> ~36 µs for a
        # compact three-channel ColorPoint).
        matrix = new_color_system.inv_matrix @ source_system.matrix
        output.spectral_dist = apply_color_matrix(matrix, self.spectral_dist)
        if self.uncertainty is not None:
            # Perf: propagate the compact variance directly instead of
            # materializing a diagonal covariance and validating the result
            # again. `Uncertainty.propagate()` keeps a shared matrix shared and
            # returns an unchecked internal result.
            output.uncertainty = self.uncertainty.propagate(matrix)
        minimum = np.min(output.spectral_dist, axis=0)
        if np.any(minimum < 0):
            # We're not in the color system gamut: approximate by desaturating
            # 1D implementation: rgb -= np.min(rgb)
            output.spectral_dist -= np.minimum(minimum, 0.)
            if warn_on_gamut_clipping and output.uncertainty is not None:
                gamut_clipping_warning(new_color_system.color_space_name, self.name)
        return output

    def render(
        self,
        settings: DisplaySettings = DEFAULT_SETTINGS,
    ) -> tuple[npt.NDArray[np.floating], Uncertainty | None]:
        """
        Returns display-ready values and their uncertainty.

        Converts the color to `settings.color_system`, optionally normalizes
        brightness, applies `scale_factor` and the target color space transfer
        function. The object itself is not modified.

        Gamut handling follows the contract of `to_color_system()`: if the
        target system requires desaturation, the values are shifted but the
        uncertainty is not recomputed after that nonlinear step and still
        describes the values before desaturation. Such a conversion emits
        `GamutClippingWarning` when the object has an uncertainty.

        The uncertainty is propagated through color-system conversion, display
        scaling and transfer encoding by first-order linearization.
        `maximize_brightness` is a display normalization: the brightest value
        in the array (across channels and pixels) is the reference that sets
        the scale, and it is treated as an exact constant. Its own uncertainty
        is not propagated, so the common-mode error that it would add to every
        channel is omitted. This is intentional: normalization chooses the
        absolute scale of the display and should not inflate the errors of the
        normalized color. Use `maximize_brightness=False` when absolute
        brightness uncertainty is needed.

        Returns `(values, uncertainty)`; `uncertainty` is `None` when the
        object has no uncertainty.

        Non-finite stored values are replaced with zeros with a
        `NonFiniteValuesWarning` before processing; the uncertainty is not
        adjusted, so it may still describe the values before replacement.
        Display scaling warns and drops the uncertainty when the factor or the
        scaled values are non-finite, or when scaling or encoding the
        uncertainty would overflow. A transfer function without an analytic
        derivative also produces a warning and `uncertainty=None`.
        """
        color = self
        uncertainty = self.uncertainty
        if self.color_system != settings.color_system:
            color = self.to_color_system(settings.color_system)
            uncertainty = color.uncertainty
        arr = color.spectral_dist.copy()
        # The constructor sanitizes its input, but conversion or direct
        # mutation can still leave non-finite values here.
        arr = _replace_non_finite_values(arr, self.name)
        factor = settings.scale_factor
        if settings.maximize_brightness:
            maximum = float(arr.max())
            if maximum != 0:
                factor /= maximum
        if factor != 1:
            # Perf: catch the overflow at the multiplication instead of scanning
            # the whole array with `np.all(np.isfinite(arr))`. A failed product
            # is not assigned, so the fallback still produces a fully scaled
            # array (with `inf`/`nan`) before the warning is emitted. Measured
            # ~134 -> ~114 µs for a 3-channel ColorPoint render; ColorImage is
            # unchanged because the allocation is proportional to its pixels.
            non_finite_scale = not np.isfinite(factor)
            if not non_finite_scale:
                try:
                    with np.errstate(over='raise', invalid='raise'):
                        arr = arr * factor
                except FloatingPointError:
                    non_finite_scale = True
            if non_finite_scale:
                with np.errstate(invalid='ignore', over='ignore'):
                    arr = arr * factor
                non_finite_scale_warning(self.name)
                if uncertainty is not None:
                    uncertainty = None
            elif uncertainty is not None:
                try:
                    uncertainty = uncertainty.scale(factor)
                except ValueError:
                    non_finite_scale_warning(self.name)
                    uncertainty = None
        if settings.gamma_correction:
            if uncertainty is not None:
                try:
                    derivative = settings.color_system.encode_derivative(arr)
                except NotImplementedError:
                    missing_derivative_warning(
                        type(settings.color_system.transfer_function).__name__,
                        self.name,
                    )
                    uncertainty = None
                else:
                    try:
                        uncertainty = uncertainty.apply_pointwise(derivative, self.name)
                    except UncertaintyOverflowError:
                        non_finite_scale_warning(self.name)
                        uncertainty = None
            arr = settings.color_system.encode(arr)
        return arr, uncertainty

    def error_colors(self, sigma: float = 1.0) -> tuple[Self, ...] | None:
        """
        Returns six colors at the principal-axis endpoints of the covariance
        ellipsoid.

        The covariance `C` is decomposed as `C = V diag(lambda) V.T`. The
        returned colors are `center +/- sigma * sqrt(lambda_i) * v_i` for
        `i = 1, 2, 3`, in the order `+sigma1, -sigma1, +sigma2, -sigma2,
        +sigma3, -sigma3`, with `lambda_1 >= lambda_2 >= lambda_3`. This is
        the three-dimensional analogue of per-channel error bars: for a
        diagonal covariance the axes are the channels, and the six colors are
        the usual `center +/- standard_deviation`.

        The axes are computed in `self.color_system`, the metric in which the
        covariance is stored. To obtain the axes of another color system,
        convert the color first with `to_color_system()`; that propagates the
        covariance and recomputes the axes in the new metric. Converting the
        six returned colors instead preserves the same physical endpoints but
        does not rotate them to the new system's principal axes.

        `+sigma` is the endpoint with the larger CIE Y luminance. If the two
        endpoints have equal luminance, their order is arbitrary.

        The returned colors are linear, are not gamut-clipped and carry no
        uncertainty: they are geometric summaries, not new measurements.
        Negative channels are possible and mean that the endpoint lies outside
        the gamut; `to_color_system()` and `to_html()` may then desaturate or
        clip the values. `sigma` scales the ellipsoid: `sigma=1` is one
        standard deviation along each principal axis, not a three-dimensional
        confidence level. When eigenvalues are repeated, the axes within the
        eigenspace are not unique, so the six colors are not unique either,
        although they always describe the same covariance.

        Returns `None` when the object has no uncertainty. For display, use a
        common `DisplaySettings` with `maximize_brightness=False` (for example
        `LINEAR_SETTINGS`); the default per-color normalization would hide the
        relative size of the error.

        Raises `ValueError` if `sigma` is negative or not finite, and
        `UncertaintyOverflowError` if an endpoint overflows.
        """
        if self.uncertainty is None:
            return None
        sigma_value = float(sigma)
        if not np.isfinite(sigma_value) or sigma_value < 0:
            raise ValueError('sigma must be a finite non-negative number.')
        eigenvalues, eigenvectors = self.uncertainty.principal_axes(name=self.name)
        # `semi_axes[:, i]` is sqrt(lambda_i) * v_i; the new axis broadcasts
        # the standard deviation over the component axis of the eigenvectors.
        semi_axes = np.sqrt(eigenvalues)[np.newaxis, :] * eigenvectors
        # Row 1 of the linear RGB -> XYZ matrix contains the CIE Y weights,
        # i.e. the luminance of each stored channel.
        luminance_weights = cast(npt.NDArray[np.floating], self.color_system.matrix[1])
        output: list[Self] = []
        for index in range(3):
            # A large but finite sigma can overflow the endpoint. Suppress the
            # NumPy warning and report the overflow as a library error instead.
            with np.errstate(over='ignore', invalid='ignore'):
                offset = sigma_value * semi_axes[:, index]
                positive = self.spectral_dist + offset
                negative = self.spectral_dist - offset
                positive_luminance = np.tensordot(
                    luminance_weights, positive, axes=(0, 0)
                )
                negative_luminance = np.tensordot(
                    luminance_weights, negative, axes=(0, 0)
                )
                positive_is_brighter = np.asarray(
                    positive_luminance >= negative_luminance
                )
                plus = cast(
                    npt.NDArray[np.floating],
                    np.where(positive_is_brighter, positive, negative),
                )
                minus = cast(
                    npt.NDArray[np.floating],
                    np.where(positive_is_brighter, negative, positive),
                )
                for values, label in ((plus, '+'), (minus, '-')):
                    color = copy(self)
                    color.spectral_dist = values
                    color.uncertainty = None
                    if self.name is not None:
                        color.name = f'{self.name} {label}sigma{index + 1}'
                    if not np.all(np.isfinite(color.spectral_dist)):
                        raise UncertaintyOverflowError(
                            'Error color calculation produced non-finite values; the values are too large.'
                        )
                    output.append(color)
        return tuple(output)

    def grayscale(self) -> npt.NDArray[np.floating] | float:
        """
        Converts color to linear grayscale using CIE 1931 luminance (Y in XYZ color space).

        The result carries no uncertainty, so gamut desaturation during the
        conversion does not emit `GamutClippingWarning`.
        """
        sd = self._to_color_system(
            xyz_color_system, warn_on_gamut_clipping=False
        ).spectral_dist
        return cast(npt.NDArray[np.floating] | float, sd[1])

    @property
    def color_system(self) -> ColorSystem:
        """
        Color system cannot be set directly for safety reasons.
        Use to_color_system() to perform data conversion together with the color system.
        """
        return self._color_system


class ColorPoint(ColorObject[Spectrum | Photospectrum]):
    """
    Class to work with a point of three color channels.
    Stores linear brightness values in the `spectral_dist` attribute, numpy array of shape (3).
    Use `render()` for display-ready values and uncertainty, or `to_html()` for a hexadecimal string.
    """

    ndim: ClassVar[int] = 1

    def to_bit(
        self,
        bit: int,
        clip: bool = False,
        settings: DisplaySettings = DEFAULT_SETTINGS,
    ) -> npt.NDArray[np.floating]:
        """ Returns display-ready color array, scaled to the appropriate power of two (not rounded) """
        factor = cast(int, 2**bit) - 1
        arr, _ = self.render(settings)
        if clip:
            arr = np.clip(arr, 0, 1)
        return arr * factor

    def to_html(self, settings: DisplaySettings = DEFAULT_SETTINGS) -> str:
        """ Converts linear color values to a display-ready HTML hexadecimal string """
        return '#{:02x}{:02x}{:02x}'.format(*self.to_bit(8, clip=True, settings=settings).round().astype('int'))  # pyright: ignore[reportAny]


class ColorLine(ColorObject[SpectralSet | PhotospectralSet]):
    """
    Class to work with a line of three color channels.
    Stores linear brightness values in the `spectral_dist` attribute, numpy array of shape (3, X).
    A single color point is promoted to a line of one pixel.
    Use `render()` for display-ready values and their uncertainty.
    """

    ndim: ClassVar[int] = 2


class ColorImage(ColorObject[SpectralCube | PhotospectralCube]):
    """
    Class to work with an image of three color channels.
    Stores linear brightness values in the `spectral_dist` attribute, numpy array of shape (3, X, Y).
    A single color point or line is promoted to an image.
    Use `render()` for display-ready values and their uncertainty.
    """

    ndim: ClassVar[int] = 3

    @override
    @classmethod
    def from_spectral_data(cls, data: SpectralCube | PhotospectralCube) -> Self:
        """ Convolves a (photo)spectral cube with the CIE 1931 XYZ color matching functions """
        px_num = data.spatial_size
        px_limit = Config.pixel_upper_limit
        if px_num <= px_limit:
            # The image size does not exceed the size of the batch
            return super().from_spectral_data(data)
        # Processing by dividing into batches
        message = f'Processing {px_num} pixels'
        if data.name is not None:
            message += f' of "{data.name}"'
        print(message + '...')
        start_time = monotonic()
        flatten_cube = data.flatten()
        flatten_img = np.empty((3, px_num))
        flatten_cov: npt.NDArray[np.floating] | None = None
        batches = range(0, px_num, px_limit)
        batch_num = len(batches)
        for batch_index, x0 in enumerate(batches, start=1):
            x1 = min(x0 + px_limit, px_num)
            batch_color = ColorLine.from_spectral_data(flatten_cube[x0:x1])
            flatten_img[:, x0:x1] = batch_color.spectral_dist
            covariance = batch_color.covariance_matrix
            if covariance is not None:
                if flatten_cov is None:
                    flatten_cov = np.zeros((3, 3, px_num))
                flatten_cov[:, :, x0:x1] = covariance
            print(f'Progress: {batch_index} / {batch_num}')
        # End of processing, summarizing
        time = monotonic() - start_time
        speed = px_num / time
        print(f'Processing took {time:.1f} seconds ({speed:.1f} px/sec)')
        covariance = None if flatten_cov is None else flatten_cov.reshape(3, 3, data.width, data.height)
        return cls(
            flatten_img.reshape(3, data.width, data.height),
            covariance,
            color_system=xyz_color_system,
            name=data.name,
        )

    def upscale(
        self,
        times: int
    ) -> 'ColorImage':
        """ Creates a new ColorImage with increased size by an integer number of times """
        output = deepcopy(self)
        output.spectral_dist = np.repeat(
            np.repeat(output.spectral_dist, times, axis=1), times, axis=2
        )
        if output.uncertainty is not None:
            output.uncertainty = output.uncertainty.repeat_spatial(times)
        return output

    def downscale(
        self,
        pixels_limit: int
    ) -> 'ColorImage':
        """ Brings the resolution of the image to approximately match the number of pixels """
        output = deepcopy(self)
        output.spectral_dist = spatial_downscaling(output.spectral_dist, None, pixels_limit)[0]
        if output.uncertainty is not None:
            output.uncertainty = output.uncertainty.downscale_spatial(pixels_limit)
        return output

    @property
    def width(self) -> int:
        """ Returns horizontal spatial axis length """
        return cast(int, self.spectral_dist.shape[1])

    @property
    def height(self) -> int:
        """ Returns vertical spatial axis length """
        return cast(int, self.spectral_dist.shape[2])


@overload
def get_color(
    data: Spectrum | Photospectrum,
    color_system: ColorSystem = default_color_system,
) -> ColorPoint:
    ...

@overload
def get_color(
    data: SpectralSet | PhotospectralSet,
    color_system: ColorSystem = default_color_system,
) -> ColorLine:
    ...

@overload
def get_color(
    data: SpectralCube | PhotospectralCube,
    color_system: ColorSystem = default_color_system,
) -> ColorImage:
    ...

@overload
def get_color(
    data: SpectralObject | PhotospectralObject,
    color_system: ColorSystem = default_color_system,
) -> ColorPoint | ColorLine | ColorImage:
    ...

def get_color(
    data: SpectralObject | PhotospectralObject,
    color_system: ColorSystem = default_color_system,
) -> ColorPoint | ColorLine | ColorImage:
    """
    Converts (photo)spectral data into a linear color object in the requested
    color system. The default is the recommended sRGB with Illuminant E.

    Use `render()` or `to_html()` on the result for display-ready values.

    Example:
    ```
    >>> color = get_color(get_standard_spectrum('Sun', 'TSIS-1 HSRS'))
    >>> color.to_html()
    '#ecfeff'
    ```
    """
    color: ColorPoint | ColorLine | ColorImage
    match data.ndim:
        case 1:
            color = ColorPoint.from_spectral_data(cast(Spectrum | Photospectrum, data))
        case 2:
            color = ColorLine.from_spectral_data(cast(SpectralSet | PhotospectralSet, data))
        case 3:
            color = ColorImage.from_spectral_data(cast(SpectralCube | PhotospectralCube, data))
        case _:
            raise ValueError(f'Unsupported color data dimensionality: {data.ndim}')
    if color.color_system is color_system:
        return color
    return color.to_color_system(color_system)
