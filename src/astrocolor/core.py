"""
Shared spectral grid and dimensional base classes.

`UniformSpectralGrid` defines the fixed wavelength grid, `DimensionalObject`
provides the metrics and data model shared by every public object, and
`SpectralAxisObject` adds the spectral axis and arithmetic for the spectral
family. `Item`, `Set` and `Cube` add 1D/2D/3D spatial behavior.
"""

from collections.abc import Callable, Iterator
from copy import copy, deepcopy
from math import prod
from typing import ClassVar, Final, Self, TypeVar, cast, override

import numpy as np
import numpy.typing as npt

from .algebra import (
    add_value,
    div_value,
    mul_value,
    rdiv_value,
    rsub_value,
    sub_value,
)
from .auxiliary import (
    get_extremal_grid_endpoints,
    grid_endpoints_preprocessing,
    repr_generator,
    spatial_downscaling,
    uniform_grid,
)
from .uncertainty import (
    Uncertainty,
    add_uncertainty,
    div_uncertainty,
    mul_uncertainty,
    rdiv_uncertainty,
    sub_uncertainty,
)

ValueHandler = Callable[[npt.ArrayLike, npt.ArrayLike], npt.NDArray[np.floating]]
UncertaintyHandler = Callable[
    [npt.ArrayLike, Uncertainty | None, npt.ArrayLike, Uncertainty | None],
    Uncertainty | None,
]

# For the sake of simplifying work with the spectrum,
# its discretization step is fixed and frozen.
nm_step: Final[int] = 5  # nm

# Wavelength and brightness axis storage data type
wavelength_nm_dtype: Final[npt.DTypeLike] = np.int64
spectral_dist_dtype: Final[npt.DTypeLike] = np.float64
uncertainty_dtype: Final[npt.DTypeLike] = np.float64

# Maximum wavelength, the clipping level
# It is important that there be no overflow when raising a number to the second power
# See convert_from_energy_spectral_density_per_frequency()
nm_red_limit: Final[int] = int(cast(float, np.sqrt(np.iinfo(wavelength_nm_dtype).max))) # 3037000499 nm ~ 3 meters


class UniformSpectralGrid:
    """
    Internal class for inheriting spectral grid processing methods.
    """

    nm_step: Final[int] = nm_step
    nm_red_limit: Final[int] = nm_red_limit

    def get_extremal_grid_endpoints(
        self,
        requested_wavelengths: npt.ArrayLike
    ) -> tuple[int | float, int | float]:
        """
        Wavelength grid generation pipeline.
        Getting the minimum and maximum values of an untrusted array.

        Args:
        - requested_wavelengths: Array-like object containing wavelength values.

        Returns:
        - Tuple of (nm_min, nm_max) clamped to [0, nm_red_limit].
        """
        return get_extremal_grid_endpoints(requested_wavelengths, upper_limit=nm_red_limit)

    def _grid_endpoints_preprocessing(
        self,
        start: float,
        end: float
    ) -> tuple[int, int]:
        """
        Wavelength grid generation pipeline.
        Maps the endpoints to a standard grid (wavelengths are multiples of the grid step).

        Args:
        - start: Start wavelength value.
        - end: End wavelength value.

        Returns:
        - Tuple of (start, end) as integers after preprocessing.
        """
        return grid_endpoints_preprocessing(start, end, nm_step)

    def uniform_grid(
        self,
        start: float,
        end: float
    ) -> npt.NDArray[np.integer]:
        """
        Wavelength grid generation pipeline.
        Returns a uniform grid array with the points being multiples of the grid step (endpoints included).

        Args:
        - start: Start wavelength value.
        - end: End wavelength value.

        Returns:
        - Array of wavelengths as int values on a uniform grid.
        """
        return uniform_grid(start, end, nm_step, dtype=wavelength_nm_dtype)


class DimensionalObject:
    """
    Internal class for inheriting the data model shared by all public objects.

    It declares the dimensional metrics (`ndim`, `spectral_size`,
    `spatial_shape`, `spatial_size`), the uncertainty accessors and the common
    string representation. `SpectralAxisObject` adds the spectral axis and
    arithmetic; `ColorObject` adds the color system and the display pipeline.
    The second axis is always spatial, so `spatial_shape` is `()` for 1D
    objects, `(length,)` for 2D ones, and `(width, height)` for 3D ones.

    `ndim` is a class-level property of the object family, not of a particular
    array: subclasses declare it and are responsible for validating the stored
    data against it.
    """
    spectral_dist: npt.NDArray[np.floating] = NotImplemented
    uncertainty: Uncertainty | None = None
    name: object = None

    ndim: ClassVar[int] = NotImplemented

    @property
    def spectral_size(self) -> int:
        """ Returns the spectral axis length. """
        # Alternative `self.wavelength_nm.size` is not used because
        # `wavelength_nm` is not always implemented.
        return cast(int, self.spectral_dist.shape[0])

    @property
    def spatial_size(self) -> int:
        """ Returns the total number of (photo)spectra stored in the object. """
        return prod(self.spatial_shape)

    @property
    def spatial_shape(self) -> tuple[int, ...]:
        """ Returns the spatial axes shape: length of the set or (width, height). """
        return self.spectral_dist.shape[1:]

    @property
    def standard_deviation(self) -> npt.NDArray[np.floating] | None:
        """ Read-only standard deviations, or None if there is no uncertainty. """
        if self.uncertainty is None:
            return None
        return self.uncertainty.standard_deviation

    @property
    def covariance_matrix(self) -> npt.NDArray[np.floating] | None:
        """
        Read-only full covariance matrix, materialized on access.

        Mutating the returned array does not change the stored uncertainty;
        replace it through `uncertainty` instead.
        """
        if self.uncertainty is None:
            return None
        return self.uncertainty.covariance_matrix

    def _repr_metadata_config(self) -> dict[str, str]:
        """ Generates the name and size entries of the string representation. """
        # Name preparation
        if self.name is None:
            repr_config: dict[str, str] = {}
        else:
            if isinstance(self.name, str):
                name_str = f"'{self.name}'"
            else:
                name_str = str(self.name)
            repr_config = {
                'name': name_str,
            }
        # Size preparation
        spatial_shape = self.spatial_shape
        size_str = f'{self.spectral_size} spectral'
        if spatial_shape:
            if len(spatial_shape) == 1:
                spatial_info = spatial_shape[0]
            else:
                spatial_info = str(spatial_shape).replace(', ', ' × ')
            size_str += f' × {spatial_info} spatial'
        size_str += ' data points'
        return repr_config | {'size': size_str}

    def _repr_data_config(self) -> dict[str, str]:
        """ Generates the data entries of the string representation. """
        repr_config: dict[str, str] = {
            'spectral_dist': repr_generator(self.spectral_dist)
        }
        if self.uncertainty is not None:
            if self.spectral_dist.ndim > 1:
                # Perf: a summary avoids materializing a full std/covariance
                # array just to print a few rows or a generic placeholder.
                # repr on 21 x 500 x 1000 cube with std: 98.4 -> 0.10 ms.
                repr_config |= {'uncertainty': repr(self.uncertainty)}
            elif self.uncertainty.is_covariance:
                repr_config |= {
                    'covariance_matrix': repr_generator(self.uncertainty.covariance_matrix)
                }
            else:
                repr_config |= {
                    'standard_deviation': repr_generator(self.uncertainty.standard_deviation)
                }
        return repr_config

    def _generate_repr_config(self) -> dict[str, str]:
        """ Generates configuration for string representation in __repr__() """
        return self._repr_metadata_config() | self._repr_data_config()

    @override
    def __repr__(self) -> str:
        """
        Returns a string representation of the object.
        The string is formatted based on the `_generate_repr_config`, unique for different classes.
        """
        repr_config = self._generate_repr_config()
        output = f'{self.__class__.__name__}('
        for key, value in repr_config.items():
            output += f'\n\t{key} = {value.replace("\n", "\n\t")},'
        output = output[:-1] # removing the last comma
        output += '\n)'
        return output


class SpectralAxisObject(DimensionalObject, UniformSpectralGrid):
    """
    Internal class for objects indexed by a spectral axis.

    The first axis is a wavelength or filter-band axis, as opposed to the
    color-channel axis of `ColorObject`. It is shared by continuous spectra
    (`SpectralObject`), photometric measurements (`PhotospectralObject`) and
    filter profiles (`FilterObject`). Adds the wavelength axis, spectral grid
    helpers and element-wise arithmetic on top of `DimensionalObject`.
    """
    wavelength_nm: npt.NDArray[np.integer] = NotImplemented  # the own spectral axis or the wavelength range of the filter set

    wavelength_nm_dtype: Final[npt.DTypeLike] = wavelength_nm_dtype
    spectral_dist_dtype: Final[npt.DTypeLike] = spectral_dist_dtype
    uncertainty_dtype: Final[npt.DTypeLike] = uncertainty_dtype

    # Reflected operators must handle `ndarray <op> object` as a whole array;
    # otherwise NumPy builds an object array of the operation results.
    __array_ufunc__: ClassVar[None] = None

    @classmethod
    def _from_trusted_arrays(
        cls,
        wavelength_nm: npt.NDArray[np.integer],
        spectral_dist: npt.NDArray[np.floating],
        uncertainty: Uncertainty | None,
        name: object = None
    ) -> Self:
        """ Internal fast constructor for already validated, owned arrays. """
        obj = object.__new__(cls)
        obj.wavelength_nm = wavelength_nm.copy()
        obj.spectral_dist = spectral_dist
        obj.uncertainty = uncertainty
        obj.name = name
        return obj

    def _as_operand(self) -> 'SpectralAxisObject':
        """
        Returns the representation in which this object participates in arithmetic.

        Plain data objects are their own operands. Specialized families may
        override this method to return a plain representation instead, for
        example a filter profile that participates as a `Spectrum`.
        """
        return self

    @classmethod
    def stub(cls, name: object = None) -> Self:  # pyright: ignore[reportUnusedParameter]
        """
        Initializes a stub object in case of data problems.
        Implemented in the inherited classes.
        """
        raise NotImplementedError('Implemented in the inherited classes.')

    def convert_from_photon_spectral_density(self) -> Self:
        """
        Returns a new SpectralAxisObject converted from photon spectral density
        to energy spectral density, using the fact that E = h c / λ.
        Implemented in the inherited classes.
        """
        raise NotImplementedError('Implemented in the inherited classes.')

    def convert_from_energy_spectral_density_per_frequency(self) -> Self:
        """
        Returns a new SpectralAxisObject converted from frequency spectral density
        to energy spectral density, using the fact that f_λ = f_ν c / λ².
        Implemented in the inherited classes.
        """
        raise NotImplementedError('Implemented in the inherited classes.')

    def _apply_element_wise_operation(
        self,
        other: 'SpectralAxisObject',  # pyright: ignore[reportUnusedParameter]
        value_handling: ValueHandler,  # pyright: ignore[reportUnusedParameter]
        uncertainty_handling: UncertaintyHandler  # pyright: ignore[reportUnusedParameter]
    ) -> Self:
        """
        Returns a new object formed from element-wise operation.
        Implemented in the inherited classes.

        Args:
        - other: Another SpectralAxisObject for element-wise operations.
        - value_handling: Function to handle the value transformation.
        - uncertainty_handling: Function to handle the uncertainty propagation.

        Returns:
        - A new (photo)spectral object with the element-wise operation applied.
        """
        raise NotImplementedError('Implemented in the inherited classes.')

    def _apply_spectral_operation(
        self,
        other: 'SpectralAxisObject',
        value_handling: ValueHandler,
        uncertainty_handling: UncertaintyHandler
    ) -> Self:
        """
        Returns a new object formed from an operation defined on the spectral
        distribution rather than on its photometric integrals.
        By default, it is equivalent to the element-wise operation.

        Args:
        - other: Another SpectralAxisObject for the operation.
        - value_handling: Function to handle the value transformation.
        - uncertainty_handling: Function to handle the uncertainty propagation.

        Returns:
        - A new object with the spectral operation applied.
        """
        return self._apply_element_wise_operation(other, value_handling, uncertainty_handling)

    def _apply_scalar_operation(
        self,
        operand: npt.ArrayLike,
        value_handling: ValueHandler,
        uncertainty_handling: UncertaintyHandler
    ) -> Self:
        """
        Returns a new object of the same class transformed according to the operator.

        Args:
        - operand: A scalar or array-like value for the operation.
        - value_handling: Function to handle the value transformation.
        - uncertainty_handling: Function to handle the uncertainty propagation.

        Returns:
        - A new (photo)spectral object with the scalar operation applied.
        """
        # Perf: shallow copy avoids copying the full spectral array; the result
        # gets a new array below. cube * scalar (61 x 100 x 100): 3.68 -> 0.44 ms.
        output = copy(self)
        output.spectral_dist = value_handling(self.spectral_dist, operand)
        output.uncertainty = uncertainty_handling(self.spectral_dist, self.uncertainty, operand, None)
        return output

    def __add__(self, other: 'SpectralAxisObject | npt.ArrayLike') -> Self:
        """
        Implements the addition operator.

        Returns:
        - A new (photo)spectral object with element-wise or scalar addition applied.
        """
        if isinstance(other, SpectralAxisObject):
            return self._apply_element_wise_operation(other._as_operand(), add_value, add_uncertainty)
        else:
            return self._apply_scalar_operation(other, add_value, add_uncertainty)

    def __sub__(self, other: 'SpectralAxisObject | npt.ArrayLike') -> Self:
        """
        Implements the subtraction operator.

        Returns:
        - A new (photo)spectral object with element-wise or scalar subtraction applied.
        """
        if isinstance(other, SpectralAxisObject):
            return self._apply_element_wise_operation(other._as_operand(), sub_value, sub_uncertainty)
        else:
            return self._apply_scalar_operation(other, sub_value, sub_uncertainty)

    def __mul__(self, other: 'SpectralAxisObject | npt.ArrayLike') -> Self:
        """
        Implements the multiplication operator.

        Returns:
        - A new object with spectral (element-wise) or scalar multiplication applied.
        """
        if isinstance(other, SpectralAxisObject):
            return self._apply_spectral_operation(other._as_operand(), mul_value, mul_uncertainty)
        else:
            return self._apply_scalar_operation(other, mul_value, mul_uncertainty)

    def __truediv__(self, other: 'SpectralAxisObject | npt.ArrayLike') -> Self:
        """
        Implements the division operator.

        Returns:
        - A new object with spectral (element-wise) or scalar division applied.
        """
        if isinstance(other, SpectralAxisObject):
            return self._apply_spectral_operation(other._as_operand(), div_value, div_uncertainty)
        else:
            return self._apply_scalar_operation(other, div_value, div_uncertainty)

    def __radd__(self, other: 'SpectralAxisObject | npt.ArrayLike') -> Self:
        """
        Implements the reflected addition operator (`other + self`).
        """
        return self.__add__(other)

    def __rsub__(self, other: 'SpectralAxisObject | npt.ArrayLike') -> Self:
        """
        Implements the reflected subtraction operator (`other - self`).
        """
        if isinstance(other, SpectralAxisObject):
            return self._apply_element_wise_operation(other._as_operand(), rsub_value, sub_uncertainty)
        else:
            return self._apply_scalar_operation(other, rsub_value, sub_uncertainty)

    def __rmul__(self, other: 'SpectralAxisObject | npt.ArrayLike') -> Self:
        """
        Implements the reflected multiplication operator (`other * self`).
        """
        return self.__mul__(other)

    def __rtruediv__(self, other: 'SpectralAxisObject | npt.ArrayLike') -> Self:
        """
        Implements the reflected division operator (`other / self`).
        """
        if isinstance(other, SpectralAxisObject):
            return self._apply_spectral_operation(other._as_operand(), rdiv_value, rdiv_uncertainty)
        else:
            return self._apply_scalar_operation(other, rdiv_value, rdiv_uncertainty)

    def _comparison_wavelengths(self) -> npt.ArrayLike | None:
        """
        Returns the wavelength axis used by `__eq__` and `__hash__`.

        Photospectral objects do not store their own wavelength array and
        override this method to expose the filter-set grid.
        """
        if self.wavelength_nm is NotImplemented:
            return None
        return self.wavelength_nm

    @override
    def __eq__(self, other: object) -> bool:
        """
        Checks equality with another SpectralAxisObject instance.

        Returns:
        - True if both wavelength and spectral distribution arrays are equal.
        """
        if isinstance(other, SpectralAxisObject):
            self_wavelengths = self._comparison_wavelengths()
            other_wavelengths = other._comparison_wavelengths()
            if self_wavelengths is None or other_wavelengths is None:
                return False
            return np.array_equal(self_wavelengths, other_wavelengths) and np.array_equal(self.spectral_dist, other.spectral_dist)
        return False

    @override
    def __hash__(self) -> int:
        """
        Hashes the spectral data consistently with `__eq__`.

        Wavelengths and values are converted to a canonical representation
        before hashing, so equal objects hash equally regardless of their
        input array dtype or signed zeros. Names and uncertainties are ignored
        because `__eq__` ignores them too.

        Objects remain mutable; do not modify an object while it is used as a
        dictionary key or set member.
        """
        wavelengths = self._comparison_wavelengths()
        if wavelengths is None:
            # A SpectralAxisObject without a wavelength axis cannot be compared by
            # content, so fall back to identity semantics for hashing.
            return object.__hash__(self)
        wavelength_array = np.ascontiguousarray(wavelengths, dtype=np.float64)
        values = np.ascontiguousarray(self.spectral_dist, dtype=np.float64)
        # `+ 0.` turns -0. into 0., which compares equal but has other bytes.
        wavelength_array = wavelength_array + 0.
        values = values + 0.
        return hash((
            wavelength_array.shape,
            wavelength_array.tobytes(),
            values.shape,
            values.tobytes(),
        ))

    @override
    def _repr_data_config(self) -> dict[str, str]:
        """ Generates the spectral axis and data entries of the representation. """
        if self.wavelength_nm is NotImplemented:
            nm_str = 'NotImplemented'
        else:
            nm_str = repr_generator(self.wavelength_nm)
        return {'wavelength_nm': nm_str} | super()._repr_data_config()


# For type checkers, this structure needed to set a dimensional hierarchy between classes
LowerDimensionalType = TypeVar('LowerDimensionalType', bound='SpectralAxisObject')
HigherDimensionalType = TypeVar('HigherDimensionalType', bound='SpectralAxisObject')


class Item[HigherDimensionalType: SpectralAxisObject](SpectralAxisObject):
    """
    Internal class for inheriting spatial data properties (1D).
    Represents a single spectrum.
    """

    ndim: ClassVar[int] = 1


class Set[HigherDimensionalType: SpectralAxisObject, LowerDimensionalType: SpectralAxisObject](SpectralAxisObject):
    """
    Internal class for inheriting spatial data properties (2D).
    Represents a set of spectra.
    """

    ndim: ClassVar[int] = 2

    def __len__(self) -> int:
        """ Returns the spatial axis length (alias for .spatial_size). """
        return self.spatial_size

    def __iter__(self) -> Iterator[Self]:
        """ Creates an iterator over the elements in the set. """
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, item: int | slice) -> Self:
        """ Returns the spatial axis element or slice. """
        # Perf: copy metadata instead of deep-copying the whole object.
        # Slicing 10 of 100 spectra from a 61 x 100 set: 0.35 -> 0.003 ms.
        output = copy(self)
        if isinstance(output.wavelength_nm, np.ndarray):  # pyright: ignore[reportUnnecessaryIsInstance]
            output.wavelength_nm = output.wavelength_nm.copy()
        output.spectral_dist = output.spectral_dist[:,item]
        if output.uncertainty is not None:
            output.uncertainty = output.uncertainty.index_spatial(item)
        return output


class Cube[LowerDimensionalType: SpectralAxisObject](SpectralAxisObject):
    """
    Internal class for inheriting spatial data properties (3D).
    Represents a cube of spectra.
    """

    ndim: ClassVar[int] = 3

    def downscale(
        self,
        pixels_limit: int
    ) -> Self:
        """
        Brings the spatial resolution of the cube to approximately match the number of pixels.

        Args:
        - pixels_limit: Target maximum number of pixels in the output.
        """
        # Perf: copy only the decimated data, not the whole cube.
        # cube.downscale(1000) on 61 x 100 x 100: 0.39 -> 0.07 ms.
        output = copy(self)
        if isinstance(output.wavelength_nm, np.ndarray):  # pyright: ignore[reportUnnecessaryIsInstance]
            output.wavelength_nm = output.wavelength_nm.copy()
        output.spectral_dist = spatial_downscaling(output.spectral_dist, None, pixels_limit)[0].copy()
        if output.uncertainty is not None:
            output.uncertainty = deepcopy(output.uncertainty.downscale_spatial(pixels_limit))
        return output

    def flatten(self) -> LowerDimensionalType:
        """
        Returns a (photo)spectral set with linearized spatial axis.
        Implemented in the inherited classes.
        """
        raise NotImplementedError('Implemented in the inherited classes.')

    @property
    def width(self) -> int:
        """ Returns horizontal spatial axis length. """
        return self.spatial_shape[0]

    @property
    def height(self) -> int:
        """ Returns vertical spatial axis length. """
        return self.spatial_shape[1]
