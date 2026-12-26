"""
Measurement uncertainty storage and first-order propagation.

`Uncertainty` stores either compact variances `(n, *spatial)` or a full
covariance matrix `(n, n, *spatial)`. The compact form is kept as long as no
operation creates correlations between spectral points.

A shared `(n, n)` covariance matrix may be stored once and broadcast over
spatial axes. `Uncertainty.covariance_matrix` materializes a full array on
access; internal code uses `variance`, `covariance_input()` and `propagate()`
to avoid that allocation.

Covariance validation policy. Construction and `validate()` check the cheap
invariants: shape, finiteness, symmetry and non-negative diagonal. Full
positive semidefiniteness is checked only by `principal_axes()`, which already
performs an eigendecomposition. A full PSD check at construction would be
O(n**3) per matrix, including batched spatial axes, and would dominate common
spectral operations. `from_covariance_unchecked()` is therefore a trusted
internal API: callers must provide a valid covariance.
"""

from math import ceil, prod, sqrt
from sys import float_info
from typing import Final, Self, cast, override

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix, issparse

from .algebra import broadcast_means
from .auxiliary import COVARIANCE_RTOL
from .errors import (
    AsymmetricCovarianceError,
    InconsistentDerivativeShapeError,
    InconsistentUncertaintyShapeError,
    InconsistentUncertaintySizeError,
    IndefiniteCovarianceError,
    NegativeStandardDeviationError,
    NegativeVarianceError,
    NonFiniteCovarianceError,
    UncertaintyOverflowError,
    non_finite_values_warning,
)

type CovarianceResult = npt.NDArray[np.floating] | float | None

_DENSE_OPERATOR_LIMIT: Final[int] = 4096

# `std**2` overflows exactly when `std` exceeds this value; comparing the
# maximum avoids both the `errstate` context and a raw NumPy warning.
_MAX_FINITE_STANDARD_DEVIATION = sqrt(float_info.max)


def _broadcast_to_shape(
    array: npt.NDArray[np.floating],
    shape: tuple[int, ...]
) -> npt.NDArray[np.floating]:
    """ Appends missing spatial axes and broadcasts to `shape` without copying. """
    if array.shape == shape:
        return array
    if array.ndim < len(shape):
        array = array.reshape((*array.shape, *((1,) * (len(shape) - array.ndim))))
    return np.broadcast_to(array, shape)


def _diagonal_from_variance(
    variance: npt.NDArray[np.floating]
) -> npt.NDArray[np.floating]:
    """ Builds a `(n, n, *spatial)` covariance matrix from variances `(n, *spatial)`. """
    n = cast(int, variance.shape[0])
    covariance = np.zeros((n, n, *variance.shape[1:]), dtype=np.float64)
    indices = np.arange(n)
    covariance[indices, indices] = variance
    return covariance


def _zero_tolerated_negative_variances(
    covariance: npt.NDArray[np.floating],
    diagonal: npt.NDArray[np.floating],
) -> None:
    """
    Replaces negative diagonal entries with zeros in place.

    Called only after `_validate_covariance()`, so every remaining negative
    entry is within the roundoff tolerance and cannot represent a physical
    variance. Normalizing them once keeps the stored matrix consistent with
    `variance` and prevents `standard_deviation` from returning `nan`.
    """
    if diagonal.size and diagonal.min() < 0:
        indices = np.arange(cast(int, covariance.shape[0]))
        covariance[indices, indices] = np.maximum(diagonal, 0.)


def propagate_covariance(
    cov: npt.ArrayLike,
    matrix: npt.ArrayLike
) -> npt.NDArray[np.floating]:
    """
    Applies a linear operator to a covariance matrix:
    `C_out = matrix @ C_in @ matrix.T`.

    Supports covariance matrices with spatial axes: `C_in` has shape
    `(n, n, *spatial)`, `matrix` has shape `(m, n)`, and the result has shape
    `(m, m, *spatial)`.
    """
    cov = np.asarray(cov, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)
    if cov.ndim < 2:
        raise ValueError(f'Covariance matrix must have at least 2 dimensions, not {cov.ndim}')
    if matrix.ndim != 2:
        raise ValueError(f'Linear operator must have 2 dimensions, not {matrix.ndim}')
    n = cast(int, cov.shape[0])
    if cov.shape[1] != n:
        raise ValueError(f'Covariance matrix must be square, not {cov.shape[:2]}')
    if matrix.shape[1] != n:
        raise ValueError(
            f'Linear operator shape {matrix.shape} does not match the covariance size {n}'
        )
    m = cast(int, matrix.shape[0])
    spatial_shape = cov.shape[2:]
    # Fold all spatial axes into one to use a single BLAS matrix multiplication
    # for `matrix @ cov`. A direct three-operand `einsum` is orders of magnitude
    # slower for large spectra because it does not use the optimized BLAS path.
    intermediate = matrix @ cov.reshape(n, -1)
    if not spatial_shape:
        # Perf: a plain matrix product avoids the two-operand `einsum` path
        # construction. For a 3x3 color covariance this is ~18 -> ~1.5 µs.
        return cast(npt.NDArray[np.floating], intermediate @ matrix.T)
    intermediate = intermediate.reshape((m, n, *spatial_shape))
    # `optimize=True` only builds a contraction path; with two operands there
    # is nothing to choose, while the path search itself dominated small
    # spatial arrays (measured ~1.0 -> ~0.18 ms for a 3x3x100x100 covariance).
    return cast(
        npt.NDArray[np.floating],
        np.einsum('aj...,bj->ab...', intermediate, matrix),
    )


def _prepare_covariance(
    cov: npt.ArrayLike,
    weight: npt.NDArray[np.floating]
) -> npt.NDArray[np.floating]:
    """ Brings a covariance or variance array to the `(n, n, *spatial)` form. """
    cov = np.asarray(cov, dtype=np.float64)
    if weight.ndim == 0:
        return cov
    n = cast(int, weight.shape[0])
    if cov.shape == weight.shape:
        return _diagonal_from_variance(cov)
    if cov.ndim == 1 and cov.shape[0] == n:
        cov = _diagonal_from_variance(cov)
    if cov.ndim >= 2 and cov.shape[:2] == (n, n):
        extra = weight.ndim - (cov.ndim - 1)
        if extra < 0:
            raise ValueError(f'Covariance shape {cov.shape} does not match data shape {weight.shape}')
        return cov.reshape((*cov.shape, *((1,) * extra)))
    raise ValueError(f'Covariance shape {cov.shape} does not match data shape {weight.shape}')


def _covariance_term(
    cov: npt.ArrayLike | None,
    weight: npt.NDArray[np.floating]
) -> npt.NDArray[np.floating] | None:
    """ Returns `cov[i, j] * weight[i] * weight[j]` for first-order propagation. """
    if cov is None:
        return None
    cov_array = np.asarray(cov, dtype=np.float64)
    if cov_array.ndim == 0:
        return _diagonal_from_variance(weight**2 * cov_array.item())
    covariance = _prepare_covariance(cov_array, weight)
    target_shape = (weight.shape[0], weight.shape[0], *weight.shape[1:])
    return np.broadcast_to(covariance, target_shape) * weight[:, np.newaxis] * weight[np.newaxis, :]


def combine_covariance_terms(
    cov_x: npt.ArrayLike | None,
    weight_x: npt.ArrayLike,
    cov_y: npt.ArrayLike | None,
    weight_y: npt.ArrayLike
) -> CovarianceResult:
    """
    Combines two first-order covariance contributions:
    `C_x[i, j] * weight_x[i] * weight_x[j] + C_y[i, j] * weight_y[i] * weight_y[j]`.

    The weights are the derivatives of the output with respect to each input.
    Covariances may be full matrices or compact variance arrays; `None` means
    that the corresponding input has no uncertainty.
    """
    if cov_x is None and cov_y is None:
        return None
    weight_x = np.asarray(weight_x, dtype=np.float64)
    weight_y = np.asarray(weight_y, dtype=np.float64)
    if weight_x.ndim == 0 and weight_y.ndim == 0:
        total = 0.
        if cov_x is not None:
            total += weight_x.item() * weight_x.item() * cast(float, np.asarray(cov_x).item())
        if cov_y is not None:
            total += weight_y.item() * weight_y.item() * cast(float, np.asarray(cov_y).item())
        return total if not np.allclose(total, 0) else None
    if weight_x.ndim == 0:
        weight_x = np.broadcast_to(weight_x, weight_y.shape)
    elif weight_y.ndim == 0:
        weight_y = np.broadcast_to(weight_y, weight_x.shape)
    terms = (
        _covariance_term(cov_x, weight_x),
        _covariance_term(cov_y, weight_y),
    )
    covariance = sum(term for term in terms if term is not None)
    return cast(npt.NDArray[np.floating], np.asarray(covariance)) if not np.allclose(covariance, 0) else None


def _check_covariance_symmetry(
    covariance: npt.NDArray[np.floating],
    name: object = None
) -> None:
    """
    Rejects a covariance matrix that is not symmetric within roundoff.

    The comparison is relative to the largest entry of the same matrix, so the
    tolerance is meaningful for tiny and huge covariances alike.
    """
    if covariance.size == 0:
        return
    transposed = np.swapaxes(covariance, 0, 1)
    scale = np.max(np.abs(covariance), axis=(0, 1), keepdims=True)
    if np.any(np.abs(covariance - transposed) > COVARIANCE_RTOL * scale):
        raise AsymmetricCovarianceError(name)


def _eigh_covariance(
    covariance: npt.NDArray[np.floating],
    data_shape: tuple[int, ...],
    name: object
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """
    Decomposes a validated shared `(n, n)` or batched covariance.

    Eigenvalues are returned in descending order. Small negative eigenvalues
    caused by roundoff are clamped to zero; a substantially indefinite matrix
    raises `IndefiniteCovarianceError`.
    """
    n = data_shape[0]
    spatial_shape = data_shape[1:]
    if n == 0:
        return (
            np.empty((0, *spatial_shape), dtype=np.float64),
            np.empty((0, 0, *spatial_shape), dtype=np.float64),
        )
    _check_covariance_symmetry(covariance, name)
    shared = covariance.ndim == 2
    matrix = covariance if shared else np.moveaxis(covariance, (0, 1), (-2, -1))
    transposed = np.swapaxes(matrix, -2, -1)
    # Remove roundoff-level asymmetry before LAPACK, which reads only one
    # triangle and would otherwise silently ignore the other one.
    # Halve before adding: a covariance entry near the float maximum would
    # otherwise overflow in `matrix + transposed` even when it is diagonal.
    matrix = 0.5 * matrix + 0.5 * transposed
    try:
        values, vectors = np.linalg.eigh(matrix)
    except np.linalg.LinAlgError as exc:
        raise IndefiniteCovarianceError(name) from exc
    value_scale = np.max(np.abs(values), axis=-1, keepdims=True)
    if np.any(values < -COVARIANCE_RTOL * value_scale):
        raise IndefiniteCovarianceError(name)
    values = np.maximum(values, 0.)
    # `eigh` returns ascending eigenvalues; the public contract is descending.
    values = values[..., ::-1]
    vectors = vectors[..., ::-1]
    eigenvalues = np.moveaxis(values, -1, 0)
    eigenvectors = np.moveaxis(vectors, (-2, -1), (0, 1))
    if shared:
        # Perf: decompose once and broadcast over pixels instead of repeating
        # the `eigh` call for every spatial element of a shared covariance.
        eigenvalues = _broadcast_to_shape(eigenvalues, (n, *spatial_shape))
        eigenvectors = _broadcast_to_shape(eigenvectors, (n, n, *spatial_shape))
    return (
        cast(npt.NDArray[np.floating], eigenvalues),
        cast(npt.NDArray[np.floating], eigenvectors),
    )


class Uncertainty:
    """
    Measurement uncertainty of a (photo)spectral object.

    The compact representation stores only variances `(n, *spatial)` while the
    spectral axis is uncorrelated. A full covariance matrix `(n, n, *spatial)`
    is stored when the input or an operation introduces correlations between
    spectral points. A shared covariance matrix may also be stored as `(n, n)`
    and broadcast over spatial axes when needed.

    `standard_deviation` is the square root of the diagonal, and
    `covariance_matrix` is a full materialization. Both are read-only views of
    the stored uncertainty: mutating the returned array does not change the
    representation. Use `from_covariance()` or `from_input()` to replace it.
    Negative variances within a relative roundoff tolerance are stored as zero
    for validated covariance inputs; larger negative variances are rejected.
    """

    __slots__: tuple[str, ...] = ('_covariance_matrix', '_data_shape', '_variance')

    _variance: npt.NDArray[np.floating] | None
    _covariance_matrix: npt.NDArray[np.floating] | None
    _data_shape: tuple[int, ...]

    def __init__(
        self,
        *,
        variance: npt.NDArray[np.floating] | None = None,
        covariance_matrix: npt.NDArray[np.floating] | None = None,
        data_shape: tuple[int, ...]
    ) -> None:
        """ Stores exactly one of variances or a covariance matrix. """
        if (variance is None) == (covariance_matrix is None):
            raise ValueError('Exactly one of variance and covariance_matrix must be provided')
        self._variance = variance
        self._covariance_matrix = covariance_matrix
        self._data_shape = data_shape

    @classmethod
    def from_variance_unchecked(
        cls,
        variance: npt.ArrayLike,
        data_shape: tuple[int, ...]
    ) -> Self:
        """ Creates a compact uncertainty without validation (internal use). """
        array = np.asarray(variance, dtype=np.float64)
        return cls(variance=array, data_shape=data_shape)

    @classmethod
    def from_covariance_unchecked(
        cls,
        covariance_matrix: npt.ArrayLike,
        data_shape: tuple[int, ...]
    ) -> Self:
        """ Creates a covariance uncertainty without validation (internal use). """
        array = np.asarray(covariance_matrix, dtype=np.float64)
        return cls(covariance_matrix=array, data_shape=data_shape)

    @classmethod
    def from_standard_deviation(
        cls,
        standard_deviation: npt.ArrayLike,
        data_shape: tuple[int, ...] | None = None,
        name: object = None
    ) -> Self:
        """
        Creates an uncertainty from standard deviations `(n, *spatial)`.

        Non-finite standard deviations are replaced with zeros after a
        `NonFiniteValuesWarning`.
        """
        std = np.array(standard_deviation, dtype=np.float64)
        if data_shape is None:
            data_shape = std.shape
        if std.shape != data_shape:
            raise InconsistentUncertaintyShapeError(std.shape, data_shape, name)
        non_finite = ~np.isfinite(std)
        if np.any(non_finite):
            std[non_finite] = 0.
            non_finite_values_warning('standard deviation', name)
        if np.any(std < 0):
            raise NegativeStandardDeviationError(name)
        if std.size and float(std.max()) > _MAX_FINITE_STANDARD_DEVIATION:
            raise UncertaintyOverflowError(
                'Standard deviation is too large: its square is not finite.'
            )
        return cls.from_variance_unchecked(std**2, data_shape)

    @classmethod
    def from_covariance(
        cls,
        covariance_matrix: npt.ArrayLike,
        data_shape: tuple[int, ...],
        name: object = None
    ) -> Self:
        """
        Creates an uncertainty from a covariance matrix `(n, n, *spatial)`.

        Negative diagonal entries within the roundoff tolerance are treated as
        zero, so the resulting object always has non-negative variances. The
        matrix is checked for shape, finiteness, symmetry and non-negative
        diagonal. Positive semidefiniteness is checked lazily by
        `principal_axes()`, because a full eigendecomposition would be too
        expensive for every covariance construction.
        """
        return cls._from_covariance_owned(
            np.array(covariance_matrix, dtype=np.float64), data_shape, name
        )

    @classmethod
    def _from_covariance_owned(
        cls,
        covariance_matrix: npt.NDArray[np.floating],
        data_shape: tuple[int, ...],
        name: object = None
    ) -> Self:
        """
        Validates a covariance and takes ownership of its array.

        Internal counterpart of `from_covariance()` for freshly allocated
        matrices: skipping the defensive copy avoids a second full-size
        allocation during covariance extension and propagation.
        """
        # Perf: the caller owns the freshly allocated matrix, so no copy.
        covariance = np.asarray(covariance_matrix, dtype=np.float64)
        diagonal = cls._validate_covariance(covariance, data_shape, name)
        _zero_tolerated_negative_variances(covariance, diagonal)
        return cls.from_covariance_unchecked(covariance, data_shape)

    @classmethod
    def from_input(
        cls,
        uncertainty: 'npt.ArrayLike | Uncertainty',
        data_shape: tuple[int, ...],
        name: object = None
    ) -> Self:
        """
        Classifies an input as standard deviations or a covariance matrix,
        validates it, and returns the corresponding `Uncertainty`.

        A shared `(n, n)` covariance is accepted for objects with spatial axes
        and is stored once.
        """
        if isinstance(uncertainty, Uncertainty):
            uncertainty.validate(data_shape, name)
            return cast(Self, uncertainty)
        array = np.array(uncertainty, dtype=np.float64)
        n = data_shape[0]
        if array.ndim == 0 or array.shape[0] != n:
            received = 0 if array.ndim == 0 else array.shape[0]
            raise InconsistentUncertaintySizeError(received, n, name)
        if array.shape == data_shape:
            return cls.from_standard_deviation(array, data_shape, name)
        expected_covariance_shape = (n, n, *data_shape[1:])
        if array.shape in (expected_covariance_shape, (n, n)):
            return cls.from_covariance(array, data_shape, name)
        if array.ndim == len(data_shape) + 1:
            raise InconsistentUncertaintyShapeError(array.shape, expected_covariance_shape, name)
        raise InconsistentUncertaintyShapeError(array.shape, data_shape, name)

    @staticmethod
    def _validate_covariance(
        covariance: npt.NDArray[np.floating],
        data_shape: tuple[int, ...],
        name: object = None
    ) -> npt.NDArray[np.floating]:
        """
        Checks the cheap covariance invariants and returns the diagonal.

        Shape, finiteness, symmetry and non-negative diagonal are checked here.
        Full positive semidefiniteness is deliberately deferred to
        `principal_axes()`; see the module docstring for the cost rationale.
        """
        n = data_shape[0]
        expected_shape = (n, n, *data_shape[1:])
        if covariance.shape not in (expected_shape, (n, n)):
            raise InconsistentUncertaintyShapeError(covariance.shape, expected_shape, name)
        if not np.all(np.isfinite(covariance)):
            raise NonFiniteCovarianceError(name)
        _check_covariance_symmetry(covariance, name)
        # The largest variance of the same spatial element sets the local
        # scale. Off-diagonal entries are deliberately excluded: a huge
        # correlation must not excuse a negative variance, and a per-element
        # scale keeps a bright pixel from masking an invalid dark one.
        diagonal = cast(
            npt.NDArray[np.floating],
            np.einsum('ii...->i...', covariance),
        )
        if n == 0:
            return diagonal
        scale = np.max(np.abs(diagonal), axis=0)
        if (diagonal < -COVARIANCE_RTOL * scale).any():
            raise NegativeVarianceError(name)
        return diagonal

    def validate(self, data_shape: tuple[int, ...], name: object = None) -> None:
        """
        Checks the storage against `data_shape` and revalidates the cheap
        covariance invariants. Full PSD is checked by `principal_axes()`.
        """
        n = data_shape[0]
        if self.spectral_size != n:
            raise InconsistentUncertaintySizeError(self.spectral_size, n, name)
        if self._variance is not None:
            if self._variance.shape != data_shape:
                raise InconsistentUncertaintyShapeError(self._variance.shape, data_shape, name)
        else:
            covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
            _ = self._validate_covariance(covariance, data_shape, name)

    def _raise_if_non_finite(self, operation: str) -> None:
        """ Rejects a computed variance or covariance that overflowed to `inf` or `nan`. """
        values = (
            self._variance if self._variance is not None
            else cast(npt.NDArray[np.floating], self._covariance_matrix)
        )
        if not np.all(np.isfinite(values)):
            raise UncertaintyOverflowError(
                f'{operation} produced a non-finite variance or covariance; the values are too large.'
            )

    @property
    def data_shape(self) -> tuple[int, ...]:
        return self._data_shape

    @property
    def spectral_size(self) -> int:
        return self._data_shape[0]

    @property
    def spatial_shape(self) -> tuple[int, ...]:
        return self._data_shape[1:]

    @property
    def is_covariance(self) -> bool:
        """ `True` when correlations between spectral points are stored. """
        return self._covariance_matrix is not None

    @property
    def nbytes(self) -> int:
        """ Number of bytes used by the stored array, excluding object overhead. """
        if self._variance is not None:
            return self._variance.nbytes
        return cast(npt.NDArray[np.floating], self._covariance_matrix).nbytes

    @property
    def variance(self) -> npt.NDArray[np.floating]:
        """
        Variances `(n, *spatial)`, extracted from the covariance diagonal if needed.

        Roundoff-level negative diagonal entries are returned as zeros.
        A validated covariance is already normalized, so this only matters
        for objects created through the unchecked constructor.
        """
        if self._variance is not None:
            return self._variance
        covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
        variance = cast(npt.NDArray[np.floating], np.einsum('ii...->i...', covariance))
        variance = _broadcast_to_shape(variance, self._data_shape)
        # Perf: `.min()` avoids allocating a boolean mask on every access;
        # measured ~3.0 -> ~0.8 µs for a 121-point covariance.
        if variance.size and variance.min() < 0:
            return np.maximum(variance, 0.)
        return variance

    @property
    def standard_deviation(self) -> npt.NDArray[np.floating]:
        """ Standard deviations `(n, *spatial)`. """
        return cast(npt.NDArray[np.floating], np.sqrt(self.variance))

    @property
    def covariance_matrix(self) -> npt.NDArray[np.floating]:
        """
        Full covariance matrix `(n, n, *spatial)`.

        For the compact representation the diagonal matrix is materialized on
        access; this does not change the stored representation. For a shared
        matrix the result may be a read-only broadcast view.
        """
        if self._covariance_matrix is not None:
            target = (self.spectral_size, self.spectral_size, *self.spatial_shape)
            return _broadcast_to_shape(self._covariance_matrix, target)
        return _diagonal_from_variance(cast(npt.NDArray[np.floating], self._variance))

    def covariance_input(self) -> npt.NDArray[np.floating]:
        """ Returns compact variance or the stored covariance without broadcasting. """
        if self._covariance_matrix is not None:
            return self._covariance_matrix
        return cast(npt.NDArray[np.floating], self._variance)

    def principal_axes(
        self,
        name: object = None,
    ) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        """
        Returns the eigenvalues and eigenvectors of the covariance matrix.

        The covariance is decomposed as `C = V diag(eigenvalues) V.T`, with
        eigenvalues sorted in descending order. `eigenvectors[:, i, ...]` is
        the unit eigenvector of `eigenvalues[i, ...]`.

        A compact uncertainty is already diagonal: its eigenvectors are the
        coordinate axes, sorted by variance without calling `eigh`. A shared
        `(n, n)` covariance is decomposed once and broadcast over spatial axes.

        The sign of an eigenvector is arbitrary. Callers that assign meaning to
        the two opposite directions must fix it themselves.

        Raises:
        - `AsymmetricCovarianceError`: if a full covariance is not symmetric
          within the roundoff tolerance. Symmetry is checked at construction;
          this also covers unchecked inputs.
        - `IndefiniteCovarianceError`: if it has a substantially negative
          eigenvalue. This full check is deferred to this method because an
          eigendecomposition is too expensive for every covariance
          construction.
        - `NonFiniteCovarianceError`: if it contains non-finite values.
        - `ValueError`: if the covariance shape does not match the data shape.

        The full decomposition costs `O(n**3)` per matrix, so it is intended
        for small matrices such as three-channel colors, not for every
        spectral covariance by default.
        """
        if self.is_covariance:
            covariance = self.covariance_input()
            # The unchecked constructor bypasses `from_covariance()`; validate
            # here so LAPACK never receives a malformed or non-finite matrix.
            _ = self._validate_covariance(covariance, self.data_shape, name)
            return _eigh_covariance(covariance, self.data_shape, name)
        variance = self.variance
        n = self.spectral_size
        # `kind='stable'` keeps equal variances in coordinate order, so a
        # diagonal covariance has a reproducible basis.
        order = np.argsort(-variance, axis=0, kind='stable')
        eigenvalues = np.take_along_axis(variance, order, axis=0)
        eigenvectors = np.eye(n, dtype=np.float64)[:, order]
        return (
            eigenvalues,
            cast(npt.NDArray[np.floating], eigenvectors),
        )

    def select(self, indices: npt.ArrayLike | slice) -> Self:
        """ Selects spectral points, preserving the uncertainty representation. """
        if isinstance(indices, slice):
            indices = np.arange(self.spectral_size)[indices]
        else:
            indices = np.asarray(indices)
            if indices.dtype == np.bool_:
                indices = np.flatnonzero(indices)
        new_shape = (indices.size, *self.spatial_shape)
        if self._variance is not None:
            return self.from_variance_unchecked(self._variance[indices], new_shape)
        covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
        return self.from_covariance_unchecked(covariance[np.ix_(indices, indices)], new_shape)

    def index_spatial(self, item: int | slice) -> Self:
        """ Selects the first spatial axis, preserving the representation. """
        new_spatial = self._indexed_spatial_shape(item)
        new_shape = (self.spectral_size, *new_spatial)
        if self._variance is not None:
            return self.from_variance_unchecked(self._variance[(slice(None), item)], new_shape)
        covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
        if covariance.ndim == 2:
            return self.from_covariance_unchecked(covariance, new_shape)
        return self.from_covariance_unchecked(covariance[(slice(None), slice(None), item)], new_shape)

    def _indexed_spatial_shape(self, item: int | slice) -> tuple[int, ...]:
        if not self.spatial_shape:
            raise IndexError('The uncertainty has no spatial axes')
        if isinstance(item, int):
            return self.spatial_shape[1:]
        start, stop, step = item.indices(self.spatial_shape[0])
        return (len(range(start, stop, step)), *self.spatial_shape[1:])

    def reshape_spatial(self, shape: tuple[int, ...]) -> Self:
        """ Reinterprets spatial axes, e.g. for cube flattening. """
        new_shape = (self.spectral_size, *shape)
        if self._variance is not None:
            return self.from_variance_unchecked(self._variance.reshape(new_shape), new_shape)
        covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
        if covariance.ndim == 2:
            return self.from_covariance_unchecked(covariance, new_shape)
        return self.from_covariance_unchecked(
            covariance.reshape((self.spectral_size, self.spectral_size, *shape)),
            new_shape,
        )

    def mean_spatial(self) -> Self:
        """
        Reduces the uncertainty for the mean over all spatial axes.

        Spatial elements are treated as independent because the representation
        does not store spatial covariances, so for `P` elements
        `C_mean = mean_p(C_p) / P`. The spectral representation is preserved:
        compact variances stay compact and a full covariance stays full.

        Raises:
        - `ValueError`: if a spatial axis is empty.
        """
        if not self.spatial_shape:
            return self
        pixel_count = prod(self.spatial_shape)
        if pixel_count < 1:
            raise ValueError('Cannot average uncertainty over an empty spatial axis')
        new_shape = (self.spectral_size,)
        if self._variance is not None:
            variance = self.variance
            axes = tuple(range(1, variance.ndim))
            averaged = np.mean(variance, axis=axes) / pixel_count
            return self.from_variance_unchecked(averaged, new_shape)
        covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
        if covariance.ndim == 2:
            # The same matrix is shared by every spatial element.
            averaged_covariance = covariance / pixel_count
        else:
            axes = tuple(range(2, covariance.ndim))
            averaged_covariance = np.mean(covariance, axis=axes) / pixel_count
        return self.from_covariance_unchecked(
            cast(npt.NDArray[np.floating], averaged_covariance), new_shape
        )

    def pad_spectral(self, *, left: bool) -> Self:
        """ Adds one uncorrelated spectral point with zero variance. """
        n = self.spectral_size
        new_shape = (n + 1, *self.spatial_shape)
        if self._variance is not None:
            zeros = np.zeros((1, *self.spatial_shape), dtype=np.float64)
            variance = np.concatenate((zeros, self._variance)) if left else np.concatenate((self._variance, zeros))
            return self.from_variance_unchecked(variance, new_shape)
        covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
        extended = np.zeros(
            (n + 1, n + 1, *covariance.shape[2:]),
            dtype=np.float64,
        )
        if left:
            extended[1:, 1:] = covariance
        else:
            extended[:-1, :-1] = covariance
        return self.from_covariance_unchecked(extended, new_shape)

    def downscale_spatial(self, pixels_limit: int) -> Self:
        """ Decimates spatial axes in the same way as `spatial_downscaling()`. """
        if len(self.spatial_shape) != 2:
            return self
        x, y = self.spatial_shape
        factor = ceil(sqrt(x * y / pixels_limit))
        new_spatial = (
            (x + factor - 1) // factor,
            (y + factor - 1) // factor,
        )
        new_shape = (self.spectral_size, *new_spatial)
        if self._variance is not None:
            return self.from_variance_unchecked(self._variance[:, ::factor, ::factor], new_shape)
        covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
        if covariance.ndim == 2:
            return self.from_covariance_unchecked(covariance, new_shape)
        return self.from_covariance_unchecked(covariance[:, :, ::factor, ::factor], new_shape)

    def repeat_spatial(self, times: int) -> Self:
        """ Repeats every spatial axis, matching `np.repeat`-style upscaling. """
        if times < 1:
            raise ValueError(f'Repeat count must be positive, not {times}')
        new_shape = (self.spectral_size, *(dim * times for dim in self.spatial_shape))
        if self._variance is not None:
            variance = self._variance
            for axis in range(1, variance.ndim):
                variance = np.repeat(variance, times, axis=axis)
            return self.from_variance_unchecked(variance, new_shape)
        covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
        if covariance.ndim == 2:
            return self.from_covariance_unchecked(covariance, new_shape)
        for axis in range(2, covariance.ndim):
            covariance = np.repeat(covariance, times, axis=axis)
        return self.from_covariance_unchecked(covariance, new_shape)

    def propagate(self, matrix: npt.ArrayLike | csr_matrix) -> Self:
        """
        Applies a linear operator to the uncertainty:
        `C_out = matrix @ C_in @ matrix.T`.

        The compact representation stays compact when the operator only scales
        or permutes spectral points (one non-zero per output row). Otherwise the
        result is a full covariance matrix.

        Large sparse operators are applied without densifying them, which
        keeps dense-grid spectral binning at O(n + m) memory. Small sparse
        operators are converted to dense form because BLAS handles them faster
        than the per-pixel sparse loop.

        Raises `UncertaintyOverflowError` if the propagated variance or
        covariance is not finite.
        """
        # NumPy `matmul`/elementwise operations honor `errstate`, so the common
        # compact and dense paths raise on overflow without an extra O(n) scan.
        # Sparse operators and the spatial `einsum` path do not, so their
        # result is validated explicitly.
        # Perf: small sparse operators are faster as dense BLAS matrices than
        # through the per-pixel sparse loop. On a 10x20x20 cube with
        # uncertainty, the dense path measured ~23 ms vs ~118 ms for sparse.
        if isinstance(matrix, csr_matrix) and matrix.shape[0] * matrix.shape[1] <= _DENSE_OPERATOR_LIMIT:
            matrix = matrix.toarray()
        covariance = self._covariance_matrix
        needs_post_check = issparse(matrix) or (
            covariance is not None and covariance.ndim > 2
        )
        if needs_post_check:
            with np.errstate(over='ignore', invalid='ignore'):
                result = self._propagate(matrix)
            result._raise_if_non_finite('Uncertainty propagation')
            return result
        try:
            with np.errstate(over='raise', invalid='raise'):
                return self._propagate(matrix)
        except FloatingPointError as exc:
            raise UncertaintyOverflowError(
                'Uncertainty propagation produced a non-finite variance or covariance; the values are too large.'
            ) from exc

    def propagate_pairwise(
        self,
        left: npt.ArrayLike,
        right: npt.ArrayLike,
        weight_left: npt.ArrayLike,
        weight_right: npt.ArrayLike,
        name: object = None,
    ) -> Self:
        """
        Propagates through `y_out[i] = wl[i] * y[left[i]] + wr[i] * y[right[i]]`.

        This is the per-pixel counterpart of `propagate()`: the weights may
        vary over spatial axes, which a single `(m, n)` matrix cannot express.
        It is used for log-log interpolation, where the Jacobian depends on the
        local brightness value.

        If every output point has at most one non-zero weight, the compact
        uncertainty stays compact. If any point combines two sources, the
        result becomes a full covariance. A full input covariance produces a
        full output covariance. The two source indices must differ.
        """
        left_indices: npt.NDArray[np.integer] = np.asarray(left, dtype=np.intp)
        right_indices: npt.NDArray[np.integer] = np.asarray(right, dtype=np.intp)
        left_weights: npt.NDArray[np.floating] = np.asarray(weight_left, dtype=np.float64)
        right_weights: npt.NDArray[np.floating] = np.asarray(weight_right, dtype=np.float64)
        if (
            left_indices.ndim != 1
            or right_indices.ndim != 1
            or left_indices.shape != right_indices.shape
        ):
            raise ValueError('Pairwise interpolation indices must be one-dimensional and equal in length')
        output_size = left_indices.size
        if np.any(left_indices == right_indices):  # pyright: ignore[reportAny]
            raise ValueError('Pairwise interpolation indices must differ')
        if output_size and (
            left_indices.min() < 0
            or right_indices.min() < 0
            or left_indices.max() >= self.spectral_size
            or right_indices.max() >= self.spectral_size
        ):
            raise ValueError('Pairwise interpolation index is out of range')
        expected = (output_size, *self.spatial_shape)
        if left_weights.shape != expected or right_weights.shape != expected:
            raise InconsistentUncertaintyShapeError(
                (left_weights.shape, right_weights.shape), expected, name
            )
        new_shape = (output_size, *self.spatial_shape)
        # Perf: a one-source output (at most one non-zero weight per pixel)
        # stays compact and never materializes the (m, m, *spatial) covariance.
        # Two-source interpolation does create correlations, so the compact
        # diagonal is promoted.
        if self._variance is not None:
            variance = self._variance
            left_zero = left_weights == 0  # pyright: ignore[reportAny]
            right_zero = right_weights == 0  # pyright: ignore[reportAny]
            if np.all(left_zero | right_zero):  # pyright: ignore[reportAny]
                result_variance = (
                    left_weights**2 * variance[left_indices]
                    + right_weights**2 * variance[right_indices]
                )
                result = self.from_variance_unchecked(result_variance, new_shape)
                result._raise_if_non_finite('Pairwise interpolation')
                return result
            left_values = variance[left_indices]
            right_values = variance[right_indices]
            spatial_ones = (1,) * len(self.spatial_shape)
            mask_shape = (output_size, output_size, *spatial_ones)
            same_left = cast(
                npt.NDArray[np.bool_],
                (left_indices[:, np.newaxis] == left_indices[np.newaxis, :]).reshape(mask_shape)  # pyright: ignore[reportAny]
            )
            same_right = cast(
                npt.NDArray[np.bool_],
                (right_indices[:, np.newaxis] == right_indices[np.newaxis, :]).reshape(mask_shape)  # pyright: ignore[reportAny]
            )
            left_right = cast(
                npt.NDArray[np.bool_],
                (left_indices[:, np.newaxis] == right_indices[np.newaxis, :]).reshape(mask_shape)  # pyright: ignore[reportAny]
            )
            right_left = cast(
                npt.NDArray[np.bool_],
                (right_indices[:, np.newaxis] == left_indices[np.newaxis, :]).reshape(mask_shape)  # pyright: ignore[reportAny]
            )
            left_a = left_weights[:, np.newaxis]
            left_b = left_weights[np.newaxis, :]
            right_a = right_weights[:, np.newaxis]
            right_b = right_weights[np.newaxis, :]
            result = self.from_covariance_unchecked(
                left_a * left_b * np.where(same_left, left_values[:, np.newaxis], 0.)
                + left_a * right_b * np.where(left_right, left_values[:, np.newaxis], 0.)
                + right_a * left_b * np.where(right_left, right_values[:, np.newaxis], 0.)
                + right_a * right_b * np.where(same_right, right_values[:, np.newaxis], 0.),
                new_shape,
            )
            result._raise_if_non_finite('Pairwise interpolation')
            return result
        # Perf: a shared (n, n) covariance is indexed directly instead of being
        # broadcast to (n, n, *spatial) first. When both weight arrays are
        # spatially constant, the pairwise mapping is one (m, n) operator and
        # `propagate()` keeps the result shared instead of materializing four
        # full (m, m, *spatial) terms. The fast path needs a non-empty spatial
        # axis: in 1D it has no representation advantage, and the (m, n)
        # operator is asymptotically worse than the block form.
        covariance_storage = cast(npt.NDArray[np.floating], self._covariance_matrix)
        if (
            covariance_storage.ndim == 2
            and self.spatial_shape
            and 0 not in self.spatial_shape
        ):
            def constant_spectral_weight(
                weight: npt.NDArray[np.floating],
            ) -> npt.NDArray[np.floating] | None:
                spectral = weight[(slice(None),) + (0,) * len(self.spatial_shape)]
                broadcast_shape = (output_size, *((1,) * len(self.spatial_shape)))
                if np.array_equal(
                    weight,
                    np.broadcast_to(spectral.reshape(broadcast_shape), weight.shape),
                ):
                    return spectral
                return None

            left_spectral = constant_spectral_weight(left_weights)
            right_spectral = constant_spectral_weight(right_weights)
            if left_spectral is not None and right_spectral is not None:
                rows = np.arange(output_size)
                operator = np.zeros(
                    (output_size, self.spectral_size), dtype=np.float64
                )
                operator[rows, left_indices] = left_spectral
                operator[rows, right_indices] = right_spectral
                result = self.propagate(operator)
                result._raise_if_non_finite('Pairwise interpolation')
                return result
        covariance = covariance_storage
        left_left = covariance[np.ix_(left_indices, left_indices)]
        left_right = covariance[np.ix_(left_indices, right_indices)]
        right_left = covariance[np.ix_(right_indices, left_indices)]
        right_right = covariance[np.ix_(right_indices, right_indices)]
        if covariance.ndim == 2:
            # A shared matrix has no spatial axes yet; add singleton axes so
            # the four blocks broadcast against per-pixel weights below.
            block_shape = (
                output_size,
                output_size,
                *((1,) * len(self.spatial_shape)),
            )
            left_left = left_left.reshape(block_shape)
            left_right = left_right.reshape(block_shape)
            right_left = right_left.reshape(block_shape)
            right_right = right_right.reshape(block_shape)
        left_a = left_weights[:, np.newaxis]
        left_b = left_weights[np.newaxis, :]
        right_a = right_weights[:, np.newaxis]
        right_b = right_weights[np.newaxis, :]
        result = self.from_covariance_unchecked(
            left_a * left_b * left_left
            + left_a * right_b * left_right
            + right_a * left_b * right_left
            + right_a * right_b * right_right,
            new_shape,
        )
        result._raise_if_non_finite('Pairwise interpolation')
        return result

    def _propagate(self, matrix: npt.ArrayLike | csr_matrix) -> Self:
        if issparse(matrix):
            return self._propagate_sparse(matrix)
        matrix = cast(
            npt.NDArray[np.floating],
            np.asarray(matrix, dtype=np.float64),
        )
        if matrix.ndim != 2:
            raise ValueError(f'Linear operator must have 2 dimensions, not {matrix.ndim}')
        if matrix.shape[1] != self.spectral_size:
            raise ValueError(
                f'Linear operator shape {matrix.shape} does not match the covariance size {self.spectral_size}'
            )
        output_size = cast(int, matrix.shape[0])
        new_shape = (output_size, *self.spatial_shape)
        if self._variance is not None:
            diagonal = self._diagonal_operator(matrix)
            if diagonal is not None:
                values, columns = diagonal
                scaled = values.reshape((-1, *((1,) * len(self.spatial_shape))))
                variance = self._variance[columns] * scaled**2
                return self.from_variance_unchecked(variance, new_shape)
            if not self.spatial_shape:
                # Perf: without spatial axes the full covariance can be built
                # directly from the compact diagonal: C = (M * var) @ M.T.
                # This avoids both the diagonal-matrix materialization and the
                # batched 3D path (measured ~12 µs for a dense 3x3 ColorPoint,
                # about twice as fast as the generic diagonal propagation).
                weighted = matrix * self._variance[np.newaxis, :]
                return self.from_covariance_unchecked(weighted @ matrix.T, new_shape)
            covariance = self._propagate_diagonal(matrix)
            return self.from_covariance_unchecked(covariance, new_shape)
        covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
        return self.from_covariance_unchecked(propagate_covariance(covariance, matrix), new_shape)

    def apply_pointwise(
        self,
        derivative: npt.ArrayLike,
        name: object = None,
    ) -> Self:
        """
        Propagates the uncertainty through an elementwise function.

        `derivative` contains the local derivatives `d f / d x` for every
        element and must match the data shape. The Jacobian is diagonal, so
        each covariance entry is scaled by `derivative[i] * derivative[j]`.
        A compact uncertainty stays compact, and a shared `(n, n)` matrix stays
        shared when the derivative is spatially constant; if the derivative
        varies, the result has to be a full matrix.

        Raises `InconsistentDerivativeShapeError` if `derivative` does not
        match the data shape, and `UncertaintyOverflowError` if the result is
        not finite.
        """
        slope = np.asarray(derivative, dtype=np.float64)
        if slope.shape != self._data_shape:
            raise InconsistentDerivativeShapeError(
                slope.shape, self._data_shape, name
            )
        # Perf: the compact representation and the diagonal-only mode stay
        # compact instead of materializing a (n, n, *spatial) matrix just to
        # scale it by a diagonal Jacobian.
        try:
            with np.errstate(invalid='raise', over='raise'):
                if self._variance is not None:
                    variance = self.variance * slope**2
                    return self.from_variance_unchecked(variance, self._data_shape)
                covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
                if covariance.ndim == 2:
                    # Perf: a shared (n, n) matrix stays shared when the derivative is
                    # spatially constant, instead of growing to (n, n, *spatial).
                    spectral_slope = _reduce_spatial_weight(slope, self._data_shape)
                    if spectral_slope is not None:
                        scaled = covariance * spectral_slope[:, np.newaxis] * spectral_slope[np.newaxis, :]
                        return self.from_covariance_unchecked(scaled, self._data_shape)
                    covariance = covariance.reshape(
                        (self.spectral_size, self.spectral_size, *((1,) * len(self.spatial_shape)))
                    )
                scaled_covariance = covariance * slope[:, np.newaxis] * slope[np.newaxis, :]
                return self.from_covariance_unchecked(scaled_covariance, self._data_shape)
        except FloatingPointError as exc:
            raise UncertaintyOverflowError(
                'Elementwise uncertainty propagation produced a non-finite variance or covariance; the values are too large.'
            ) from exc

    def scale(self, factor: float) -> Self:
        """
        Scales the uncertainty by a constant factor, preserving correlations.

        Variances and covariance entries are multiplied by the squared
        factor; the compact representation stays compact.

        Raises:
        - `ValueError`: if `factor` is not finite.
        - `UncertaintyOverflowError`: if its square or the scaled result
          overflows.
        """
        factor = float(factor)
        if not np.isfinite(factor):
            raise ValueError(f'Scale factor must be finite, not {factor}')
        squared = factor * factor
        if not np.isfinite(squared):
            raise UncertaintyOverflowError(
                f'Scale factor {factor} is too large: its square is not finite.'
            )
        # A finite factor and a finite square can still overflow an already
        # large variance or covariance; raise instead of returning `inf`.
        try:
            with np.errstate(invalid='raise', over='raise'):
                if self._variance is not None:
                    return self.from_variance_unchecked(
                        self.variance * squared, self._data_shape
                    )
                covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
                return self.from_covariance_unchecked(
                    covariance * squared, self._data_shape
                )
        except FloatingPointError as exc:
            raise UncertaintyOverflowError(
                f'Scaling by {factor} overflows the variance or covariance.'
            ) from exc

    def _propagate_sparse(self, matrix: csr_matrix) -> Self:
        """ Applies a sparse linear operator without materializing it as dense. """
        if matrix.shape[1] != self.spectral_size:
            raise ValueError(
                f'Linear operator shape {matrix.shape} does not match the covariance size {self.spectral_size}'
            )
        output_size = matrix.shape[0]
        new_shape = (output_size, *self.spatial_shape)
        if self._variance is not None:
            diagonal = self._sparse_diagonal_operator(matrix)
            if diagonal is not None:
                values, columns = diagonal
                scaled = values.reshape((-1, *((1,) * len(self.spatial_shape))))
                variance = self._variance[columns] * scaled**2
                return self.from_variance_unchecked(variance, new_shape)
            covariance = self._propagate_sparse_diagonal(matrix)
            return self.from_covariance_unchecked(covariance, new_shape)
        covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
        return self.from_covariance_unchecked(
            self._propagate_sparse_covariance(matrix, covariance), new_shape
        )

    def _sparse_diagonal_operator(
        self,
        matrix: csr_matrix
    ) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.integer]] | None:
        """
        Sparse counterpart of `_diagonal_operator()`: every output point must
        depend on a single distinct input point.
        """
        operator = matrix.tocsr()
        row_counts = cast(npt.NDArray[np.integer], np.diff(operator.indptr))
        column_counts = cast(
            npt.NDArray[np.integer],
            np.bincount(operator.indices, minlength=self.spectral_size),
        )
        if (
            np.all(cast(npt.NDArray[np.bool_], row_counts == 1))
            and np.all(column_counts <= 1)
        ):
            return operator.data, cast(npt.NDArray[np.integer], operator.indices)
        return None

    def _propagate_sparse_diagonal(self, matrix: csr_matrix) -> npt.NDArray[np.floating]:
        """
        Computes `matrix @ diag(variance) @ matrix.T` for a sparse operator
        without densifying it.
        """
        # Perf: a single pass over the nonzero pattern avoids rebuilding a
        # sparse matrix for every spatial pixel. Every contribution
        # `A[a, k] * A[b, k] * V[k, p]` is added to the output block, and CSC
        # arrays provide the matching rows. Measured on a 41 x 200 operator
        # with 400 pixels: ~120 ms -> ~4 ms.
        variance = cast(npt.NDArray[np.floating], self._variance)
        n = self.spectral_size
        flattened = variance.reshape(n, -1)
        output_size = matrix.shape[0]
        pixel_count = flattened.shape[1]
        operator = matrix.tocsr()
        if not operator.has_canonical_format:
            operator = operator.copy()
            operator.sum_duplicates()
        transposed = operator.tocsc()
        transposed.sum_duplicates()
        nnz = operator.nnz
        # Perf: the per-nonzero pass amortizes its Python loop only when there
        # are enough pixels. For a few pixels the per-pixel sparse product is
        # faster, especially when the operator has many nonzeros (a dense
        # input grid binned to a coarse output grid). The cutoffs follow the
        # measured crossovers for small, medium and large operators.
        if nnz <= 1024:
            vectorized = pixel_count >= 8
        elif nnz <= 4096:
            vectorized = pixel_count >= 128
        else:
            vectorized = pixel_count >= 512
        if not vectorized:
            covariance = np.empty(
                (output_size, output_size, pixel_count), dtype=np.float64
            )
            standard_deviation = np.sqrt(flattened)
            for index in range(pixel_count):
                weighted = operator.multiply(
                    standard_deviation[:, index][np.newaxis, :]
                ).tocsr()
                covariance[:, :, index] = (weighted @ weighted.T).toarray()
            return cast(
                npt.NDArray[np.floating],
                covariance.reshape(
                    (output_size, output_size, *self.spatial_shape)
                ),
            )
        covariance = np.zeros(
            (output_size, output_size, pixel_count), dtype=np.float64
        )
        indptr = cast(npt.NDArray[np.integer], operator.indptr)
        indices = cast(npt.NDArray[np.integer], operator.indices)
        data = cast(npt.NDArray[np.floating], operator.data)
        column_indptr = cast(npt.NDArray[np.integer], transposed.indptr)
        column_indices = cast(npt.NDArray[np.integer], transposed.indices)
        column_data = cast(npt.NDArray[np.floating], transposed.data)
        for row in range(output_size):
            for position in range(indptr[row], indptr[row + 1]):  # pyright: ignore[reportAny]
                column = indices[position]  # pyright: ignore[reportAny]
                row_weight = data[position]  # pyright: ignore[reportAny]
                if row_weight == 0.:
                    continue
                start = column_indptr[column]
                stop = column_indptr[column + 1]
                covariance[row, column_indices[start:stop], :] += (
                    row_weight
                    * column_data[start:stop, np.newaxis]
                    * flattened[column, :][np.newaxis, :]
                )
        return cast(
            npt.NDArray[np.floating],
            covariance.reshape((output_size, output_size, *self.spatial_shape)),
        )

    def _propagate_sparse_covariance(
        self,
        matrix: csr_matrix,
        covariance: npt.NDArray[np.floating]
    ) -> npt.NDArray[np.floating]:
        """ Computes `matrix @ covariance @ matrix.T` for a sparse operator. """
        n = self.spectral_size
        output_size = matrix.shape[0]
        matrix_t = matrix.T.tocsr()
        spatial_shape = covariance.shape[2:]
        if not spatial_shape:
            return cast(
                npt.NDArray[np.floating],
                matrix @ covariance @ matrix_t,
            )
        flattened = covariance.reshape(n, n, -1)
        pixel_count = flattened.shape[2]
        result = np.empty(
            (output_size, output_size, pixel_count), dtype=np.float64
        )
        for index in range(pixel_count):
            intermediate = matrix @ flattened[:, :, index]
            result[:, :, index] = intermediate @ matrix_t
        return result.reshape((output_size, output_size, *spatial_shape))

    def _diagonal_operator(
        self,
        matrix: npt.NDArray[np.floating]
    ) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.integer]] | None:
        """
        Returns `(values, input_indices)` when every output point depends on a
        single distinct input point, so no correlations are created.
        """
        # Perf: one non-zero per row with distinct columns implies exactly
        # `output_size` non-zeros. Dense color matrices fail this check in a
        # few microseconds, before building the boolean mask and axis counts.
        if int(np.count_nonzero(matrix)) != matrix.shape[0]:
            return None
        nonzero = cast(npt.NDArray[np.bool_], matrix != 0)
        row_counts = cast(npt.NDArray[np.integer], np.count_nonzero(nonzero, axis=1))
        column_counts = cast(npt.NDArray[np.integer], np.count_nonzero(nonzero, axis=0))
        row_single = cast(npt.NDArray[np.bool_], row_counts == 1)
        column_single = column_counts <= 1
        if np.all(row_single) and np.all(column_single):
            rows, columns = np.nonzero(nonzero)
            return matrix[rows, columns], columns
        return None

    def _propagate_diagonal(
        self,
        matrix: npt.NDArray[np.floating]
    ) -> npt.NDArray[np.floating]:
        """
        Computes `matrix @ diag(variance) @ matrix.T` without building the
        input covariance matrix. Spatial axes are folded to use batched BLAS.
        """
        variance = cast(npt.NDArray[np.floating], self._variance)
        n = self.spectral_size
        flattened = variance.reshape(n, -1)
        # (output, input, pixels) -> (pixels, output, input) @ (pixels, input, output)
        weighted = matrix[:, :, np.newaxis] * np.sqrt(flattened)[np.newaxis, :, :]
        batched = cast(
            npt.NDArray[np.floating],
            np.matmul(weighted.transpose(2, 0, 1), weighted.transpose(2, 1, 0)),
        )
        return batched.transpose(1, 2, 0).reshape(
            (matrix.shape[0], matrix.shape[0], *self.spatial_shape)
        )

    def integrate(
        self,
        weights: npt.ArrayLike,
        step: float = 1.
    ) -> npt.NDArray[np.floating]:
        """
        Variance of `sum(weights * x) * step`, without materializing the full
        covariance for the compact representation.
        """
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (self.spectral_size,):
            raise ValueError(
                f'Integration weights shape {weights.shape} does not match the spectral size {self.spectral_size}'
            )
        if self._variance is not None:
            squared = weights.reshape((-1, *((1,) * len(self.spatial_shape))))**2
            variance = cast(npt.NDArray[np.floating], np.sum(squared * self.variance, axis=0))
        else:
            covariance = cast(npt.NDArray[np.floating], self._covariance_matrix)
            projected = propagate_covariance(covariance, weights[np.newaxis, :])
            variance = cast(npt.NDArray[np.floating], projected[0, 0])
        return variance * step**2

    @override
    def __repr__(self) -> str:
        kind = 'covariance' if self.is_covariance else 'standard deviation'
        return f'Uncertainty({kind}, shape={self._data_shape})'


def _reduce_spatial_weight(
    weight: npt.NDArray[np.floating] | None,
    data_shape: tuple[int, ...]
) -> npt.NDArray[np.floating] | None:
    """
    Returns a spectral-only weight when it is constant over all spatial axes,
    or `None` when it varies across space.
    """
    if weight is None:
        return np.ones(data_shape[0], dtype=np.float64)
    if weight.ndim <= 1:
        return weight
    spatial_shape = data_shape[1:]
    if not spatial_shape or weight.shape != data_shape:
        return None
    spectral = weight[(slice(None),) + (0,) * len(spatial_shape)]
    broadcast = spectral.reshape((data_shape[0], *((1,) * len(spatial_shape))))
    if np.array_equal(weight, np.broadcast_to(broadcast, data_shape)):
        return spectral
    return None


def _combine(
    uncertainty_x: Uncertainty | None,
    weight_x: npt.NDArray[np.floating] | None,
    uncertainty_y: Uncertainty | None,
    weight_y: npt.NDArray[np.floating] | None,
    data_shape: tuple[int, ...]
) -> Uncertainty | None:
    """
    Combines first-order uncertainty terms:
    `C_z = diag(w_x) C_x diag(w_x)^T + diag(w_y) C_y diag(w_y)^T`.
    """
    if uncertainty_x is None and uncertainty_y is None:
        return None
    # Perf: diagonal path never materializes an n x n matrix. At N=121,
    # addition takes 0.020 ms vs 0.294 ms with full covariance; at N=5000,
    # storage is 40 KB vs 200 MB (5000x).
    if (
        (uncertainty_x is None or not uncertainty_x.is_covariance)
        and (uncertainty_y is None or not uncertainty_y.is_covariance)
    ):
        variance = np.zeros(data_shape, dtype=np.float64)
        if uncertainty_x is not None:
            term = _broadcast_to_shape(uncertainty_x.variance, data_shape)
            variance += term if weight_x is None else weight_x**2 * term
        if uncertainty_y is not None:
            term = _broadcast_to_shape(uncertainty_y.variance, data_shape)
            variance += term if weight_y is None else weight_y**2 * term
        return Uncertainty.from_variance_unchecked(variance, data_shape)
    # A shared (n, n) covariance stays shared if all weights are spatially constant.
    shared = all(
        uncertainty is None or (uncertainty.is_covariance and uncertainty.covariance_input().ndim == 2)
        for uncertainty in (uncertainty_x, uncertainty_y)
    )
    if shared:
        spectral_weight_x = _reduce_spatial_weight(weight_x, data_shape)
        spectral_weight_y = _reduce_spatial_weight(weight_y, data_shape)
        if spectral_weight_x is not None and spectral_weight_y is not None:
            covariance = combine_covariance_terms(
                None if uncertainty_x is None else uncertainty_x.covariance_input(),
                spectral_weight_x,
                None if uncertainty_y is None else uncertainty_y.covariance_input(),
                spectral_weight_y,
            )
            if covariance is None:
                return None
            return Uncertainty.from_covariance_unchecked(
                cast(npt.NDArray[np.floating], covariance), data_shape
            )
    if weight_x is None:
        weight_x = np.ones(data_shape, dtype=np.float64)
    if weight_y is None:
        weight_y = np.ones(data_shape, dtype=np.float64)
    covariance = combine_covariance_terms(
        None if uncertainty_x is None else uncertainty_x.covariance_input(),
        weight_x,
        None if uncertainty_y is None else uncertainty_y.covariance_input(),
        weight_y,
    )
    if covariance is None:
        return None
    covariance = cast(npt.NDArray[np.floating], covariance)
    covariance = _broadcast_to_shape(np.asarray(covariance, dtype=np.float64), (data_shape[0], data_shape[0], *data_shape[1:]))
    return Uncertainty.from_covariance_unchecked(covariance, data_shape)


def add_uncertainty(
    mean_x: npt.ArrayLike,
    uncertainty_x: Uncertainty | None,
    mean_y: npt.ArrayLike,
    uncertainty_y: Uncertainty | None
) -> Uncertainty | None:
    """ Propagates uncertainty through `x + y` or `x - y`. """
    if uncertainty_x is None and uncertainty_y is None:
        return None
    x, _ = broadcast_means(mean_x, mean_y)
    return _combine(uncertainty_x, None, uncertainty_y, None, x.shape)


def sub_uncertainty(
    mean_x: npt.ArrayLike,
    uncertainty_x: Uncertainty | None,
    mean_y: npt.ArrayLike,
    uncertainty_y: Uncertainty | None
) -> Uncertainty | None:
    """ Propagates uncertainty through `x - y` (the same covariance as addition). """
    return add_uncertainty(mean_x, uncertainty_x, mean_y, uncertainty_y)


def mul_uncertainty(
    mean_x: npt.ArrayLike,
    uncertainty_x: Uncertainty | None,
    mean_y: npt.ArrayLike,
    uncertainty_y: Uncertainty | None
) -> Uncertainty | None:
    """ Propagates uncertainty through `x * y`. """
    if uncertainty_x is None and uncertainty_y is None:
        return None
    x, y = broadcast_means(mean_x, mean_y)
    return _combine(uncertainty_x, y, uncertainty_y, x, x.shape)


def div_uncertainty(
    mean_x: npt.ArrayLike,
    uncertainty_x: Uncertainty | None,
    mean_y: npt.ArrayLike,
    uncertainty_y: Uncertainty | None
) -> Uncertainty | None:
    """ Propagates uncertainty through `x / y`. """
    if uncertainty_x is None and uncertainty_y is None:
        return None
    x, y = broadcast_means(mean_x, mean_y)
    with np.errstate(divide='ignore', invalid='ignore'):
        weight_x = cast(npt.NDArray[np.floating], 1 / y)
        weight_y = cast(npt.NDArray[np.floating], x / y**2)
    return _combine(uncertainty_x, weight_x, uncertainty_y, weight_y, x.shape)

def rdiv_uncertainty(
    mean_x: npt.ArrayLike,
    uncertainty_x: Uncertainty | None,
    mean_y: npt.ArrayLike,
    uncertainty_y: Uncertainty | None
) -> Uncertainty | None:
    """ Propagates uncertainty through the reflected quotient `y / x`. """
    return div_uncertainty(mean_y, uncertainty_y, mean_x, uncertainty_x)
