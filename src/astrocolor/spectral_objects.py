"""
Continuous spectra and their 1D/2D/3D containers.

`SpectralObject` stores a uniform wavelength grid and an energy spectral
distribution. `Spectrum`, `SpectralSet` and `SpectralCube` cover a single
spectrum, a line of spectra and a spectral cube.
"""

from copy import copy, deepcopy
from typing import Literal, Self, cast, override

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

from .auxiliary import (
    grid_endpoints_preprocessing,
    integrate,
    is_diagonal,
    stretch,
)
from .config import Config
from .core import (
    Cube,
    Item,
    Set,
    SpectralAxisObject,
    UncertaintyHandler,
    ValueHandler,
    nm_step,
    spectral_dist_dtype,
    wavelength_nm_dtype,
)

# No dependency on .photospectral_objects to avoid cycle!
from .errors import (
    InconsistentAxesError,
    InconsistentDimensionError,
    InconsistentUncertaintySizeError,
    SpectralAxisDimensionError,
    UnsupportedDimensionError,
    cube_uncertainty_ignored_warning,
    duplicate_wavelengths_warning,
    empty_spectral_axis_warning,
    empty_spectral_intersection_operator_warning,
    empty_spectral_intersection_warning,
    erasing_correlations_warning,
    non_finite_values_warning,
    uncertainty_loss_warning,
    unsorted_wavelengths_warning,
    zero_brightness_warning,
)
from .extrapolation import extrapolate
from .interpolation import interpolate, interpolation_weights
from .resampling import (
    agglomerate,
    dense_binning_grid,
    spectral_binning,
    spectral_binning_operator,
    trapezoid_weights,
)
from .uncertainty import Uncertainty

# Perf: keep the dense interpolation temporaries under ~4 MiB. The budget
# covers the dense result and, when merging, the dense merge matrix. Measured:
# dense wins for a ~100-point clustered grid; CSR wins for a ~1000-point loose
# grid.
_DENSE_INTERPOLATION_BUDGET_BYTES = 4 * 1024 * 1024


def _extend_covariance(
    covariance: npt.NDArray[np.floating],
    old_wavelengths: npt.NDArray[np.integer | np.floating],
    new_wavelengths: npt.NDArray[np.integer | np.floating],
    new_standard_deviation: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """
    Places an existing covariance block into an extended wavelength grid.

    The known block keeps all its correlations. Extrapolated points receive
    their variances from `new_standard_deviation` and are treated as
    uncorrelated with the known block.
    """
    old_indices = cast(
        npt.NDArray[np.integer],
        np.searchsorted(new_wavelengths, old_wavelengths),
    )
    if (
        np.any(old_indices >= new_wavelengths.size)
        or not np.array_equal(np.asarray(new_wavelengths)[old_indices], old_wavelengths)
    ):
        raise ValueError('The extended grid does not contain all original wavelengths')
    new_mask = np.ones(new_wavelengths.size, dtype=bool)
    new_mask[old_indices] = False
    has_new = np.any(new_mask)
    old_size = old_wavelengths.size
    new_size = new_wavelengths.size
    # Perf: the known block is a contiguous run inside the extended grid, so a
    # plain slice copies it without building two advanced index arrays.
    if old_size:
        old_start = cast(int, old_indices[0])
        if cast(int, old_indices[-1]) - old_start != old_size - 1:
            raise ValueError('The extended grid does not contain the original wavelengths contiguously')
        old_block = slice(old_start, old_start + old_size)
    else:
        old_block = slice(0, 0)

    # A shared (n, n) covariance stays shared while the new variances are
    # spatially constant; otherwise it has to be broadcast over the spatial
    # axes so every pixel keeps its own extrapolated variance.
    if covariance.ndim == 2:
        spatial_shape = new_standard_deviation.shape[1:]
        if not spatial_shape:
            extended = np.zeros((new_size, new_size), dtype=np.float64)
            extended[old_block, old_block] = covariance
            if has_new:
                extended[new_mask, new_mask] = new_standard_deviation[new_mask]**2
            return extended
        new_values = new_standard_deviation[new_mask]
        pixel_count = int(np.prod(spatial_shape))
        if pixel_count == 0:
            extended = np.zeros((new_size, new_size), dtype=np.float64)
            extended[old_block, old_block] = covariance
            return extended
        flat_values = new_values.reshape((-1, pixel_count))
        same_values = cast(npt.NDArray[np.bool_], flat_values == flat_values[:, :1])
        if np.all(same_values):
            extended = np.zeros((new_size, new_size), dtype=np.float64)
            extended[old_block, old_block] = covariance
            if flat_values.shape[0]:
                extended[new_mask, new_mask] = flat_values[:, 0]**2
            return extended
        extended = np.zeros((new_size, new_size, *spatial_shape), dtype=np.float64)
        shared_block = np.broadcast_to(
            covariance.reshape(
                (old_size, old_size, *((1,) * len(spatial_shape)))
            ),
            (old_size, old_size, *spatial_shape),
        )
        extended[old_block, old_block] = shared_block
        if has_new:
            extended[new_mask, new_mask] = new_standard_deviation[new_mask]**2
        return extended

    spatial_shape = covariance.shape[2:]
    extended = np.zeros(
        (new_size, new_size, *spatial_shape),
        dtype=np.float64,
    )
    extended[old_block, old_block] = covariance
    if has_new:
        extended[new_mask, new_mask] = new_standard_deviation[new_mask]**2
    return extended


def _merge_duplicate_wavelengths(
    wavelength_nm: npt.NDArray[np.integer | np.floating],
    spectral_dist: npt.NDArray[np.floating],
    uncertainty: Uncertainty | None,
    combine: Literal['mean', 'sum'] = 'mean',
) -> tuple[
    npt.NDArray[np.integer | np.floating],
    npt.NDArray[np.floating],
    Uncertainty | None,
]:
    """
    Merges exact duplicate wavelengths before resampling.

    `combine='mean'` averages duplicate samples, which is right for a
    continuous spectrum: its values are samples of one density at the same
    wavelength.
    `combine='sum'` adds them, which is right for an emission spectrum:
    its values are integrals of separate lines that happen to share a wavelength.

    Merging leaves a strictly increasing axis, so the resampling stage never
    receives a zero-width interval. The same linear operator is applied to the
    values and the uncertainty, so correlations survive and, with
    `combine='sum'`, independent variances add.
    """
    size = wavelength_nm.size
    changes = cast(npt.NDArray[np.bool_], np.diff(wavelength_nm) != 0)
    starts = cast(
        npt.NDArray[np.integer],
        np.concatenate((
            np.array([0], dtype=np.intp),
            np.flatnonzero(changes) + 1,
        )),
    )
    if starts.size == size:
        return wavelength_nm, spectral_dist, uncertainty
    group_sizes = cast(npt.NDArray[np.integer], np.diff(np.append(starts, size)))
    group_ids = cast(
        npt.NDArray[np.integer],
        np.repeat(np.arange(starts.size), group_sizes),
    )
    weights = (
        np.ones(size, dtype=np.float64)
        if combine == 'sum'
        else 1. / np.asarray(group_sizes[group_ids], dtype=np.float64)
    )
    merge = csr_matrix(
        (weights, (group_ids, np.arange(size, dtype=np.intp))),
        shape=(starts.size, size),
    )
    merged_values = cast(
        npt.NDArray[np.floating],
        np.asarray(merge @ spectral_dist.reshape(size, -1), dtype=np.float64),
    ).reshape((starts.size, *spectral_dist.shape[1:]))
    merged_uncertainty = uncertainty
    if uncertainty is not None:
        if uncertainty.is_covariance:
            merged_uncertainty = uncertainty.propagate(merge)
        else:
            variance = uncertainty.variance
            merged_variance = cast(
                npt.NDArray[np.floating],
                np.asarray(
                    merge.multiply(merge) @ variance.reshape(size, -1),
                    dtype=np.float64,
                ),
            ).reshape((starts.size, *variance.shape[1:]))
            merged_uncertainty = Uncertainty.from_variance_unchecked(
                merged_variance,
                (starts.size, *variance.shape[1:]),
            )
    return (
        wavelength_nm[starts],
        merged_values,
        merged_uncertainty,
    )


def _monochromatic_profile(
    wavelength: float,
    step: int,
) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.floating]]:
    """
    Returns the support and interpolation weights of a monochromatic line.

    The weights sum to one; divide by `step` for the density stored by
    `SpectralObject`. Keeping one implementation here prevents the emission
    synthesizer and `monochromatic()` from drifting apart.
    """
    nm_point = wavelength / step
    nm_point_int = int(nm_point)
    nm_ref = nm_point_int * step
    if nm_point == nm_point_int:
        positions = np.array(
            (nm_ref - step, nm_ref, nm_ref + step),
            dtype=wavelength_nm_dtype,
        )
        weights = np.array((0., 1., 0.), dtype=np.float64)
        return positions, weights
    proximity_factor = nm_point - nm_point_int
    positions = np.array(
        (
            nm_ref - step,
            nm_ref,
            nm_ref + step,
            nm_ref + 2 * step,
        ),
        dtype=wavelength_nm_dtype,
    )
    weights = np.array(
        (0., 1. - proximity_factor, proximity_factor, 0.),
        dtype=np.float64,
    )
    return positions, weights


def _linear_grid_operator(
    input_size: int,
    output_size: int,
    input_indices: npt.NDArray[np.intp],
    missing_indices: npt.NDArray[np.intp],
    left_indices: npt.NDArray[np.intp],
    right_indices: npt.NDArray[np.intp],
    left_weights: npt.NDArray[np.float64],
) -> csr_matrix:
    """
    Builds the linear operator for on-grid samples with linearly filled gaps.

    Measured input nodes are copied unchanged; every missing node combines its
    two bracketing input samples with `left_weights` and `1 - left_weights`.
    """
    data = np.concatenate((
        np.ones(input_size, dtype=np.float64),
        left_weights,
        1. - left_weights,
    ))
    rows = np.concatenate((input_indices, missing_indices, missing_indices))
    columns = np.concatenate((
        np.arange(input_size, dtype=np.intp),
        left_indices,
        right_indices,
    ))
    return csr_matrix((data, (rows, columns)), shape=(output_size, input_size))


def _emission_kernel_matrix(
    wavelengths: npt.NDArray[np.integer | np.floating],
    output_grid: npt.NDArray[np.integer],
    step: int,
) -> npt.NDArray[np.floating] | None:
    """
    Builds the line-to-grid operator directly.

    Returns `None` when a line support falls outside the output grid and would
    need the general extrapolation path.
    """
    matrix = np.zeros((output_grid.size, wavelengths.size), dtype=np.float64)
    for column in range(wavelengths.size):
        positions, weights = _monochromatic_profile(
            cast(float, wavelengths[column]), step
        )
        indices = cast(
            npt.NDArray[np.integer],
            np.searchsorted(output_grid, positions),
        )
        in_range = indices < output_grid.size
        safe_indices = cast(
            npt.NDArray[np.integer],
            np.minimum(indices, output_grid.size - 1),
        )
        on_grid = cast(
            npt.NDArray[np.bool_],
            in_range & (output_grid[safe_indices] == positions),
        )
        if not np.all(on_grid):
            return None
        matrix[safe_indices, column] = weights / step
    return matrix


class SpectralObject(SpectralAxisObject):
    """
    Internal parent class for Spectrum (1D), SpectralSet (2D) and SpectralCube (3D).
    The first index of the "brightness" array iterates over the spectral axis.

    Non-finite `spectral_dist` values are removed with a
    `NonFiniteValuesWarning`: for `Spectrum` the affected points are dropped
    together with their wavelengths and uncertainty, and for `SpectralSet` and
    `SpectralCube` only fully non-finite spectral slices are dropped, while
    remaining non-finite values are replaced with zeros. Resampling then fills
    interior gaps on the 5 nm grid linearly, shortens the range at an affected
    edge, and leaves a stub when no points remain.

    Attributes:
    - `wavelength_nm` (NDArray): spectral axis, list of wavelengths in nanometers on a uniform grid
    - `spectral_dist` (NDArray): array of "brightness" in energy density units (not a photon counter)
    - `uncertainty` (Uncertainty): optional compact uncertainty (variance or covariance)
    - `standard_deviation` (NDArray): optional array of standard deviations
    - `covariance_matrix` (NDArray): optional full matrix, materialized on access
    - `name` (object): human-readable identifier

    Global configuration:
    `Config.ignore_uncertainty_for_cubes` is process-wide and is read when an
    object is constructed and when an operation runs, not captured per object.
    With the default `True`, uncertainty passed to a cube is discarded with a
    `CubeUncertaintyIgnoredWarning`; use
    `Config.override(ignore_uncertainty_for_cubes=False)` to keep it. Changing
    the flag also affects later operations on objects that already exist.
    """

    def __init__(
        self,
        wavelength_nm: npt.ArrayLike,
        spectral_dist: npt.ArrayLike,
        uncertainty: npt.ArrayLike | Uncertainty | None = None,
        name: object = None,
        is_emission_spectrum: bool = False
    ) -> None:
        """
        Creates a SpectralObject from arrays of wavelength, brightness and (optionally) uncertainty.
        Performs checks for data type and uniformity and resamples onto the
        fixed uniform grid. A loose grid merges adjacent samples closer than
        half the grid step before interpolation; a narrow spectrum is integrated
        into a monochromatic template; a dense grid is flux-conserving binned.
        Extending to a wider requested range is deferred to `get_spectrometry()`.

        Args:
        - `wavelength_nm` (ArrayLike): list of wavelengths in nanometers on an arbitrary grid
        - `spectral_dist` (ArrayLike): array of "brightness" in energy density units (not a photon counter)
        - `uncertainty`: (ArrayLike): optional array of standard deviations or a covariance matrix
        - `name` (object): human-readable identifier
        - `is_emission_spectrum` (bool): if `True`, creates an emission spectral object from the spectral lines;
          duplicate wavelengths there are separate lines, so their intensities are summed
        """
        self.name: object = name
        self.uncertainty: Uncertainty | None = None
        prepared = self._prepare_input(
            wavelength_nm, spectral_dist, uncertainty, name, is_emission_spectrum
        )
        if prepared is None:
            return
        nm, sd, uncertainty_obj, diff = prepared
        nm_0 = cast(float, nm[0])
        nm_1 = cast(float, nm[-1])
        if is_emission_spectrum:
            nm_uniform, sd, uncertainty_obj = self._resample_emission(
                nm, sd, uncertainty_obj, nm_0, nm_1
            )
        else:
            nm_uniform, sd, uncertainty_obj = self._resample_spectrum(
                nm, sd, uncertainty_obj, diff, nm_0
            )
        self.wavelength_nm = nm_uniform
        self.spectral_dist = sd
        self.uncertainty = uncertainty_obj

        # Negative brightness values are intentionally preserved. Filter profiles
        # may have a negative lobe: for example the Stiles & Burch (1955) 2-degree
        # R color-matching function dips to about -0.30 between 450 and 520 nm.
        # Validation of a filter only requires finite values and a positive total
        # integral (see `Filter`/`FilterSet`); the sign of individual points is data.

    def _prepare_input(
        self,
        wavelength_nm: npt.ArrayLike,
        spectral_dist: npt.ArrayLike,
        uncertainty: npt.ArrayLike | Uncertainty | None,
        name: object,
        is_emission_spectrum: bool = False,
    ) -> tuple[
        npt.NDArray[np.integer | np.floating],
        npt.NDArray[np.floating],
        Uncertainty | None,
        npt.NDArray[np.integer | np.floating],
    ] | None:
        """
        Validates the input and normalizes its spectral axis.

        Returns the finite, sorted, duplicate-free axis,
        the matching values and uncertainty, and the current axis differences.
        Duplicate wavelengths are averaged for a continuous spectrum and
        summed for an emission spectrum. A data problem that leaves no points
        replaces this object with a stub and returns `None`.
        """
        # Spatial axis check
        sd: npt.NDArray[np.floating] = np.array(spectral_dist, dtype=spectral_dist_dtype)
        if self.ndim != sd.ndim:
            raise InconsistentDimensionError(self.ndim, sd.ndim, name)
        # Spectral axis check
        nm: npt.NDArray[np.integer | np.floating] = np.array(wavelength_nm) # numpy decides int or float
        if nm.ndim != 1:
            raise SpectralAxisDimensionError(nm.ndim, name)
        if (len_nm := nm.size) != (len_values := len(sd)):
            raise InconsistentAxesError(len_nm, len_values, name)
        if nm.size == 0:
            empty_spectral_axis_warning(name)
            self._set_stub(sd.shape[1:], name)
            return None
        # Uncertainty check. The global flag is applied here, so warn only when
        # there is actually something to discard.
        uncertainty_obj: Uncertainty | None
        if uncertainty is None:
            uncertainty_obj = None
        elif Config.ignore_uncertainty_for_cubes and self.ndim == 3:
            cube_uncertainty_ignored_warning(name)
            uncertainty_obj = None
        else:
            uncertainty_obj = Uncertainty.from_input(uncertainty, sd.shape, name)
        # Non-finite brightness cannot be recovered. For a single spectrum the
        # affected points are removed; for sets and cubes a spectral slice is
        # removed only when all its spatial values are non-finite.
        non_finite = ~np.isfinite(sd)
        if np.any(non_finite):
            if self.ndim == 1:
                remove_slices = non_finite
            else:
                remove_slices = np.all(
                    non_finite, axis=tuple(range(1, self.ndim))
                )
            has_removed = bool(np.any(remove_slices))
            if has_removed:
                keep = ~remove_slices
                nm = nm[keep]
                sd = sd[keep]
                if uncertainty_obj is not None:
                    uncertainty_obj = uncertainty_obj.select(keep)
                non_finite = non_finite[keep]
            has_replaced = bool(np.any(non_finite))
            if has_replaced:
                sd[non_finite] = 0.
            if has_removed and has_replaced:
                action = (
                    'removed where an entire spectral slice was non-finite '
                    'and replaced with zeros elsewhere'
                )
            elif has_removed:
                action = 'removed'
            else:
                action = 'replaced with zeros'
            non_finite_values_warning('spectral_dist', name, action)
            if sd.size == 0:
                self._set_stub(sd.shape[1:], name)
                return None
        # Non-finite wavelengths cannot be recovered, so the affected points are removed.
        finite_nm = np.isfinite(nm)
        if not np.all(finite_nm):
            non_finite_values_warning('wavelength', name, 'removed')
            nm = nm[finite_nm]
            sd = sd[finite_nm]
            if uncertainty_obj is not None:
                uncertainty_obj = uncertainty_obj.select(finite_nm)
            if sd.size == 0:
                self._set_stub(sd.shape[1:], name)
                return None
        # Perf: one `np.diff` allocation serves both axis checks and the grid
        # classification below; `.min()` avoids two temporary boolean arrays on
        # every construction.
        diff = np.diff(nm)
        diff_min = cast(float, diff.min()) if diff.size else 0.
        # Fast increasing check
        if diff_min < 0:
            unsorted_wavelengths_warning(name)
            order = np.argsort(nm)
            nm = nm[order]
            sd = sd[order]
            if uncertainty_obj is not None:
                uncertainty_obj = uncertainty_obj.select(order)
            diff = np.diff(nm)
            diff_min = cast(float, diff.min()) if diff.size else 0.
        # Exact duplicates create zero-width intervals, so merge them before
        # choosing a resampling path; the dense binning branch must never see
        # an interval of length zero.
        if diff_min == 0 and diff.size:
            combine: Literal['mean', 'sum'] = 'sum' if is_emission_spectrum else 'mean'
            nm, sd, uncertainty_obj = _merge_duplicate_wavelengths(
                nm, sd, uncertainty_obj, combine
            )
            diff = np.diff(nm)
            duplicate_wavelengths_warning(name, is_emission_spectrum)
        return nm, sd, uncertainty_obj, diff

    def _resample_spectrum(
        self,
        nm: npt.NDArray[np.integer | np.floating],
        sd: npt.NDArray[np.floating],
        uncertainty: Uncertainty | None,
        diff: npt.NDArray[np.integer | np.floating],
        nm_0: float,
    ) -> tuple[
        npt.NDArray[np.integer],
        npt.NDArray[np.floating],
        Uncertainty | None,
    ]:
        """
        Resamples a continuous spectrum onto the fixed uniform grid.

        Grids aligned to the 5 nm output grid are handled first: a uniform
        5 nm axis is already final, a uniform 10 nm axis is linearly filled
        between samples, and a gapped axis containing a 5 nm interval has
        only its gaps filled linearly. Other aligned sparse grids and
        unaligned inputs use the general paths: loose interpolation, narrow
        integration, or dense binning.
        """
        if nm_0 % nm_step == 0:
            if not diff.size:
                # A single on-grid point is already the whole output grid.
                return cast(npt.NDArray[np.integer], nm), sd, uncertainty
            at_step = cast(npt.NDArray[np.bool_], diff == nm_step)
            # Spectral grid check to be a uniform 5 nm grid.
            if np.all(at_step):
                return cast(npt.NDArray[np.integer], nm), sd, uncertainty
            # Perf: HAMSTER, a hyperspectral Earth map dataset, uses a uniform
            # 10 nm grid. Its 5 nm midpoints are simple adjacent averages, so
            # the shortcut avoids log-log interpolation and the loose-grid
            # operator (61 x 20 x 20 cube: ~2.34 -> ~0.21 ms).
            if np.all(cast(npt.NDArray[np.bool_], diff == 2 * nm_step)):
                return self._resample_hamster(nm, sd, uncertainty)
            # Perf: spectral cubes VLT/MUSE keep 5 nm sampling with missing
            # channels (gaps). Copying measured nodes and linearly filling each
            # gap avoids the generic loose-grid path and its log-log interpolation
            # (83 x 20 x 20 cube with ~25% missing channels: ~2.16 -> ~0.97 ms).
            if (
                np.any(at_step)
                and np.all(cast(npt.NDArray[np.bool_], diff % nm_step == 0))
            ):
                return self._resample_on_grid_gaps(nm, sd, uncertainty, nm_0)
            # Other aligned sparse grids without a 5 nm interval (for example
            # a coarse power-law sample) intentionally keep log-log
            # interpolation through the general loose-grid path below.
        if diff.size and diff.mean() >= self.nm_step:
            # Option 1: loose spectral grid. Merge adjacent samples
            # while their separation is below half the output step.
            # This handles a short segment anywhere in the spectrum,
            # including the edges.
            return self._resample_loose(nm, sd, uncertainty)
        if not diff.size or nm[-1] - nm[0] < 2 * nm_step:
            # Option 2: a very narrow spectrum (or a single off-grid sample).
            return self._resample_narrow(nm, sd, uncertainty, nm_0)
        # Option 3: dense grid, with or without gaps.
        return self._resample_dense(nm, sd, uncertainty, diff)

    def _resample_hamster(
        self,
        nm: npt.NDArray[np.integer | np.floating],
        sd: npt.NDArray[np.floating],
        uncertainty: Uncertainty | None,
    ) -> tuple[
        npt.NDArray[np.integer],
        npt.NDArray[np.floating],
        Uncertainty | None,
    ]:
        """
        Linearly interpolates a uniform 10 nm on-grid spectrum onto 5 nm nodes.

        Every input sample falls on an even node of the output grid, so the
        odd nodes are exact midpoints between adjacent samples.
        """
        n = nm.size
        nm_uniform = self.uniform_grid(
            float(cast(float, nm[0])),
            float(cast(float, nm[-1])),
        )
        # Perf: writing the measured samples and their adjacent averages
        # directly into the output avoids searchsorted, logarithms and the
        # generic interpolation weight path.
        sd_uniform = np.empty(
            (nm_uniform.size, *sd.shape[1:]),
            dtype=np.float64,
        )
        sd_uniform[0::2] = sd
        midpoints = sd_uniform[1::2]
        _ = np.add(sd[:-1], sd[1:], out=midpoints)
        midpoints *= 0.5
        if uncertainty is not None:
            even = np.arange(n, dtype=np.intp) * 2
            odd = even[:-1] + 1
            left = np.arange(n - 1, dtype=np.intp)
            operator = _linear_grid_operator(
                n,
                nm_uniform.size,
                even,
                odd,
                left,
                left + 1,
                np.full(n - 1, 0.5, dtype=np.float64),
            )
            uncertainty = uncertainty.propagate(operator)
        return nm_uniform, sd_uniform, uncertainty

    def _resample_on_grid_gaps(
        self,
        nm: npt.NDArray[np.integer | np.floating],
        sd: npt.NDArray[np.floating],
        uncertainty: Uncertainty | None,
        nm_0: float,
    ) -> tuple[
        npt.NDArray[np.integer],
        npt.NDArray[np.floating],
        Uncertainty | None,
    ]:
        """
        Copies on-grid 5 nm samples and linearly fills each missing gap node.

        Every input wavelength lies on the output grid, so only nodes inside
        gaps are interpolated, each from the samples that bracket its own gap.
        """
        nm_uniform = self.uniform_grid(nm_0, float(cast(float, nm[-1])))
        input_indices = np.rint(
            (np.asarray(nm, dtype=np.float64) - nm_0) / self.nm_step
        ).astype(np.intp)
        present = np.zeros(nm_uniform.size, dtype=bool)
        present[input_indices] = True
        missing_indices = np.flatnonzero(~present)
        right = np.searchsorted(input_indices, missing_indices)
        left = right - 1
        left_positions = input_indices[left]
        right_positions = input_indices[right]
        weights_left = (
            (missing_indices - left_positions)
            / (right_positions - left_positions)
        )
        # Perf: fill the output array directly from the measured rows and the
        # per-gap linear bridges; no global interpolation operator is needed
        # for the value path.
        weights = weights_left.reshape((-1, *(1,) * (sd.ndim - 1)))
        sd_uniform = np.empty(
            (nm_uniform.size, *sd.shape[1:]),
            dtype=np.float64,
        )
        sd_uniform[input_indices] = sd
        left_values = sd[left]
        delta = sd[right] - left_values
        delta *= weights
        delta += left_values
        sd_uniform[missing_indices] = delta
        if uncertainty is not None:
            operator = _linear_grid_operator(
                nm.size,
                nm_uniform.size,
                input_indices,
                missing_indices,
                left,
                right,
                weights_left,
            )
            uncertainty = uncertainty.propagate(operator)
        return nm_uniform, sd_uniform, uncertainty

    def _resample_loose(
        self,
        nm: npt.NDArray[np.integer | np.floating],
        sd: npt.NDArray[np.floating],
        uncertainty: Uncertainty | None,
    ) -> tuple[
        npt.NDArray[np.integer],
        npt.NDArray[np.floating],
        Uncertainty | None,
    ]:
        """ Merges short segments and interpolates a loose grid. """
        agglomerated = agglomerate(
            nm, sd, self.nm_step / 2,
            with_matrix=uncertainty is not None,
        )
        nm_uniform = self.uniform_grid(
            float(cast(float, agglomerated.wavelength_nm[0])),
            float(cast(float, agglomerated.wavelength_nm[-1])),
        )
        if uncertainty is None:
            sd = interpolate(
                agglomerated.wavelength_nm,
                agglomerated.spectral_dist,
                nm_uniform,
            )
            return nm_uniform, sd, None
        left, right, weight_left, weight_right = interpolation_weights(
            agglomerated.wavelength_nm,
            agglomerated.spectral_dist,
            nm_uniform,
        )
        sd = (
            weight_left * agglomerated.spectral_dist[left]
            + weight_right * agglomerated.spectral_dist[right]
        )
        if sd.ndim == 1:
            # Perf: one operator handles both merging and interpolation,
            # avoiding an intermediate full covariance and a second
            # propagation pass for the common 1D case. A dense matrix is
            # faster for small operators; CSR avoids the O(m*k) allocation
            # and `merge_matrix.toarray()` copy for large loose grids.
            rows = np.arange(nm_uniform.size)
            merge_matrix = agglomerated.merge_matrix
            dense_columns = (
                merge_matrix.shape[1]
                if merge_matrix is not None
                else agglomerated.spectral_dist.size
            )
            dense_entries = nm_uniform.size * dense_columns
            if merge_matrix is not None:
                dense_entries += merge_matrix.shape[0] * dense_columns
            dense_bytes = dense_entries * np.dtype(np.float64).itemsize
            if dense_bytes <= _DENSE_INTERPOLATION_BUDGET_BYTES:
                interpolation_operator: npt.NDArray[np.floating] | csr_matrix = np.zeros(
                    (nm_uniform.size, agglomerated.spectral_dist.size),
                    dtype=np.float64,
                )
                interpolation_operator[rows, left] = weight_left
                interpolation_operator[rows, right] = weight_right
                if merge_matrix is not None:
                    interpolation_operator = (
                        interpolation_operator @ merge_matrix.toarray()
                    )
            else:
                tiled_rows = np.tile(rows, 2)
                columns = np.concatenate((left, right))
                values = np.concatenate((weight_left, weight_right))
                nonzero = cast(npt.NDArray[np.bool_], values != 0)
                interpolation_operator = csr_matrix(
                    (values[nonzero], (tiled_rows[nonzero], columns[nonzero])),
                    shape=(nm_uniform.size, agglomerated.spectral_dist.size),
                )
                if merge_matrix is not None:
                    interpolation_operator = (
                        interpolation_operator @ merge_matrix
                    )
            uncertainty = uncertainty.propagate(interpolation_operator)
        else:
            # Spatial data: the merge matrix is common to all
            # pixels, while interpolation weights vary per pixel.
            if agglomerated.merge_matrix is not None:
                uncertainty = uncertainty.propagate(agglomerated.merge_matrix)
            uncertainty = uncertainty.propagate_pairwise(
                left, right, weight_left, weight_right, self.name
            )
        return nm_uniform, sd, uncertainty

    def _resample_narrow(
        self,
        nm: npt.NDArray[np.integer | np.floating],
        sd: npt.NDArray[np.floating],
        uncertainty: Uncertainty | None,
        nm_0: float,
    ) -> tuple[
        npt.NDArray[np.integer],
        npt.NDArray[np.floating],
        Uncertainty | None,
    ]:
        """ Integrates a narrow spectrum into a monochromatic template. """
        # A single sample is integrated by the rectangle rule, matching
        # integrate(); wider input uses the trapezoidal rule.
        if nm.size == 1:
            template = self.monochromatic(nm_0)
            integral = sd * nm_step
            quadratic_weights = np.ones(1, dtype=np.float64)
            quadratic_step = float(nm_step)
        else:
            # The output grid is common to all spatial pixels, so
            # one brightness-weighted center is used for the whole
            # object. Absolute brightness keeps the center stable
            # for signed profiles and avoids cancellation in sets.
            center_weights = cast(npt.NDArray[np.floating], np.abs(sd))
            if center_weights.ndim > 1:
                center_weights = np.sum(
                    center_weights,
                    axis=tuple(range(1, center_weights.ndim)),
                )
            if np.any(center_weights):
                center = cast(float, np.average(nm, weights=center_weights))
            else:
                center = cast(float, np.mean(nm))
            template = self.monochromatic(center)
            # The quadrature weights belong to the spectral axis.
            # `einsum` keeps them aligned with that axis for sets
            # and cubes, without mixing in the spatial axes.
            quadratic_weights = trapezoid_weights(nm)
            integral = cast(
                npt.NDArray[np.floating],
                np.einsum('i,i...->...', quadratic_weights, sd),
            )
            quadratic_step = 1.
        nm_uniform = template.wavelength_nm
        sd = cast(npt.NDArray[np.floating], template.spectral_dist * integral)
        if uncertainty is not None:
            quadratic = uncertainty.integrate(
                quadratic_weights, step=quadratic_step
            )
            template_sd = template.spectral_dist
            covariance = cast(
                npt.NDArray[np.floating],
                template_sd[:, np.newaxis, ...]
                * template_sd[np.newaxis, :, ...]
                * quadratic[np.newaxis, np.newaxis, ...],
            )
            uncertainty = Uncertainty.from_covariance(covariance, sd.shape)
        return nm_uniform, sd, uncertainty

    def _resample_dense(
        self,
        nm: npt.NDArray[np.integer | np.floating],
        sd: npt.NDArray[np.floating],
        uncertainty: Uncertainty | None,
        diff: npt.NDArray[np.integer | np.floating],
    ) -> tuple[
        npt.NDArray[np.integer],
        npt.NDArray[np.floating],
        Uncertainty | None,
    ]:
        """ Flux-conserving binning of a dense grid, with or without gaps. """
        nm_uniform = dense_binning_grid(nm, nm_step)
        # The same operator is used for values and covariance, so gaps are
        # bridged by the piecewise-linear interpolant and correlations survive
        # resampling.
        # Perf: values reuse the operator only when it has already been built;
        # the uncertainty-free path keeps the cheaper O(n + m) CDF binning.
        if uncertainty is None:
            sd, _ = spectral_binning(nm, sd, None, nm_uniform, nm_step, diff)
        else:
            operator = spectral_binning_operator(nm, nm_uniform, nm_step, diff)
            uncertainty = uncertainty.propagate(operator)
            binned = operator @ sd.reshape(nm.size, -1)
            sd = cast(
                npt.NDArray[np.floating],
                np.asarray(binned, dtype=np.float64),
            ).reshape((nm_uniform.size, *sd.shape[1:]))
        return nm_uniform, sd, uncertainty

    def _resample_emission(
        self,
        nm: npt.NDArray[np.integer | np.floating],
        sd: npt.NDArray[np.floating],
        uncertainty: Uncertainty | None,
        nm_0: float,
        nm_1: float,
    ) -> tuple[
        npt.NDArray[np.integer],
        npt.NDArray[np.floating],
        Uncertainty | None,
    ]:
        """ Synthesizes a spectrum from the input line intensities. """
        # The input values are the intensities of spectral lines.
        # Each line is a kernel on the output grid, so the whole synthesis
        # is a linear operator `K`: values = K @ line_intensities.
        first_kernel = self.monochromatic(nm_0)
        if nm.size > 1:
            last_kernel = self.monochromatic(nm_1)
            nm_range = (first_kernel.wavelength_nm[0], last_kernel.wavelength_nm[-1])
            nm_min, nm_max = last_kernel.get_extremal_grid_endpoints(nm_range)
            nm_uniform = last_kernel.uniform_grid(nm_min, nm_max)
        else:
            nm_uniform = first_kernel.wavelength_nm
        # Perf: build the whole kernel matrix in one pass. The per-line
        # `monochromatic()` + extrapolation loop below is the rare fallback.
        kernel_matrix = _emission_kernel_matrix(nm, nm_uniform, self.nm_step)
        if kernel_matrix is None:
            # Rare fallback: a line support lies outside the output grid and
            # needs the general extrapolation path.
            kernel_matrix = np.empty((nm_uniform.size, nm.size), dtype=np.float64)
            for i in range(nm.size):
                line = self.monochromatic(cast(float, nm[i]))
                line = line.determine_at_trusted_wavelengths(nm_uniform)
                kernel_matrix[:, i] = np.asarray(line.spectral_dist).reshape(nm_uniform.size, -1)[:, 0]
        sd = cast(
            npt.NDArray[np.floating],
            np.einsum('mi,i...->m...', kernel_matrix, sd),
        )
        if uncertainty is not None:
            uncertainty = uncertainty.propagate(kernel_matrix)
        return nm_uniform, sd, uncertainty

    @override
    @classmethod
    def stub(cls, name: object = None) -> Self:
        """ Initializes an object in case of the data problems """
        return cls((555,), np.zeros((1,) * cls.ndim), name=name)

    def _set_stub(self, spatial_shape: tuple[int, ...], name: object) -> None:
        """ Replaces this object with a stub preserving its spatial shape. """
        stub = self.stub(name)
        self.wavelength_nm: npt.NDArray[np.integer] = stub.wavelength_nm
        self.spectral_dist: npt.NDArray[np.floating] = cast(
            npt.NDArray[np.floating],
            np.zeros((1, *spatial_shape), dtype=spectral_dist_dtype),
        )
        self.uncertainty = None

    @classmethod
    def monochromatic(
        cls,
        wavelength: float,
        intensity: float | npt.ArrayLike = 1.,
        standard_deviation: float | npt.ArrayLike | None = None
    ) -> Self:
        """
        Creates a monochromatic SpectralObject, the integral of which matches the intensity.
        By default, the integral intensity of a spectral line is 1.

        The input intensity must be one dimension lower than the class dimension
        (float for Spectrum, 1D for SpectralSet, 2D for SpectralCube).
        If the intensity value is a float, the result will be uniform along the spatial axes.

        The optional `standard_deviation` is the uncertainty of the line
        integral, not of the spectral density: the rectangle-rule integral of
        the returned standard deviation equals the supplied value per spatial
        pixel.

        Make sure you use the rectangle method for integration,
        otherwise the intensity would not conserve.

        Non-finite `intensity` values are replaced with zeros after a
        `NonFiniteValuesWarning`.
        """
        name = f'{wavelength} nm'
        # Spatial axis check
        sd0: npt.NDArray[np.floating] = np.array(intensity, dtype=spectral_dist_dtype)
        if sd0.ndim == 0:
            if cls.ndim == 2:
                sd0 = np.expand_dims(sd0, axis=0)
            elif cls.ndim == 3:
                sd0 = np.expand_dims(sd0, axis=(0, 1))
        if cls.ndim - 1 != sd0.ndim:
            raise InconsistentDimensionError(cls.ndim - 1, sd0.ndim, name)
        non_finite = ~np.isfinite(sd0)
        if np.any(non_finite):
            sd0[non_finite] = 0.
            non_finite_values_warning('intensity', name)
        # Uncertainty check
        std0 = None
        if standard_deviation is not None:
            if Config.ignore_uncertainty_for_cubes and cls.ndim == 3:
                cube_uncertainty_ignored_warning(name)
            else:
                std0 = np.array(standard_deviation, dtype=spectral_dist_dtype)
                if std0.ndim > 0 and std0.shape != sd0.shape:
                    raise InconsistentUncertaintySizeError(std0.size, sd0.size, name)
        # Creating and scaling the spectral distribution
        nm1, sd1 = _monochromatic_profile(wavelength, cls.nm_step)
        match cls.ndim:
            case 1:
                pass
            case 2:
                sd1 = np.expand_dims(sd1, axis=1)
            case 3:
                sd1 = np.expand_dims(sd1, axis=(1, 2))
            case _:
                raise UnsupportedDimensionError(cls.ndim, name)
        std1 = None
        if std0 is not None:
            std1 = sd1 * std0 / cls.nm_step
        sd1 = sd1 * sd0 / cls.nm_step
        return cls._from_computed_arrays(nm1, sd1, std1, name)

    def integrate(self) -> float | npt.NDArray[np.floating]:
        """
        Integrates the SpectralObject along the spectral axis.
        Uses the rectangle method to match with matrix multiplication used for the spectral reconstruction.
        """
        return integrate(self.spectral_dist, nm_step, precisely=False)

    def normalized(self) -> Self:
        """
        Returns a new SpectralObject with each spectrum divided by its area.

        A zero-area spectrum (a stub, or a set column whose positive and negative
        parts cancel) has no meaningful normalization and is returned unchanged.
        This is the only special case; ordinary division follows IEEE 754, so
        `0 / 0` is `NaN` and `x / 0` keeps its sign as ±inf.
        """
        integral = self.integrate()
        # The integral of a 1D spectrum is a scalar. For sets and cubes it is a
        # spatial array, where the explicit leading axis keeps it spatial when
        # the spatial size happens to equal the spectral size.
        if self.ndim == 1:
            integral_value = float(integral)
            if integral_value == 0.:
                non_zero = cast(npt.NDArray[np.bool_], self.spectral_dist != 0.)
                if np.any(non_zero):
                    zero_brightness_warning(self.name)
                return deepcopy(self)
            # Perf: the scalar branch avoids ~10 us of a (1,)-shaped broadcast operand.
            return self / integral_value
        integral_array = np.asarray(integral, dtype=np.float64)
        zero_area = cast(npt.NDArray[np.bool_], integral_array == 0.)
        if not np.any(zero_area):
            # Perf: the common path does not touch the full spectral array.
            return self / np.expand_dims(integral_array, axis=0)
        safe_integral = cast(
            npt.NDArray[np.floating],
            np.where(zero_area, 1., integral_array),
        )
        non_zero = cast(npt.NDArray[np.bool_], self.spectral_dist != 0.)
        if np.any(np.any(non_zero, axis=0) & zero_area):
            zero_brightness_warning(self.name)
        return self / np.expand_dims(safe_integral, axis=0)

    def normalize(self) -> None:
        """ Divides SpectralObject by its integral """
        result = self.normalized()
        self.spectral_dist = result.spectral_dist
        self.uncertainty = result.uncertainty

    @override
    def convert_from_photon_spectral_density(self) -> Self:
        """
        Returns a new SpectralObject converted from photon spectral density
        to energy spectral density, using the fact that E = h c / λ.
        """
        return (self / self.wavelength_nm).normalized()

    @override
    def convert_from_energy_spectral_density_per_frequency(self) -> Self:
        """
        Returns a new SpectralObject converted from energy spectral density per frequency
        to energy spectral density per wavelength, using the fact that f_λ = f_ν c / λ².
        """
        # Convert before squaring: an int64 wavelength square overflows for large values.
        scale_factors = 1 / self.wavelength_nm.astype(np.float64)**2
        return (self / scale_factors).normalized()

    def mean_spectrum(self) -> 'Spectrum':
        """
        Returns the mean spectrum along the spatial axes.

        The uncertainty is propagated under the existing assumption that
        spatial elements are independent: `C_mean = mean_p(C_p) / P`.
        """
        match self.ndim:
            case 1:
                sd = self.spectral_dist
            case 2:
                sd = np.mean(self.spectral_dist, axis=1)
            case 3:
                sd = np.mean(self.spectral_dist, axis=(1, 2))
            case _:
                raise UnsupportedDimensionError(self.ndim, name=self.name)
        uncertainty = None
        if self.uncertainty is not None:
            uncertainty = self.uncertainty.mean_spatial()
        return Spectrum(self.wavelength_nm, sd, uncertainty, name=self.name)

    def median_spectrum(self) -> 'Spectrum':
        """
        Returns the median spectrum along the spatial axes.

        The median is not a linear operator, so uncertainty is preserved only
        when there is a single spatial element: a spectrum, or a set/cube with
        one pixel. For larger sets and cubes it is dropped with a warning.
        """
        match self.ndim:
            case 1:
                sd = self.spectral_dist
            case 2:
                sd = np.median(self.spectral_dist, axis=1)
            case 3:
                sd = np.median(self.spectral_dist, axis=(1, 2))
            case _:
                raise UnsupportedDimensionError(self.ndim, name=self.name)
        uncertainty = None
        if self.uncertainty is not None:
            if self.spatial_size == 1:
                uncertainty = self.uncertainty.mean_spatial()
            else:
                uncertainty_loss_warning('`median_spectrum()`', self.name)
        return Spectrum(self.wavelength_nm, sd, uncertainty, name=self.name)

    def mean_nm(self) -> float | npt.NDArray[np.floating]:
        """
        Returns the weighted average wavelength for each element of spatial axis:
        float value for a Spectrum, arrays for SpectralSet and SpectralCube.
        """
        try:
            return np.average(stretch(self.wavelength_nm, self.spatial_shape), weights=self.spectral_dist, axis=0)
        except ZeroDivisionError:
            zero_brightness_warning(self.name)
            return np.nan

    def std_of_nm(self) -> float | npt.NDArray[np.floating]:
        """ Returns uncorrected standard deviation or an array of uncorrected standard deviations """
        return np.sqrt(np.average((stretch(self.wavelength_nm, self.spatial_shape) - self.mean_nm())**2, weights=self.spectral_dist, axis=0))

    def get_spectral_dist_at_wavelengths(
        self,
        start: float,
        end: float
    ) -> npt.NDArray[np.floating]:
        """ Returns brightness values over a range of wavelengths (endpoints included) """
        start, end = grid_endpoints_preprocessing(start, end, nm_step)
        mask = (self.wavelength_nm >= start) & (self.wavelength_nm <= end)
        intersection = self.spectral_dist[mask]
        if len(intersection) == 0:
            nm_0 = cast(int, self.wavelength_nm[0])
            nm_1 = cast(int, self.wavelength_nm[-1])
            empty_spectral_intersection_warning(nm_0, nm_1, start, end)
        return intersection

    def get_uncertainty_at_wavelengths(
        self,
        start: float,
        end: float
    ) -> Uncertainty | None:
        """ Returns uncertainty over a range of wavelengths (endpoints included). """
        if self.uncertainty is None:
            return None
        start, end = grid_endpoints_preprocessing(start, end, nm_step)
        slice_indices = np.where((self.wavelength_nm >= start) & (self.wavelength_nm <= end))[0]
        if len(slice_indices) == 0:
            nm_0 = cast(int, self.wavelength_nm[0])
            nm_1 = cast(int, self.wavelength_nm[-1])
            empty_spectral_intersection_warning(nm_0, nm_1, start, end)
        return self.uncertainty.select(slice_indices)

    def determine_at_trusted_wavelengths(self,
        requested_wavelengths: npt.NDArray[np.integer]
    ) -> Self:
        """
        Returns a copy covering the requested wavelength range, resampling or
        extrapolating only when the range extends beyond the current grid.
        Does not clip the result. See `get_spectrometry()` for the general case.
        Edge extrapolation fits a robust log-log tail whose slope is optionally
        clipped by `Config.extrapolation_slope_bounds`.
        """
        requested_wavelengths = np.atleast_1d(np.asarray(requested_wavelengths))
        if requested_wavelengths.size == 0:
            raise ValueError('The requested wavelength grid must contain at least one wavelength')
        old_wavelengths = self.wavelength_nm
        old_uncertainty = self.uncertainty
        # Perf: cache the covariance block once; it is needed both by the
        # extension path and by its defensive fallback.
        old_covariance = (
            old_uncertainty.covariance_input()
            if old_uncertainty is not None and old_uncertainty.is_covariance
            else None
        )
        # No resampling or extrapolation is needed. Keeping the original
        # covariance here is important: get_spectrometry(clip=True)
        # clips the result afterwards, and its slicing preserves correlations.
        if (
            requested_wavelengths[0] >= old_wavelengths[0]
            and requested_wavelengths[-1] <= old_wavelengths[-1]
        ):
            output = copy(self)
            output.wavelength_nm = self.wavelength_nm.copy()
            output.spectral_dist = self.spectral_dist.copy()
            if old_uncertainty is not None:
                output.uncertainty = deepcopy(old_uncertainty)
            return output
        # Preparing standard deviation for the extrapolated points
        std = None
        if old_uncertainty is not None:
            std = old_uncertainty.standard_deviation
        # Extrapolation
        nm, br, std = extrapolate(old_wavelengths, self.spectral_dist, std, requested_wavelengths, nm_step)
        # Creating new object
        obj = copy(self)
        obj.wavelength_nm = nm
        obj.spectral_dist = br
        if old_uncertainty is None:
            obj.uncertainty = None
        else:
            if std is None:
                raise ValueError('Extrapolation did not return standard deviations')
            if not old_uncertainty.is_covariance:
                # Uncorrelated input stays uncorrelated after extrapolation.
                obj.uncertainty = Uncertainty.from_standard_deviation(std, br.shape, self.name)
            else:
                if old_covariance is None:
                    raise ValueError('The covariance input is missing')
                try:
                    covariance = _extend_covariance(
                        old_covariance, old_wavelengths, nm, std
                    )
                except ValueError:
                    # Defensive fallback: the grid mapping is not exact, so the
                    # extrapolated points cannot be placed into the old block.
                    if not is_diagonal(old_covariance):
                        erasing_correlations_warning(self.name)
                    obj.uncertainty = Uncertainty.from_standard_deviation(std, br.shape, self.name)
                else:
                    obj.uncertainty = Uncertainty._from_covariance_owned(  # pyright: ignore[reportPrivateUsage]
                        covariance, br.shape, self.name
                    )
        return obj

    def zero_edged(self) -> Self:
        """
        Returns a copy with zero brightness at both spectral edges.
        Recommended for use with filters: improves the integral and the profile graph.

        Non-mutating counterpart of `edges_to_zero()`: a zero point is added to
        every non-zero edge, continuing the local grid step, and extra
        leading/trailing zeros are trimmed back to one. The source object is
        never modified.

        Works for 1D (Spectrum/Filter), 2D (SpectralSet/FilterSet) and 3D (SpectralCube) objects:
        - If an edge has non-zero values at *any* spatial pixel, a zero point is added.
        - If the first/last two spectral points are all zeros across every spatial pixel,
          those extra leading/trailing zeros are trimmed back to one.
        """
        result = copy(self)
        result.edges_to_zero()
        return result

    def edges_to_zero(self) -> None:
        """
        Sets brightness at both spectral edges to zero, in place.
        Recommended for use with filters: improves the integral and the profile graph.

        A zero point is added to every non-zero edge, continuing the local grid step,
        and extra leading/trailing zeros are trimmed back to one. Use `zero_edged()`
        when a modified copy is needed instead of mutating this object.

        Works for 1D (Spectrum/Filter), 2D (SpectralSet/FilterSet) and 3D (SpectralCube) objects:
        - If an edge has non-zero values at *any* spatial pixel, a zero point is added.
        - If the first/last two spectral points are all zeros across every spatial pixel,
          those extra leading/trailing zeros are trimmed back to one.
        """
        if self.spectral_size == 0:
            return  # an empty set has no edges
        if self.spectral_size == 1:
            if not cast(npt.NDArray[np.floating], self.spectral_dist[0]).any():
                return  # a zero stub already has zero edges
            # There is no local step to continue, so use the fixed grid step.
            edge = cast(int, self.wavelength_nm[0])
            left = np.array([edge - nm_step], dtype=self.wavelength_nm.dtype)
            right = np.array([edge + nm_step], dtype=self.wavelength_nm.dtype)
            self.wavelength_nm = np.concatenate((left, self.wavelength_nm, right))
            zeros = np.zeros((1, *self.spatial_shape), dtype=self.spectral_dist.dtype)
            self.spectral_dist = np.concatenate((zeros, self.spectral_dist, zeros), axis=0)
            if self.uncertainty is not None:
                self.uncertainty = self.uncertainty.pad_spectral(left=True)
                self.uncertainty = self.uncertainty.pad_spectral(left=False)
            return
        # - Left edge (index 0 along spectral axis)
        sd_0 = cast(npt.NDArray[np.floating], self.spectral_dist[0])
        if sd_0.any():
            # No zero on the left edge at some spatial pixel -> prepend a zero point
            left_edge = cast(int, self.wavelength_nm[0])
            left_step = cast(int, self.wavelength_nm[1]) - left_edge
            new_wl = np.array([left_edge - left_step], dtype=wavelength_nm_dtype)
            self.wavelength_nm = np.concatenate((new_wl, self.wavelength_nm))
            zeros_left = np.zeros(self.spatial_shape, dtype=wavelength_nm_dtype)
            self.spectral_dist = np.concatenate((zeros_left[np.newaxis], self.spectral_dist), axis=0)
            if self.uncertainty is not None:
                self.uncertainty = self.uncertainty.pad_spectral(left=True)
        else:
            sd_1 = cast(npt.NDArray[np.floating], self.spectral_dist[1])
            if not sd_1.any():
                # Consecutive zeros on the left -> trim back to exactly one
                idx = None
                for i in range(2, self.spectral_size):
                    sd_i = cast(npt.NDArray[np.floating], self.spectral_dist[i])
                    if sd_i.any():
                        idx = i - 1
                        break
                if idx is not None:
                    self.wavelength_nm = self.wavelength_nm[idx:]
                    self.spectral_dist = self.spectral_dist[idx:]
                    if self.uncertainty is not None:
                        self.uncertainty = self.uncertainty.select(slice(idx, None))
        # else: exactly one zero on the left — nothing to do
        # - Right edge (index -1 along spectral axis)
        sd_1 = cast(npt.NDArray[np.floating], self.spectral_dist[-1])
        if sd_1.any():
            # No zero on the right edge at some spatial pixel -> append a zero point
            right_edge = cast(int, self.wavelength_nm[-1])
            right_step = right_edge - cast(int, self.wavelength_nm[-2])
            new_wl = np.array([right_edge + right_step], dtype=wavelength_nm_dtype)
            self.wavelength_nm = np.concatenate((self.wavelength_nm, new_wl))
            zeros_right = np.zeros(self.spatial_shape, dtype=wavelength_nm_dtype)
            self.spectral_dist = np.concatenate((self.spectral_dist, zeros_right[np.newaxis]), axis=0)
            if self.uncertainty is not None:
                self.uncertainty = self.uncertainty.pad_spectral(left=False)
        else:
            sd_2 = cast(npt.NDArray[np.floating], self.spectral_dist[-2])
            if not sd_2.any():
                # Consecutive zeros on the right -> trim back to exactly one
                idx = None
                for i in range(-3, -self.spectral_size - 1, -1):
                    sd_i = cast(npt.NDArray[np.floating], self.spectral_dist[i])
                    if sd_i.any():
                        idx = i + 2
                        break
                if idx is not None:
                    self.wavelength_nm = self.wavelength_nm[:idx]
                    self.spectral_dist = self.spectral_dist[:idx]
                    if self.uncertainty is not None:
                        self.uncertainty = self.uncertainty.select(slice(None, idx))
        # else: exactly one zero on the right -> nothing to do

    def is_zero_edged(self) -> bool:
        """ Checks that the first and last brightness entries on the spectral axis are zero """
        sd_0 = cast(npt.NDArray[np.floating], self.spectral_dist[0])
        sd_1 = cast(npt.NDArray[np.floating], self.spectral_dist[-1])
        return not (sd_0.any() or sd_1.any())

    @classmethod
    def _from_computed_arrays(
        cls,
        wavelength_nm: npt.ArrayLike,
        spectral_dist: npt.NDArray[np.floating],
        uncertainty: Uncertainty | npt.ArrayLike | None,
        name: object = None
    ) -> Self:
        """ Builds an operation result, keeping subclass-specific constructors. """
        return cls(wavelength_nm, spectral_dist, uncertainty, name=name)

    @override
    def _apply_element_wise_operation(
        self,
        other: 'SpectralAxisObject',
        value_handling: ValueHandler,
        uncertainty_handling: UncertaintyHandler
    ) -> 'SpectralObject':
        """
        Returns a new SpectralObject formed from element-wise operation between SpectralObjects
        of the same nature or with a Spectrum.

        Only works at the intersection of the spectral axes! If you need to extrapolate one axis
        to the range of another, use the `get_spectrometry()` method.
        """
        if isinstance(other, SpectralObject):
            higher_dim = (self, other)[self.ndim < other.ndim]
            # Perf: identical grids skip intersection slicing and constructor copies.
            # cube + cube (61 x 100 x 100): 9.72 -> 0.44 ms.
            if np.array_equal(self.wavelength_nm, other.wavelength_nm):
                value = value_handling(self.spectral_dist, other.spectral_dist)
                uncertainty = uncertainty_handling(
                    self.spectral_dist, self.uncertainty,
                    other.spectral_dist, other.uncertainty,
                )
                if type(higher_dim) in (Spectrum, SpectralSet, SpectralCube):
                    output = copy(higher_dim)
                    output.wavelength_nm = higher_dim.wavelength_nm.copy()
                    output.spectral_dist = value
                    output.uncertainty = uncertainty
                    return output
                return higher_dim._from_computed_arrays(
                    higher_dim.wavelength_nm, value, uncertainty, higher_dim.name
                )
            self_nm_0 = cast(int, self.wavelength_nm[0])
            self_nm_1 = cast(int, self.wavelength_nm[-1])
            other_nm_0 = cast(int, other.wavelength_nm[0])
            other_nm_1 = cast(int, other.wavelength_nm[-1])
            start = max(self_nm_0, other_nm_0)
            end = min(self_nm_1, other_nm_1)
            if start > end: # `>` is needed to process operations with stub objects with no extra logs
                the_first = other.name
                the_second = other.name
                if self.wavelength_nm[0] > other.wavelength_nm[0]:
                    the_first, the_second = the_second, the_first
                empty_spectral_intersection_operator_warning(value_handling.__name__, start, end, the_first, the_second)
                return higher_dim.__class__.stub(self.name)
            else:
                value1 = self.get_spectral_dist_at_wavelengths(start, end)
                value2 = other.get_spectral_dist_at_wavelengths(start, end)
                value = value_handling(value1, value2)
                uncertainty = uncertainty_handling(
                    value1,
                    self.get_uncertainty_at_wavelengths(start, end),
                    value2,
                    other.get_uncertainty_at_wavelengths(start, end),
                )
                return higher_dim._from_computed_arrays(
                    self.uniform_grid(start, end), value, uncertainty, higher_dim.name
                )
        else:
            return NotImplemented


class Spectrum(SpectralObject, Item['SpectralSet']):
    """
    Class to work with a single spectrum (1D SpectralObject).

    Attributes:
    - `wavelength_nm` (NDArray): spectral axis, list of wavelengths in nanometers on a uniform grid
    - `spectral_dist` (NDArray): array of "brightness" in energy density units (not a photon counter)
    - `uncertainty` (Uncertainty): optional compact uncertainty (variance or covariance)
    - `covariance_matrix` (NDArray): optional full matrix, materialized on access
    - `name` (object): human-readable identifier
    """


class SpectralSet(SpectralObject, Set['Spectrum', 'SpectralCube']):
    """
    Class to work with a line of continuous spectra (2D SpectralObject).

    Attributes:
    - `wavelength_nm` (NDArray): spectral axis, list of wavelengths in nanometers on a uniform grid
    - `spectral_dist` (NDArray): array of "brightness" in energy density units (not a photon counter)
    - `uncertainty` (Uncertainty): optional compact uncertainty (variance or covariance)
    - `covariance_matrix` (NDArray): optional full matrix, materialized on access
    - `name` (object): human-readable identifier
    - `spatial_size` (int): spatial axis length
    """


class SpectralCube(SpectralObject, Cube['SpectralSet']):
    """
    Class to work with an image of continuous spectra (3D SpectralObject).

    Attributes:
    - `wavelength_nm` (NDArray): spectral axis, list of wavelengths in nanometers on a uniform grid
    - `spectral_dist` (NDArray): array of "brightness" in energy density units (not a photon counter)
    - `uncertainty` (Uncertainty): optional compact uncertainty (variance or covariance)
    - `covariance_matrix` (NDArray): optional full matrix, materialized on access
    - `name` (object): human-readable identifier
    - `width` (int): horizontal spatial axis length
    - `height` (int): vertical spatial axis length
    - `spatial_size` (int): number of pixels

    With the default `Config.ignore_uncertainty_for_cubes=True`, uncertainty
    passed to the constructor is discarded with a
    `CubeUncertaintyIgnoredWarning`; use
    `Config.override(ignore_uncertainty_for_cubes=False)` to keep it.
    """

    @override
    def flatten(self) -> SpectralSet:
        """ Returns a SpectralSet with linearized spatial axis """
        # Perf: trusted construction skips validation and extra copies.
        # cube.flatten() on 61 x 100 x 100: 1.18 -> 0.37 ms.
        value = self.spectral_dist.reshape(self.spectral_size, self.spatial_size).copy()
        uncertainty = None
        if self.uncertainty is not None:
            uncertainty = deepcopy(self.uncertainty.reshape_spatial((self.spatial_size,)))
        return SpectralSet._from_trusted_arrays(self.wavelength_nm, value, uncertainty, self.name)
