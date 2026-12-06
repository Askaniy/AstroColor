"""
Benchmarks for uncertainty propagation: compact std versus full covariance.
"""

from typing import cast

import numpy as np
import numpy.typing as npt
import pytest
from pytest_benchmark.fixture import BenchmarkFixture

import astrocolor as ac

pytestmark = pytest.mark.benchmark(group='uncertainty')

REPRESENTATIONS = pytest.mark.parametrize(
    'representation',
    ['compact', 'full'],
    ids=['std', 'covariance'],
)


@pytest.fixture(scope='session')
def nm() -> npt.NDArray[np.floating]:
    return np.arange(400., 1001., 5.)


@pytest.fixture(scope='session')
def spectra(nm: npt.NDArray[np.floating]) -> dict[str, ac.Spectrum]:
    values = np.linspace(1., 2., nm.size)
    std = np.full(nm.size, 0.1)
    covariance = np.diag(std**2)
    return {
        'compact': ac.Spectrum(nm, values, std),
        'full': ac.Spectrum(nm, values, covariance),
    }


@pytest.fixture(scope='session')
def covariance_121(
    nm: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    return np.diag(np.full(nm.size, 0.01))


@pytest.fixture(scope='session')
def covariance_121x4(
    covariance_121: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    return np.repeat(covariance_121[:, :, np.newaxis], 4, axis=2)


@pytest.fixture(scope='session')
def covariance_121_roundoff(
    covariance_121: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """ A valid covariance with roundoff-level negative diagonal entries. """
    covariance = covariance_121.copy()
    positions = np.arange(0, len(covariance), 10)
    covariance[positions, positions] = -1e-16
    return covariance


@pytest.fixture(scope='session')
def full_uncertainty(spectra: dict[str, ac.Spectrum]) -> ac.Uncertainty:
    uncertainty = spectra['full'].uncertainty
    assert uncertainty is not None
    return uncertainty


@pytest.fixture(scope='session')
def covariance_extension_spectrum() -> ac.Spectrum:
    """ A large full covariance that has to be placed into a wider grid. """
    size = 1000
    nm = np.arange(400., 400. + 5. * size, 5.)
    return ac.Spectrum(nm, (nm / 500.) ** -2, np.eye(size))


@pytest.fixture(scope='session')
def covariance_extension_request() -> npt.NDArray[np.floating]:
    size = 1000
    return np.arange(400., 400. + 5. * (size + 200), 5.)


@pytest.fixture(scope='session')
def shared_pairwise_inputs() -> tuple[
    ac.Uncertainty,
    npt.NDArray[np.integer],
    npt.NDArray[np.integer],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
]:
    """ A shared covariance with constant per-pixel interpolation weights. """
    size, output_size, pixels = 20, 18, 1000
    shared = np.eye(size) * 0.01
    uncertainty = ac.Uncertainty.from_covariance(shared, (size, pixels))
    left: npt.NDArray[np.integer] = np.arange(output_size)
    right: npt.NDArray[np.integer] = np.minimum(left + 1, size - 1)
    same = cast(npt.NDArray[np.bool_], left == right)
    left = np.asarray(np.where(same, right - 1, left), dtype=np.intp)
    weight_left = np.full((output_size, pixels), 0.5)
    return uncertainty, left, right, weight_left, 1. - weight_left


@pytest.fixture(scope='session')
def sparse_diagonal_inputs() -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
]:
    """ A dense input grid whose binning operator exceeds the dense-operator limit. """
    wavelengths = np.arange(400., 601., 1.)
    profile = (wavelengths / 500.) ** -2
    values: npt.NDArray[np.floating] = np.repeat(profile[:, np.newaxis], 400, axis=1)
    standard_deviation: npt.NDArray[np.floating] = np.full(values.shape, 0.01)
    return wavelengths, values, standard_deviation


@REPRESENTATIONS
def test_scalar_multiply(
    benchmark: BenchmarkFixture,
    spectra: dict[str, ac.Spectrum],
    representation: str,
) -> None:
    spectrum = spectra[representation]
    benchmark(spectrum.__mul__, 2)


@REPRESENTATIONS
def test_scalar_division(
    benchmark: BenchmarkFixture,
    spectra: dict[str, ac.Spectrum],
    representation: str,
) -> None:
    spectrum = spectra[representation]
    benchmark(spectrum.__truediv__, 2)


@REPRESENTATIONS
def test_addition(
    benchmark: BenchmarkFixture,
    spectra: dict[str, ac.Spectrum],
    representation: str,
) -> None:
    spectrum = spectra[representation]
    benchmark(spectrum.__add__, spectrum)


@REPRESENTATIONS
def test_normalize(
    benchmark: BenchmarkFixture,
    spectra: dict[str, ac.Spectrum],
    representation: str,
) -> None:
    benchmark(spectra[representation].normalized)


@REPRESENTATIONS
def test_photometry_v(
    benchmark: BenchmarkFixture,
    spectra: dict[str, ac.Spectrum],
    v_filter: ac.Filter,
    representation: str,
) -> None:
    spectrum = spectra[representation]
    benchmark(ac.get_photometry, spectrum, v_filter)


@REPRESENTATIONS
def test_color_point_construction(
    benchmark: BenchmarkFixture,
    color_values: npt.NDArray[np.floating],
    color_uncertainties: dict[str, npt.NDArray[np.floating]],
    representation: str,
) -> None:
    uncertainty = color_uncertainties[representation]
    benchmark(ac.ColorPoint, color_values, uncertainty)


def test_covariance_validation_shared(
    benchmark: BenchmarkFixture,
    covariance_121: npt.NDArray[np.floating],
    nm: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.Uncertainty.from_covariance, covariance_121, (nm.size,))


def test_covariance_validation_batched(
    benchmark: BenchmarkFixture,
    covariance_121x4: npt.NDArray[np.floating],
    nm: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.Uncertainty.from_covariance, covariance_121x4, (nm.size, 4))


def test_covariance_validation_with_roundoff(
    benchmark: BenchmarkFixture,
    covariance_121_roundoff: npt.NDArray[np.floating],
    nm: npt.NDArray[np.floating],
) -> None:
    benchmark(
        ac.Uncertainty.from_covariance,
        covariance_121_roundoff,
        (nm.size,),
    )


def test_covariance_extension(
    benchmark: BenchmarkFixture,
    covariance_extension_spectrum: ac.Spectrum,
    covariance_extension_request: npt.NDArray[np.floating],
) -> None:
    benchmark(
        covariance_extension_spectrum.determine_at_trusted_wavelengths,
        covariance_extension_request,
    )


def test_shared_covariance_pairwise_propagation(
    benchmark: BenchmarkFixture,
    shared_pairwise_inputs: tuple[
        ac.Uncertainty,
        npt.NDArray[np.integer],
        npt.NDArray[np.integer],
        npt.NDArray[np.floating],
        npt.NDArray[np.floating],
    ],
) -> None:
    uncertainty, left, right, weight_left, weight_right = shared_pairwise_inputs
    benchmark(uncertainty.propagate_pairwise, left, right, weight_left, weight_right)


def test_sparse_diagonal_binning_with_uncertainty(
    benchmark: BenchmarkFixture,
    sparse_diagonal_inputs: tuple[
        npt.NDArray[np.floating],
        npt.NDArray[np.floating],
        npt.NDArray[np.floating],
    ],
) -> None:
    wavelengths, values, standard_deviation = sparse_diagonal_inputs
    benchmark(ac.SpectralSet, wavelengths, values, standard_deviation)


def test_full_covariance_variance_access(
    benchmark: BenchmarkFixture,
    full_uncertainty: ac.Uncertainty,
) -> None:
    benchmark(getattr, full_uncertainty, 'variance')


def test_full_covariance_standard_deviation_access(
    benchmark: BenchmarkFixture,
    full_uncertainty: ac.Uncertainty,
) -> None:
    benchmark(getattr, full_uncertainty, 'standard_deviation')
