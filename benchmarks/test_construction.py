"""
Benchmarks for object construction and normalization.
"""

import numpy as np
import numpy.typing as npt
import pytest
from pytest_benchmark.fixture import BenchmarkFixture

import astrocolor as ac

pytestmark = pytest.mark.benchmark(group='construction')


@pytest.fixture(scope='session')
def nm() -> npt.NDArray[np.floating]:
    return np.arange(400., 701., 5.)


@pytest.fixture(scope='session')
def values_2d(nm: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    values = np.linspace(1., 2., nm.size)
    return np.repeat(values[:, np.newaxis], 100, axis=1)


@pytest.fixture(scope='session')
def nm_sparse() -> npt.NDArray[np.floating]:
    return np.array([400., 420., 450., 490., 530., 580., 640., 700.])


@pytest.fixture(scope='session')
def sparse_values(nm_sparse: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    return np.linspace(1., 2., nm_sparse.size)


@pytest.fixture(scope='session')
def sparse_cube(sparse_values: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    cube = np.repeat(sparse_values[:, np.newaxis, np.newaxis], 50, axis=1)
    return np.repeat(cube, 50, axis=2)


@pytest.fixture(scope='session')
def nm_clustered() -> npt.NDArray[np.floating]:
    return np.array([400., 420., 450., 490., 499.9, 500., 500.1, 530., 580., 640., 700.])


@pytest.fixture(scope='session')
def clustered_values(nm_clustered: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    return np.linspace(1., 2., nm_clustered.size)


@pytest.fixture(scope='session')
def clustered_cube(clustered_values: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    cube = np.repeat(clustered_values[:, np.newaxis, np.newaxis], 50, axis=1)
    return np.repeat(cube, 50, axis=2)


@pytest.fixture(scope='session')
def nm_covariance_cluster() -> npt.NDArray[np.floating]:
    """ 100 points with one short cluster, so the sparse path merges and interpolates. """
    base = np.linspace(400., 900., 90)
    cluster = 500. + 0.01 * np.arange(10.)
    return np.sort(np.concatenate((base, cluster)))


@pytest.fixture(scope='session')
def nm_gapped() -> npt.NDArray[np.floating]:
    """ A dense grid split by one wide gap: the conservative binning path. """
    left = np.arange(400., 550., 0.01)
    right = np.arange(600., 750., 0.01)
    return np.concatenate((left, right))


@pytest.fixture(scope='session')
def gapped_values(nm_gapped: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    return (nm_gapped / 500.) ** -4


@pytest.fixture(scope='session')
def gapped_std(nm_gapped: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    return np.full(nm_gapped.size, 0.01)


@pytest.fixture(scope='session')
def covariance_cluster_values(
    nm_covariance_cluster: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    return (nm_covariance_cluster / 500.) ** -2


@pytest.fixture(scope='session')
def covariance_cluster_std(
    nm_covariance_cluster: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    return np.full(nm_covariance_cluster.size, 0.01)


@pytest.fixture(scope='session')
def values_cube(
    values_2d: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    return np.repeat(values_2d[:, :, np.newaxis], 100, axis=2)


@pytest.fixture(scope='session')
def std_cube(
    values_cube: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    return np.full_like(values_cube, 0.01)


@pytest.fixture(scope='session')
def spectral_set(
    nm: npt.NDArray[np.floating],
    values_2d: npt.NDArray[np.floating],
) -> ac.SpectralSet:
    return ac.SpectralSet(nm, values_2d)


@pytest.fixture(scope='session')
def filter_profiles(v_filter: ac.Filter) -> npt.NDArray[np.floating]:
    return np.repeat(v_filter.spectral_dist[:, np.newaxis], 3, axis=1)


@pytest.fixture(scope='session')
def color_point() -> npt.NDArray[np.floating]:
    return np.array([0.5, 0.25, 0.1])


@pytest.fixture(scope='session')
def color_line(
    color_point: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    return np.repeat(color_point[:, np.newaxis], 100, axis=1)


@pytest.fixture(scope='session')
def color_image(
    color_line: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    return np.repeat(color_line[:, :, np.newaxis], 100, axis=2)


def test_spectrum_construction(
    benchmark: BenchmarkFixture,
    nm: npt.NDArray[np.floating],
    values_2d: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.Spectrum, nm, values_2d[:, 0])


def test_spectral_set_construction(
    benchmark: BenchmarkFixture,
    nm: npt.NDArray[np.floating],
    values_2d: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.SpectralSet, nm, values_2d)


def test_spectrum_construction_from_sparse_grid(
    benchmark: BenchmarkFixture,
    nm_sparse: npt.NDArray[np.floating],
    sparse_values: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.Spectrum, nm_sparse, sparse_values)


def test_spectral_cube_construction_from_sparse_grid(
    benchmark: BenchmarkFixture,
    nm_sparse: npt.NDArray[np.floating],
    sparse_cube: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.SpectralCube, nm_sparse, sparse_cube)


def test_spectrum_construction_from_clustered_grid(
    benchmark: BenchmarkFixture,
    nm_clustered: npt.NDArray[np.floating],
    clustered_values: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.Spectrum, nm_clustered, clustered_values)


def test_spectral_cube_construction_from_clustered_grid(
    benchmark: BenchmarkFixture,
    nm_clustered: npt.NDArray[np.floating],
    clustered_cube: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.SpectralCube, nm_clustered, clustered_cube)


def test_spectrum_construction_from_gapped_grid(
    benchmark: BenchmarkFixture,
    nm_gapped: npt.NDArray[np.floating],
    gapped_values: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.Spectrum, nm_gapped, gapped_values)


def test_spectrum_construction_from_gapped_grid_with_uncertainty(
    benchmark: BenchmarkFixture,
    nm_gapped: npt.NDArray[np.floating],
    gapped_values: npt.NDArray[np.floating],
    gapped_std: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.Spectrum, nm_gapped, gapped_values, gapped_std)


def test_spectral_cube_construction(
    benchmark: BenchmarkFixture,
    nm: npt.NDArray[np.floating],
    values_cube: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.SpectralCube, nm, values_cube)


def test_spectral_cube_construction_with_uncertainty(
    benchmark: BenchmarkFixture,
    nm: npt.NDArray[np.floating],
    values_cube: npt.NDArray[np.floating],
    std_cube: npt.NDArray[np.floating],
    include_cube_uncertainty: None,
) -> None:
    # The session fixture ignores cube uncertainty; measure the real path.
    assert include_cube_uncertainty is None
    assert not ac.Config.ignore_uncertainty_for_cubes
    benchmark(ac.SpectralCube, nm, values_cube, std_cube)


def test_filter_construction(
    benchmark: BenchmarkFixture,
    v_filter: ac.Filter,
) -> None:
    benchmark(ac.Filter, v_filter.wavelength_nm, v_filter.spectral_dist)


def test_filter_set_construction(
    benchmark: BenchmarkFixture,
    v_filter: ac.Filter,
    filter_profiles: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.FilterSet, v_filter.wavelength_nm, filter_profiles)


def test_color_point_construction(
    benchmark: BenchmarkFixture,
    color_point: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.ColorPoint, color_point)


def test_color_line_construction(
    benchmark: BenchmarkFixture,
    color_line: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.ColorLine, color_line)


def test_color_image_construction(
    benchmark: BenchmarkFixture,
    color_image: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.ColorImage, color_image)


def test_color_line_from_point_construction(
    benchmark: BenchmarkFixture,
    color_point: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.ColorLine, color_point)


def test_color_image_from_point_construction(
    benchmark: BenchmarkFixture,
    color_point: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.ColorImage, color_point)


def test_color_image_from_line_construction(
    benchmark: BenchmarkFixture,
    color_line: npt.NDArray[np.floating],
) -> None:
    benchmark(ac.ColorImage, color_line)


def test_normalize_spectral_set(
    benchmark: BenchmarkFixture,
    spectral_set: ac.SpectralSet,
) -> None:
    benchmark(spectral_set.normalized)

@pytest.mark.parametrize('kind', ['spectrum', 'spectral_set'])
def test_sparse_uncertainty_construction_1d_vs_spatial(
    benchmark: BenchmarkFixture,
    kind: str,
    nm_covariance_cluster: npt.NDArray[np.floating],
    covariance_cluster_values: npt.NDArray[np.floating],
    covariance_cluster_std: npt.NDArray[np.floating],
) -> None:
    if kind == 'spectrum':
        benchmark(ac.Spectrum, nm_covariance_cluster, covariance_cluster_values, covariance_cluster_std)
    else:
        benchmark(
            ac.SpectralSet,
            nm_covariance_cluster,
            covariance_cluster_values[:, np.newaxis],
            covariance_cluster_std[:, np.newaxis],
        )
