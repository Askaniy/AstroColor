"""
Benchmarks for the reconstruction PSD factorization.
"""

import numpy as np
import numpy.typing as npt
import pytest
from pytest_benchmark.fixture import BenchmarkFixture

from astrocolor.spectral_reconstruction import (
    _nonnegative_factor,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.benchmark(group='reconstruction')


@pytest.fixture(scope='session')
def singular_normal_matrix() -> npt.NDArray[np.floating]:
    # The zero eigenvalue makes Cholesky fail, so the benchmark measures the
    # eigen fallback that carries the relative PSD tolerance.
    diagonal = np.ones(61)
    diagonal[-1] = 0.
    return np.diag(diagonal)


def test_nonnegative_factor_eigen_fallback(
    benchmark: BenchmarkFixture,
    singular_normal_matrix: npt.NDArray[np.floating],
) -> None:
    benchmark(_nonnegative_factor, singular_normal_matrix)
