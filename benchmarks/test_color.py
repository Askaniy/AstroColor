"""
Benchmarks for color conversion and rendering.
"""

import numpy as np
import numpy.typing as npt
import pytest
from pytest_benchmark.fixture import BenchmarkFixture

import astrocolor as ac

pytestmark = pytest.mark.benchmark(group='color')

REPRESENTATIONS = pytest.mark.parametrize(
    'representation',
    ['compact', 'full'],
    ids=['std', 'covariance'],
)

COLOR_LINE_SIZE = 100
COLOR_IMAGE_SIDE = 32


@pytest.fixture(scope='session')
def color_point_no_uncertainty(
    color_values: npt.NDArray[np.floating],
) -> ac.ColorPoint:
    return ac.ColorPoint(color_values)


@pytest.fixture(scope='session')
def color_line_values() -> npt.NDArray[np.floating]:
    rng = np.random.default_rng(3)
    return rng.random((3, COLOR_LINE_SIZE)) + 0.1


@pytest.fixture(scope='session')
def color_image_values() -> npt.NDArray[np.floating]:
    rng = np.random.default_rng(4)
    return rng.random((3, COLOR_IMAGE_SIDE, COLOR_IMAGE_SIDE)) + 0.1


@pytest.fixture(scope='session')
def color_line(
    color_line_values: npt.NDArray[np.floating],
) -> ac.ColorLine:
    return ac.ColorLine(color_line_values, np.full_like(color_line_values, 0.01))


@pytest.fixture(scope='session')
def color_image(
    color_image_values: npt.NDArray[np.floating],
) -> ac.ColorImage:
    return ac.ColorImage(color_image_values, np.full_like(color_image_values, 0.01))


@pytest.fixture(scope='session')
def shared_color_covariance() -> npt.NDArray[np.floating]:
    rng = np.random.default_rng(5)
    base = rng.normal(size=(3, 3))
    return base @ base.T * 1e-4 + np.eye(3) * 1e-6


@REPRESENTATIONS
def test_color_point_to_srgb(
    benchmark: BenchmarkFixture,
    color_points: dict[str, ac.ColorPoint],
    srgb: ac.ColorSystem,
    representation: str,
) -> None:
    color_point = color_points[representation]
    benchmark(color_point.to_color_system, srgb)


@REPRESENTATIONS
def test_render_color_point(
    benchmark: BenchmarkFixture,
    color_points: dict[str, ac.ColorPoint],
    representation: str,
) -> None:
    benchmark(color_points[representation].render)


def test_color_point_to_srgb_without_uncertainty(
    benchmark: BenchmarkFixture,
    color_point_no_uncertainty: ac.ColorPoint,
    srgb: ac.ColorSystem,
) -> None:
    benchmark(color_point_no_uncertainty.to_color_system, srgb)


def test_color_point_to_equivalent_system(
    benchmark: BenchmarkFixture,
    color_points: dict[str, ac.ColorPoint],
    equivalent_srgb: ac.ColorSystem,
) -> None:
    # A distinct ColorSystem object with equal matrices takes the shallow-copy
    # fast path: no matrix application and no uncertainty propagation.
    benchmark(color_points['compact'].to_color_system, equivalent_srgb)


def test_color_point_to_srgb_ignore_correlations(
    benchmark: BenchmarkFixture,
    color_points: dict[str, ac.ColorPoint],
    srgb: ac.ColorSystem,
    ignore_correlations: None,
) -> None:
    assert ignore_correlations is None
    assert ac.Config.ignore_correlations
    benchmark(color_points['full'].to_color_system, srgb)


def test_color_line_to_srgb_shared_covariance(
    benchmark: BenchmarkFixture,
    color_line_values: npt.NDArray[np.floating],
    shared_color_covariance: npt.NDArray[np.floating],
    srgb: ac.ColorSystem,
) -> None:
    color_line = ac.ColorLine(color_line_values, shared_color_covariance)
    benchmark(color_line.to_color_system, srgb)


def test_render_color_line_with_uncertainty(
    benchmark: BenchmarkFixture,
    color_line: ac.ColorLine,
) -> None:
    benchmark(color_line.render)


def test_render_color_image_with_uncertainty(
    benchmark: BenchmarkFixture,
    color_image: ac.ColorImage,
) -> None:
    benchmark(color_image.render)


def test_error_colors_color_point(
    benchmark: BenchmarkFixture,
    color_points: dict[str, ac.ColorPoint],
) -> None:
    benchmark(color_points['full'].error_colors)


def test_error_colors_color_image(
    benchmark: BenchmarkFixture,
    color_image: ac.ColorImage,
) -> None:
    benchmark(color_image.error_colors)
