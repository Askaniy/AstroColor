"""
Benchmarks for color conversion and rendering.
"""

import pytest
from pytest_benchmark.fixture import BenchmarkFixture

import astrocolor as ac

pytestmark = pytest.mark.benchmark(group='color')

REPRESENTATIONS = pytest.mark.parametrize(
    'representation',
    ['compact', 'full'],
    ids=['std', 'covariance'],
)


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
