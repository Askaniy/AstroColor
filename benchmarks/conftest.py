"""
Shared fixtures and isolation for the benchmark suite.

Benchmarks are not collected by the normal test run (see ``testpaths`` in
``pyproject.toml``); run them explicitly with
``pytest benchmarks --benchmark-only``.

The session-wide ``ignore_uncertainty_for_cubes=True`` keeps the cube
benchmarks comparable with the common production path and avoids allocating
uncertainties that non-uncertainty measurements do not use. It must not leak
into a measurement of cube uncertainty: such a benchmark should request
``include_cube_uncertainty`` (a local override) instead of changing the flag
for the whole session.
"""

from collections.abc import Generator

import numpy as np
import numpy.typing as npt
import pytest

from astrocolor import ColorPoint, Filter, FilterSet
from astrocolor.color_standards import ColorSystem, default_color_system
from astrocolor.config import Config


@pytest.fixture(scope='session', autouse=True)
def _isolate_filters(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[None]:
    """Keep benchmarks offline and away from the user's filter cache."""
    folder = tmp_path_factory.mktemp('astrocolor_benchmarks')
    with Config.override(
        allow_internet_access=False,
        cached_filters_folder=folder,
        custom_filters_folder=None,
        ignore_uncertainty_for_cubes=True,
    ):
        yield


@pytest.fixture(scope='session')
def v_filter() -> Filter:
    """Bessell V, a representative single filter profile."""
    return Filter.get('Generic/Bessell.V')


@pytest.fixture(scope='session')
def ubv_filter_set() -> FilterSet:
    """Bessell UBV, a representative three-filter set."""
    return FilterSet.get(
        'Generic/Bessell.U',
        'Generic/Bessell.B',
        'Generic/Bessell.V',
    )


@pytest.fixture(scope='session')
def srgb() -> ColorSystem:
    """The default sRGB color system."""
    return default_color_system


@pytest.fixture(scope='session')
def equivalent_srgb(srgb: ColorSystem) -> ColorSystem:
    """A distinct object with the same matrices as ``srgb`` (the fast path)."""
    return ColorSystem(srgb.color_space, srgb.adaptation_white_point)


@pytest.fixture()
def include_cube_uncertainty() -> Generator[None]:
    """Measure cube uncertainty without changing the session-wide flag."""
    with Config.override(ignore_uncertainty_for_cubes=False):
        yield


@pytest.fixture()
def ignore_correlations() -> Generator[None]:
    """Measure the compact path without changing the session-wide flag."""
    with Config.override(ignore_correlations=True):
        yield


@pytest.fixture(scope='session')
def color_values() -> npt.NDArray[np.floating]:
    return np.array([0.2, 0.3, 0.4])


@pytest.fixture(scope='session')
def color_uncertainties() -> dict[str, npt.NDArray[np.floating]]:
    std = np.array([0.01, 0.02, 0.03])
    return {
        'compact': std,
        'full': np.diag(std**2),
    }


@pytest.fixture(scope='session')
def color_points(
    color_values: npt.NDArray[np.floating],
    color_uncertainties: dict[str, npt.NDArray[np.floating]],
) -> dict[str, ColorPoint]:
    return {
        name: ColorPoint(color_values, uncertainty)
        for name, uncertainty in color_uncertainties.items()
    }
