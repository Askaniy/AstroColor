"""
Warnings must point at the user's call, not at library internals.

`stacklevel` cannot express that reliably because the number of internal frames
depends on the call path (`Filter.__init__` -> `super().__init__()`, helpers
called from another helper, and so on). These tests pin the package-wide
`skip_file_prefixes` policy and a few deep public paths.
"""

import ast
import inspect
import warnings
from collections.abc import Callable, Mapping
from functools import partial
from math import nan
from pathlib import Path
from typing import cast, override

import numpy as np
import numpy.typing as npt
import pytest

import astrocolor as ac
from astrocolor import errors
from astrocolor.errors import (
    CubeUncertaintyIgnoredWarning,
    ErasingCorrelationsWarning,
    GamutClippingWarning,
    LowOverlapWarning,
    MissingDerivativeWarning,
    NonFiniteScaleWarning,
    NonFiniteValuesWarning,
    PhaseFunctionWarning,
    SpatialAxisWarning,
    SpectralAxisWarning,
    UncertaintyLossWarning,
)


def _next_line() -> int:
    """ Returns the line number that follows the caller's current line.

    Callers must keep the warning-emitting call on the immediately following
    line, so the expected `warning.lineno` is stable and obvious.
    """
    frame = inspect.currentframe()
    assert frame is not None
    caller = frame.f_back
    assert caller is not None
    return caller.f_lineno + 1


def _assert_single_warning_at(
    caught: list[warnings.WarningMessage],
    line: int,
    category: type[Warning],
) -> None:
    assert len(caught) == 1
    warning = caught[0]
    assert warning.category is category
    assert Path(warning.filename).resolve() == Path(__file__).resolve()
    assert warning.lineno == line


def _warn_calls(path: Path) -> list[ast.Call]:
    """ Returns the `warnings.warn(...)` calls in a source file. """
    tree = ast.parse(path.read_text(encoding='utf-8'))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'warn'
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == 'warnings'
    ]


# Helper name, callable and expected category. The name is the test id and lets
# `test_every_warning_helper_is_covered` keep the table in sync with the module.
_WARNING_CALLS: tuple[tuple[str, Callable[[], None], type[Warning]], ...] = (
    (
        'erasing_correlations_warning',
        partial(errors.erasing_correlations_warning, 'demo'),
        ErasingCorrelationsWarning,
    ),
    (
        'non_finite_values_warning',
        partial(errors.non_finite_values_warning, 'spectral_dist', 'demo'),
        NonFiniteValuesWarning,
    ),
    (
        'non_finite_scale_warning',
        partial(errors.non_finite_scale_warning, 'demo'),
        NonFiniteScaleWarning,
    ),
    (
        'missing_derivative_warning',
        partial(errors.missing_derivative_warning, 'custom', 'demo'),
        MissingDerivativeWarning,
    ),
    (
        'uncertainty_loss_warning',
        partial(errors.uncertainty_loss_warning, 'median', 'demo'),
        UncertaintyLossWarning,
    ),
    (
        'cube_uncertainty_ignored_warning',
        partial(errors.cube_uncertainty_ignored_warning, 'demo'),
        CubeUncertaintyIgnoredWarning,
    ),
    (
        'gamut_clipping_warning',
        partial(errors.gamut_clipping_warning, 'sRGB', 'demo'),
        GamutClippingWarning,
    ),
    (
        'empty_spatial_axis_warning',
        partial(errors.empty_spatial_axis_warning, 'demo'),
        SpatialAxisWarning,
    ),
    (
        'zero_brightness_warning',
        partial(errors.zero_brightness_warning, 'demo'),
        SpatialAxisWarning,
    ),
    (
        'unsorted_wavelengths_warning',
        partial(errors.unsorted_wavelengths_warning, 'demo'),
        SpectralAxisWarning,
    ),
    (
        'duplicate_wavelengths_warning',
        partial(errors.duplicate_wavelengths_warning, 'demo'),
        SpectralAxisWarning,
    ),
    (
        'empty_spectral_axis_warning',
        partial(errors.empty_spectral_axis_warning, 'demo'),
        SpectralAxisWarning,
    ),
    (
        'red_limit_wavelengths_warning',
        partial(errors.red_limit_wavelengths_warning, 2, 3037000499, 'demo'),
        SpectralAxisWarning,
    ),
    (
        'empty_spectral_intersection_warning',
        partial(errors.empty_spectral_intersection_warning, 400, 700, 800, 900, 'demo'),
        SpectralAxisWarning,
    ),
    (
        'empty_spectral_intersection_operator_warning',
        partial(errors.empty_spectral_intersection_operator_warning, 'add', 600, 500),
        SpectralAxisWarning,
    ),
    (
        'invalid_phase_function_warning',
        partial(errors.invalid_phase_function_warning, 1, 'demo'),
        PhaseFunctionWarning,
    ),
    (
        'unsupported_phase_function_warning',
        partial(errors.unsupported_phase_function_warning, 'model', 'demo'),
        PhaseFunctionWarning,
    ),
    (
        'low_overlap_warning',
        partial(
            errors.low_overlap_warning,
            0.5, 500., 700., 'the demo filter', 'demo',
        ),
        LowOverlapWarning,
    ),
)


class TestWarningHelpers:
    """ Every helper attributes its warning to the first frame outside the package. """

    @pytest.mark.parametrize(
        ('emit', 'category'),
        [
            pytest.param(emit, category, id=name)
            for name, emit, category in _WARNING_CALLS
        ],
    )
    def test_helper_points_to_direct_call(
        self,
        emit: Callable[[], None],
        category: type[Warning],
    ) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            line = _next_line()
            emit()
        _assert_single_warning_at(caught, line, category)

    def test_every_warning_helper_is_covered(self) -> None:
        module_dict = cast(Mapping[str, object], vars(errors))
        helpers = {
            name
            for name, value in module_dict.items()
            if name.endswith('_warning') and callable(value)
        }
        assert {name for name, _, _ in _WARNING_CALLS} == helpers


class TestWarningPolicy:
    """ The package emits warnings only through the central helper. """

    def test_warnings_warn_is_called_only_in_errors(self) -> None:
        package_root = Path(ac.__file__).resolve().parent
        errors_path = Path(errors.__file__).resolve()
        offenders = [
            f'{path.relative_to(package_root)}:{call.lineno}'
            for path in package_root.rglob('*.py')
            if path.resolve() != errors_path
            for call in _warn_calls(path)
        ]
        assert offenders == []

    def test_central_helper_uses_skip_file_prefixes(self) -> None:
        calls = _warn_calls(Path(errors.__file__).resolve())
        assert len(calls) == 1, 'all warnings must go through `_warn()`'
        keywords = {keyword.arg: keyword.value for keyword in calls[0].keywords}
        prefix = keywords.get('skip_file_prefixes')
        assert isinstance(prefix, ast.Name)
        assert prefix.id == '_WARNING_SKIP_PREFIXES'
        assert 'stacklevel' not in keywords


class _NoDerivativeTransferFunction(ac.transfer_functions.TransferFunction):
    """ Identity curve without an analytic derivative. """

    @override
    def encode(self, values: npt.ArrayLike) -> npt.NDArray[np.floating]:
        return cast(npt.NDArray[np.floating], np.asarray(values, dtype=np.float64))

    @override
    def decode(self, values: npt.ArrayLike) -> npt.NDArray[np.floating]:
        return cast(npt.NDArray[np.floating], np.asarray(values, dtype=np.float64))


class TestPublicWarningLocations:
    """ Deep public paths keep the caller's location through internal frames. """

    def test_spectrum_constructor(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            line = _next_line()
            _ = ac.Spectrum([500., 400.], [1., 1.])
        _assert_single_warning_at(caught, line, SpectralAxisWarning)

    def test_filter_constructor_through_super(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            line = _next_line()
            _ = ac.Filter([500., 400., 600.], [1., 1., 1.])
        _assert_single_warning_at(caught, line, SpectralAxisWarning)

    def test_filter_set_constructor_through_super(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            line = _next_line()
            _ = ac.FilterSet([500., 400., 600.], [[1.], [1.], [1.]])
        _assert_single_warning_at(caught, line, SpectralAxisWarning)

    def test_cube_uncertainty_ignored_by_config(self) -> None:
        nm = np.arange(500, 521, 5)
        values = np.ones((nm.size, 2, 2))
        with (
            ac.Config.override(ignore_uncertainty_for_cubes=True),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter('always')
            line = _next_line()
            _ = ac.SpectralCube(nm, values, np.ones_like(values))
        _assert_single_warning_at(caught, line, CubeUncertaintyIgnoredWarning)

    def test_spectral_operation_without_intersection(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            line = _next_line()
            _ = ac.Spectrum([400., 500.], [1., 1.]) + ac.Spectrum([600., 700.], [1., 1.])
        _assert_single_warning_at(caught, line, SpectralAxisWarning)

    def test_color_constructor_through_sanitizer(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            line = _next_line()
            _ = ac.ColorPoint([1., nan, 0.2])
        _assert_single_warning_at(caught, line, NonFiniteValuesWarning)

    def test_gamut_clipping_through_conversion(self) -> None:
        color = ac.ColorPoint(
            [0.25146044, -0.26420973, 1.2808453],
            np.eye(3) * 0.01,
            color_system=ac.xyz_color_system,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            line = _next_line()
            _ = color.to_color_system(ac.ColorSystem('sRGB'))
        _assert_single_warning_at(caught, line, GamutClippingWarning)

    def test_render_through_uncertainty_scale_overflow(self) -> None:
        # The display factor is finite, but its square overflows, so
        # `Uncertainty.scale()` rejects it and `render()` drops the uncertainty.
        color = ac.ColorPoint(
            [1e-300, 0.5e-300, 0.2e-300],
            [1e-301, 1e-301, 1e-301],
            color_system=ac.default_color_system,
            name='dark color',
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            line = _next_line()
            _, uncertainty = color.render()
        assert uncertainty is None
        _assert_single_warning_at(caught, line, NonFiniteScaleWarning)

    def test_render_through_missing_derivative(self) -> None:
        space = ac.ColorSpace(
            name='Linear without derivative',
            primaries=ac.ColorSystem.supported_color_spaces['sRGB'].primaries,
            white_point=ac.ColorSystem.supported_white_points['Illuminant E'],
            transfer_function=_NoDerivativeTransferFunction(),
        )
        system = ac.ColorSystem(space)
        color = ac.ColorPoint(
            [0.2, 0.3, 0.4],
            [0.01, 0.01, 0.01],
            color_system=system,
            name='custom color',
        )
        settings = ac.DisplaySettings(
            color_system=system,
            maximize_brightness=False,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            line = _next_line()
            _, uncertainty = color.render(settings)
        assert uncertainty is None
        _assert_single_warning_at(caught, line, MissingDerivativeWarning)

    def test_photometry_extrapolation(self) -> None:
        nm = np.arange(500, 701, 5, dtype=float)
        spectrum = ac.Spectrum(nm, np.ones_like(nm))
        filter_nm = np.arange(400, 801, 5, dtype=float)
        band = ac.Filter(filter_nm, np.ones_like(filter_nm), name='box')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            line = _next_line()
            _ = ac.get_photometry(spectrum, band)
        _assert_single_warning_at(caught, line, LowOverlapWarning)

    def test_photometry_to_photometry_extrapolation(self) -> None:
        filter_nm = np.arange(400, 801, 5, dtype=float)
        input_filter = ac.Filter(
            filter_nm[(filter_nm >= 500) & (filter_nm <= 700)],
            np.ones(41),
            name='input',
        )
        photospectrum = ac.Photospectrum(
            ac.FilterSet.from_filters([input_filter]), [1.],
        )
        band = ac.Filter(filter_nm, np.ones_like(filter_nm), name='box')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            line = _next_line()
            _ = ac.get_photometry(photospectrum, band)
        _assert_single_warning_at(caught, line, LowOverlapWarning)

    def test_spectrometry_extrapolation(self) -> None:
        nm = np.arange(500, 701, 5, dtype=float)
        spectrum = ac.Spectrum(nm, np.ones_like(nm))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            line = _next_line()
            _ = ac.get_spectrometry(spectrum, [400, 800])
        _assert_single_warning_at(caught, line, LowOverlapWarning)
