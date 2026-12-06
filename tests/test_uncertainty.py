import warnings
from math import sqrt
from sys import float_info
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

import astrocolor as ac
from astrocolor.errors import (
    AsymmetricCovarianceError,
    CubeUncertaintyIgnoredWarning,
    InconsistentDerivativeShapeError,
    NegativeStandardDeviationError,
    NegativeVarianceError,
    NonFiniteCovarianceError,
    UncertaintyLossWarning,
    UncertaintyOverflowError,
)
from astrocolor.uncertainty import Uncertainty, combine_covariance_terms


def test_standard_deviation_input_stays_compact():
    nm = np.arange(500, 1001, 5)
    std = np.full(nm.size, 0.1)
    obj = ac.Spectrum(nm, np.ones(nm.size), std)

    assert obj.uncertainty is not None
    assert not obj.uncertainty.is_covariance
    assert obj.uncertainty.nbytes == std.nbytes
    # Explicit access still works, but must not promote the stored representation.
    assert obj.covariance_matrix is not None
    assert obj.covariance_matrix.shape == (nm.size, nm.size)
    assert not obj.uncertainty.is_covariance


def test_arithmetic_on_standard_deviations_stays_compact():
    nm = np.arange(500, 601, 5)
    values = np.linspace(1., 2., nm.size)
    std = np.full(nm.size, 0.1)
    obj = ac.Spectrum(nm, values, std)

    for result in (
        obj + obj,
        obj - obj,
        obj * obj,
        obj / obj,
        obj * 2,
        obj / 2,
        obj.normalized(),
        obj.determine_at_trusted_wavelengths(np.arange(490, 611, 5)),
    ):
        assert result.uncertainty is not None
        assert not result.uncertainty.is_covariance

    added_std = (obj + obj).standard_deviation
    product_std = (obj * obj).standard_deviation
    scaled_std = (obj * 2).standard_deviation
    assert added_std is not None
    assert product_std is not None
    assert scaled_std is not None
    np.testing.assert_allclose(added_std**2, 2 * std**2)
    np.testing.assert_allclose(product_std**2, 2 * (values * std)**2)
    np.testing.assert_allclose(scaled_std**2, 4 * std**2)


def test_interpolate_linear_promotes_to_covariance():
    nm = np.array([500., 512., 524., 536., 548., 560., 572., 584., 596.])
    std = np.linspace(0.1, 0.2, nm.size)
    obj = ac.Spectrum(nm, np.ones(nm.size), std)

    assert obj.uncertainty is not None
    assert obj.uncertainty.is_covariance
    assert obj.uncertainty.nbytes > std.nbytes


def test_propagate_pairwise_one_source_stays_compact_with_spatial_weights() -> None:
    uncertainty = Uncertainty.from_standard_deviation(np.full((5, 2), 0.1))
    left = np.array([0, 1, 2, 3])
    right = np.array([1, 2, 3, 4])
    weight_left = np.ones((4, 2))
    weight_right = np.zeros((4, 2))

    result = uncertainty.propagate_pairwise(left, right, weight_left, weight_right)

    assert not result.is_covariance
    assert result.covariance_input().shape == (4, 2)
    np.testing.assert_allclose(result.standard_deviation, 0.1)


def test_propagate_pairwise_one_source_supports_mixed_pixels() -> None:
    uncertainty = Uncertainty.from_standard_deviation(np.full((5, 2), 0.1))
    left = np.array([0, 1, 2, 3])
    right = np.array([1, 2, 3, 4])
    weight_left = np.array([
        [1., 0.],
        [1., 0.],
        [1., 0.],
        [1., 0.],
    ])
    weight_right = np.array([
        [0., 1.],
        [0., 1.],
        [0., 1.],
        [0., 1.],
    ])

    result = uncertainty.propagate_pairwise(left, right, weight_left, weight_right)

    assert not result.is_covariance
    assert result.covariance_input().shape == (4, 2)
    np.testing.assert_allclose(result.standard_deviation, 0.1)


def test_propagate_pairwise_one_source_with_one_spatial_pixel_stays_compact() -> None:
    uncertainty = Uncertainty.from_standard_deviation(np.full((5, 1), 0.1))
    left = np.array([0, 1, 2, 3])
    right = np.array([1, 2, 3, 4])
    weight_left = np.ones((4, 1))
    weight_right = np.zeros((4, 1))

    result = uncertainty.propagate_pairwise(left, right, weight_left, weight_right)

    assert not result.is_covariance
    assert result.covariance_input().shape == (4, 1)
    np.testing.assert_allclose(result.standard_deviation, 0.1)


def test_propagate_pairwise_two_sources_promotes_to_covariance() -> None:
    uncertainty = Uncertainty.from_standard_deviation(np.full((5, 2), 0.1))
    left = np.array([0, 1, 2, 3])
    right = np.array([1, 2, 3, 4])
    weight_left = np.full((4, 2), 0.5)
    weight_right = np.full((4, 2), 0.5)

    result = uncertainty.propagate_pairwise(left, right, weight_left, weight_right)

    assert result.is_covariance
    assert result.covariance_input().shape == (4, 4, 2)
    assert result.standard_deviation is not None
    np.testing.assert_allclose(result.standard_deviation, sqrt(0.005))


def test_propagate_pairwise_keeps_shared_covariance_for_constant_weights() -> None:
    size = 6
    shared = np.eye(size) * 0.01 + 0.001
    uncertainty = Uncertainty.from_covariance(shared, (size, 2))
    left = np.array([0, 1, 2, 3])
    right = np.array([1, 2, 3, 4])
    weight_left = np.full((4, 2), 0.5)
    weight_right = np.full((4, 2), 0.5)

    result = uncertainty.propagate_pairwise(left, right, weight_left, weight_right)

    assert result.covariance_input().shape == (4, 4)
    operator = np.zeros((4, size))
    rows = np.arange(4)
    operator[rows, left] = 0.5
    operator[rows, right] = 0.5
    expected = operator @ shared @ operator.T
    np.testing.assert_allclose(result.covariance_input(), expected)


def test_propagate_pairwise_shared_covariance_with_per_pixel_weights() -> None:
    size = 6
    shared = np.eye(size) * 0.01 + 0.001
    uncertainty = Uncertainty.from_covariance(shared, (size, 2))
    left = np.array([0, 1, 2, 3])
    right = np.array([1, 2, 3, 4])
    weight_left = np.array([
        [0.2, 0.4],
        [0.3, 0.5],
        [0.4, 0.6],
        [0.5, 0.7],
    ])
    weight_right = 1. - weight_left

    result = uncertainty.propagate_pairwise(left, right, weight_left, weight_right)

    assert result.covariance_input().shape == (4, 4, 2)
    operator = np.zeros((4, size, 2))
    rows = np.arange(4)
    operator[rows, left] = weight_left
    operator[rows, right] = weight_right
    expected = cast(
        npt.NDArray[np.floating],
        np.einsum('aip,ij,bjp->abp', operator, shared, operator),
    )
    np.testing.assert_allclose(result.covariance_matrix, expected)


def test_propagate_pairwise_1d_shared_covariance_uses_block_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    size = 6
    shared = np.eye(size) * 0.01 + 0.001
    uncertainty = Uncertainty.from_covariance(shared, (size,))
    left = np.array([0, 1, 2, 3])
    right = np.array([1, 2, 3, 4])
    weight_left = np.full(4, 0.5)
    weight_right = np.full(4, 0.5)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError('1D shared covariance must stay on the block path')

    monkeypatch.setattr(Uncertainty, 'propagate', fail)
    result = uncertainty.propagate_pairwise(left, right, weight_left, weight_right)

    assert result.covariance_input().shape == (4, 4)
    operator = np.zeros((4, size))
    rows = np.arange(4)
    operator[rows, left] = 0.5
    operator[rows, right] = 0.5
    np.testing.assert_allclose(result.covariance_input(), operator @ shared @ operator.T)


def test_propagate_pairwise_handles_empty_spatial_axis() -> None:
    size = 6
    shared = np.eye(size) * 0.01
    uncertainty = Uncertainty.from_covariance(shared, (size, 0))
    left = np.array([0, 1, 2, 3])
    right = np.array([1, 2, 3, 4])
    weight_left = np.empty((4, 0))
    weight_right = np.empty((4, 0))

    result = uncertainty.propagate_pairwise(left, right, weight_left, weight_right)

    assert result.covariance_input().shape == (4, 4, 0)


def test_full_covariance_input_roundtrip():
    nm = np.arange(500, 521, 5)
    covariance = np.diag(np.full(nm.size, 0.01))
    covariance[0, 1] = covariance[1, 0] = 0.002
    obj = ac.Spectrum(nm, np.ones(nm.size), covariance)

    assert obj.uncertainty is not None
    assert obj.uncertainty.is_covariance
    stored = obj.covariance_matrix
    assert stored is not None
    np.testing.assert_allclose(stored, covariance)


def test_shared_covariance_is_not_expanded_over_space():
    nm = np.arange(500, 521, 5)
    covariance = np.eye(nm.size)
    obj = ac.SpectralSet(nm, np.ones((nm.size, 4)), covariance)

    assert obj.uncertainty is not None
    assert obj.uncertainty.is_covariance
    assert obj.uncertainty.nbytes == covariance.nbytes
    assert obj.covariance_matrix is not None
    assert obj.covariance_matrix.shape == (nm.size, nm.size, 4)


def test_filter_set_photometry_promotes_cross_filter_covariance(ubv_filterset: ac.FilterSet):
    nm = np.arange(500, 601, 5)
    std = np.full(nm.size, 0.1)
    spectrum = ac.Spectrum(nm, np.ones(nm.size), std)

    # The synthetic spectrum is narrower than UBV on purpose: this test pins
    # the cross-filter covariance, not the extrapolation policy.
    photospectrum = ac.get_photometry(spectrum, ubv_filterset, overlap='extrapolate')

    assert photospectrum.uncertainty is not None
    assert photospectrum.uncertainty.is_covariance
    assert photospectrum.covariance_matrix is not None
    assert photospectrum.covariance_matrix.shape == (
        len(ubv_filterset), len(ubv_filterset)
    )
    # Measuring a single band must not allocate the spectral covariance.
    assert spectrum.uncertainty is not None
    assert not spectrum.uncertainty.is_covariance


def test_invalid_uncertainty_is_rejected():
    nm = np.arange(500, 521, 5)
    with pytest.raises(ValueError):
        _ = ac.Spectrum(nm, np.ones(nm.size), -np.ones(nm.size))
    with pytest.raises(ValueError):
        _ = Uncertainty.from_covariance(
            np.full((nm.size, nm.size), np.nan), (nm.size,)
        )


def test_photospectral_standard_deviation_is_compact(ubv_filterset: ac.FilterSet):
    std = np.array([0.05, 0.1, 0.2])
    obj = ac.Photospectrum(ubv_filterset, [0.5, 1.0, 2.0], std)

    assert obj.uncertainty is not None
    assert not obj.uncertainty.is_covariance
    assert obj.uncertainty.nbytes == std.nbytes
    result = obj + obj
    assert result.uncertainty is not None
    assert not result.uncertainty.is_covariance


def test_cube_uncertainty_is_ignored_with_warning_by_default():
    nm = np.arange(500, 521, 5)
    values = np.ones((nm.size, 2, 2))
    with (
        ac.Config.override(ignore_uncertainty_for_cubes=True),
        pytest.warns(CubeUncertaintyIgnoredWarning, match='ignore_uncertainty_for_cubes'),
    ):
        cube = ac.SpectralCube(nm, values, np.ones_like(values))

    assert cube.uncertainty is None
    assert cube.covariance_matrix is None


def test_cube_without_uncertainty_does_not_warn_when_ignored():
    nm = np.arange(500, 521, 5)
    with (
        ac.Config.override(ignore_uncertainty_for_cubes=True),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter('error', CubeUncertaintyIgnoredWarning)
        cube = ac.SpectralCube(nm, np.ones((nm.size, 2, 2)))

    assert cube.uncertainty is None


def test_photospectral_cube_uncertainty_is_ignored_with_warning(
    ubv_filterset: ac.FilterSet,
):
    values = np.ones((3, 2, 2))
    with (
        ac.Config.override(ignore_uncertainty_for_cubes=True),
        pytest.warns(CubeUncertaintyIgnoredWarning, match='ignore_uncertainty_for_cubes'),
    ):
        cube = ac.PhotospectralCube(ubv_filterset, values, np.ones_like(values))

    assert cube.uncertainty is None


def test_monochromatic_cube_uncertainty_is_ignored_with_warning():
    intensity = np.ones((2, 2))
    with (
        ac.Config.override(ignore_uncertainty_for_cubes=True),
        pytest.warns(CubeUncertaintyIgnoredWarning, match='ignore_uncertainty_for_cubes'),
    ):
        line = ac.SpectralCube.monochromatic(555, intensity, np.ones_like(intensity))

    assert line.uncertainty is None


def test_cube_uncertainty_respects_config_override():
    # The flag is read when the cube is constructed: a local override must both
    # keep the uncertainty and restore the previous value after the block.
    nm = np.arange(500, 521, 5)
    values = np.ones((nm.size, 2, 2))
    std = np.full_like(values, 0.1)
    original = ac.Config.ignore_uncertainty_for_cubes

    with ac.Config.override(ignore_uncertainty_for_cubes=False):
        with warnings.catch_warnings():
            warnings.simplefilter('error', CubeUncertaintyIgnoredWarning)
            cube = ac.SpectralCube(nm, values, std)
        assert ac.Config.ignore_uncertainty_for_cubes is False
        assert cube.uncertainty is not None
        assert not cube.uncertainty.is_covariance

        with ac.Config.override(ignore_uncertainty_for_cubes=True):
            assert ac.Config.ignore_uncertainty_for_cubes is True
            with pytest.warns(CubeUncertaintyIgnoredWarning):
                ignored = ac.SpectralCube(nm, values, std)
            assert ignored.uncertainty is None

        assert ac.Config.ignore_uncertainty_for_cubes is False

    assert ac.Config.ignore_uncertainty_for_cubes is original


def test_shared_covariance_survives_scalar_arithmetic():
    nm = np.arange(500, 521, 5)
    covariance = np.eye(nm.size) * 0.01
    obj = ac.SpectralSet(nm, np.ones((nm.size, 4)), covariance)

    for result in (obj * 2, obj / 2, obj + obj, obj - obj):
        assert result.uncertainty is not None
        assert result.uncertainty.is_covariance
        assert result.uncertainty.nbytes == covariance.nbytes

    scaled = (obj * 2).covariance_matrix
    added = (obj + obj).covariance_matrix
    assert scaled is not None
    assert added is not None
    np.testing.assert_allclose(scaled[..., 0], covariance * 4)
    np.testing.assert_allclose(added[..., 0], covariance * 2)


def test_shared_covariance_plus_diagonal_becomes_spatial():
    nm = np.arange(500, 521, 5)
    shared = np.eye(nm.size) * 0.01
    std = np.full((nm.size, 2), 0.2)
    left = ac.SpectralSet(nm, np.ones((nm.size, 2)), shared)
    right = ac.SpectralSet(nm, np.ones((nm.size, 2)), std)

    result = left + right

    covariance = result.covariance_matrix
    assert covariance is not None
    assert covariance.shape == (nm.size, nm.size, 2)
    expected = shared[:, :, np.newaxis] + np.diag(std[:, 0]**2)[:, :, np.newaxis]
    np.testing.assert_allclose(covariance[:, :, 0], expected[:, :, 0])
    np.testing.assert_allclose(covariance[:, :, 1], shared + np.diag(std[:, 1]**2))


def test_repr_uses_uncertainty_summary_for_spatial_objects():
    nm = np.arange(500, 601, 5)
    obj = ac.SpectralSet(nm, np.ones((nm.size, 2)), np.full((nm.size, 2), 0.1))

    text = repr(obj)

    assert 'uncertainty = Uncertainty(standard deviation' in text
    assert 'standard_deviation =' not in text


def test_repr_keeps_standard_deviation_values_for_spectrum():
    nm = np.arange(500, 601, 5)
    obj = ac.Spectrum(nm, np.ones(nm.size), np.full(nm.size, 0.1))

    text = repr(obj)

    assert 'standard_deviation = [0.100, 0.100, ..., 0.100]' in text


@pytest.mark.parametrize(
    'name, expected_message',
    [
        (None, 'Covariance matrix contains negative variances.'),
        ('broken object', 'Covariance matrix contains negative variances for "broken object".'),
    ],
)
def test_negative_covariance_raises_typed_error(name: str | None, expected_message: str):
    nm = np.arange(500, 521, 5)
    covariance = np.eye(nm.size)
    covariance[0, 0] = -1.

    with pytest.raises(NegativeVarianceError) as exc_info:
        _ = ac.Spectrum(nm, np.ones(nm.size), covariance, name=name)

    message = str(exc_info.value)
    assert message == expected_message
    assert '"None"' not in message


@pytest.mark.parametrize(
    'name, expected_message',
    [
        (None, 'Standard deviations contain negative values.'),
        ('broken object', 'Standard deviations contain negative values for "broken object".'),
    ],
)
def test_negative_standard_deviation_raises_typed_error(
    name: str | None,
    expected_message: str,
):
    nm = np.arange(500, 521, 5)
    std = np.ones(nm.size)
    std[0] = -1.

    with pytest.raises(NegativeStandardDeviationError) as exc_info:
        _ = ac.Spectrum(nm, np.ones(nm.size), std, name=name)

    message = str(exc_info.value)
    assert message == expected_message
    assert '"None"' not in message


@pytest.mark.parametrize(
    'name, expected_message',
    [
        (None, 'Covariance matrix contains non-finite values.'),
        ('broken object', 'Covariance matrix contains non-finite values for "broken object".'),
    ],
)
def test_non_finite_covariance_raises_typed_error(
    name: str | None,
    expected_message: str,
):
    nm = np.arange(500, 521, 5)
    covariance = np.eye(nm.size)
    covariance[0, 0] = np.nan

    with pytest.raises(NonFiniteCovarianceError) as exc_info:
        _ = ac.Spectrum(nm, np.ones(nm.size), covariance, name=name)

    message = str(exc_info.value)
    assert message == expected_message
    assert '"None"' not in message


class TestCovarianceTolerance:
    """ Regression tests for the relative tolerance of negative variances. """

    def test_asymmetric_covariance_is_rejected_at_construction(self):
        covariance = np.array([[1., 0.5], [0., 1.]])
        with pytest.raises(AsymmetricCovarianceError, match='not symmetric'):
            _ = Uncertainty.from_covariance(covariance, (2,))

    def test_validate_rechecks_symmetry_for_unchecked_covariance(self):
        covariance = np.array([[1., 0.5], [0., 1.]])
        uncertainty = Uncertainty.from_covariance_unchecked(covariance, (2,))
        with pytest.raises(AsymmetricCovarianceError, match='not symmetric'):
            uncertainty.validate((2,))

    def test_tolerated_negative_variance_is_zeroed(self):
        covariance = np.diag([1., 2., 4.])
        covariance[0, 0] = -1e-12

        uncertainty = Uncertainty.from_covariance(covariance, (3,))

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            standard_deviation = uncertainty.standard_deviation
        np.testing.assert_array_equal(uncertainty.variance, [0., 2., 4.])
        np.testing.assert_array_equal(standard_deviation, [0., np.sqrt(2.), 2.])
        assert uncertainty.covariance_input()[0, 0] == 0.

    def test_small_variance_scale_does_not_get_absolute_tolerance(self):
        # The old global scale was max(1.0, max|C|), so -1e-11 was accepted
        # for variances of 1e-12 and produced a negative stored variance.
        covariance = np.diag([1e-12, 2e-12])
        covariance[0, 0] = -1e-11

        with pytest.raises(NegativeVarianceError):
            _ = Uncertainty.from_covariance(covariance, (2,))

    def test_large_off_diagonal_does_not_mask_negative_variance(self):
        # A huge correlation must not set the tolerance for the diagonal.
        covariance = np.array([[1e-6, 1e6], [1e6, 1e-6]])
        covariance[0, 0] = -1e-8

        with pytest.raises(NegativeVarianceError):
            _ = Uncertainty.from_covariance(covariance, (2,))

    @pytest.mark.parametrize('scale', [1e-12, 1., 1e6])
    def test_tolerance_is_relative_to_the_variance_scale(self, scale: float):
        covariance = np.eye(2) * scale
        covariance[0, 0] = -0.5e-8 * scale

        uncertainty = Uncertainty.from_covariance(covariance, (2,))
        assert uncertainty.variance[0] == 0.

        covariance[0, 0] = -2e-8 * scale
        with pytest.raises(NegativeVarianceError):
            _ = Uncertainty.from_covariance(covariance, (2,))

    def test_tolerance_is_per_spatial_element(self):
        covariance = np.zeros((2, 2, 2))
        covariance[:, :, 0] = np.eye(2)
        covariance[:, :, 1] = np.eye(2) * 1e-12
        covariance[0, 0, 0] = -1e-12

        uncertainty = Uncertainty.from_covariance(covariance, (2, 2))

        assert uncertainty.variance[0, 0] == 0.
        assert uncertainty.variance[0, 1] == 1e-12
        # A bright pixel must not excuse a negative variance in a dark one.
        covariance[0, 0, 1] = -1e-11
        with pytest.raises(NegativeVarianceError):
            _ = Uncertainty.from_covariance(covariance, (2, 2))

    def test_unchecked_covariance_exposes_nonnegative_derived_values(self):
        # `standard_deviation` must not return nan for an internal object that
        # carries roundoff-level negative diagonal entries.
        uncertainty = Uncertainty.from_covariance_unchecked(
            np.diag([-1e-12, 1.]), (2,)
        )

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            standard_deviation = uncertainty.standard_deviation
        np.testing.assert_array_equal(uncertainty.variance, [0., 1.])
        np.testing.assert_array_equal(standard_deviation, [0., 1.])


def test_scale_scales_standard_deviation_and_keeps_compact():
    std = np.array([1., 2., 3.])
    uncertainty = Uncertainty.from_standard_deviation(std, std.shape)

    scaled = uncertainty.scale(2.5)

    assert not scaled.is_covariance
    assert scaled.nbytes == uncertainty.nbytes
    np.testing.assert_allclose(scaled.standard_deviation, std * 2.5)
    np.testing.assert_allclose(uncertainty.standard_deviation, std)


def test_scale_scales_shared_covariance_without_expanding_it():
    covariance = np.array([
        [0.04, 0.01, 0.0],
        [0.01, 0.09, 0.02],
        [0.0, 0.02, 0.16],
    ])
    uncertainty = Uncertainty.from_covariance(covariance, (3,))

    scaled = uncertainty.scale(2.)

    assert scaled.is_covariance
    assert scaled.covariance_input().shape == (3, 3)
    np.testing.assert_allclose(scaled.covariance_matrix, covariance * 4.)
    np.testing.assert_allclose(uncertainty.covariance_matrix, covariance)


def test_apply_pointwise_rejects_wrong_derivative_shape():
    uncertainty = Uncertainty.from_standard_deviation(np.ones(3), (3,))

    with pytest.raises(
        InconsistentDerivativeShapeError,
        match='Derivative shape',
    ) as exc_info:
        _ = uncertainty.apply_pointwise(np.ones((3, 2)), name='test color')

    assert 'test color' in str(exc_info.value)


def test_scale_rejects_non_finite_factor():
    std = np.array([1., 2., 3.])
    uncertainty = Uncertainty.from_standard_deviation(std, std.shape)

    for factor in (float('nan'), float('inf'), float('-inf')):
        with pytest.raises(ValueError, match='Scale factor must be finite'):
            _ = uncertainty.scale(factor)


def test_scale_rejects_factor_whose_square_overflows():
    std = np.array([1., 2., 3.])
    uncertainty = Uncertainty.from_standard_deviation(std, std.shape)

    with pytest.raises(ValueError, match='square is not finite'):
        _ = uncertainty.scale(1e300)


@pytest.mark.parametrize(
    'uncertainty',
    [
        pytest.param(
            Uncertainty.from_standard_deviation(np.array([1e154]), (1,)),
            id='variance',
        ),
        pytest.param(
            Uncertainty.from_covariance(np.array([[1e308]]), (1,)),
            id='covariance',
        ),
    ],
)
def test_scale_rejects_result_overflow(uncertainty: Uncertainty):
    # The factor and its square are finite, but the scaled result is not.
    with pytest.raises(ValueError, match='overflows'):
        _ = uncertainty.scale(10.)


def test_combine_covariance_terms_handles_large_scalar_weights():
    result = combine_covariance_terms(1., 1e200, None, 1.)

    assert result is not None
    assert np.isinf(result)


def test_from_standard_deviation_rejects_overflow_without_raw_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(UncertaintyOverflowError, match='square is not finite'):
            _ = Uncertainty.from_standard_deviation(np.array([1e200]), (1,))

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_from_standard_deviation_accepts_the_largest_safe_value():
    limit = sqrt(float_info.max)
    uncertainty = Uncertainty.from_standard_deviation(np.array([limit]), (1,))
    assert np.isfinite(uncertainty.variance).all()

    with pytest.raises(UncertaintyOverflowError, match='square is not finite'):
        _ = Uncertainty.from_standard_deviation(
            np.array([np.nextafter(limit, np.inf)]), (1,)
        )


@pytest.mark.parametrize(
    'uncertainty',
    [
        pytest.param(
            Uncertainty.from_standard_deviation(np.array([1e154]), (1,)),
            id='variance',
        ),
        pytest.param(
            Uncertainty.from_covariance(np.array([[1e308]]), (1,)),
            id='covariance',
        ),
    ],
)
def test_apply_pointwise_rejects_overflow_without_raw_warning(uncertainty: Uncertainty):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(UncertaintyOverflowError, match='Elementwise uncertainty propagation'):
            _ = uncertainty.apply_pointwise(np.array([10.]))

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize(
    'uncertainty',
    [
        pytest.param(
            Uncertainty.from_standard_deviation(np.array([1e154]), (1,)),
            id='variance',
        ),
        pytest.param(
            Uncertainty.from_covariance(np.array([[1e308]]), (1,)),
            id='covariance',
        ),
    ],
)
def test_propagate_rejects_overflow_without_raw_warning(uncertainty: Uncertainty):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(UncertaintyOverflowError, match='Uncertainty propagation'):
            _ = uncertainty.propagate(np.array([[10.]]))

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_spatial_covariance_propagation_rejects_overflow():
    # Spatial covariance takes the `einsum` path, which does not honor
    # `np.errstate`; the explicit result check must catch the overflow.
    uncertainty = Uncertainty.from_covariance(np.full((1, 1, 2), 1e308), (1, 2))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(UncertaintyOverflowError, match='Uncertainty propagation'):
            _ = uncertainty.propagate(np.array([[10.]]))

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


class TestMeanSpectrumUncertainty:
    """ Spatial aggregation must not lose the spectral uncertainty. """

    def test_mean_spectrum_preserves_spectral_uncertainty(self):
        nm = np.arange(500, 551, 5)
        std = np.linspace(0.1, 0.5, nm.size)
        obj = ac.Spectrum(nm, np.ones(nm.size), std)

        result = obj.mean_spectrum()

        assert result.uncertainty is not None
        result_std = result.standard_deviation
        assert result_std is not None
        np.testing.assert_allclose(result_std, std)
        np.testing.assert_array_equal(result.spectral_dist, obj.spectral_dist)

    def test_mean_spectrum_preserves_1d_covariance(self):
        nm = np.arange(500, 531, 5)
        covariance = np.eye(nm.size) * 0.1
        covariance[0, 1] = covariance[1, 0] = 0.02
        obj = ac.Spectrum(nm, np.ones(nm.size), covariance)

        result = obj.mean_spectrum()

        assert result.uncertainty is not None
        assert result.uncertainty.is_covariance
        result_covariance = result.covariance_matrix
        assert result_covariance is not None
        np.testing.assert_allclose(result_covariance, covariance)

    def test_mean_spectrum_averages_independent_pixels(self):
        nm = np.arange(500, 551, 5)
        std = np.linspace(0.1, 0.5, nm.size)[:, np.newaxis] * np.array([1., 2., 3.])[np.newaxis, :]
        obj = ac.SpectralSet(nm, np.ones((nm.size, 3)), std)

        result = obj.mean_spectrum()

        assert result.uncertainty is not None
        assert not result.uncertainty.is_covariance
        expected_variance = np.mean(std**2, axis=1) / 3
        np.testing.assert_allclose(result.uncertainty.variance, expected_variance)

    def test_mean_spectrum_preserves_full_spectral_covariance(self):
        nm = np.arange(500, 531, 5)
        n = nm.size
        rng = np.random.default_rng(0)
        base = rng.normal(size=(n, n))
        covariance = np.stack(
            [
                (base @ base.T) / n + np.eye(n) * (0.1 + 0.01 * pixel)
                for pixel in range(4)
            ],
            axis=2,
        )
        obj = ac.SpectralSet(nm, np.ones((n, 4)), covariance)

        result = obj.mean_spectrum()

        assert result.uncertainty is not None
        assert result.uncertainty.is_covariance
        result_covariance = result.covariance_matrix
        assert result_covariance is not None
        np.testing.assert_allclose(result_covariance, covariance.mean(axis=2) / 4)

    def test_mean_spectrum_divides_shared_covariance_by_pixel_count(self):
        nm = np.arange(500, 531, 5)
        rng = np.random.default_rng(1)
        base = rng.normal(size=(nm.size, nm.size))
        covariance = (base @ base.T) / nm.size + np.eye(nm.size) * 0.1
        obj = ac.SpectralSet(nm, np.ones((nm.size, 4)), covariance)

        result = obj.mean_spectrum()

        assert result.uncertainty is not None
        assert result.uncertainty.is_covariance
        result_covariance = result.covariance_matrix
        assert result_covariance is not None
        np.testing.assert_allclose(result_covariance, covariance / 4)

    def test_mean_spectrum_averages_cube_variance(self):
        nm = np.arange(500, 531, 5)
        std = np.full((nm.size, 2, 3), 0.1)
        with ac.Config.override(ignore_uncertainty_for_cubes=False):
            cube = ac.SpectralCube(nm, np.ones((nm.size, 2, 3)), std)
            result = cube.mean_spectrum()

        assert result.uncertainty is not None
        assert not result.uncertainty.is_covariance
        np.testing.assert_allclose(result.uncertainty.variance, np.mean(std**2, axis=(1, 2)) / 6)

    def test_mean_spatial_rejects_empty_spatial_axis(self):
        uncertainty = Uncertainty.from_standard_deviation(
            np.ones((5, 0)), (5, 0)
        )

        with pytest.raises(ValueError, match='empty spatial'):
            _ = uncertainty.mean_spatial()


class TestMedianSpectrumUncertainty:
    """ The median is nonlinear, so only one spatial element can preserve uncertainty. """

    def test_median_spectrum_preserves_1d_uncertainty(self):
        nm = np.arange(500, 551, 5)
        std = np.linspace(0.1, 0.5, nm.size)
        obj = ac.Spectrum(nm, np.ones(nm.size), std)

        result = obj.median_spectrum()

        assert result.uncertainty is not None
        result_std = result.standard_deviation
        assert result_std is not None
        np.testing.assert_allclose(result_std, std)

    def test_median_spectrum_preserves_1d_covariance(self):
        nm = np.arange(500, 531, 5)
        covariance = np.eye(nm.size) * 0.1
        covariance[0, 1] = covariance[1, 0] = 0.02
        obj = ac.Spectrum(nm, np.ones(nm.size), covariance)

        result = obj.median_spectrum()

        assert result.uncertainty is not None
        assert result.uncertainty.is_covariance
        result_covariance = result.covariance_matrix
        assert result_covariance is not None
        np.testing.assert_allclose(result_covariance, covariance)

    def test_median_spectrum_preserves_single_pixel_set_uncertainty(self):
        nm = np.arange(500, 531, 5)
        std = np.full((nm.size, 1), 0.1)
        obj = ac.SpectralSet(nm, np.ones((nm.size, 1)), std)

        result = obj.median_spectrum()

        assert result.uncertainty is not None
        result_std = result.standard_deviation
        assert result_std is not None
        np.testing.assert_allclose(result_std, std[:, 0])

    def test_median_spectrum_reduces_single_pixel_covariance_shape(self):
        nm = np.arange(500, 531, 5)
        covariance = np.eye(nm.size) * 0.1
        obj = ac.SpectralSet(
            nm, np.ones((nm.size, 1)), covariance[:, :, np.newaxis]
        )

        result = obj.median_spectrum()

        assert result.uncertainty is not None
        assert result.uncertainty.is_covariance
        result_covariance = result.covariance_matrix
        assert result_covariance is not None
        np.testing.assert_allclose(result_covariance, covariance)

    def test_median_spectrum_preserves_single_pixel_cube_uncertainty(self):
        nm = np.arange(500, 531, 5)
        std = np.full((nm.size, 1, 1), 0.1)
        with ac.Config.override(ignore_uncertainty_for_cubes=False):
            obj = ac.SpectralCube(nm, np.ones((nm.size, 1, 1)), std)
            result = obj.median_spectrum()

        assert result.uncertainty is not None
        result_std = result.standard_deviation
        assert result_std is not None
        np.testing.assert_allclose(result_std, std[:, 0, 0])

    def test_median_spectrum_warns_and_drops_spatial_uncertainty(self):
        nm = np.arange(500, 551, 5)
        std = np.full((nm.size, 3), 0.1)
        obj = ac.SpectralSet(nm, np.ones((nm.size, 3)), std)

        with pytest.warns(UncertaintyLossWarning, match='median_spectrum'):
            result = obj.median_spectrum()

        assert result.uncertainty is None


class TestSpectralOperationUncertaintyLoss:
    """ 2D/3D confidence bands are not reconstructed: the loss must be explicit. """

    def test_reconstruction_warns_for_set_uncertainty(self, ubv_filterset: ac.FilterSet):
        photometry = ac.PhotospectralSet(
            ubv_filterset, np.ones((3, 2)), np.full((3, 2), 0.1)
        )

        with pytest.warns(UncertaintyLossWarning, match='reconstruct_from_photometry'):
            reconstructed = ac.get_spectrometry(
                photometry, ubv_filterset.wavelength_nm, clip=True
            )

        assert reconstructed.uncertainty is None

    def test_reconstruction_warns_when_config_ignores_cube_uncertainty(
        self, ubv_filterset: ac.FilterSet
    ):
        values = np.ones((3, 2, 2))
        with ac.Config.override(ignore_uncertainty_for_cubes=False):
            photometry = ac.PhotospectralCube(
                ubv_filterset, values, np.full_like(values, 0.1)
            )
            assert photometry.uncertainty is not None
            with (
                ac.Config.override(ignore_uncertainty_for_cubes=True),
                pytest.warns(
                    CubeUncertaintyIgnoredWarning,
                    match='ignore_uncertainty_for_cubes',
                ),
            ):
                reconstructed = ac.get_spectrometry(
                    photometry, ubv_filterset.wavelength_nm, clip=True
                )

        assert reconstructed.uncertainty is None

    def test_reconstruction_warns_for_single_filter_spectrum(self):
        filter_set = ac.FilterSet.get('Generic/Bessell.V')
        photometry = ac.Photospectrum(filter_set, [1.0], [0.1])

        with pytest.warns(UncertaintyLossWarning, match='single-filter'):
            reconstructed = ac.get_spectrometry(
                photometry, filter_set.wavelength_nm, clip=True
            )

        assert reconstructed.uncertainty is None

    def test_reconstruction_supports_single_filter_set(self):
        filter_set = ac.FilterSet.get('Generic/Bessell.V')
        photometry = ac.PhotospectralSet(
            filter_set, np.ones((1, 2)), np.full((1, 2), 0.1)
        )

        with pytest.warns(UncertaintyLossWarning, match='reconstruct_from_photometry'):
            reconstructed = ac.get_spectrometry(
                photometry, filter_set.wavelength_nm, clip=True
            )

        assert reconstructed.spectral_dist.shape == (filter_set.wavelength_nm.size, 2)
        assert reconstructed.uncertainty is None

    def test_spectral_operation_warns_for_2d_uncertainty(self, ubv_filterset: ac.FilterSet):
        nm = ubv_filterset.wavelength_nm
        # The photometry itself has no uncertainty: the only possible loss is
        # the uncertainty of the spectral operand of the product.
        photometry = ac.PhotospectralSet(ubv_filterset, np.ones((3, 2)))
        spectra = ac.SpectralSet(
            nm, np.ones((nm.size, 2)), np.full((nm.size, 2), 0.1)
        )

        with pytest.warns(UncertaintyLossWarning, match='spectral operation'):
            result = photometry * spectra

        assert result.uncertainty is None

    def test_spectral_operation_warns_once_for_reconstruction_loss(
        self, ubv_filterset: ac.FilterSet
    ):
        nm = ubv_filterset.wavelength_nm
        photometry = ac.PhotospectralSet(
            ubv_filterset, np.ones((3, 2)), np.full((3, 2), 0.1)
        )
        spectra = ac.SpectralSet(
            nm, np.ones((nm.size, 2)), np.full((nm.size, 2), 0.1)
        )

        with pytest.warns(UncertaintyLossWarning, match='spectral operation') as record:
            result = photometry * spectra

        loss_warnings = [
            warning for warning in record
            if isinstance(warning.message, UncertaintyLossWarning)
        ]
        assert len(loss_warnings) == 1
        assert result.uncertainty is None

    def test_spectral_operation_warns_once_for_two_photometry_operands(
        self, ubv_filterset: ac.FilterSet
    ):
        left = ac.PhotospectralSet(
            ubv_filterset, np.ones((3, 2)), np.full((3, 2), 0.1)
        )
        right = ac.PhotospectralSet(
            ubv_filterset, np.ones((3, 2)), np.full((3, 2), 0.1)
        )

        with pytest.warns(UncertaintyLossWarning, match='spectral operation') as record:
            result = left * right

        loss_warnings = [
            warning for warning in record
            if isinstance(warning.message, UncertaintyLossWarning)
        ]
        assert len(loss_warnings) == 1
        assert result.uncertainty is None

    def test_spectral_operation_warns_for_single_filter_operand(self):
        filter_set = ac.FilterSet.get('Generic/Bessell.V')
        nm = filter_set.wavelength_nm
        photometry = ac.Photospectrum(filter_set, [1.0], [0.1])
        spectrum = ac.Spectrum(nm, np.ones(nm.size), np.full(nm.size, 0.1))

        with pytest.warns(UncertaintyLossWarning, match='spectral operation') as record:
            result = photometry * spectrum

        loss_warnings = [
            warning for warning in record
            if isinstance(warning.message, UncertaintyLossWarning)
        ]
        assert len(loss_warnings) == 1
        assert result.uncertainty is not None
