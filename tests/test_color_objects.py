import math
import warnings
from typing import cast, override

import numpy as np
import numpy.typing as npt
import pytest

import astrocolor as ac
from astrocolor.errors import (
    AsymmetricCovarianceError,
    GamutClippingWarning,
    InconsistentDimensionError,
    IndefiniteCovarianceError,
    InvalidColorChannelsError,
    MissingDerivativeWarning,
    NegativeStandardDeviationError,
    NonFiniteCovarianceError,
    NonFiniteScaleWarning,
    NonFiniteValuesWarning,
    UncertaintyOverflowError,
)

from .color_oracles import srgb_decode_derivative, srgb_encode_derivative

# Synthetic spectra in this module are deliberately narrower than the filters;
# the overlap policy itself is covered by tests/test_measurements.py.
pytestmark = pytest.mark.filterwarnings(
    'ignore::astrocolor.errors.LowOverlapWarning'
)


class _SquareTransferFunction(ac.transfer_functions.TransferFunction):
    """ Custom curve without an analytic derivative. """

    @override
    def encode(self, values: npt.ArrayLike) -> npt.NDArray[np.floating]:
        return cast(
            npt.NDArray[np.floating],
            np.asarray(values, dtype=np.float64) ** 2,
        )

    @override
    def decode(self, values: npt.ArrayLike) -> npt.NDArray[np.floating]:
        return cast(
            npt.NDArray[np.floating],
            np.sqrt(np.asarray(values, dtype=np.float64)),
        )


class TestColorBasics:
    """ Basic color construction and color-system conversion behavior. """

    def test_invalid_color_channels(self):
        for color_type in (ac.ColorPoint, ac.ColorLine, ac.ColorImage):
            with pytest.raises(InvalidColorChannelsError, match='three channels'):
                _ = color_type([1., 2.])

    def test_invalid_color_channels_message_uses_name(self):
        with pytest.raises(InvalidColorChannelsError) as exc_info:
            _ = ac.ColorPoint([1., 2.], name='broken color')

        expected = 'Color data must have exactly three channels along the first axis, not shape (2,) for "broken color".'
        assert str(exc_info.value) == expected

        with pytest.raises(InvalidColorChannelsError) as exc_info:
            _ = ac.ColorPoint([1., 2.])
        assert '"None"' not in str(exc_info.value)

    def test_color_object_stores_name(self):
        for color_type in (ac.ColorPoint, ac.ColorLine, ac.ColorImage):
            color = color_type([1., 2., 3.], name='test color')
            assert color.name == 'test color'

    def test_uncertainty_error_uses_color_object_name(self):
        std = np.array([0.1, -0.1, 0.2])
        with pytest.raises(NegativeStandardDeviationError) as exc_info:
            _ = ac.ColorPoint(np.ones(3), std, name='broken color')

        expected = 'Standard deviations contain negative values for "broken color".'
        assert str(exc_info.value) == expected

    def test_color_of_flat_spectrum(self):
        nm = np.arange(200, 800, 5)
        spectrum = ac.Spectrum(nm, np.ones(nm.size), name='Flat spectrum test')
        color = ac.ColorPoint.from_spectral_data(spectrum)
        assert color.name == 'Flat spectrum test'
        target_rgb = np.ones(3)
        np.testing.assert_allclose(color.spectral_dist, target_rgb)
        color_system = ac.ColorSystem('sRGB', 'Illuminant E')
        color = color.to_color_system(color_system)
        assert color.name == 'Flat spectrum test'
        np.testing.assert_allclose(color.spectral_dist, target_rgb)

    def test_color_system_reversibility(self, sun_tsis1_hsrs: ac.Spectrum):
        """ Converting a color point between systems should be reversible to machine precision. """
        srgb = ac.ColorSystem('sRGB')
        xyz = ac.ColorSystem('CIE 1931 XYZ')
        color0 = ac.ColorPoint.from_spectral_data(sun_tsis1_hsrs)  # in XYZ
        color1 = color0.to_color_system(srgb)
        color2 = color1.to_color_system(xyz)
        np.testing.assert_allclose(color0.spectral_dist, color2.spectral_dist, rtol=1e-13)

    def test_adaptation_white_point(self, sun_tsis1_hsrs: ac.Spectrum):
        """ CIE 1931 RGB should have Illuminant E white point """
        rgb = ac.ColorSystem('CIE 1931 RGB')
        rgb_ = ac.ColorSystem('CIE 1931 RGB', adaptation_white_point='Illuminant E')
        color0 = ac.ColorPoint.from_spectral_data(sun_tsis1_hsrs)  # in XYZ
        color1 = color0.to_color_system(rgb)
        color2 = color1.to_color_system(rgb_)
        np.testing.assert_allclose(color1.spectral_dist, color2.spectral_dist, rtol=1e-13)


class TestDimensionalContract:
    """ Color objects share the dimensional metrics of the spectral families. """

    def test_point_metrics(self):
        color = ac.ColorPoint([1., 2., 3.])
        assert color.ndim == 1
        assert color.spectral_size == 3
        assert color.spatial_shape == ()
        assert color.spatial_size == 1

    def test_line_metrics(self):
        line = ac.ColorLine(np.ones((3, 4)))
        assert line.ndim == 2
        assert line.spectral_size == 3
        assert line.spatial_shape == (4,)
        assert line.spatial_size == 4

    def test_image_metrics(self):
        image = ac.ColorImage(np.ones((3, 4, 5)))
        assert image.ndim == 3
        assert image.spectral_size == 3
        assert image.spatial_shape == (4, 5)
        assert image.spatial_size == 20
        assert image.width == 4
        assert image.height == 5

    def test_point_is_promoted_to_line_with_channel_axis_first(self):
        line = ac.ColorLine([1., 2., 3.])
        assert line.spectral_dist.shape == (3, 1)
        assert line.ndim == 2
        assert line.spatial_shape == (1,)
        assert line.spatial_size == 1

    def test_point_and_line_are_promoted_to_image_with_channel_axis_first(self):
        from_point = ac.ColorImage([1., 2., 3.])
        assert from_point.spectral_dist.shape == (3, 1, 1)
        assert from_point.spatial_shape == (1, 1)

        from_line = ac.ColorImage(np.ones((3, 4)))
        assert from_line.spectral_dist.shape == (3, 4, 1)
        assert from_line.spatial_shape == (4, 1)

    def test_promotion_reshapes_uncertainty(self):
        std = np.array([0.1, 0.2, 0.3])

        line = ac.ColorLine([1., 2., 3.], std)
        assert line.standard_deviation is not None
        assert line.standard_deviation.shape == (3, 1)
        np.testing.assert_allclose(line.standard_deviation[:, 0], std)

        image = ac.ColorImage([1., 2., 3.], std)
        assert image.standard_deviation is not None
        assert image.standard_deviation.shape == (3, 1, 1)

    def test_line_is_promoted_to_image_with_uncertainty(self):
        std = np.full((3, 4), 0.1)
        image = ac.ColorImage(np.ones((3, 4)), std)
        assert image.spectral_dist.shape == (3, 4, 1)
        assert image.standard_deviation is not None
        assert image.standard_deviation.shape == (3, 4, 1)
        np.testing.assert_allclose(image.standard_deviation[:, :, 0], std)

        covariance = np.repeat(np.eye(3)[:, :, np.newaxis] * 0.01, 4, axis=2)
        image = ac.ColorImage(np.ones((3, 4)), covariance)
        assert image.uncertainty is not None
        assert image.uncertainty.is_covariance
        assert image.uncertainty.covariance_input().shape == (3, 3, 4, 1)
        np.testing.assert_allclose(
            image.uncertainty.covariance_input()[:, :, :, 0], covariance
        )

    def test_promotion_keeps_a_shared_covariance_shared(self):
        covariance = np.array([
            [0.04, 0.01, 0.00],
            [0.01, 0.09, 0.02],
            [0.00, 0.02, 0.16],
        ])
        image = ac.ColorImage(np.ones((3, 4)), covariance)
        assert image.uncertainty is not None
        assert image.uncertainty.is_covariance
        assert image.uncertainty.nbytes == covariance.nbytes
        np.testing.assert_allclose(image.uncertainty.covariance_input(), covariance)

    def test_dimension_mismatch_is_rejected(self):
        with pytest.raises(
            InconsistentDimensionError,
            match=r'\(2\) differs from the expected one \(1\)',
        ):
            _ = ac.ColorPoint(np.ones((3, 2)))
        with pytest.raises(
            InconsistentDimensionError,
            match=r'\(3\) differs from the expected one \(2\)',
        ):
            _ = ac.ColorLine(np.ones((3, 2, 2)))
        with pytest.raises(
            InconsistentDimensionError,
            match=r'\(4\) differs from the expected one \(3\)',
        ):
            _ = ac.ColorImage(np.ones((3, 2, 2, 2)))

    def test_spatial_size_replaces_size(self):
        line = ac.ColorLine(np.ones((3, 4)))
        image = ac.ColorImage(np.ones((3, 4, 5)))
        assert not hasattr(line, 'size')
        assert not hasattr(image, 'size')

    def test_repr_reports_dimensions_and_color_system(self):
        color = ac.ColorPoint([1., 2., 3.], name='point')
        text = repr(color)
        assert text.startswith('ColorPoint(')
        assert "name = 'point'" in text
        assert '3 spectral data points' in text
        assert 'color_system = ColorSystem(' in text
        assert 'spectral_dist = [1.000, 2.000, 3.000]' in text

        image = ac.ColorImage(np.ones((3, 2, 4)), name='image')
        assert '3 spectral × (2 × 4) spatial data points' in repr(image)


class TestNonFiniteValues:
    """ Non-finite color values are replaced with zeros and reported. """

    @pytest.mark.parametrize(
        ('color_type', 'values'),
        [
            (ac.ColorPoint, np.array([1., np.nan, 3.])),
            (
                ac.ColorLine,
                np.array([[1., 2.], [np.nan, np.inf], [3., 4.]]),
            ),
            (
                ac.ColorImage,
                np.array([
                    [[1., 2.], [3., 4.]],
                    [[np.nan, 2.], [3., 4.]],
                    [[1., 2.], [3., np.inf]],
                ]),
            ),
        ],
        ids=['point', 'line', 'image'],
    )
    def test_non_finite_values_are_replaced_with_warning(
        self,
        color_type: type[ac.ColorPoint] | type[ac.ColorLine] | type[ac.ColorImage],
        values: npt.NDArray[np.floating],
    ) -> None:
        original = values.copy()
        expected = np.where(np.isfinite(values), values, 0.)
        std = np.full(values.shape, 0.1)

        with pytest.warns(NonFiniteValuesWarning, match='spectral_dist') as record:
            color = color_type(values, std, name='broken color')

        assert len(record) == 1
        assert 'broken color' in str(record[0].message)
        assert np.all(np.isfinite(color.spectral_dist))
        np.testing.assert_array_equal(color.spectral_dist, expected)
        # Sanitization must not rewrite the caller's array, and the reported
        # uncertainty is kept independently of the replaced values.
        np.testing.assert_array_equal(values, original)
        standard_deviation = color.standard_deviation
        assert standard_deviation is not None
        np.testing.assert_allclose(standard_deviation, std)

    def test_gamma_corrected_non_finite_input_is_replaced(self):
        system = ac.ColorSystem('sRGB', 'Illuminant E')
        std = np.array([0.01, 0.02, 0.03])
        encoded = np.array([0.5, np.nan, 0.1])

        with pytest.warns(NonFiniteValuesWarning) as record:
            color = ac.ColorPoint(
                encoded, std, color_system=system, gamma_corrected=True
            )

        assert len(record) == 1
        sanitized = np.array([0.5, 0., 0.1])
        np.testing.assert_allclose(color.spectral_dist, system.decode(sanitized))
        standard_deviation = color.standard_deviation
        assert standard_deviation is not None
        np.testing.assert_allclose(
            standard_deviation,
            srgb_decode_derivative(sanitized) * std,
            rtol=1e-12,
        )

    def test_render_replaces_non_finite_stored_values(self):
        system = ac.ColorSystem('sRGB', 'Illuminant E')
        color = ac.ColorPoint(
            [0.5, 0.25, 0.1], color_system=system, name='broken color'
        )
        # Direct mutation bypasses the constructor validation.
        color.spectral_dist[1] = np.nan
        settings = ac.DisplaySettings(
            color_system=system, maximize_brightness=False
        )

        with pytest.warns(NonFiniteValuesWarning, match='broken color') as record:
            rendered, uncertainty = color.render(settings)

        assert len(record) == 1
        assert uncertainty is None
        assert np.all(np.isfinite(rendered))
        np.testing.assert_allclose(
            rendered, system.encode(np.array([0.5, 0., 0.1]))
        )


class TestColorObjectUncertainty:
    """ Covariance propagation through color system conversions. """

    @staticmethod
    def transform_covariance(
        matrix: npt.NDArray[np.floating],
        covariance: npt.NDArray[np.floating],
    ) -> npt.NDArray[np.floating]:
        """ Independent oracle for `matrix @ covariance @ matrix.T` with optional spatial axes. """
        return cast(
            npt.NDArray[np.floating],
            np.einsum('ij,jk...,lk->il...', matrix, covariance, matrix, optimize=True),
        )

    @staticmethod
    def _small_covariance() -> npt.NDArray[np.floating]:
        # A valid covariance close to the one produced by a real photospectrum.
        # The previous `matrix @ covariance @ matrix` formula gave a negative
        # variance for this matrix in sRGB.
        return np.array([
            [1.30509531e-07, 4.86807268e-08, 2.36600566e-07],
            [4.86807268e-08, 2.40317984e-08, 2.61052037e-07],
            [2.36600566e-07, 2.61052037e-07, 5.51256834e-06],
        ], dtype=np.float64)

    def test_xyz_to_rgb_covariance_uses_transpose(self):
        system = ac.ColorSystem('sRGB')
        covariance = self._small_covariance()

        _, actual = system.xyz_to_rgb(np.array([0.2, 0.3, 0.4]), covariance)

        assert actual is not None
        expected = self.transform_covariance(system.inv_matrix, covariance)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-18)
        assert np.all(np.diag(actual) >= 0.)

    def test_rgb_to_xyz_covariance_uses_transpose(self):
        system = ac.ColorSystem('sRGB')
        covariance: npt.NDArray[np.floating] = np.array([
            [0.01, 0.002, 0.001],
            [0.002, 0.02, 0.003],
            [0.001, 0.003, 0.03],
        ], dtype=np.float64)

        _, actual = system.rgb_to_xyz(np.array([0.2, 0.3, 0.4]), covariance)

        assert actual is not None
        expected = self.transform_covariance(system.matrix, covariance)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)

    def test_color_point_conversion_does_not_create_negative_variances(self):
        covariance = self._small_covariance()
        color = ac.ColorPoint(np.array([0.2, 0.3, 0.4]), covariance)
        target_system = ac.ColorSystem('sRGB')

        with pytest.warns(GamutClippingWarning):
            converted = color.to_color_system(target_system)

        actual = converted.covariance_matrix
        assert actual is not None
        expected = self.transform_covariance(
            target_system.inv_matrix,
            self.transform_covariance(color.color_system.matrix, covariance),
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-18)
        assert np.all(np.diag(actual) >= 0.)

    def test_color_point_conversion_roundtrip_preserves_covariance(self):
        covariance = self._small_covariance()
        color = ac.ColorPoint(np.array([0.2, 0.3, 0.4]), covariance)
        source_system = color.color_system
        target_system = ac.ColorSystem('sRGB')

        with pytest.warns(GamutClippingWarning):
            converted = color.to_color_system(target_system)
        restored = converted.to_color_system(source_system)

        actual = restored.covariance_matrix
        assert actual is not None
        np.testing.assert_allclose(actual, covariance, rtol=1e-10, atol=1e-18)

    def test_color_line_conversion_propagates_covariance_along_spatial_axis(self):
        covariance = self._small_covariance()[:, :, np.newaxis] * np.array([1., 2., 3.])
        color = ac.ColorLine(np.ones((3, 3)) * 0.5, covariance)
        target_system = ac.ColorSystem('sRGB')

        converted = color.to_color_system(target_system)

        actual = converted.covariance_matrix
        assert actual is not None
        assert actual.shape == (3, 3, 3)
        expected = self.transform_covariance(
            target_system.inv_matrix,
            self.transform_covariance(color.color_system.matrix, covariance),
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(actual, np.swapaxes(actual, 0, 1), rtol=1e-12, atol=1e-18)
        assert np.all(np.diagonal(actual, axis1=0, axis2=1) >= 0.)

    def test_color_image_conversion_propagates_covariance_along_spatial_axes(self):
        scales = np.array([[1., 2.], [3., 4.]])
        covariance = self._small_covariance()[:, :, np.newaxis, np.newaxis] * scales
        color = ac.ColorImage(np.ones((3, 2, 2)) * 0.5, covariance)
        target_system = ac.ColorSystem('sRGB')

        converted = color.to_color_system(target_system)

        actual = converted.covariance_matrix
        assert actual is not None
        assert actual.shape == (3, 3, 2, 2)
        expected = self.transform_covariance(
            target_system.inv_matrix,
            self.transform_covariance(color.color_system.matrix, covariance),
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-18)
        np.testing.assert_allclose(actual, np.swapaxes(actual, 0, 1), rtol=1e-12, atol=1e-18)
        assert np.all(np.diagonal(actual, axis1=0, axis2=1) >= 0.)


class TestGammaCorrectedInput:
    """ Gamma-corrected input is decoded at construction; storage stays linear. """

    def test_srgb_d65_to_srgb_e(self):
        source = ac.ColorSystem('sRGB')
        target = ac.ColorSystem('sRGB', 'Illuminant E')
        encoded = np.array([0.5, 0.25, 0.1])
        color = ac.ColorPoint(encoded, color_system=source, gamma_corrected=True)

        np.testing.assert_allclose(color.spectral_dist, source.decode(encoded))
        converted = color.to_color_system(target)

        expected = target.inv_matrix @ source.matrix @ source.decode(encoded)
        np.testing.assert_allclose(converted.spectral_dist, expected)
        assert converted.color_system is target
        # The returned object stays linear; render()/encode() produce display values.
        rendered, _ = converted.render(
            ac.DisplaySettings(color_system=target, maximize_brightness=False)
        )
        np.testing.assert_allclose(rendered, target.encode(expected))
        # Treating the same encoded values as linear must give a different result.
        linear_color = ac.ColorPoint(encoded, color_system=source)
        assert not np.allclose(
            converted.spectral_dist,
            linear_color.to_color_system(target).spectral_dist,
        )

    def test_gamma_corrected_input_is_decoded_on_construction(self):
        system = ac.ColorSystem('sRGB', 'Illuminant E')
        encoded = np.array([0.5, 0.25, 0.1])
        color = ac.ColorPoint(encoded, color_system=system, gamma_corrected=True)

        np.testing.assert_allclose(color.spectral_dist, system.decode(encoded))
        converted = color.to_color_system(system)
        np.testing.assert_allclose(converted.spectral_dist, color.spectral_dist)
        assert converted.color_system is system

    def test_gamma_corrected_line_is_decoded_on_construction(self):
        system = ac.ColorSystem('sRGB', 'Illuminant E')
        encoded = np.array([
            [0.5, 0.25],
            [0.25, 0.5],
            [0.1, 0.2],
        ])
        line = ac.ColorLine(encoded, color_system=system, gamma_corrected=True)

        np.testing.assert_allclose(line.spectral_dist, system.decode(encoded))

    def test_gamma_corrected_input_propagates_standard_deviation(self):
        system = ac.ColorSystem('sRGB', 'Illuminant E')
        encoded = np.array([0.5, 0.25, 0.1])
        std = np.array([0.01, 0.02, 0.03])

        color = ac.ColorPoint(encoded, std, color_system=system, gamma_corrected=True)

        np.testing.assert_allclose(color.spectral_dist, system.decode(encoded))
        standard_deviation = color.standard_deviation
        assert standard_deviation is not None
        np.testing.assert_allclose(
            standard_deviation,
            srgb_decode_derivative(encoded) * std,
            rtol=1e-12,
        )

    def test_gamma_corrected_input_propagates_full_covariance(self):
        system = ac.ColorSystem('sRGB', 'Illuminant E')
        encoded = np.array([0.5, 0.25, 0.1])
        covariance = np.array([
            [0.01, 0.002, 0.001],
            [0.002, 0.02, 0.003],
            [0.001, 0.003, 0.03],
        ])

        color = ac.ColorPoint(
            encoded, covariance, color_system=system, gamma_corrected=True
        )

        actual = color.covariance_matrix
        assert actual is not None
        derivative = srgb_decode_derivative(encoded)
        expected = covariance * derivative[:, np.newaxis] * derivative[np.newaxis, :]
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.)
        np.testing.assert_allclose(actual, actual.T, rtol=1e-15)
        assert np.all(np.diag(actual) >= 0.)

    def test_gamma_corrected_line_keeps_compact_uncertainty(self):
        system = ac.ColorSystem('sRGB', 'Illuminant E')
        encoded = np.array([
            [0.5, 0.25],
            [0.25, 0.5],
            [0.1, 0.2],
        ])
        std = np.array([
            [0.01, 0.02],
            [0.02, 0.01],
            [0.03, 0.04],
        ])

        line = ac.ColorLine(encoded, std, color_system=system, gamma_corrected=True)

        assert line.uncertainty is not None
        assert not line.uncertainty.is_covariance
        standard_deviation = line.standard_deviation
        assert standard_deviation is not None
        np.testing.assert_allclose(
            standard_deviation,
            srgb_decode_derivative(encoded) * std,
            rtol=1e-12,
        )

    def test_gamma_corrected_line_propagates_covariance_per_pixel(self):
        system = ac.ColorSystem('sRGB', 'Illuminant E')
        encoded = np.array([
            [0.5, 0.25],
            [0.25, 0.5],
            [0.1, 0.2],
        ])
        base = np.array([
            [0.01, 0.002, 0.001],
            [0.002, 0.02, 0.003],
            [0.001, 0.003, 0.03],
        ])
        covariance = base[:, :, np.newaxis] * np.array([1., 2.])

        line = ac.ColorLine(
            encoded, covariance, color_system=system, gamma_corrected=True
        )

        actual = line.covariance_matrix
        assert actual is not None
        assert actual.shape == (3, 3, 2)
        derivative = srgb_decode_derivative(encoded)
        expected = (
            covariance
            * derivative[:, np.newaxis, :]
            * derivative[np.newaxis, :, :]
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.)
        np.testing.assert_allclose(actual, np.swapaxes(actual, 0, 1), rtol=1e-15)
        assert np.all(np.diagonal(actual, axis1=0, axis2=1) >= 0.)

    def test_gamma_corrected_line_broadcasts_shared_covariance(self):
        system = ac.ColorSystem('sRGB', 'Illuminant E')
        encoded = np.array([
            [0.5, 0.25],
            [0.25, 0.5],
            [0.1, 0.2],
        ])
        base = np.array([
            [0.01, 0.002, 0.001],
            [0.002, 0.02, 0.003],
            [0.001, 0.003, 0.03],
        ])

        line = ac.ColorLine(
            encoded, base, color_system=system, gamma_corrected=True
        )

        actual = line.covariance_matrix
        assert actual is not None
        assert actual.shape == (3, 3, 2)
        derivative = srgb_decode_derivative(encoded)
        expected = (
            base[:, :, np.newaxis]
            * derivative[:, np.newaxis, :]
            * derivative[np.newaxis, :, :]
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.)

    def test_gamma_corrected_line_keeps_shared_covariance_when_derivative_is_uniform(self):
        system = ac.ColorSystem('sRGB', 'Illuminant E')
        encoded = np.array([
            [0.5, 0.5],
            [0.25, 0.25],
            [0.1, 0.1],
        ])
        base = np.array([
            [0.01, 0.002, 0.001],
            [0.002, 0.02, 0.003],
            [0.001, 0.003, 0.03],
        ])

        line = ac.ColorLine(
            encoded, base, color_system=system, gamma_corrected=True
        )

        assert line.uncertainty is not None
        assert line.uncertainty.is_covariance
        assert line.uncertainty.covariance_input().shape == (3, 3)
        actual = line.covariance_matrix
        assert actual is not None
        derivative = srgb_decode_derivative(encoded[:, 0])
        expected_shared = base * derivative[:, np.newaxis] * derivative[np.newaxis, :]
        expected = np.broadcast_to(expected_shared[:, :, np.newaxis], (3, 3, 2))
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.)


def _out_of_gamut_xyz_color() -> ac.ColorPoint:
    """ A color outside the sRGB gamut with a full covariance. """
    return ac.ColorPoint(
        [0.25146044, -0.26420973, 1.2808453],
        [
            [0.04, 0.01, 0.00],
            [0.01, 0.09, 0.02],
            [0.00, 0.02, 0.16],
        ],
        color_system=ac.xyz_color_system,
    )


class TestGamutHandling:
    """ Out-of-gamut colors are desaturated without changing their shape. """

    def test_out_of_gamut_color_point_is_desaturated(self):
        color = ac.ColorPoint(
            np.array([0.25146044, -0.26420973, 1.2808453]),
            color_system=ac.xyz_color_system,
        )

        # Without an uncertainty there is no pre-clipping covariance to warn about.
        with warnings.catch_warnings():
            warnings.simplefilter('error', GamutClippingWarning)
            converted = color.to_color_system(ac.ColorSystem('sRGB'))

        assert converted.spectral_dist.shape == (3,)
        np.testing.assert_allclose(converted.spectral_dist, [1.2686396, 0., 2.10821783], rtol=1e-6)
        assert np.all(converted.spectral_dist >= 0)

    def test_out_of_gamut_line_desaturates_only_affected_points(self):
        xyz = np.array([
            [0.3, 0.25146044],
            [0.4, -0.26420973],
            [0.5, 1.2808453],
        ])
        color = ac.ColorLine(xyz, color_system=ac.xyz_color_system)
        target = ac.ColorSystem('sRGB')

        converted = color.to_color_system(target).spectral_dist
        raw = target.xyz_to_rgb(xyz)[0]

        np.testing.assert_allclose(converted[:, 0], raw[:, 0])
        minimum = float(raw[:, 1].min())
        np.testing.assert_allclose(converted[:, 1], raw[:, 1] - minimum)
        assert np.all(converted >= 0)

    def test_out_of_gamut_conversion_keeps_preclip_covariance(self):
        source = ac.xyz_color_system
        target = ac.ColorSystem('sRGB')
        color = _out_of_gamut_xyz_color()
        assert color.uncertainty is not None

        with pytest.warns(GamutClippingWarning, match='sRGB gamut'):
            converted = color.to_color_system(target)
        matrix = target.inv_matrix @ source.matrix
        raw: npt.NDArray[np.floating] = matrix @ color.spectral_dist
        minimum_index = int(np.argmin(raw))
        clipped: npt.NDArray[np.floating] = raw - min(float(raw.min()), 0.)

        # Desaturation changes the values but not the reported uncertainty.
        np.testing.assert_allclose(converted.spectral_dist, clipped)
        assert not np.allclose(converted.spectral_dist, raw)
        assert converted.spectral_dist[minimum_index] == 0.

        assert converted.uncertainty is not None
        expected = color.uncertainty.propagate(matrix).covariance_matrix
        actual = converted.uncertainty.covariance_matrix
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.)

        # The covariance after linearizing `y = x - min(x)` is different:
        # clipping sets the minimum channel to a constant, and its own
        # variance is not supposed to disappear from the reported result.
        jacobian = np.eye(3)
        jacobian[:, minimum_index] -= 1.
        post_clip = jacobian @ expected @ jacobian.T
        assert not np.allclose(actual, post_clip)
        assert actual[minimum_index, minimum_index] > 0.

    def test_render_keeps_preclip_covariance_on_conversion(self):
        source = ac.xyz_color_system
        target = ac.ColorSystem('sRGB')
        color = _out_of_gamut_xyz_color()
        assert color.uncertainty is not None
        settings = ac.DisplaySettings(
            color_system=target,
            gamma_correction=False,
            maximize_brightness=False,
        )

        with pytest.warns(GamutClippingWarning, match='sRGB gamut'):
            rendered, uncertainty = color.render(settings)

        matrix = target.inv_matrix @ source.matrix
        raw: npt.NDArray[np.floating] = matrix @ color.spectral_dist
        clipped: npt.NDArray[np.floating] = raw - min(float(raw.min()), 0.)
        np.testing.assert_allclose(rendered, clipped)

        assert uncertainty is not None
        expected = color.uncertainty.propagate(matrix).covariance_matrix
        np.testing.assert_allclose(
            uncertainty.covariance_matrix,
            expected,
            rtol=1e-12,
            atol=0.,
        )

    def test_in_gamut_conversion_does_not_warn(self):
        color = ac.ColorPoint(
            [0.3, 0.3, 0.3],
            np.eye(3) * 0.01,
            color_system=ac.xyz_color_system,
        )

        with warnings.catch_warnings():
            warnings.simplefilter('error', GamutClippingWarning)
            converted = color.to_color_system(ac.ColorSystem('sRGB'))

        assert np.all(converted.spectral_dist >= 0.)

    def test_grayscale_suppresses_gamut_warning(self):
        # `grayscale()` returns only Y and discards the uncertainty, so the
        # gamut-clipping contract does not apply to its result.
        color = ac.ColorPoint(
            [0.5, 0.5, -0.2],
            np.eye(3) * 0.01,
            color_system=ac.ColorSystem('sRGB'),
        )

        with warnings.catch_warnings():
            warnings.simplefilter('error', GamutClippingWarning)
            grayscale = color.grayscale()

        assert np.isfinite(grayscale)


class TestDisplaySettings:
    """ Display settings and the render pipeline. """

    def test_default_settings_use_recommended_color_system(self):
        assert ac.DEFAULT_SETTINGS.color_system is ac.default_color_system
        assert ac.DEFAULT_SETTINGS.gamma_correction
        assert ac.DEFAULT_SETTINGS.maximize_brightness
        assert ac.DEFAULT_SETTINGS.scale_factor == 1.0
        assert not ac.LINEAR_SETTINGS.gamma_correction
        assert not ac.LINEAR_SETTINGS.maximize_brightness

    def test_render_default_path(self, sun_tsis1_hsrs: ac.Spectrum):
        color = ac.ColorPoint.from_spectral_data(sun_tsis1_hsrs)
        raw = color.spectral_dist.copy()
        rendered, uncertainty = color.render()
        assert uncertainty is None
        np.testing.assert_allclose(
            rendered,
            [0.92652538, 0.99430624, 1.0],
            rtol=1e-7,
        )
        assert color.to_html() == '#ecfeff'
        np.testing.assert_allclose(color.spectral_dist, raw)

    def test_render_linear_settings(self, sun_tsis1_hsrs: ac.Spectrum):
        color = ac.get_color(sun_tsis1_hsrs)
        rendered, _ = color.render(ac.LINEAR_SETTINGS)
        np.testing.assert_allclose(rendered, color.spectral_dist)

    def test_render_custom_color_system(self, sun_tsis1_hsrs: ac.Spectrum):
        color = ac.ColorPoint.from_spectral_data(sun_tsis1_hsrs)
        rendered, _ = color.render(ac.DisplaySettings(color_system=ac.xyz_color_system))
        raw = color.spectral_dist
        raw_max = float(raw.max())
        np.testing.assert_allclose(rendered, raw / raw_max)

    def test_render_scale_factor_and_no_maximize(self, sun_tsis1_hsrs: ac.Spectrum):
        color = ac.get_color(sun_tsis1_hsrs)
        settings = ac.DisplaySettings(maximize_brightness=False, scale_factor=0.5)
        rendered, _ = color.render(settings)
        np.testing.assert_allclose(
            rendered,
            ac.default_color_system.encode(color.spectral_dist * 0.5),
        )

    def test_render_uses_target_color_space_transfer_function(self):
        adobe = ac.ColorSystem('Adobe RGB')
        color = ac.ColorPoint(np.full(3, 0.5), color_system=adobe)
        rendered, _ = color.render(
            ac.DisplaySettings(color_system=adobe, maximize_brightness=False)
        )
        np.testing.assert_allclose(rendered, math.pow(0.5, 1./2.2), rtol=1e-15)

    def test_render_does_not_modify_object(self, sun_tsis1_hsrs: ac.Spectrum):
        color = ac.get_color(sun_tsis1_hsrs)
        before = color.spectral_dist.copy()
        _ = color.render()
        _ = color.to_html()
        np.testing.assert_allclose(color.spectral_dist, before)

    def test_render_image(self):
        image = ac.ColorImage(
            np.ones((3, 2, 2)) * 0.5,
            color_system=ac.default_color_system,
        )
        rendered, _ = image.render(ac.DisplaySettings(maximize_brightness=False))
        expected = ac.default_color_system.encode(np.ones((3, 2, 2)) * 0.5)
        np.testing.assert_allclose(rendered, expected)
        assert rendered.shape == (3, 2, 2)

    def test_render_propagates_standard_deviation_through_transfer_function(self):
        system = ac.ColorSystem('sRGB')
        linear = np.array([0.5, 0.21404114, 0.03310477])
        std = np.array([0.05, 0.05, 0.05])
        color = ac.ColorPoint(linear, std, color_system=system)
        settings = ac.DisplaySettings(color_system=system, maximize_brightness=False)

        rendered, uncertainty = color.render(settings)

        assert uncertainty is not None
        assert not uncertainty.is_covariance
        np.testing.assert_allclose(rendered, system.encode(linear))
        np.testing.assert_allclose(
            uncertainty.standard_deviation,
            srgb_encode_derivative(linear) * std,
            rtol=1e-12,
        )

    def test_render_propagates_full_covariance_through_transfer_function(self):
        system = ac.ColorSystem('sRGB')
        linear = np.array([0.5, 0.21404114, 0.03310477])
        covariance = np.array([
            [0.0025, 0.0004, 0.0001],
            [0.0004, 0.0025, 0.0002],
            [0.0001, 0.0002, 0.0025],
        ])
        color = ac.ColorPoint(linear, covariance, color_system=system)
        settings = ac.DisplaySettings(color_system=system, maximize_brightness=False)

        _, uncertainty = color.render(settings)

        assert uncertainty is not None
        derivative = srgb_encode_derivative(linear)
        expected = covariance * derivative[:, np.newaxis] * derivative[np.newaxis, :]
        np.testing.assert_allclose(
            uncertainty.covariance_matrix, expected, rtol=1e-12, atol=0.
        )
        np.testing.assert_allclose(
            uncertainty.covariance_matrix,
            uncertainty.covariance_matrix.T,
            rtol=1e-15,
        )

    def test_render_propagates_uncertainty_through_brightness_normalization(self):
        system = ac.ColorSystem('sRGB')
        linear: npt.NDArray[np.floating] = np.array([0.5, 0.25, 0.1])
        std = np.array([0.01, 0.02, 0.03])
        color = ac.ColorPoint(linear, std, color_system=system)

        rendered, uncertainty = color.render(ac.DisplaySettings(color_system=system))

        assert uncertainty is not None
        maximum = float(linear.max())
        normalized = linear / maximum
        np.testing.assert_allclose(rendered, system.encode(normalized))
        np.testing.assert_allclose(
            uncertainty.standard_deviation,
            srgb_encode_derivative(normalized) * std / maximum,
            rtol=1e-12,
        )

    def test_render_propagates_uncertainty_through_scale_factor(self):
        system = ac.ColorSystem('sRGB')
        linear = np.array([0.5, 0.25, 0.1])
        std = np.array([0.01, 0.02, 0.03])
        color = ac.ColorPoint(linear, std, color_system=system)
        settings = ac.DisplaySettings(
            color_system=system,
            maximize_brightness=False,
            scale_factor=0.5,
        )

        rendered, uncertainty = color.render(settings)

        assert uncertainty is not None
        scaled = linear * 0.5
        np.testing.assert_allclose(rendered, system.encode(scaled))
        np.testing.assert_allclose(
            uncertainty.standard_deviation,
            srgb_encode_derivative(scaled) * std * 0.5,
            rtol=1e-12,
        )

    @pytest.mark.parametrize('with_uncertainty', [False, True])
    def test_render_warns_on_non_finite_normalization_factor(self, with_uncertainty: bool):
        system = ac.ColorSystem('sRGB')
        tiny = np.finfo(float).smallest_subnormal
        uncertainty = np.full(3, 1e-10) if with_uncertainty else None
        color = ac.ColorPoint(
            np.array([tiny, 0., 0.]),
            uncertainty,
            color_system=system,
            name='tiny color',
        )

        with pytest.warns(NonFiniteScaleWarning, match='tiny color'):
            rendered, rendered_uncertainty = color.render(
                ac.DisplaySettings(color_system=system)
            )

        assert not np.all(np.isfinite(rendered))
        assert rendered_uncertainty is None

    @pytest.mark.parametrize(
        ('values', 'standard_deviation', 'name'),
        [
            pytest.param(
                np.array([1e-300, 0.5e-300, 0.2e-300]),
                np.full(3, 1e-301),
                'dark color',
                id='factor-square',
            ),
            pytest.param(
                np.array([1e-154, 0.5e-154, 0.2e-154]),
                np.full(3, 1e154),
                'large uncertainty',
                id='scaled-variance',
            ),
        ],
    )
    def test_render_drops_uncertainty_when_scale_overflows(
        self,
        values: npt.NDArray[np.floating],
        standard_deviation: npt.NDArray[np.floating],
        name: str,
    ):
        system = ac.default_color_system
        color = ac.ColorPoint(
            values,
            standard_deviation,
            color_system=system,
            name=name,
        )

        with pytest.warns(NonFiniteScaleWarning, match=name):
            rendered, uncertainty = color.render()

        assert uncertainty is None
        np.testing.assert_allclose(
            rendered,
            system.encode(np.array([1., 0.5, 0.2])),
            rtol=1e-12,
        )

    def test_render_does_not_warn_when_only_uncertainty_scale_would_overflow(self):
        system = ac.default_color_system
        color = ac.ColorPoint(
            np.array([1e-300, 0.5e-300, 0.2e-300]),
            color_system=system,
            name='dark color',
        )

        with warnings.catch_warnings():
            warnings.simplefilter('error', NonFiniteScaleWarning)
            rendered, uncertainty = color.render()

        assert uncertainty is None
        np.testing.assert_allclose(
            rendered,
            system.encode(np.array([1., 0.5, 0.2])),
            rtol=1e-12,
        )

    def test_render_warns_when_values_overflow_for_finite_factor(self):
        system = ac.default_color_system
        color = ac.ColorPoint(
            np.array([1e200, 2e200, 3e200]),
            color_system=system,
            name='huge color',
        )
        settings = ac.DisplaySettings(
            color_system=system,
            maximize_brightness=False,
            scale_factor=1e150,
        )

        with pytest.warns(NonFiniteScaleWarning, match='huge color'):
            rendered, uncertainty = color.render(settings)

        assert uncertainty is None
        assert not np.all(np.isfinite(rendered))

    def test_render_drops_uncertainty_when_encoding_overflows(self):
        system = ac.default_color_system
        color = ac.ColorPoint(
            np.array([0.001, 0.001, 0.001]),
            np.diag([1e307, 1e307, 1e307]),
            color_system=system,
            name='huge covariance',
        )

        with pytest.warns(NonFiniteScaleWarning, match='huge covariance'):
            rendered, uncertainty = color.render(
                ac.DisplaySettings(color_system=system, maximize_brightness=False)
            )

        assert uncertainty is None
        np.testing.assert_allclose(
            rendered,
            system.encode(np.array([0.001, 0.001, 0.001])),
        )

    def test_render_warns_and_drops_uncertainty_without_derivative(self):
        custom_space = ac.ColorSpace(
            name='Custom square',
            primaries=ac.ColorSystem.supported_color_spaces['sRGB'].primaries,
            white_point=ac.ColorSystem.supported_white_points['Illuminant E'],
            transfer_function=_SquareTransferFunction(),
        )
        system = ac.ColorSystem(custom_space)
        color = ac.ColorPoint(
            np.array([0.2, 0.3, 0.4]),
            np.full(3, 0.01),
            color_system=system,
            name='custom color',
        )

        with pytest.warns(MissingDerivativeWarning, match='custom color'):
            rendered, uncertainty = color.render(
                ac.DisplaySettings(color_system=system, maximize_brightness=False)
            )

        assert uncertainty is None
        np.testing.assert_allclose(rendered, color.spectral_dist**2)

    def test_gamma_corrected_input_drops_uncertainty_without_derivative(self):
        custom_space = ac.ColorSpace(
            name='Custom square',
            primaries=ac.ColorSystem.supported_color_spaces['sRGB'].primaries,
            white_point=ac.ColorSystem.supported_white_points['Illuminant E'],
            transfer_function=_SquareTransferFunction(),
        )
        system = ac.ColorSystem(custom_space)
        encoded = np.array([0.2, 0.3, 0.4])

        with pytest.warns(MissingDerivativeWarning, match='custom color'):
            color = ac.ColorPoint(
                encoded,
                np.full(3, 0.01),
                color_system=system,
                gamma_corrected=True,
                name='custom color',
            )

        assert color.uncertainty is None
        np.testing.assert_allclose(color.spectral_dist, np.sqrt(encoded))

    def test_render_line_keeps_compact_uncertainty(self):
        system = ac.ColorSystem('sRGB')
        linear = np.full((3, 4), 0.5)
        std = np.full((3, 4), 0.01)
        line = ac.ColorLine(linear, std, color_system=system)

        rendered, uncertainty = line.render(
            ac.DisplaySettings(color_system=system, maximize_brightness=False)
        )

        assert uncertainty is not None
        assert not uncertainty.is_covariance
        assert rendered.shape == (3, 4)
        assert uncertainty.standard_deviation.shape == (3, 4)
        np.testing.assert_allclose(
            uncertainty.standard_deviation,
            srgb_encode_derivative(linear) * std,
            rtol=1e-12,
        )

    def test_invalid_scale_factor(self):
        for value in (-1.0, float('nan'), float('inf')):
            with pytest.raises(ValueError):
                _ = ac.DisplaySettings(scale_factor=value)


class TestGetColor:
    """ The one-call shortcut for linear color data. """

    def test_get_color_uses_recommended_system(self, sun_tsis1_hsrs: ac.Spectrum):
        color = ac.get_color(sun_tsis1_hsrs)
        assert isinstance(color, ac.ColorPoint)
        assert color.color_system is ac.default_color_system
        assert color.to_html() == '#ecfeff'

    def test_get_color_preserves_dimensions(self):
        nm = np.arange(400, 501, 10)
        spectrum = ac.Spectrum(nm, np.ones(nm.size))
        spectral_set = ac.SpectralSet(nm, np.ones((nm.size, 2)))
        cube = ac.SpectralCube(nm, np.ones((nm.size, 2, 2)))

        assert isinstance(ac.get_color(spectrum), ac.ColorPoint)
        assert isinstance(ac.get_color(spectral_set), ac.ColorLine)
        assert isinstance(ac.get_color(cube), ac.ColorImage)

    def test_get_color_can_return_xyz(self, sun_tsis1_hsrs: ac.Spectrum):
        color = ac.get_color(sun_tsis1_hsrs, ac.xyz_color_system)
        assert color.color_system is ac.xyz_color_system

    def test_get_color_preserves_an_equal_custom_system(self, sun_tsis1_hsrs: ac.Spectrum):
        target = ac.ColorSystem('CIE 1931 XYZ', 'Illuminant E')
        color = ac.get_color(sun_tsis1_hsrs, target)
        assert color.color_system is target
        np.testing.assert_allclose(
            color.spectral_dist,
            ac.ColorPoint.from_spectral_data(sun_tsis1_hsrs).spectral_dist,
        )

    def test_grayscale_is_linear_luminance(self, sun_tsis1_hsrs: ac.Spectrum):
        color = ac.get_color(sun_tsis1_hsrs)
        expected = cast(
            float,
            color.to_color_system(ac.xyz_color_system).spectral_dist[1],
        )
        assert color.grayscale() == pytest.approx(expected)


def rotation_z(angle: float) -> np.ndarray:
    """ Returns a rotation matrix around the Z axis. """
    cosine = cast(float, np.cos(angle))
    sine = cast(float, np.sin(angle))
    return np.array([
        [cosine, -sine, 0.],
        [sine, cosine, 0.],
        [0., 0., 1.],
    ])


class TestColorErrorColors:
    """ Six color endpoints at the principal axes of a color covariance. """

    def test_diagonal_covariance_matches_channel_error_bars(self):
        center = np.array([1., 2., 3.])
        color = ac.ColorPoint(center, np.array([0.1, 0.2, 0.3]))
        colors = color.error_colors()
        assert colors is not None

        expected = (
            [1., 2., 3.3],
            [1., 2., 2.7],
            [1., 2.2, 3.],
            [1., 1.8, 3.],
            [1.1, 2., 3.],
            [0.9, 2., 3.],
        )
        assert len(colors) == len(expected)
        for color_error, values in zip(colors, expected, strict=True):
            np.testing.assert_allclose(color_error.spectral_dist, values)

    def test_rotated_covariance_reconstructs_the_matrix(self):
        covariance = (
            rotation_z(0.4)
            @ np.diag([4., 1., 0.25])
            @ rotation_z(0.4).T
        )
        color = ac.ColorPoint([1., 2., 3.], covariance)
        assert color.uncertainty is not None
        eigenvalues, eigenvectors = color.uncertainty.principal_axes()

        np.testing.assert_allclose(eigenvalues, [4., 1., 0.25], rtol=1e-12)
        assert eigenvectors.shape == (3, 3)
        np.testing.assert_allclose(eigenvectors.T @ eigenvectors, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(
            eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T,
            covariance,
            atol=1e-12,
        )

    def test_endpoints_lie_on_the_one_sigma_ellipsoid(self):
        covariance = (
            rotation_z(-0.7)
            @ np.diag([0.16, 0.04, 0.01])
            @ rotation_z(-0.7).T
        )
        center = np.array([1., 2., 3.])
        color = ac.ColorPoint(center, covariance)
        colors = color.error_colors()
        assert colors is not None

        inverse = np.linalg.inv(covariance)
        for color_error in colors:
            delta = color_error.spectral_dist - center
            np.testing.assert_allclose(delta @ inverse @ delta, 1., atol=1e-10)

    def test_compact_and_full_diagonal_covariances_agree(self):
        center = np.array([1., 2., 3.])
        std = np.array([0.1, 0.2, 0.3])
        compact = ac.ColorPoint(center, std)
        full = ac.ColorPoint(center, np.diag(std**2))

        compact_colors = compact.error_colors()
        full_colors = full.error_colors()
        assert compact_colors is not None
        assert full_colors is not None
        assert len(compact_colors) == len(full_colors) == 6
        for left in compact_colors:
            matches = sum(
                np.allclose(left.spectral_dist, right.spectral_dist)
                for right in full_colors
            )
            assert matches == 1

    def test_point_line_and_image_keep_class_and_shape(self):
        point = ac.ColorPoint([1., 2., 3.], np.eye(3) * 0.01)
        line_covariance = np.repeat(
            np.eye(3)[:, :, np.newaxis] * 0.01, 4, axis=2
        )
        line = ac.ColorLine(np.ones((3, 4)), line_covariance)
        image_covariance = np.repeat(
            np.repeat(
                np.eye(3)[:, :, np.newaxis, np.newaxis] * 0.01, 2, axis=2
            ),
            3,
            axis=3,
        )
        image = ac.ColorImage(np.ones((3, 2, 3)), image_covariance)

        for obj, expected_type, shape in (
            (point, ac.ColorPoint, (3,)),
            (line, ac.ColorLine, (3, 4)),
            (image, ac.ColorImage, (3, 2, 3)),
        ):
            colors = obj.error_colors()
            assert colors is not None
            assert len(colors) == 6
            for color_error in colors:
                assert type(color_error) is expected_type
                assert color_error.spectral_dist.shape == shape

    def test_shared_covariance_image_returns_six_images(self):
        covariance = np.array([
            [0.04, 0.01, 0.00],
            [0.01, 0.09, 0.02],
            [0.00, 0.02, 0.16],
        ])
        image = ac.ColorImage(np.ones((3, 2, 3)), covariance)
        colors = image.error_colors()
        assert colors is not None

        for color_error in colors:
            assert isinstance(color_error, ac.ColorImage)
            assert color_error.spectral_dist.shape == (3, 2, 3)
            np.testing.assert_allclose(
                color_error.spectral_dist,
                np.broadcast_to(
                    color_error.spectral_dist[:, :1, :1],
                    color_error.spectral_dist.shape,
                ),
            )

        luminance = cast(
            npt.NDArray[np.floating], image.color_system.matrix[1]
        )
        for plus, minus in zip(colors[::2], colors[1::2], strict=True):
            plus_y = np.tensordot(luminance, plus.spectral_dist, axes=(0, 0))
            minus_y = np.tensordot(luminance, minus.spectral_dist, axes=(0, 0))
            assert np.all(plus_y >= minus_y - 1e-12)

    def test_batched_covariance_endpoints_are_per_pixel(self):
        covariances = np.empty((3, 3, 2, 2))
        parameters = (
            (0.1, 4., 1., 0.25),
            (0.5, 2., 0.5, 0.1),
            (-0.8, 1., 0.6, 0.2),
            (1.2, 3., 0.7, 0.05),
        )
        for index, (angle, first, second, third) in enumerate(parameters):
            x, y = divmod(index, 2)
            rotation = rotation_z(angle)
            covariances[:, :, x, y] = (
                rotation @ np.diag([first, second, third]) @ rotation.T
            )

        image = ac.ColorImage(np.ones((3, 2, 2)), covariances)
        colors = image.error_colors()
        assert colors is not None

        for x in range(2):
            for y in range(2):
                inverse = np.linalg.inv(covariances[:, :, x, y])
                for color_error in colors:
                    delta = color_error.spectral_dist[:, x, y] - 1.
                    np.testing.assert_allclose(delta @ inverse @ delta, 1., atol=1e-10)

    def test_no_uncertainty_returns_none(self):
        assert ac.ColorPoint([1., 2., 3.]).error_colors() is None

    def test_sigma_scales_and_validates(self):
        center = np.array([1., 2., 3.])
        color = ac.ColorPoint(center, np.array([0.1, 0.2, 0.3]))
        base = color.error_colors()
        doubled = color.error_colors(sigma=2.)
        zero = color.error_colors(sigma=0.)
        assert base is not None and doubled is not None and zero is not None

        for base_color, doubled_color in zip(base, doubled, strict=True):
            np.testing.assert_allclose(
                doubled_color.spectral_dist - center,
                2. * (base_color.spectral_dist - center),
            )
        for zero_color in zero:
            np.testing.assert_allclose(zero_color.spectral_dist, center)

        for invalid in (-1., np.nan, np.inf):
            with pytest.raises(ValueError, match='finite non-negative'):
                _ = color.error_colors(sigma=invalid)

    def test_returned_colors_have_no_uncertainty(self):
        color = ac.ColorPoint([1., 2., 3.], np.eye(3) * 0.01, name='center')
        colors = color.error_colors()
        assert colors is not None

        for color_error in colors:
            assert color_error.uncertainty is None
            assert color_error.color_system is color.color_system
            assert color_error.name is not None
            assert 'sigma' in str(color_error.name)

    def test_plus_sigma_is_the_brighter_endpoint(self):
        covariance = (
            rotation_z(-0.6)
            @ np.diag([4., 1., 0.25])
            @ rotation_z(-0.6).T
        )
        color = ac.ColorPoint([1., 2., 3.], covariance)
        colors = color.error_colors()
        assert colors is not None

        for plus, minus in (
            (colors[0], colors[1]),
            (colors[2], colors[3]),
            (colors[4], colors[5]),
        ):
            assert plus.spectral_dist[1] >= minus.spectral_dist[1] - 1e-12

    def test_negative_linear_values_are_preserved(self):
        color = ac.ColorPoint([0.1, 0., 0.], np.diag([1., 0., 0.]))
        colors = color.error_colors()
        assert colors is not None

        np.testing.assert_allclose(colors[0].spectral_dist, [1.1, 0., 0.])
        np.testing.assert_allclose(colors[1].spectral_dist, [-0.9, 0., 0.])
        assert colors[1].spectral_dist[0] < 0

    def test_color_system_conversion_keeps_the_physical_endpoints(self):
        rgb = ac.ColorSystem('sRGB', 'Illuminant E')
        covariance = np.array([
            [0.04, 0.01, 0.00],
            [0.01, 0.09, 0.02],
            [0.00, 0.02, 0.16],
        ])
        center = np.array([1., 2., 3.])
        rgb_color = ac.ColorPoint(center, covariance, color_system=rgb)
        rgb_colors = rgb_color.error_colors()
        assert rgb_colors is not None

        xyz_color = rgb_color.to_color_system(ac.xyz_color_system)
        mapped = [color.to_color_system(ac.xyz_color_system) for color in rgb_colors]
        recomputed = xyz_color.error_colors()
        assert recomputed is not None

        matrix = np.asarray(rgb.matrix, dtype=np.float64)
        assert matrix.shape == (3, 3)
        for source, target in zip(rgb_colors, mapped, strict=True):
            np.testing.assert_allclose(
                target.spectral_dist, matrix @ source.spectral_dist, atol=1e-12
            )

        assert xyz_color.uncertainty is not None
        xyz_covariance = xyz_color.uncertainty.covariance_matrix
        inverse = np.linalg.inv(xyz_covariance)
        for color_error in (*mapped, *recomputed):
            delta = color_error.spectral_dist - xyz_color.spectral_dist
            np.testing.assert_allclose(delta @ inverse @ delta, 1., atol=1e-10)

        # Recomputing in XYZ uses the XYZ metric, so the six points generally
        # differ from the merely converted RGB endpoints.
        assert not np.allclose(mapped[0].spectral_dist, recomputed[0].spectral_dist)

    def test_endpoint_overflow_is_reported(self):
        color = ac.ColorPoint([1.7e308, 0., 0.], np.eye(3) * 1e308)
        with pytest.raises(UncertaintyOverflowError, match='non-finite'):
            _ = color.error_colors(sigma=1e154)

    def test_asymmetric_covariance_is_rejected(self):
        covariance = np.array([
            [1., 0.5, 0.],
            [0., 0.5, 0.],
            [0., 0., 1.],
        ])
        with pytest.raises(AsymmetricCovarianceError, match='not symmetric'):
            _ = ac.ColorPoint([1., 2., 3.], covariance, name='asymmetric')

    def test_indefinite_covariance_is_rejected_lazily(self):
        covariance = np.array([
            [1., 2., 0.],
            [2., 1., 0.],
            [0., 0., 1.],
        ])
        color = ac.ColorPoint([1., 2., 3.], covariance, name='indefinite')
        with pytest.raises(IndefiniteCovarianceError, match='positive semidefinite'):
            _ = color.error_colors()

    def test_non_finite_covariance_is_rejected(self):
        covariance = np.eye(3)
        covariance[0, 0] = np.nan
        with pytest.raises(NonFiniteCovarianceError, match='non-finite'):
            _ = ac.ColorPoint([1., 2., 3.], covariance, name='non-finite')

        uncertainty = ac.Uncertainty.from_covariance_unchecked(covariance, (3,))
        with pytest.raises(NonFiniteCovarianceError, match='non-finite'):
            _ = uncertainty.principal_axes()

    def test_roundoff_negative_eigenvalue_is_clamped(self):
        covariance = (
            rotation_z(0.2)
            @ np.diag([1., 1., -1e-12])
            @ rotation_z(0.2).T
        )
        color = ac.ColorPoint([1., 2., 3.], covariance)
        colors = color.error_colors()
        assert colors is not None
        assert all(np.all(np.isfinite(c.spectral_dist)) for c in colors)

    def test_roundoff_asymmetry_is_tolerated(self):
        covariance = np.array([
            [0.04, 0.01, 0.00],
            [0.01, 0.09, 0.02],
            [0.00, 0.02, 0.16],
        ])
        covariance[0, 1] += 1e-12
        color = ac.ColorPoint([1., 2., 3.], covariance)
        colors = color.error_colors()
        assert colors is not None
        assert all(np.all(np.isfinite(c.spectral_dist)) for c in colors)
