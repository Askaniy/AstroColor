import warnings
from math import sqrt
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

import astrocolor as ac
from astrocolor.errors import (
    LowOverlapWarning,
    NegativeStandardDeviationError,
    NonFiniteValuesWarning,
    SpectralAxisDimensionError,
    SpectralAxisWarning,
)
from astrocolor.interpolation import interpolate
from astrocolor.resampling import agglomerate, trapezoid_weights

# === Spectral Objects Creation & Properties Tests ===

class TestMonochromaticSpectrum:

    def test_spectrum_int(self):
        spectrum = ac.Spectrum.monochromatic(555)
        np.testing.assert_allclose(spectrum.integrate(), 1.0, rtol=1e-10)
        np.testing.assert_allclose(spectrum.mean_nm(), 555, rtol=1e-10)
        np.testing.assert_allclose(spectrum.spectral_dist, [0., 0.2, 0.], rtol=1e-10)

    def test_spectrum_float(self):
        spectrum = ac.Spectrum.monochromatic(555.5)
        np.testing.assert_allclose(spectrum.integrate(), 1.0, rtol=1e-10)
        np.testing.assert_allclose(spectrum.mean_nm(), 555.5, rtol=1e-10)
        np.testing.assert_allclose(spectrum.spectral_dist, [0., 0.18, 0.02, 0.], rtol=1e-10)

    def test_spectral_cube_int(self):
        cube = ac.SpectralCube.monochromatic(555)
        np.testing.assert_allclose(cube.integrate(), np.ones((1, 1)), rtol=1e-10)
        np.testing.assert_allclose(cube.mean_nm(), 555, rtol=1e-10)

    def test_spectral_cube_float(self):
        cube = ac.SpectralCube.monochromatic(555.5)
        np.testing.assert_allclose(cube.integrate(), np.ones((1, 1)), rtol=1e-10)
        np.testing.assert_allclose(cube.mean_nm(), 555.5, rtol=1e-10)

    def test_intensity_int(self):
        spectrum = ac.Spectrum.monochromatic(555, intensity=np.pi)
        cube = ac.SpectralCube.monochromatic(555, intensity=[[np.pi]])
        np.testing.assert_allclose(spectrum.integrate(), np.pi, rtol=1e-10)
        np.testing.assert_allclose(cube.integrate(), [[np.pi]], rtol=1e-10)

    def test_intensity_float(self):
        spectrum = ac.Spectrum.monochromatic(555.5, intensity=np.pi)
        cube = ac.SpectralCube.monochromatic(555.5, intensity=[[np.pi]])
        np.testing.assert_allclose(spectrum.integrate(), np.pi, rtol=1e-10)
        np.testing.assert_allclose(cube.integrate(), [[np.pi]], rtol=1e-10)

    def test_standard_deviation_matches_the_line_integral(self):
        spectrum = ac.Spectrum.monochromatic(555., intensity=2., standard_deviation=5.)
        np.testing.assert_allclose(spectrum.spectral_dist, [0., 0.4, 0.], rtol=1e-10)
        assert spectrum.standard_deviation is not None
        np.testing.assert_allclose(spectrum.standard_deviation, [0., 1., 0.], rtol=1e-10)
        np.testing.assert_allclose(
            np.sum(spectrum.standard_deviation) * spectrum.nm_step, 5., rtol=1e-10
        )

    def test_fractional_standard_deviation_matches_the_line_integral(self):
        spectrum = ac.Spectrum.monochromatic(555.5, intensity=2., standard_deviation=5.)
        np.testing.assert_allclose(
            spectrum.spectral_dist, [0., 0.36, 0.04, 0.], rtol=1e-10
        )
        assert spectrum.standard_deviation is not None
        np.testing.assert_allclose(
            spectrum.standard_deviation, [0., 0.9, 0.1, 0.], rtol=1e-10
        )
        np.testing.assert_allclose(
            np.sum(spectrum.standard_deviation) * spectrum.nm_step, 5., rtol=1e-10
        )

    def test_standard_deviation_supports_spatial_axes(self):
        intensity = np.array([2., 4.])
        standard_deviation = np.array([5., 10.])
        spectral_set = ac.SpectralSet.monochromatic(555., intensity, standard_deviation)
        np.testing.assert_allclose(
            spectral_set.spectral_dist,
            [[0., 0.], [0.4, 0.8], [0., 0.]],
            rtol=1e-10,
        )
        assert spectral_set.standard_deviation is not None
        np.testing.assert_allclose(
            spectral_set.standard_deviation,
            [[0., 0.], [1., 2.], [0., 0.]],
            rtol=1e-10,
        )

    def test_zero_standard_deviation_is_preserved(self):
        spectrum = ac.Spectrum.monochromatic(555., standard_deviation=0.)
        assert spectrum.standard_deviation is not None
        np.testing.assert_array_equal(spectrum.standard_deviation, [0., 0., 0.])

    def test_negative_standard_deviation_is_rejected(self):
        with pytest.raises(NegativeStandardDeviationError):
            _ = ac.Spectrum.monochromatic(555., standard_deviation=-1.)

    def test_non_finite_standard_deviation_is_replaced(self):
        with pytest.warns(NonFiniteValuesWarning):
            spectrum = ac.Spectrum.monochromatic(555., standard_deviation=np.nan)
        assert spectrum.standard_deviation is not None
        np.testing.assert_array_equal(spectrum.standard_deviation, [0., 0., 0.])

    def test_emission_spectrum_1_line(self):
        nm = [555.5]
        sd = [1.]
        spectrum = ac.Spectrum(nm, sd, is_emission_spectrum=True)
        assert spectrum.spectral_dist[-1] == 0.
        assert spectrum.wavelength_nm[0] == 550
        assert spectrum.wavelength_nm[-1] == 565
        np.testing.assert_allclose(spectrum.integrate(), 1., rtol=1e-10)
        np.testing.assert_allclose(spectrum.spectral_dist, [0., 0.18, 0.02, 0.], rtol=1e-10)

    def test_emission_spectrum_2_lines(self):
        nm = [501, 602]
        sd = [2, 3]
        spectrum = ac.Spectrum(nm, sd, is_emission_spectrum=True)
        assert spectrum.spectral_dist[0] == 0.
        assert spectrum.spectral_dist[-1] == 0.
        assert spectrum.wavelength_nm[0] == 495
        assert spectrum.wavelength_nm[-1] == 610
        np.testing.assert_allclose(spectrum.integrate(), sum(sd), rtol=1e-10)

    def test_emission_spectral_cube(self):
        nm = [501, 602]
        sd = [[[0.5]], [[0.5]]]
        cube = ac.SpectralCube(nm, sd, is_emission_spectrum=True)
        assert cube.wavelength_nm[0] == 495
        assert cube.wavelength_nm[-1] == 610
        np.testing.assert_allclose(cube.integrate(), np.ones((1, 1)), rtol=1e-10)

    def test_emission_does_not_resample_each_line(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fail(*_args: object, **_kwargs: object) -> None:
            raise AssertionError('Emission kernels must be built directly')

        monkeypatch.setattr(ac.Spectrum, 'determine_at_trusted_wavelengths', fail)
        spectrum = ac.Spectrum([501., 602.], [2., 3.], is_emission_spectrum=True)

        np.testing.assert_allclose(spectrum.integrate(), 5., rtol=1e-10)

    def test_emission_matches_sum_of_monochromatic_kernels(self) -> None:
        wavelengths = [501.3, 602.7]
        intensities = [2., 3.]
        spectrum = ac.Spectrum(
            wavelengths, intensities, is_emission_spectrum=True
        )

        combined = np.zeros_like(spectrum.spectral_dist)
        for wavelength, intensity in zip(wavelengths, intensities):
            line = ac.Spectrum.monochromatic(wavelength, intensity)
            combined += line.determine_at_trusted_wavelengths(
                spectrum.wavelength_nm
            ).spectral_dist

        np.testing.assert_allclose(spectrum.spectral_dist, combined, rtol=1e-12)


class TestNarrowSpectrum:

    def test_one_dimensional_narrow_spectrum_uses_all_intervals(self):
        spectrum = ac.Spectrum([400., 400.3, 401.], [1., 2., 3.])
        np.testing.assert_allclose(spectrum.integrate(), 2.2)

    def test_spectral_set_uses_a_common_center(self):
        nm = np.array([400., 400.3, 401.])
        values = np.array([[1., 10.], [2., 20.], [3., 30.]])
        spectral_set = ac.SpectralSet(nm, values)
        expected: npt.NDArray[np.floating] = np.array([2.2, 22.])
        profile = spectral_set.spectral_dist
        assert profile.shape == (4, 2)
        np.testing.assert_allclose(spectral_set.integrate(), expected)
        normalized = profile / expected[np.newaxis, :]
        np.testing.assert_allclose(
            normalized,
            np.broadcast_to(normalized[:, :1], normalized.shape),
        )

    def test_spectral_set_broadcasts_over_the_spatial_axes(self):
        values = np.ones((3, 4))
        spectral_set = ac.SpectralSet([400., 400.3, 401.], values)
        np.testing.assert_allclose(spectral_set.integrate(), np.ones(4))

    def test_spectral_cube_uses_a_common_center(self):
        nm = np.array([400., 400.3, 401.])
        values = np.arange(12., dtype=np.float64).reshape(3, 2, 2)
        cube = ac.SpectralCube(nm, values)
        expected = np.tensordot(np.array([0.15, 0.5, 0.35]), values, axes=(0, 0))
        assert cube.spectral_dist.shape == (4, 2, 2)
        np.testing.assert_allclose(cube.integrate(), expected)
        normalized = cube.spectral_dist / expected[np.newaxis, :, :]
        np.testing.assert_allclose(
            normalized,
            np.broadcast_to(normalized[:, :1, :1], normalized.shape),
        )

    def test_zero_brightness_falls_back_to_midpoint(self):
        spectrum = ac.Spectrum([400., 401.], [0., 0.], [0.1, 0.1])
        np.testing.assert_array_equal(spectrum.wavelength_nm, [395, 400, 405, 410])
        assert spectrum.standard_deviation is not None
        np.testing.assert_allclose(
            spectrum.standard_deviation,
            np.array([0., 0.18, 0.02, 0.]) * sqrt(0.005),
        )
        np.testing.assert_array_equal(spectrum.spectral_dist, [0., 0., 0., 0.])
        assert spectrum.integrate() == 0.

    def test_signed_brightness_does_not_move_the_center_outside(self):
        spectrum = ac.Spectrum([400., 401.], [1., -2.])
        np.testing.assert_array_equal(spectrum.wavelength_nm, [395, 400, 405, 410])
        np.testing.assert_allclose(
            spectrum.spectral_dist,
            [0., -0.08666666666666667, -0.013333333333333334, 0.],
        )
        np.testing.assert_allclose(spectrum.integrate(), -0.5)

    def test_single_on_grid_point_keeps_the_input_sample(self):
        spectrum = ac.Spectrum([500.], [2.])
        np.testing.assert_array_equal(spectrum.wavelength_nm, [500])
        np.testing.assert_allclose(spectrum.spectral_dist, [2.])
        np.testing.assert_allclose(spectrum.integrate(), 10.)

    def test_single_off_grid_point_uses_rectangle_integral(self):
        spectrum = ac.Spectrum([500.1], [2.])
        np.testing.assert_array_equal(spectrum.wavelength_nm, [495, 500, 505, 510])
        np.testing.assert_allclose(spectrum.spectral_dist, [0., 1.96, 0.04, 0.])
        np.testing.assert_allclose(spectrum.integrate(), 10.)

    def test_single_off_grid_point_keeps_spatial_integrals(self):
        spectral_set = ac.SpectralSet([500.1], np.array([[2., 4.]]))
        np.testing.assert_allclose(spectral_set.integrate(), [10., 20.])
        cube = ac.SpectralCube([500.1], np.array([[[2., 4.], [6., 8.]]]))
        np.testing.assert_allclose(cube.integrate(), [[10., 20.], [30., 40.]])

    def test_single_off_grid_point_propagates_uncertainty(self):
        spectrum = ac.Spectrum([500.1], [2.], [0.5])
        assert spectrum.standard_deviation is not None
        np.testing.assert_allclose(
            spectrum.standard_deviation, [0., 0.49, 0.01, 0.], rtol=1e-12
        )
        assert spectrum.uncertainty is not None
        assert spectrum.uncertainty.is_covariance
        covariance = spectrum.uncertainty.covariance_matrix
        assert covariance.shape == (4, 4)
        assert covariance[1, 2] != 0.


class TestDuplicateWavelengths:

    @pytest.mark.parametrize(('nm', 'values', 'expected'), [
        (
            [400., 400., 405., 410., 415., 420.],
            [1., 2., 3., 4., 5., 6.],
            [1.5, 3., 4., 5., 6.],
        ),
        (
            [400., 405., 410., 415., 420., 420.],
            [1., 2., 3., 4., 5., 6.],
            [1., 2., 3., 4., 5.5],
        ),
        (
            [400., 405., 410., 410., 415., 420.],
            [1., 2., 3., 4., 5., 6.],
            [1., 2., 3.5, 5., 6.],
        ),
    ])
    def test_duplicate_groups_are_averaged(
        self,
        nm: list[float],
        values: list[float],
        expected: list[float],
    ) -> None:
        with pytest.warns(SpectralAxisWarning):
            spectrum = ac.Spectrum(nm, values)
        np.testing.assert_array_equal(spectrum.wavelength_nm, [400, 405, 410, 415, 420])
        np.testing.assert_allclose(spectrum.spectral_dist, expected)
        assert np.all(np.isfinite(spectrum.spectral_dist))

    def test_all_duplicates_collapse_to_one_sample(self):
        with pytest.warns(SpectralAxisWarning):
            spectrum = ac.Spectrum([500., 500., 500.], [1., 2., 3.])
        np.testing.assert_array_equal(spectrum.wavelength_nm, [500])
        np.testing.assert_allclose(spectrum.spectral_dist, [2.])
        np.testing.assert_allclose(spectrum.integrate(), 10.)

    def test_emission_duplicates_are_lines_and_their_intensities_are_summed(self):
        with pytest.warns(SpectralAxisWarning, match='summed'):
            duplicate = ac.Spectrum([500., 500.], [1., 2.], is_emission_spectrum=True)
        reference = ac.Spectrum([500.], [3.], is_emission_spectrum=True)

        np.testing.assert_array_equal(duplicate.wavelength_nm, reference.wavelength_nm)
        np.testing.assert_allclose(duplicate.spectral_dist, reference.spectral_dist)
        np.testing.assert_allclose(duplicate.integrate(), 3., rtol=1e-12)

    def test_emission_duplicates_sum_variances_and_covariance(self):
        with pytest.warns(SpectralAxisWarning, match='summed'):
            compact = ac.Spectrum(
                [500., 500.], [1., 2.], [0.1, 0.3], is_emission_spectrum=True
            )
        compact_reference = ac.Spectrum(
            [500.], [3.], [sqrt(0.1**2 + 0.3**2)], is_emission_spectrum=True
        )
        compact_std = compact.standard_deviation
        reference_std = compact_reference.standard_deviation
        assert compact_std is not None
        assert reference_std is not None
        np.testing.assert_allclose(compact_std, reference_std)

        covariance = np.array([
            [0.04, 0.01, 0.02],
            [0.01, 0.09, 0.03],
            [0.02, 0.03, 0.16],
        ])
        merge = np.array([
            [1., 1., 0.],
            [0., 0., 1.],
        ])
        with pytest.warns(SpectralAxisWarning, match='summed'):
            duplicate = ac.Spectrum(
                [500., 500., 600.], [1., 2., 3.], covariance,
                is_emission_spectrum=True,
            )
        reference = ac.Spectrum(
            [500., 600.], [3., 3.], merge @ covariance @ merge.T,
            is_emission_spectrum=True,
        )

        duplicate_covariance = duplicate.covariance_matrix
        reference_covariance = reference.covariance_matrix
        assert duplicate_covariance is not None
        assert reference_covariance is not None
        np.testing.assert_allclose(duplicate_covariance, reference_covariance)

    def test_compact_uncertainty_is_averaged(self):
        with pytest.warns(SpectralAxisWarning):
            spectrum = ac.Spectrum(
                [400., 400., 405., 410.],
                [1., 2., 3., 4.],
                [0.1, 0.3, 0.2, 0.2],
            )
        assert spectrum.standard_deviation is not None
        np.testing.assert_allclose(
            spectrum.standard_deviation,
            [sqrt(0.025), 0.2, 0.2],
        )
        assert spectrum.uncertainty is not None
        assert not spectrum.uncertainty.is_covariance

    def test_full_covariance_is_merged_with_the_same_operator(self):
        covariance = np.array([
            [1., 0.2, 0.1, 0.3],
            [0.2, 4., 0.5, 0.6],
            [0.1, 0.5, 9., 0.7],
            [0.3, 0.6, 0.7, 16.],
        ])
        merge = np.array([
            [0.5, 0.5, 0., 0.],
            [0., 0., 1., 0.],
            [0., 0., 0., 1.],
        ])
        with pytest.warns(SpectralAxisWarning):
            spectrum = ac.Spectrum([400., 400., 405., 410.], [1., 2., 3., 4.], covariance)
        covariance_matrix = spectrum.covariance_matrix
        assert covariance_matrix is not None
        np.testing.assert_allclose(covariance_matrix, merge @ covariance @ merge.T)

    def test_spatial_compact_uncertainty_is_averaged(self):
        with pytest.warns(SpectralAxisWarning):
            spectral_set = ac.SpectralSet(
                [400., 400., 405., 410.],
                np.array([[1., 2.], [2., 4.], [3., 6.], [4., 8.]]),
                np.full((4, 2), 0.1),
            )
        assert spectral_set.standard_deviation is not None
        np.testing.assert_allclose(
            spectral_set.standard_deviation,
            [[sqrt(0.005), sqrt(0.005)], [0.1, 0.1], [0.1, 0.1]],
        )

    def test_spatial_shared_covariance_stays_shared(self):
        covariance = np.array([
            [1., 0.2, 0.1, 0.3],
            [0.2, 4., 0.5, 0.6],
            [0.1, 0.5, 9., 0.7],
            [0.3, 0.6, 0.7, 16.],
        ])
        with pytest.warns(SpectralAxisWarning):
            spectral_set = ac.SpectralSet(
                [400., 400., 405., 410.],
                np.ones((4, 2)),
                covariance,
            )
        assert spectral_set.uncertainty is not None
        covariance_input = spectral_set.uncertainty.covariance_input()
        assert covariance_input.shape == (3, 3)
        merge = np.array([
            [0.5, 0.5, 0., 0.],
            [0., 0., 1., 0.],
            [0., 0., 0., 1.],
        ])
        np.testing.assert_allclose(covariance_input, merge @ covariance @ merge.T)


class TestEmptySpectralAxis:

    def test_empty_spectrum_returns_stub(self):
        with pytest.warns(SpectralAxisWarning, match='No wavelength data'):
            spectrum = ac.Spectrum([], [])
        np.testing.assert_array_equal(spectrum.wavelength_nm, [555])
        np.testing.assert_array_equal(spectrum.spectral_dist, [0.])
        assert spectrum.uncertainty is None

    def test_empty_spectral_set_preserves_spatial_shape(self):
        with pytest.warns(SpectralAxisWarning, match='No wavelength data'):
            spectral_set = ac.SpectralSet([], np.zeros((0, 3)))
        assert spectral_set.spectral_dist.shape == (1, 3)
        np.testing.assert_array_equal(spectral_set.wavelength_nm, [555])
        np.testing.assert_array_equal(spectral_set.spectral_dist, np.zeros((1, 3)))

    def test_empty_spectral_cube_preserves_spatial_shape(self):
        with pytest.warns(SpectralAxisWarning, match='No wavelength data'):
            cube = ac.SpectralCube([], np.zeros((0, 2, 2)))
        assert cube.spectral_dist.shape == (1, 2, 2)
        np.testing.assert_array_equal(cube.wavelength_nm, [555])
        np.testing.assert_array_equal(cube.spectral_dist, np.zeros((1, 2, 2)))

    def test_all_non_finite_wavelengths_preserve_spatial_shape(self):
        with pytest.warns(NonFiniteValuesWarning, match='wavelength'):
            spectral_set = ac.SpectralSet([np.nan, np.nan], np.ones((2, 3)))
        assert spectral_set.spectral_dist.shape == (1, 3)
        np.testing.assert_array_equal(spectral_set.wavelength_nm, [555])
        np.testing.assert_array_equal(spectral_set.spectral_dist, np.zeros((1, 3)))


class TestLargeWavelengths:
    """ The spectral axis is not capped; large wavelengths keep their flux. """

    def test_large_wavelength_is_preserved_after_resampling(self):
        spectrum = ac.Spectrum([4e9 + 1], [1.])
        np.testing.assert_array_equal(
            spectrum.wavelength_nm, [4e9 - 5, 4e9, 4e9 + 5, 4e9 + 10]
        )
        np.testing.assert_allclose(
            spectrum.spectral_dist, [0., 0.8, 0.2, 0.], rtol=1e-6
        )
        np.testing.assert_allclose(spectrum.integrate(), 5.)

    def test_monochromatic_large_wavelength_conserves_intensity(self):
        spectrum = ac.Spectrum.monochromatic(4e9, 1.)
        np.testing.assert_allclose(spectrum.integrate(), 1.)
        assert np.all(np.isfinite(spectrum.spectral_dist))

    def test_filter_large_wavelength_is_zero_edged(self):
        filter_obj = ac.Filter([4e9], [1.])
        assert filter_obj.is_zero_edged()
        np.testing.assert_allclose(filter_obj.integrate(), 1.)

    def test_large_wavelength_conversion_stays_finite(self):
        nm = np.array([4e9, 4e9 + 5, 4e9 + 10])
        sd = np.array([1., 2., 1.])
        spectrum = ac.Spectrum(nm, sd)
        converted = spectrum.convert_from_energy_spectral_density_per_frequency()
        # Convert before squaring: an int64 wavelength square overflows for large values.
        weighted = sd * nm.astype(np.float64)**2
        expected = weighted / (weighted.sum() * spectrum.nm_step)
        np.testing.assert_allclose(converted.spectral_dist, expected)


class TestSpectralAxisValidation:

    def test_wavelength_axis_must_be_one_dimensional(self):
        with pytest.raises(SpectralAxisDimensionError, match='one-dimensional'):
            _ = ac.Spectrum(
                [[500.], [505.], [510.], [515.]],
                np.ones(4),
            )


class TestTrustedWavelengthRequests:

    def test_scalar_request_is_accepted(self):
        spectrum = ac.Spectrum([500., 505., 510.], [1., 2., 3.])
        result = spectrum.determine_at_trusted_wavelengths(np.array(505.))
        np.testing.assert_array_equal(result.wavelength_nm, [500, 505, 510])

    def test_empty_request_is_rejected(self):
        spectrum = ac.Spectrum([500., 505., 510.], [1., 2., 3.])
        with pytest.raises(ValueError, match='at least one'):
            _ = spectrum.determine_at_trusted_wavelengths(np.array([]))


class TestSpectrum:

    def test_spectrum_integrate(
        self,
        sun_calspec: ac.Spectrum,
        sun_tsis1_hsrs: ac.Spectrum,
        vega_calspec: ac.Spectrum,
    ):
        # Nominal total solar irradiance = 1361 W/m², according to IAU 2015 Resolution B3
        # https://en.wikipedia.org/wiki/Solar_constant
        np.testing.assert_allclose(sun_calspec.integrate(), 1326.2373, rtol=0.001)
        np.testing.assert_allclose(sun_tsis1_hsrs.integrate(), 1361.4892, rtol=0.001)
        # Apparent bolometric magnitude zero point = 2.518021002e-8 W/m², according to IAU 2015 Resolution B2
        # https://arxiv.org/abs/1510.06262
        np.testing.assert_allclose(vega_calspec.integrate(), 3.0417e-08, rtol=0.001)


class TestLogLogResampling:
    """ Log-log interpolation/extrapolation and the Martins2018 Model B edge case. """

    # Traced spectrum of Martins2018 Model B for HD 76700 b:
    # eight points with nearly coincident pairs at both ends.
    # Agglomeration merges those pairs before interpolation, so the
    # 390 and 520 nm grid endpoints extrapolate from stable groups
    # instead of from a sub-step segment.
    MODEL_B_NM: npt.NDArray[np.float64] = np.array([
        393.9297335721586, 394.00454685065347, 394.0248663774986,
        426.88257607679196, 427.06441702767916, 466.00302807465806,
        515.4475856283775, 515.4836099335585,
    ])
    MODEL_B_SD: npt.NDArray[np.float64] = np.array([
        0.7219405639805258, 0.7451257503518456, 0.6986346729301893,
        0.6287516809469132, 0.6122131853169979, 0.43944127199144284,
        0.1350937620543198, 0.14984913558412322,
    ])

    def test_model_b_constructor_does_not_amplify_edges(self):
        spectrum = ac.Spectrum(self.MODEL_B_NM, self.MODEL_B_SD, name='HD 76700 b B')
        assert spectrum.wavelength_nm[0] == 390
        assert spectrum.wavelength_nm[-1] == 520
        assert np.all(np.isfinite(spectrum.spectral_dist))
        assert np.all(spectrum.spectral_dist >= 0.)
        assert spectrum.spectral_dist.max() < 0.75

    def test_model_b_visible_extrapolation_stays_physical(self):
        spectrum = ac.Spectrum(self.MODEL_B_NM, self.MODEL_B_SD, name='HD 76700 b B')
        wide = ac.get_spectrometry(
            spectrum, ac.visible_range, clip=True, overlap='extrapolate'
        )
        values = wide.spectral_dist
        nm = wide.wavelength_nm
        assert np.all(np.isfinite(values))
        assert np.all(values >= 0.)
        assert values.max() < 0.85
        assert values[nm == 520] < 0.2
        assert values[nm == 555] < 0.1
        assert values[nm == 780] < 0.01

    def test_log_log_resampling_preserves_a_power_law(self):
        nm = np.array([400., 450., 500., 550., 600.])
        values = (nm / 500.) ** -4
        spectrum = ac.Spectrum(nm, values)
        np.testing.assert_allclose(
            spectrum.spectral_dist,
            (spectrum.wavelength_nm / 500.) ** -4,
            rtol=1e-12,
        )
        wide = ac.get_spectrometry(
            spectrum, np.arange(380., 781., 5.), clip=True, overlap='extrapolate'
        )
        np.testing.assert_allclose(
            wide.spectral_dist,
            (wide.wavelength_nm / 500.) ** -4,
            rtol=1e-10,
        )

    def test_log_log_jacobian_matches_finite_difference(self):
        nm = np.array([400., 500.])
        values = np.array([1., 100.])
        std = np.array([0.01, 0.01])
        spectrum = ac.Spectrum(nm, values, std)
        index = list(spectrum.wavelength_nm).index(450)
        step = 1e-6
        jacobian: list[float] = []
        for position in range(2):
            plus = values.copy()
            minus = values.copy()
            plus[position] += step
            minus[position] -= step
            jacobian.append(float(
                (interpolate(nm, plus, np.array([450.]))[0]  # pyright: ignore[reportAny]
                 - interpolate(nm, minus, np.array([450.]))[0]) / (2 * step)
            ))
        expected = float(np.sqrt(sum((j * std[0])**2 for j in jacobian)))  # pyright: ignore[reportAny]
        assert spectrum.standard_deviation is not None
        assert spectrum.standard_deviation[index] == pytest.approx(expected, rel=1e-9)
        assert spectrum.uncertainty is not None
        assert spectrum.uncertainty.is_covariance

    def test_non_positive_values_use_the_linear_fallback(self):
        nm = np.array([400., 500.])
        value = interpolate(nm, np.array([-1., 1.]), np.array([450.]))
        np.testing.assert_allclose(value, [0.])

    def test_bad_pair_straddling_a_grid_node_does_not_amplify_the_tail(self):
        nm = np.array([
            400., 410., 420., 430., 440., 450., 460.,
            470., 480., 490., 500., 510., 514.999, 515.001,
        ])
        values = np.ones(nm.size)
        values[-1] = 3.
        spectrum = ac.Spectrum(nm, values)
        assert spectrum.wavelength_nm[-1] == 515
        wide = ac.get_spectrometry(
            spectrum, ac.visible_range, clip=True, overlap='extrapolate'
        )
        assert np.all(np.isfinite(wide.spectral_dist))
        assert wide.spectral_dist.max() < 2.
        index_780 = list(wide.wavelength_nm).index(780)
        at_780 = float(wide.spectral_dist[index_780])  # pyright: ignore[reportAny]
        assert at_780 < 1.1

    def test_valid_edge_data_are_not_discarded(self):
        spectrum = ac.Spectrum([400.1, 500.1], [1., 2.])
        assert spectrum.wavelength_nm[0] == 400
        assert spectrum.wavelength_nm[-1] == 505
        with warnings.catch_warnings():
            warnings.simplefilter('error', LowOverlapWarning)
            result = ac.get_spectrometry(spectrum, [400, 500])
        assert result.wavelength_nm[0] == 400


class TestOnGridShortcuts:
    """ Linear shortcuts for spectra sampled on multiples of 5 nm. """

    def test_hamster_10nm_grid_uses_linear_midpoints(self):
        nm = np.array([400., 410., 420., 430.])
        values = np.array([1., 4., 16., 64.])

        spectrum = ac.Spectrum(nm, values)

        np.testing.assert_array_equal(spectrum.wavelength_nm, np.arange(400, 431, 5))
        np.testing.assert_allclose(
            spectrum.spectral_dist,
            [1., 2.5, 4., 10., 16., 40., 64.],
        )

    def test_hamster_grid_supports_spatial_axes(self):
        nm = np.array([400., 410., 420.])
        values = np.array([[1., 10.], [3., 30.], [6., 60.]])

        spectral_set = ac.SpectralSet(nm, values)

        np.testing.assert_allclose(
            spectral_set.spectral_dist,
            [[1., 10.], [2., 20.], [3., 30.], [4.5, 45.], [6., 60.]],
        )

    def test_hamster_grid_propagates_uncertainty_linearly(self):
        nm = np.array([400., 410., 420.])
        values = np.array([1., 3., 6.])
        std = np.array([0.1, 0.2, 0.3])

        spectrum = ac.Spectrum(nm, values, std)

        operator = np.array([
            [1., 0., 0.],
            [0.5, 0.5, 0.],
            [0., 1., 0.],
            [0., 0.5, 0.5],
            [0., 0., 1.],
        ])
        expected_covariance = operator @ np.diag(std**2) @ operator.T
        assert spectrum.covariance_matrix is not None
        np.testing.assert_allclose(spectrum.covariance_matrix, expected_covariance)

    def test_hamster_shortcut_requires_aligned_start(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(*_args: object, **_kwargs: object) -> None:
            raise AssertionError('HAMSTER shortcut requires 5 nm alignment')

        monkeypatch.setattr(ac.Spectrum, '_resample_hamster', fail)
        spectrum = ac.Spectrum([401., 411., 421.], [1., 4., 16.])

        assert spectrum.wavelength_nm[0] == 400
        assert spectrum.wavelength_nm[-1] == 425

    def test_muse_gapped_grid_fills_each_gap_linearly(self):
        nm = np.array([400., 405., 410., 420., 435., 440.])
        values = np.array([0., 1., 2., 8., 23., 24.])

        spectrum = ac.Spectrum(nm, values)

        np.testing.assert_array_equal(spectrum.wavelength_nm, np.arange(400, 441, 5))
        np.testing.assert_allclose(
            spectrum.spectral_dist,
            [0., 1., 2., 5., 8., 13., 18., 23., 24.],
        )

    def test_muse_shortcut_requires_all_points_on_grid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(*_args: object, **_kwargs: object) -> None:
            raise AssertionError('MUSE shortcut requires 5 nm aligned points')

        monkeypatch.setattr(ac.Spectrum, '_resample_on_grid_gaps', fail)
        spectrum = ac.Spectrum([400., 405., 410., 420., 430.5], [1., 2., 3., 4., 5.])

        assert spectrum.wavelength_nm[0] == 400
        assert spectrum.wavelength_nm[-1] == 435

    def test_muse_gapped_grid_propagates_uncertainty_linearly(self):
        nm = np.array([400., 405., 415., 420.])
        values = np.array([1., 2., 4., 5.])
        std = np.array([0.1, 0.2, 0.4, 0.5])

        spectrum = ac.Spectrum(nm, values, std)

        operator = np.array([
            [1., 0., 0., 0.],
            [0., 1., 0., 0.],
            [0., 0.5, 0.5, 0.],
            [0., 0., 1., 0.],
            [0., 0., 0., 1.],
        ])
        expected_covariance = operator @ np.diag(std**2) @ operator.T
        assert spectrum.covariance_matrix is not None
        np.testing.assert_allclose(spectrum.covariance_matrix, expected_covariance)


class TestAgglomeration:
    """ Weighted merging of short spectral segments. """

    def test_merge_preserves_mass_and_wavelength_moment(self):
        nm = np.array([400., 410., 420., 450., 499.9, 500., 500.1, 510., 520.])
        values = np.array([1.5625, 1.352, 1.131, 1.004, 1.001, 3., 0.999, 1., 0.9])
        result = agglomerate(nm, values, 2.5)
        matrix = result.merge_matrix
        assert matrix is not None
        np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1.)
        np.testing.assert_allclose(matrix @ values, result.spectral_dist)
        assert matrix.nnz == nm.size
        assert np.all(np.diff(result.wavelength_nm) >= 2.5) or result.wavelength_nm.size == 2
        original_weights = trapezoid_weights(nm)
        np.testing.assert_allclose(
            np.sum(result.group_mass * result.spectral_dist),
            np.sum(original_weights * values),
        )
        np.testing.assert_allclose(
            np.sum(result.group_mass * result.wavelength_nm),
            np.sum(original_weights * nm),
        )

    def test_stale_heap_entries_are_ignored(self):
        nm = np.array([0., 2.45, 2.55, 102.55])
        values = np.ones(nm.size)
        result = agglomerate(nm, values, 2.5)
        assert result.wavelength_nm.size == 3
        weights = trapezoid_weights(nm)
        expected_centroid = float(cast(
            float,
            (weights[1] * nm[1] + weights[2] * nm[2])
            / (weights[1] + weights[2]),
        ))
        np.testing.assert_allclose(
            result.wavelength_nm,
            [nm[0], expected_centroid, nm[-1]],
        )

    def test_clean_grid_is_returned_unchanged(self):
        nm = np.array([400., 450., 500., 550.])
        values = np.array([1., 2., 3., 4.])
        result = agglomerate(nm, values, 2.5)
        assert result.merge_matrix is None
        np.testing.assert_array_equal(result.wavelength_nm, nm)
        np.testing.assert_array_equal(result.spectral_dist, values)

    def test_clean_grid_aliases_input_brightness(self):
        """ The no-merge fast path intentionally returns a view of y. """
        nm = np.array([400., 450., 500., 550.])
        values = np.array([1., 2., 3., 4.])
        result = agglomerate(nm, values, 2.5)
        assert np.shares_memory(result.spectral_dist, values)

    def test_interior_short_pair_does_not_amplify(self):
        nm = np.array([
            400., 410., 420., 430., 440., 450.,
            470., 499.9, 500., 500.1, 510., 520.,
        ])
        values = np.ones(nm.size)
        values[8] = 3.
        spectrum = ac.Spectrum(nm, values)
        at_500 = float(spectrum.spectral_dist[list(spectrum.wavelength_nm).index(500)])  # pyright: ignore[reportAny]
        assert at_500 < 1.1
        assert spectrum.spectral_dist.max() < 1.1

    def test_merged_uncertainty_matches_finite_difference(self):
        nm = np.array([
            400., 410., 420., 430., 440., 450.,
            470., 499.9, 500., 500.1, 510., 520.,
        ])
        values = np.ones(nm.size)
        values[8] = 3.
        std = np.full(nm.size, 0.01)
        spectrum = ac.Spectrum(nm, values, std)
        target = 505
        index = list(spectrum.wavelength_nm).index(target)
        step = 1e-6
        jacobian = np.empty(nm.size)
        for column in range(nm.size):
            plus = values.copy()
            minus = values.copy()
            plus[column] += step
            minus[column] -= step
            plus_spectrum = ac.Spectrum(nm, plus)
            minus_spectrum = ac.Spectrum(nm, minus)
            plus_index = list(plus_spectrum.wavelength_nm).index(target)
            minus_index = list(minus_spectrum.wavelength_nm).index(target)
            jacobian[column] = (
                plus_spectrum.spectral_dist[plus_index]
                - minus_spectrum.spectral_dist[minus_index]
            ) / (2 * step)
        expected = float(np.sqrt(np.sum((jacobian * std) ** 2)))  # pyright: ignore[reportAny]
        assert spectrum.standard_deviation is not None
        actual = float(spectrum.standard_deviation[index])  # pyright: ignore[reportAny]
        assert actual == pytest.approx(expected, rel=1e-8)

    def test_spatial_uncertainty_keeps_shape(self):
        nm = np.array([400., 450., 499.9, 500., 500.1, 550., 600.])
        values = np.repeat((nm / 500.) ** -2, 2).reshape(nm.size, 2)
        std = np.full(values.shape, 0.01)
        spectrum = ac.SpectralSet(nm, values, std)
        assert spectrum.spectral_dist.shape[1] == 2
        assert spectrum.standard_deviation is not None
        assert spectrum.standard_deviation.shape == spectrum.spectral_dist.shape
        assert np.all(np.isfinite(spectrum.standard_deviation))
        with ac.Config.override(ignore_uncertainty_for_cubes=False):
            cube_values = np.repeat(values[:, :, np.newaxis], 2, axis=2)
            cube_std = np.full(cube_values.shape, 0.01)
            cube = ac.SpectralCube(nm, cube_values, cube_std)
        assert cube.spectral_dist.shape[1:] == (2, 2)
        assert cube.standard_deviation is not None
        assert cube.standard_deviation.shape == cube.spectral_dist.shape
        assert np.all(np.isfinite(cube.standard_deviation))


class TestNonFiniteValues:

    def test_non_finite_spectral_dist_is_removed(self):
        nm = np.arange(500., 521., 5.)
        sd = np.arange(1., nm.size + 1.)
        std = np.full(nm.size, 0.1)
        sd[[0, -1]] = [np.nan, -np.inf]
        std[[0, -1]] = 9.

        with pytest.warns(NonFiniteValuesWarning, match='spectral_dist.*removed'):
            spectrum = ac.Spectrum(nm, sd, std, name='test')

        np.testing.assert_array_equal(spectrum.wavelength_nm, nm[1:-1])
        np.testing.assert_allclose(spectrum.spectral_dist, [2., 3., 4.])
        assert spectrum.standard_deviation is not None
        np.testing.assert_allclose(spectrum.standard_deviation, 0.1)

    def test_non_finite_interior_point_is_not_replaced_with_zero(self):
        with pytest.warns(NonFiniteValuesWarning, match='spectral_dist.*removed'):
            spectrum = ac.Spectrum([500, 505, 510, 515], [1., np.nan, 3., 4.])

        np.testing.assert_allclose(spectrum.spectral_dist, [1., 2., 3., 4.])

    def test_all_non_finite_spectral_dist_creates_stub(self):
        with pytest.warns(NonFiniteValuesWarning, match='spectral_dist.*removed'):
            spectrum = ac.Spectrum([500, 505], [np.nan, np.inf], name='test')

        np.testing.assert_array_equal(spectrum.wavelength_nm, [555])
        np.testing.assert_array_equal(spectrum.spectral_dist, [0.])

    def test_fully_non_finite_spectral_set_slice_is_removed(self):
        nm = np.arange(500., 521., 5.)
        values = np.arange(1., 16., dtype=float).reshape(5, 3)
        values[-1, :] = np.nan

        with pytest.warns(NonFiniteValuesWarning, match='spectral_dist.*removed'):
            spectral_set = ac.SpectralSet(nm, values, name='test')

        np.testing.assert_array_equal(spectral_set.wavelength_nm, nm[:-1])
        np.testing.assert_allclose(spectral_set.spectral_dist, values[:-1])

    def test_partially_non_finite_spectral_set_values_are_replaced(self):
        nm = np.arange(500., 516., 5.)
        values = np.ones((4, 3))
        values[1, 0] = np.nan
        values[2, :2] = [np.inf, -np.inf]
        expected = np.where(np.isfinite(values), values, 0.)

        with pytest.warns(NonFiniteValuesWarning, match='spectral_dist.*replaced with zeros'):
            spectral_set = ac.SpectralSet(nm, values, name='test')

        assert spectral_set.wavelength_nm.size == 4
        np.testing.assert_array_equal(spectral_set.spectral_dist, expected)

    def test_non_finite_spectral_cube_keeps_shape_and_orientation(self):
        nm = np.arange(500., 526., 5.)
        values = np.arange(1., 25., dtype=float).reshape(6, 2, 2)
        values[0, :, :] = np.inf
        values[3, 1, 0] = np.nan
        expected = values[1:].copy()
        expected[2, 1, 0] = 0.

        with pytest.warns(NonFiniteValuesWarning, match='spectral_dist.*removed') as record:
            cube = ac.SpectralCube(nm, values, name='test')

        assert len(record) == 1
        assert 'replaced with zeros' in str(record[0].message)
        assert cube.spectral_dist.shape == (5, 2, 2)
        np.testing.assert_array_equal(cube.wavelength_nm, nm[1:])
        np.testing.assert_array_equal(cube.spectral_dist, expected)

    def test_all_non_finite_spectral_set_slices_create_stub(self):
        with pytest.warns(NonFiniteValuesWarning, match='spectral_dist.*removed'):
            spectral_set = ac.SpectralSet([500, 505], np.full((2, 3), np.nan))

        assert spectral_set.spectral_dist.shape == (1, 3)
        np.testing.assert_array_equal(spectral_set.wavelength_nm, [555])
        np.testing.assert_array_equal(spectral_set.spectral_dist, np.zeros((1, 3)))

    def test_non_finite_wavelengths_are_removed(self):
        nm = np.array([500., np.nan, 510., np.inf, 520.])
        sd = np.array([1., 2., 3., 4., 5.])
        std = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

        with pytest.warns(NonFiniteValuesWarning, match='wavelength'):
            spectrum = ac.Spectrum(nm, sd, std, name='test')

        assert np.all(np.isfinite(spectrum.wavelength_nm))
        np.testing.assert_allclose(spectrum.spectral_dist[spectrum.wavelength_nm == 510], 3.)
        assert spectrum.standard_deviation is not None
        np.testing.assert_allclose(spectrum.standard_deviation[spectrum.wavelength_nm == 510], 0.3)

    def test_all_non_finite_wavelengths_create_a_stub(self):
        with pytest.warns(NonFiniteValuesWarning, match='wavelength'):
            spectrum = ac.Spectrum([np.nan, np.inf], [1., 2.], name='test')

        np.testing.assert_array_equal(spectrum.wavelength_nm, [555])
        np.testing.assert_array_equal(spectrum.spectral_dist, [0.])

    def test_non_finite_photospectral_dist_is_replaced_with_zero(self, ubv_filterset: ac.FilterSet):
        with pytest.warns(NonFiniteValuesWarning, match='spectral_dist'):
            spectrum = ac.Photospectrum(ubv_filterset, [1., np.nan, np.inf], name='test')

        np.testing.assert_array_equal(spectrum.spectral_dist, [1., 0., 0.])

    def test_non_finite_monochromatic_intensity_is_replaced_with_zero(self):
        with pytest.warns(NonFiniteValuesWarning, match='intensity'):
            spectrum = ac.Spectrum.monochromatic(555., intensity=np.inf)

        np.testing.assert_array_equal(spectrum.spectral_dist, [0., 0., 0.])

    @pytest.mark.parametrize('non_finite', [np.nan, np.inf, -np.inf])
    def test_non_finite_standard_deviation_is_replaced_with_zero(self, non_finite: float):
        nm = np.arange(500., 601., 5.)
        std = np.full(nm.size, 0.1)
        std[3] = non_finite

        with pytest.warns(NonFiniteValuesWarning, match='standard deviation'):
            spectrum = ac.Spectrum(nm, np.ones(nm.size), std, name='test')

        assert spectrum.standard_deviation is not None
        np.testing.assert_allclose(cast(float, spectrum.standard_deviation[3]), 0.)
        np.testing.assert_allclose(np.delete(spectrum.standard_deviation, 3), 0.1)
        assert spectrum.covariance_matrix is not None
        assert np.all(np.isfinite(spectrum.covariance_matrix))


class TestSpectralAxisWarnings:
    """ Non-monotonic and duplicate wavelengths used to be repaired silently. """

    def test_unsorted_wavelengths_warn_and_are_sorted(self):
        with pytest.warns(SpectralAxisWarning, match='not strictly increasing'):
            spectrum = ac.Spectrum([510, 500, 505], [3., 1., 2.], name='unsorted')

        np.testing.assert_array_equal(spectrum.wavelength_nm, [500, 505, 510])
        np.testing.assert_allclose(spectrum.spectral_dist, [1., 2., 3.])

    def test_duplicate_wavelengths_warn(self):
        with pytest.warns(SpectralAxisWarning, match='Duplicate wavelengths.*averaged'):
            _ = ac.Spectrum([500, 500, 505], [1., 2., 3.], name='duplicate')

    def test_sorted_spectrum_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error', SpectralAxisWarning)
            _ = ac.Spectrum([500, 505, 510], [1., 2., 3.], name='sorted')


class TestZeroEdged:
    """ The non-mutating edge helper must leave 2D and 3D sources untouched. """

    def test_spectral_set_zero_edged_does_not_mutate_source(self):
        nm = np.arange(500, 511, 5)
        values = np.ones((nm.size, 3))
        spectral_set = ac.SpectralSet(nm, values)

        result = spectral_set.zero_edged()

        assert spectral_set.spectral_size == nm.size
        assert not spectral_set.is_zero_edged()
        assert result.spectral_size == nm.size + 2
        assert result.is_zero_edged()
        np.testing.assert_array_equal(spectral_set.spectral_dist, values)

    def test_spectral_cube_zero_edged_does_not_mutate_source(self):
        nm = np.arange(500, 511, 5)
        values = np.ones((nm.size, 3, 2))
        cube = ac.SpectralCube(nm, values)

        result = cube.zero_edged()

        assert cube.spectral_size == nm.size
        assert not cube.is_zero_edged()
        assert result.spectral_size == nm.size + 2
        assert result.is_zero_edged()
        np.testing.assert_array_equal(cube.spectral_dist, values)

    def test_single_point_spectrum_gets_two_zero_edges(self):
        spectrum = ac.Spectrum([500.], [1.])

        result = spectrum.zero_edged()

        np.testing.assert_array_equal(result.wavelength_nm, [495, 500, 505])
        np.testing.assert_allclose(result.spectral_dist, [0., 1., 0.])
        assert result.is_zero_edged()
        assert spectrum.spectral_size == 1

    def test_single_point_spectral_set_gets_two_zero_edges(self):
        values = np.array([[1., 2.]])
        spectral_set = ac.SpectralSet([500.], values)

        result = spectral_set.zero_edged()

        np.testing.assert_array_equal(result.wavelength_nm, [495, 500, 505])
        np.testing.assert_array_equal(
            result.spectral_dist,
            np.array([[0., 0.], [1., 2.], [0., 0.]]),
        )
        assert result.is_zero_edged()
        np.testing.assert_array_equal(spectral_set.spectral_dist, values)

    def test_single_point_spectral_cube_gets_two_zero_edges(self):
        values = np.array([[[1., 2.], [3., 4.]]])
        cube = ac.SpectralCube([500.], values)

        result = cube.zero_edged()

        assert result.spectral_dist.shape == (3, 2, 2)
        middle = cast(npt.NDArray[np.floating], result.spectral_dist[1])
        expected_middle = cast(npt.NDArray[np.floating], values[0])
        np.testing.assert_array_equal(middle, expected_middle)
        assert result.is_zero_edged()
        np.testing.assert_array_equal(cube.spectral_dist, values)

    def test_single_point_zero_edged_preserves_uncertainty(self):
        spectrum = ac.Spectrum([500.], [1.], [0.1])

        result = spectrum.zero_edged()

        assert result.standard_deviation is not None
        np.testing.assert_allclose(result.standard_deviation, [0., 0.1, 0.])
        covariance = result.covariance_matrix
        assert covariance is not None
        assert covariance.shape == (3, 3)
        assert result.is_zero_edged()


class TestHashing:

    def test_hash_is_consistent_with_equality(self):
        integer_spectrum = ac.Spectrum([500, 505, 510], [1., 2., 3.], name='first')
        float_spectrum = ac.Spectrum(
            np.array([500., 505., 510.]),
            np.array([1., 2., 3.]),
            name='second',
        )

        assert integer_spectrum == float_spectrum
        assert hash(integer_spectrum) == hash(float_spectrum)
        assert len({integer_spectrum, float_spectrum}) == 1
        assert {integer_spectrum: 'value'}[float_spectrum] == 'value'

    def test_signed_zero_hashes_like_zero(self):
        positive = ac.Spectrum([500, 505, 510], [0., 1., 2.])
        negative = ac.Spectrum([500, 505, 510], [-0., 1., 2.])

        assert positive == negative
        assert hash(positive) == hash(negative)

    def test_standard_spectra_are_hashable_and_distinct(self):
        references = {
            ac.get_standard_spectrum('Sun', 'CALSPEC'): 'Sun [CALSPEC]',
            ac.get_standard_spectrum('Sun', 'TSIS-1 HSRS'): 'Sun [TSIS-1 HSRS]',
            ac.get_standard_spectrum('Vega', 'CALSPEC'): 'Vega [CALSPEC]',
        }

        assert len(references) == 3
        for spectrum, name in references.items():
            assert spectrum.name == name

    def test_photospectral_objects_hash_by_filter_grid_and_values(
        self,
        ubv_filterset: ac.FilterSet,
    ):
        first = ac.PhotospectralSet(
            ubv_filterset,
            [[1., 2.], [3., 4.], [5., 6.]],
            name='first',
        )
        second = ac.PhotospectralSet(
            ubv_filterset,
            [[1., 2.], [3., 4.], [5., 6.]],
            name='second',
        )

        assert first == second
        assert hash(first) == hash(second)
        assert {first: 'photometry'}[second] == 'photometry'

        other_grid = ac.FilterSet.get('SLOAN/SDSS.g', 'SLOAN/SDSS.r')
        assert first != ac.Photospectrum(other_grid, [1., 2.])


class TestDenseNonUniformBinning:

    def test_dense_grid_does_not_build_the_dense_operator(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from astrocolor import resampling

        def fail(*_args: object, **_kwargs: object) -> None:
            raise AssertionError('The dense binning operator must not be built')

        monkeypatch.setattr(resampling, 'spectral_binning_matrix', fail)
        nm = np.linspace(300., 3000., 30055)

        spectrum = ac.Spectrum(nm, np.ones_like(nm))

        assert spectrum.wavelength_nm.size == 539
        assert spectrum.wavelength_nm[0] == 305
        assert spectrum.wavelength_nm[-1] == 2995
        np.testing.assert_allclose(spectrum.spectral_dist, 1.)

    def test_dense_grid_with_uncertainty_uses_sparse_operator(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from astrocolor import resampling

        def fail(*_args: object, **_kwargs: object) -> None:
            raise AssertionError('The dense binning operator must not be built')

        monkeypatch.setattr(resampling, 'spectral_binning_matrix', fail)
        nm = np.linspace(300., 3000., 30055)
        std = np.full(nm.size, 0.1)

        spectrum = ac.Spectrum(nm, np.ones_like(nm), std)

        assert spectrum.covariance_matrix is not None
        assert spectrum.covariance_matrix.shape == (539, 539)
        assert np.all(np.isfinite(spectrum.covariance_matrix))

    def test_dense_values_do_not_depend_on_uncertainty(self):
        nm = np.concatenate((np.arange(400., 450., 1.), np.arange(500., 550., 1.)))
        values = (nm / 500.) ** -4
        without_uncertainty = ac.Spectrum(nm, values)
        with_uncertainty = ac.Spectrum(nm, values, np.full(nm.size, 0.1))

        np.testing.assert_array_equal(
            with_uncertainty.wavelength_nm,
            without_uncertainty.wavelength_nm,
        )
        np.testing.assert_allclose(
            with_uncertainty.spectral_dist,
            without_uncertainty.spectral_dist,
            rtol=1e-12,
            atol=1e-12,
        )
        assert with_uncertainty.standard_deviation is not None
        assert np.all(with_uncertainty.standard_deviation >= 0.)

    def test_dense_values_match_on_random_gapped_grids(self):
        rng = np.random.default_rng(12)
        for _ in range(3):
            nm = np.concatenate((
                np.sort(rng.uniform(400., 500., 150)),
                np.sort(rng.uniform(560., 700., 150)),
            ))
            values = rng.uniform(0.1, 2., nm.size)

            without_uncertainty = ac.Spectrum(nm, values)
            with_uncertainty = ac.Spectrum(
                nm, values, np.full(nm.size, 0.05)
            )

            np.testing.assert_allclose(
                with_uncertainty.spectral_dist,
                without_uncertainty.spectral_dist,
                rtol=1e-12,
                atol=1e-12,
            )

    def test_dense_grid_with_gaps_is_binned_exactly(self):
        nm = np.array([500., 502., 510., 512., 520., 522., 530., 532., 540., 542.])
        spectrum = ac.Spectrum(nm, nm / 100.)

        expected_nm = np.arange(505, 545, 5)
        np.testing.assert_array_equal(spectrum.wavelength_nm, expected_nm)
        expected_dist = expected_nm / 100.
        expected_dist[-1] = 539.75 / 100.
        np.testing.assert_allclose(spectrum.spectral_dist, expected_dist)

    @pytest.mark.parametrize(('start', 'end', 'expected'), [
        pytest.param(402.6, 447.4, np.arange(405, 450, 5), id='zero coverage'),
        pytest.param(400.1, 449.9, np.arange(405, 450, 5), id='below half coverage'),
        pytest.param(400., 450., np.arange(405, 450, 5), id='exact half coverage'),
        pytest.param(399.9, 505.1, np.arange(400, 510, 5), id='partial edges kept'),
        pytest.param(397.5, 452.5, np.arange(400, 455, 5), id='full coverage'),
        pytest.param(475.04, 935.16, np.arange(480, 940, 5), id='TRAPPIST-1'),
        pytest.param(474.975, 934.975, np.arange(475, 935, 5), id='Neptune'),
    ])
    def test_dense_edge_bins_require_more_than_half_coverage(
        self,
        start: float,
        end: float,
        expected: npt.NDArray[np.integer],
    ) -> None:
        nm = np.linspace(start, end, 4000)
        spectrum = ac.Spectrum(nm, np.ones_like(nm))

        np.testing.assert_array_equal(spectrum.wavelength_nm, expected)

    def test_dense_partial_edge_bins_are_normalized_by_covered_width(self):
        nm = np.linspace(399.9, 505.1, 800)
        std = np.full(nm.size, 0.3)
        spectrum = ac.Spectrum(nm, nm)
        with_uncertainty = ac.Spectrum(nm, nm, std)

        assert spectrum.wavelength_nm[0] == 400
        assert spectrum.wavelength_nm[-1] == 505
        np.testing.assert_allclose(cast(float, spectrum.spectral_dist[0]), 401.2)
        np.testing.assert_allclose(cast(float, spectrum.spectral_dist[-1]), 503.8)
        np.testing.assert_allclose(
            with_uncertainty.wavelength_nm, spectrum.wavelength_nm
        )
        np.testing.assert_allclose(
            with_uncertainty.spectral_dist, spectrum.spectral_dist
        )
        assert with_uncertainty.standard_deviation is not None
        assert np.all(np.isfinite(with_uncertainty.standard_deviation))
        assert np.all(with_uncertainty.standard_deviation > 0.)

    def test_dense_edge_bins_fully_covered_keep_plain_average(self):
        nm = np.linspace(402., 502.6, 800)
        spectrum = ac.Spectrum(nm, nm)

        assert spectrum.wavelength_nm[0] == 405
        assert spectrum.wavelength_nm[-1] == 500
        np.testing.assert_allclose(spectrum.spectral_dist, spectrum.wavelength_nm)

    def test_dense_grid_with_gaps_supports_sets_and_cubes(self):
        nm = np.array([500., 502., 510., 512., 520., 522., 530., 532., 540., 542.])
        values = nm / 100.
        spectrum = ac.Spectrum(nm, values)

        set_values = np.repeat(values[:, np.newaxis], 2, axis=1)
        spectral_set = ac.SpectralSet(nm, set_values)
        np.testing.assert_allclose(
            spectral_set.spectral_dist,
            np.repeat(spectrum.spectral_dist[:, np.newaxis], 2, axis=1),
        )

        cube_values = np.repeat(set_values[:, :, np.newaxis], 2, axis=2)
        with ac.Config.override(ignore_uncertainty_for_cubes=False):
            cube = ac.SpectralCube(nm, cube_values)
        np.testing.assert_allclose(
            cube.spectral_dist,
            np.broadcast_to(
                spectrum.spectral_dist[:, np.newaxis, np.newaxis],
                (spectrum.spectral_size, 2, 2),
            ),
        )


def test_loose_set_and_cube_with_empty_spatial_axis_and_shared_covariance():
    """ Empty spatial axes survive loose resampling with shared covariance. """
    nm = np.array([400., 420., 499.9, 500., 500.1, 530., 580., 640., 700.])
    covariance = np.eye(nm.size)

    spectral_set = ac.SpectralSet(nm, np.empty((nm.size, 0)), covariance)
    assert spectral_set.spectral_dist.shape[1:] == (0,)
    assert spectral_set.wavelength_nm.size > 0
    assert spectral_set.uncertainty is not None
    assert spectral_set.uncertainty.covariance_input().shape[2:] == (0,)

    with ac.Config.override(ignore_uncertainty_for_cubes=False):
        cube = ac.SpectralCube(nm, np.empty((nm.size, 0, 0)), covariance)
    assert cube.spectral_dist.shape[1:] == (0, 0)
    assert cube.wavelength_nm.size > 0
    assert cube.uncertainty is not None
    assert cube.uncertainty.covariance_input().shape[2:] == (0, 0)


def test_photon_conversion_keeps_square_spectral_set_per_spectrum():
    """ Wavelength division must follow the spectral axis when spatial size matches it. """
    nm = np.array([400., 405., 410., 415.])
    values = np.arange(1., 17.).reshape(4, 4)
    spectral_set = ac.SpectralSet(nm, values)
    converted = spectral_set.convert_from_photon_spectral_density()
    expected = ac.SpectralSet(nm, values / nm[:, np.newaxis]).normalized()
    np.testing.assert_allclose(converted.spectral_dist, expected.spectral_dist)
