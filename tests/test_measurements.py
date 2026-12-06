"""
Tests for spectrometry, photometry, scaling and the overlap policy.
"""

import warnings
from typing import assert_type, cast

import numpy as np
import numpy.typing as npt
import pytest

import astrocolor as ac
from astrocolor.errors import (
    InsufficientOverlapError,
    LowOverlapWarning,
    NegativeStandardDeviationError,
)
from astrocolor.measurements import OverlapPolicy
from astrocolor.spectral_objects import SpectralObject

_INVALID_OVERLAP: str = 'ignore'

# Vega zero points through Bessell UBVRI from the SVO Filter Profile Service.
# These are external reference values, not AstroColor output: do not replace
# them with the values produced by the test.
SVO_FPS_VEGA_UBVRI_ZERO_POINTS: npt.NDArray[np.float64] = np.array([
    3.96526e-11, 6.13268e-11, 3.62708e-11, 2.17037e-11, 1.12588e-11,
])


def _overlap_warnings(
    caught: list[warnings.WarningMessage],
) -> list[warnings.WarningMessage]:
    return [item for item in caught if issubclass(item.category, LowOverlapWarning)]


def _spectrum(lo: float, hi: float, power: float = 0.0) -> ac.Spectrum:
    nm = np.arange(lo, hi + 1, 5, dtype=float)
    return ac.Spectrum(nm, (nm / 500.) ** power)


def _box(lo: float, hi: float, name: str = 'box') -> ac.Filter:
    nm = np.arange(400, 801, 5, dtype=float)
    profile = ((nm >= lo) & (nm <= hi)).astype(float)
    return ac.Filter(nm, profile, name=name)


def _far_filter() -> ac.Filter:
    nm = np.arange(1000, 1101, 5, dtype=float)
    return ac.Filter(nm, np.ones_like(nm), name='far')


def _gap_photospectrum() -> ac.Photospectrum:
    """ U and R photometry with an uncovered gap between them. """
    filters = ac.FilterSet.from_filters([
        _box(400, 500, 'u'), _box(600, 700, 'r'),
    ])
    return ac.Photospectrum(filters, [1., 2.])


class TestGetSpectrometry:

    def test_filter(self, v_filter: ac.Filter):
        spectrum = ac.get_spectrometry(v_filter, ac.visible_range, clip=True)
        assert spectrum.wavelength_nm.size == ac.visible_range.size
        spectrum = spectrum.zero_edged()
        np.testing.assert_equal(spectrum.wavelength_nm, v_filter.wavelength_nm)
        np.testing.assert_allclose(spectrum.spectral_dist, v_filter.spectral_dist)

    def test_filter_set(self, ubv_filterset: ac.FilterSet):
        spectral_set = ac.get_spectrometry(ubv_filterset, ac.visible_range, clip=True)
        np.testing.assert_equal(spectral_set.wavelength_nm, ac.visible_range)
        for index, filter_id in enumerate(('U', 'B', 'V')):
            expected = ac.get_spectrometry(
                ac.Filter.get(f'Generic/Bessell.{filter_id}'),
                ac.visible_range,
                clip=True,
            )
            np.testing.assert_allclose(
                spectral_set.spectral_dist[:, index],
                expected.spectral_dist,
            )

    def test_spectrum(self):
        u_filter = ac.Filter.get('Generic/Bessell.U')
        spectrum0 = ac.Spectrum(u_filter.wavelength_nm, u_filter.spectral_dist)
        spectrum1 = ac.get_spectrometry(spectrum0, spectrum0.wavelength_nm, clip=True)
        np.testing.assert_equal(spectrum1.wavelength_nm, spectrum0.wavelength_nm)
        np.testing.assert_allclose(spectrum1.spectral_dist, spectrum0.spectral_dist)

    def test_spectral_set(self, ubv_filterset: ac.FilterSet):
        spectral_set0 = ac.SpectralSet(ubv_filterset.wavelength_nm, ubv_filterset.spectral_dist)
        spectral_set1 = ac.get_spectrometry(spectral_set0, spectral_set0.wavelength_nm, clip=True)
        np.testing.assert_equal(spectral_set1.wavelength_nm, spectral_set0.wavelength_nm)
        np.testing.assert_allclose(spectral_set1.spectral_dist, spectral_set0.spectral_dist)

    def test_flat_spectrum(self):
        """ A flat spectrum should remain flat after extrapolation. """
        nm = np.arange(500, 701, 5)
        spectrum = ac.Spectrum(nm, np.ones_like(nm))
        np.testing.assert_equal(
            ac.get_spectrometry(
                spectrum, ac.visible_range, clip=True, overlap='extrapolate'
            ).spectral_dist,
            np.ones(ac.visible_range.size),
        )


class TestGetPhotometry:

    def test_stub_and_possibility(self):
        spectrum_value, spectrum_error = ac.get_photometry(ac.Spectrum.stub(), ac.Filter.stub())
        _ = assert_type(spectrum_value, float)
        _ = assert_type(spectrum_error, float | None)
        set_value, set_error = ac.get_photometry(ac.SpectralSet.stub(), ac.Filter.stub())
        _ = assert_type(set_value, npt.NDArray[np.floating])
        _ = assert_type(set_error, npt.NDArray[np.floating] | None)
        assert set_value.shape == (1,)
        cube_value, _ = ac.get_photometry(ac.SpectralCube.stub(), ac.Filter.stub())
        _ = assert_type(cube_value, npt.NDArray[np.floating])
        assert cube_value.shape == (1, 1)
        photospectral_value, _ = ac.get_photometry(ac.Photospectrum.stub(), ac.Filter.stub())
        _ = assert_type(photospectral_value, float)
        photoset_value, _ = ac.get_photometry(ac.PhotospectralSet.stub(), ac.Filter.stub())
        _ = assert_type(photoset_value, npt.NDArray[np.floating])
        assert photoset_value.shape == (1,)
        photocube_value, _ = ac.get_photometry(ac.PhotospectralCube.stub(), ac.Filter.stub())
        _ = assert_type(photocube_value, npt.NDArray[np.floating])
        assert photocube_value.shape == (1, 1)
        # A generic target must resolve to the union, not to a missing overload.
        generic_value, generic_error = ac.get_photometry(
            cast(SpectralObject, ac.SpectralCube.stub()), ac.Filter.stub()
        )
        _ = assert_type(generic_value, float | npt.NDArray[np.floating])
        _ = assert_type(generic_error, float | npt.NDArray[np.floating] | None)

        assert isinstance(ac.get_photometry(ac.Spectrum.stub(), ac.FilterSet.stub()), ac.Photospectrum)
        assert isinstance(ac.get_photometry(ac.SpectralSet.stub(), ac.FilterSet.stub()), ac.PhotospectralSet)
        assert isinstance(ac.get_photometry(ac.SpectralCube.stub(), ac.FilterSet.stub()), ac.PhotospectralCube)
        assert isinstance(ac.get_photometry(ac.Photospectrum.stub(), ac.FilterSet.stub()), ac.Photospectrum)
        assert isinstance(ac.get_photometry(ac.PhotospectralSet.stub(), ac.FilterSet.stub()), ac.PhotospectralSet)
        assert isinstance(ac.get_photometry(ac.PhotospectralCube.stub(), ac.FilterSet.stub()), ac.PhotospectralCube)

    def test_convolution_filter_integral(self, v_filter: ac.Filter, vega_calspec: ac.Spectrum):
        np.testing.assert_allclose(
            ac.get_photometry(vega_calspec, v_filter)[0], (vega_calspec * v_filter).integrate(), rtol=0.001
        )

    def test_convolution_filter_set_integral(self, ubv_filterset: ac.FilterSet, vega_calspec: ac.Spectrum):
        # FilterSet is normalized by 1 by design, you can't scale it to Vegan spectrum
        # SpectralSet could be normalized instead
        ubv_spectral_set = ac.SpectralSet(ubv_filterset.wavelength_nm, ubv_filterset.spectral_dist)
        np.testing.assert_allclose(
            ac.get_photometry(vega_calspec, ubv_filterset).spectral_dist,
            (vega_calspec * ubv_spectral_set).integrate(),
            rtol=0.001,
        )

    def test_single_filter_std_matches_filter_set_std(
        self, v_filter: ac.Filter, ubv_filterset: ac.FilterSet
    ):
        photospectrum = ac.Photospectrum(
            ubv_filterset, [1., 2., 3.], [0.1, 0.2, 0.3]
        )
        _, single_std = ac.get_photometry(photospectrum, v_filter)
        filter_set = ac.FilterSet.from_filters([v_filter])
        raw_std = ac.get_photometry(photospectrum, filter_set).standard_deviation
        assert single_std is not None
        assert raw_std is not None
        np.testing.assert_allclose(np.array([single_std]), raw_std)

    def test_vega_system_zero_points_blue(self, vega_calspec: ac.Spectrum):
        """ U and B: the profile resampling error is allowed up to 5%. """
        colors = ('U', 'B')
        values = np.array([
            ac.get_photometry(
                vega_calspec, ac.Filter.get(f'Generic/Bessell.{color}')
            )[0]
            for color in colors
        ])
        np.testing.assert_allclose(
            values, SVO_FPS_VEGA_UBVRI_ZERO_POINTS[:2], rtol=0.05,
            err_msg='Bessell U, B',
        )

    def test_vega_system_zero_points_red(self, vega_calspec: ac.Spectrum):
        """ V, R and I: the profile resampling error is allowed up to 0.5%. """
        colors = ('V', 'R', 'I')
        values = np.array([
            ac.get_photometry(
                vega_calspec, ac.Filter.get(f'Generic/Bessell.{color}')
            )[0]
            for color in colors
        ])
        np.testing.assert_allclose(
            values, SVO_FPS_VEGA_UBVRI_ZERO_POINTS[2:], rtol=0.005,
            err_msg='Bessell V, R, I',
        )


class TestScaleToMatchValue:

    def test_requested_std_adds_rank_one_covariance(self, v_filter: ac.Filter):
        nm = v_filter.wavelength_nm
        spectral_dist = np.linspace(1., 2., nm.size)
        std = np.full(nm.size, 0.01)
        spectrum = ac.Spectrum(nm, spectral_dist, std)
        current_value, _ = ac.get_photometry(spectrum, v_filter)
        result = ac.scale_to_match_value(spectrum, v_filter, (0.5, 0.05))
        assert result.uncertainty is not None
        assert result.uncertainty.is_covariance
        covariance = result.covariance_matrix
        assert covariance is not None
        factor = 0.5 / current_value
        shape = spectral_dist / current_value
        expected = factor**2 * np.diag(std**2) + 0.05**2 * np.outer(shape, shape)
        np.testing.assert_allclose(covariance, expected)
        # The added scale term is a rank-one common mode.
        scale_term = np.asarray(covariance, dtype=np.float64) - factor**2 * np.diag(std**2)
        assert np.linalg.matrix_rank(scale_term) == 1
        diagonal = np.sqrt(np.diag(scale_term))
        np.testing.assert_allclose(
            scale_term / np.outer(diagonal, diagonal),
            np.ones_like(scale_term),
        )

    def test_value_without_std_keeps_compact_uncertainty(self, v_filter: ac.Filter):
        nm = v_filter.wavelength_nm
        std = np.full(nm.size, 0.01)
        spectrum = ac.Spectrum(nm, np.linspace(1., 2., nm.size), std)
        current_value, _ = ac.get_photometry(spectrum, v_filter)
        result = ac.scale_to_match_value(spectrum, v_filter, 0.5)
        assert result.uncertainty is not None
        assert not result.uncertainty.is_covariance
        covariance = result.covariance_matrix
        assert covariance is not None
        np.testing.assert_allclose(
            covariance,
            (0.5 / current_value)**2 * np.diag(std**2),
        )

    def test_std_is_a_common_mode_that_cancels_in_color_index(self, v_filter: ac.Filter):
        filter_set = ac.FilterSet.get(
            'Generic/Bessell.B', 'Generic/Bessell.V', 'Generic/Bessell.R'
        )
        spectrum = ac.Spectrum(filter_set.wavelength_nm, np.ones(filter_set.wavelength_nm.size))
        photometry = ac.get_photometry(spectrum, filter_set)
        scaled = ac.scale_to_match_value(photometry, v_filter, (0.5, 0.05))
        assert scaled.uncertainty is not None
        covariance = scaled.covariance_matrix
        assert covariance is not None
        covariance = np.asarray(covariance, dtype=np.float64)
        assert np.linalg.matrix_rank(covariance) == 1
        flux = np.asarray(scaled.spectral_dist, dtype=np.float64)
        # The B-V magnitude difference is invariant under a common scaling.
        variance = cast(
            float,
            covariance[0, 0] / flux[0]**2
            + covariance[1, 1] / flux[1]**2
            - 2 * covariance[0, 1] / (flux[0] * flux[1]),
        )
        assert variance == pytest.approx(0., abs=1e-15)
        # Absolute brightness at the constraining filter keeps the requested error.
        _, photometric_std = ac.get_photometry(scaled, v_filter)
        assert photometric_std is not None
        assert photometric_std == pytest.approx(0.05, rel=1e-6)

    def test_negative_requested_std_is_rejected(self, v_filter: ac.Filter):
        spectrum = ac.Spectrum(v_filter.wavelength_nm, np.ones(v_filter.wavelength_nm.size))
        with pytest.raises(NegativeStandardDeviationError):
            _ = ac.scale_to_match_value(spectrum, v_filter, (0.5, -0.05))

    def test_non_finite_requested_std_is_rejected(self, v_filter: ac.Filter):
        spectrum = ac.Spectrum(v_filter.wavelength_nm, np.ones(v_filter.wavelength_nm.size))
        with pytest.raises(ValueError, match='finite'):
            _ = ac.scale_to_match_value(spectrum, v_filter, (0.5, float('nan')))


class TestPhotometryOverlap:

    def test_full_coverage_is_silent(self) -> None:
        # Shifted grids force the coverage check instead of `_aligned_spectral_data`.
        spectrum = _spectrum(450, 750, power=-1.)
        band = _box(500, 700)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            value, _ = ac.get_photometry(spectrum, band)
        assert not _overlap_warnings(caught)
        assert value > 0.

    def test_partial_coverage_warns(self) -> None:
        spectrum = _spectrum(500, 700, power=-1.)
        band = _box(400, 800)
        # The box has 81 nonzero points, 41 of them inside the source range.
        assert 41 / 81 < 0.99
        with pytest.warns(LowOverlapWarning, match='covers only') as record:
            value, _ = ac.get_photometry(spectrum, band)
        assert value > 0.
        assert len(record) == 1
        assert 'the rest is extrapolated' in str(record[0].message)

    def test_partial_coverage_error(self) -> None:
        spectrum = _spectrum(500, 700, power=-1.)
        band = _box(400, 800)
        with pytest.raises(InsufficientOverlapError, match='overlap="extrapolate"'):
            _ = ac.get_photometry(spectrum, band, overlap='error')

    def test_partial_coverage_extrapolate_is_silent(self) -> None:
        spectrum = _spectrum(500, 700, power=-1.)
        band = _box(400, 800)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.get_photometry(spectrum, band, overlap='extrapolate')
        assert not _overlap_warnings(caught)

    def test_zero_coverage_warns_and_returns_a_value(self) -> None:
        # Log-log extrapolation can place the value far from the data edge.
        # The warning is the only signal.
        spectrum = _spectrum(500, 700, power=-1.)
        band = _far_filter()
        with pytest.warns(LowOverlapWarning, match='covers only 0.0%'):
            value, _ = ac.get_photometry(spectrum, band)
        assert np.isfinite(value)

    def test_zero_edge_filter_support_is_fully_covered(self) -> None:
        # The Bessell V grid is 470..700 nm, but its transmission is non-zero
        # only between 475 and 695. Range-based coverage would warn here; the
        # transmission-weighted metric must not.
        v_filter = ac.Filter.get('Generic/Bessell.V')
        nonzero = np.nonzero(v_filter.spectral_dist)[0]
        lo = float(v_filter.wavelength_nm[nonzero[0]])
        hi = float(v_filter.wavelength_nm[nonzero[-1]])
        spectrum = _spectrum(lo, hi)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.get_photometry(spectrum, v_filter)
        assert not _overlap_warnings(caught)

    def test_tolerance_boundary(self) -> None:
        spectrum = _spectrum(500, 700)
        nm = np.arange(400, 801, 5, dtype=float)

        def with_tail(tail: float) -> ac.Filter:
            profile = ((nm >= 500) & (nm <= 700)).astype(float)
            profile[nm == 495] = tail
            profile[nm == 705] = tail
            return ac.Filter(nm, profile, name='tail')

        small = with_tail(0.1)
        large = with_tail(0.5)
        # 41 in-range unit weights; the two out-of-range tails carry `tail` each.
        assert 41 / (41 + 2 * 0.1) > 0.99
        assert 41 / (41 + 2 * 0.5) < 0.99

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.get_photometry(spectrum, small)
        assert not _overlap_warnings(caught)

        with pytest.warns(LowOverlapWarning):
            _ = ac.get_photometry(spectrum, large)

    def test_filter_set_reports_all_affected_bands_in_one_warning(self) -> None:
        spectrum = _spectrum(400, 700, power=-2.)
        filter_set = ac.FilterSet.get('Generic/Bessell.U', 'Generic/Bessell.I')
        with pytest.warns(LowOverlapWarning) as record:
            _ = ac.get_photometry(spectrum, filter_set)
        assert len(record) == 1
        message = str(record[0].message)
        assert 'Bessell.U' in message
        assert 'other bands below the tolerance' in message
        assert 'Bessell.I' in message

    def test_two_and_three_dimensional_targets_warn(self) -> None:
        nm = np.arange(500, 701, 5, dtype=float)
        spectral_set = ac.SpectralSet(nm, np.ones((nm.size, 2)))
        spectral_cube = ac.SpectralCube(nm, np.ones((nm.size, 2, 2)))
        band = _box(400, 800)
        with pytest.warns(LowOverlapWarning):
            _ = ac.get_photometry(spectral_set, band)
        with pytest.warns(LowOverlapWarning):
            _ = ac.get_photometry(spectral_cube, band)

    def test_photospectral_band_inside_input_support_is_silent(self) -> None:
        # The output band is fully covered by the input filters: reconstruction
        # does not have to invent data, even though the data are not a spectrum.
        ubv = ac.FilterSet.get(
            'Generic/Bessell.U', 'Generic/Bessell.B', 'Generic/Bessell.V'
        )
        photospectrum = ac.Photospectrum(ubv, [1., 2., 3.])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.get_photometry(photospectrum, ac.Filter.get('Generic/Bessell.V'))
        assert not _overlap_warnings(caught)

    def test_photospectral_gap_between_input_filters_warns(self) -> None:
        photospectrum = _gap_photospectrum()
        with pytest.warns(LowOverlapWarning) as record:
            _ = ac.get_photometry(photospectrum, _box(520, 580, 'v'))
        assert len(record) == 1
        message = str(record[0].message)
        assert 'The input filter set covers only 0.0%' in message
        assert 'the "v" filter' in message

    def test_photospectral_partial_support_uses_band_integral(self) -> None:
        # The output band crosses both input filters and their gap. Its
        # transmission inside the 400-500 and 600-700 support is 22 of 41
        # points; a min..max check would wrongly report full coverage.
        photospectrum = _gap_photospectrum()
        with pytest.warns(LowOverlapWarning, match='covers only 53.7%'):
            _ = ac.get_photometry(photospectrum, _box(450, 650, 'wide'))

    def test_photospectral_filter_set_reports_uncovered_band(self) -> None:
        # The covered R band must not hide the uncovered V band in the output set.
        photospectrum = _gap_photospectrum()
        output = ac.FilterSet.from_filters([
            _box(520, 580, 'v'), _box(600, 700, 'r'),
        ])
        with pytest.warns(LowOverlapWarning) as record:
            _ = ac.get_photometry(photospectrum, output)
        assert len(record) == 1
        message = str(record[0].message)
        assert 'the "v" filter' in message
        assert 'the "r" filter' not in message

    def test_photospectral_overlap_policies(self) -> None:
        photospectrum = _gap_photospectrum()
        band = _box(520, 580, 'v')
        with pytest.raises(InsufficientOverlapError, match='The input filter set'):
            _ = ac.get_photometry(photospectrum, band, overlap='error')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.get_photometry(photospectrum, band, overlap='extrapolate')
        assert not _overlap_warnings(caught)

    @pytest.mark.parametrize('shape', [(2,), (2, 2), (2, 2, 2)])
    def test_photospectral_support_warns_once_in_every_dimension(
        self, shape: tuple[int, ...]
    ) -> None:
        input_filters = ac.FilterSet.from_filters([
            _box(400, 500, 'u'), _box(600, 700, 'r'),
        ])
        classes = (ac.Photospectrum, ac.PhotospectralSet, ac.PhotospectralCube)
        cls = classes[len(shape) - 1]
        photospectral = cls(input_filters, np.ones(shape))
        with pytest.warns(LowOverlapWarning) as record:
            _ = ac.get_photometry(photospectral, _box(520, 580, 'v'))
        assert len(record) == 1

    def test_same_photospectral_filter_set_short_circuits_overlap(self) -> None:
        ubv = ac.FilterSet.get(
            'Generic/Bessell.U', 'Generic/Bessell.B', 'Generic/Bessell.V'
        )
        photospectrum = ac.Photospectrum(ubv, [1., 2., 3.])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.get_photometry(photospectrum, ubv, overlap='error')
        assert not _overlap_warnings(caught)

    def test_stub_photospectral_target_is_silent(self) -> None:
        # Both the input filter set and the output profile are all-zero stubs.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.get_photometry(ac.Photospectrum.stub(), ac.Filter.stub())
        assert not caught

    def test_zero_total_filter_is_silent(self) -> None:
        # Stub profiles have zero integral; coverage must not divide by zero.
        spectrum = _spectrum(500, 550)
        for band in (ac.Filter.stub(), ac.FilterSet.stub()):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                _ = ac.get_photometry(spectrum, band)
            assert not caught

    def test_invalid_policy(self) -> None:
        spectrum = _spectrum(500, 700)
        band = _box(400, 800)
        with pytest.raises(ValueError, match='overlap must be'):
            _ = ac.get_photometry(
                spectrum, band, overlap=cast(OverlapPolicy, _INVALID_OVERLAP)
            )


class TestSpectrometryOverlap:

    def test_default_does_not_clip(self) -> None:
        spectrum = _spectrum(400, 700)
        result = ac.get_spectrometry(spectrum, [500, 600])
        np.testing.assert_equal(result.wavelength_nm, spectrum.wavelength_nm)

    def test_grid_expansion_is_checked(self) -> None:
        # [499, 697] rounds to the [495, 700] grid, so the raw request is
        # 99.5% covered while the actual grid is only 97.6% covered.
        spectrum = _spectrum(500, 700)
        with pytest.warns(LowOverlapWarning, match='requested grid 495..700'):
            result = ac.get_spectrometry(spectrum, [499, 697])
        np.testing.assert_equal(result.wavelength_nm[[0, -1]], [495, 700])
        with pytest.raises(InsufficientOverlapError):
            _ = ac.get_spectrometry(spectrum, [499, 697], overlap='error')

    def test_clip_true_returns_requested_grid(self) -> None:
        spectrum = _spectrum(400, 700)
        result = ac.get_spectrometry(spectrum, [552, 598], clip=True)
        np.testing.assert_equal(result.wavelength_nm, np.arange(550, 601, 5))

    def test_clip_false_returns_source_grid(self) -> None:
        spectrum = _spectrum(400, 700)
        result = ac.get_spectrometry(spectrum, [552, 598], clip=False)
        np.testing.assert_equal(result.wavelength_nm, spectrum.wavelength_nm)

    def test_clip_true_trims_a_wider_source(self) -> None:
        spectrum = _spectrum(400, 700)
        result = ac.get_spectrometry(spectrum, [500, 600], clip=True)
        np.testing.assert_equal(result.wavelength_nm, np.arange(500, 601, 5))
        np.testing.assert_allclose(result.spectral_dist, 1.)

    def test_clip_filter_keeps_filter_family(self) -> None:
        band = _box(450, 550, 'band')
        result = ac.get_spectrometry(band, [480, 520], clip=True)

        assert isinstance(result, ac.Filter)
        np.testing.assert_equal(result.wavelength_nm, np.arange(480, 521, 5))
        np.testing.assert_allclose(
            result.spectral_dist,
            band.get_spectral_dist_at_wavelengths(480, 520),
        )

    def test_clip_filter_set_keeps_filter_family(self) -> None:
        filters = ac.FilterSet.from_filters([
            _box(450, 500, 'a'), _box(550, 600, 'b'),
        ])
        result = ac.get_spectrometry(filters, [480, 580], clip=True)

        assert isinstance(result, ac.FilterSet)
        np.testing.assert_equal(result.wavelength_nm, np.arange(480, 581, 5))
        np.testing.assert_allclose(
            result.spectral_dist,
            filters.get_spectral_dist_at_wavelengths(480, 580),
        )

    def test_clip_preserves_covariance(self) -> None:
        nm = np.arange(400., 701., 5.)
        covariance = np.eye(nm.size) * 0.01
        covariance[0, 1] = covariance[1, 0] = 0.002
        spectrum = ac.Spectrum(nm, np.ones(nm.size), covariance)

        result = ac.get_spectrometry(spectrum, [500, 550], clip=True)

        assert result.uncertainty is not None
        assert result.uncertainty.is_covariance
        result_covariance = result.covariance_matrix
        assert result_covariance is not None
        np.testing.assert_allclose(
            result_covariance,
            covariance[20:31, 20:31],
        )

    def test_clip_inside_source_skips_full_determination(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        spectrum = _spectrum(400, 700)

        def fail(*_args: object, **_kwargs: object) -> None:
            raise AssertionError('A request inside the source must not be resampled')

        monkeypatch.setattr(ac.Spectrum, 'determine_at_trusted_wavelengths', fail)
        result = ac.get_spectrometry(spectrum, [552, 598], clip=True)

        np.testing.assert_equal(result.wavelength_nm, np.arange(550, 601, 5))
        np.testing.assert_allclose(result.spectral_dist, 1.)

    def test_request_inside_the_source_is_silent(self) -> None:
        spectrum = _spectrum(400, 700)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.get_spectrometry(spectrum, [500, 600])
        assert not _overlap_warnings(caught)

    def test_partial_overlap_warns(self) -> None:
        spectrum = _spectrum(500, 700)
        with pytest.warns(LowOverlapWarning, match='requested grid 400..800'):
            result = ac.get_spectrometry(spectrum, [400, 800])
        assert result.wavelength_nm[0] == 400
        assert result.wavelength_nm[-1] == 800

    def test_partial_overlap_error(self) -> None:
        spectrum = _spectrum(500, 700)
        with pytest.raises(InsufficientOverlapError, match='overlap="extrapolate"'):
            _ = ac.get_spectrometry(spectrum, [400, 800], overlap='error')

    def test_partial_overlap_extrapolate_is_silent(self) -> None:
        spectrum = _spectrum(500, 700)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.get_spectrometry(spectrum, [400, 800], overlap='extrapolate')
        assert not _overlap_warnings(caught)

    def test_physical_model_is_exempt(self) -> None:
        model = ac.physical_models.BlackBodyModel(7000)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.get_spectrometry(model, [100, 2000])
        assert not _overlap_warnings(caught)

    def test_filter_is_exempt(self) -> None:
        v_filter = ac.Filter.get('Generic/Bessell.V')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.get_spectrometry(v_filter, ac.visible_range)
        assert not _overlap_warnings(caught)

    def test_photospectral_object_is_exempt(self) -> None:
        ubv = ac.FilterSet.get('Generic/Bessell.U', 'Generic/Bessell.B', 'Generic/Bessell.V')
        photospectrum = ac.Photospectrum(ubv, [1., 2., 3.])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.get_spectrometry(photospectrum, [400, 700])
        assert not _overlap_warnings(caught)

    def test_two_and_three_dimensional_targets_warn(self) -> None:
        nm = np.arange(500, 701, 5, dtype=float)
        spectral_set = ac.SpectralSet(nm, np.ones((nm.size, 2)))
        spectral_cube = ac.SpectralCube(nm, np.ones((nm.size, 2, 2)))
        with pytest.warns(LowOverlapWarning):
            _ = ac.get_spectrometry(spectral_set, [400, 800])
        with pytest.warns(LowOverlapWarning):
            _ = ac.get_spectrometry(spectral_cube, [400, 800])

    @pytest.mark.parametrize('ndim', [2, 3])
    def test_zero_corner_pixel_is_not_extrapolated(self, ndim: int) -> None:
        # A zero pixel must not divide by zero in the extrapolation kernel just
        # because another pixel of the same set or cube has data. It stays zero,
        # with zero uncertainty, and no raw NumPy warning is emitted.
        nm = np.arange(500, 701, 5, dtype=float)
        ramp = 1. + (nm - 500.) / 100.
        shape = (nm.size, 2) if ndim == 2 else (nm.size, 2, 2)
        data = np.zeros(shape)
        if ndim == 2:
            data[:, 0] = ramp
        else:
            data[:, 0, 0] = ramp
        requested = np.arange(400, 801, 5, dtype=float)
        # Cube uncertainty is dropped by default; keep it to check the
        # uncertainty of the extrapolated zero pixels as well.
        with ac.Config.override(ignore_uncertainty_for_cubes=False):
            target = (
                ac.SpectralSet(nm, data, np.full(shape, 0.1))
                if ndim == 2
                else ac.SpectralCube(nm, data, np.full(shape, 0.1))
            )
            with warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                result = ac.get_spectrometry(target, requested, overlap='extrapolate')
        values = result.spectral_dist
        assert np.isfinite(values).all()
        zero_pixels = cast(npt.NDArray[np.float64], values[..., 1])
        assert not zero_pixels.any()
        uncertainty = result.uncertainty
        assert uncertainty is not None
        std = uncertainty.standard_deviation
        blue_std = cast(npt.NDArray[np.float64], std[0][..., 1])
        red_std = cast(npt.NDArray[np.float64], std[-1][..., 1])
        assert not blue_std.any()
        assert not red_std.any()

    def test_invalid_policy(self) -> None:
        spectrum = _spectrum(500, 700)
        with pytest.raises(ValueError, match='overlap must be'):
            _ = ac.get_spectrometry(
                spectrum, [400, 800], overlap=cast(OverlapPolicy, _INVALID_OVERLAP)
            )


class TestScaleToMatchValueOverlap:

    def test_policy_is_forwarded(self) -> None:
        spectrum = _spectrum(500, 700, power=-1.)
        band = _box(400, 800)
        with pytest.raises(InsufficientOverlapError):
            _ = ac.scale_to_match_value(spectrum, band, overlap='error')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = ac.scale_to_match_value(spectrum, band, overlap='extrapolate')
        assert not _overlap_warnings(caught)


def test_photometry_does_not_duplicate_the_spectrometry_warning() -> None:
    spectrum = _spectrum(500, 700, power=-1.)
    band = _box(400, 800)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _ = ac.get_photometry(spectrum, band)
    assert len(_overlap_warnings(caught)) == 1
