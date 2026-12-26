import numpy as np
import pytest

import astrocolor as ac

# === README examples ===


def test_photometry_and_reconstruction():
    spectrum = ac.Spectrum([400, 500, 600, 700], [1, 2, 3, 4])
    bessell_V = ac.Filter.get('Generic/Bessell.V')
    flux, flux_error = ac.get_photometry(spectrum, bessell_V)
    assert flux == pytest.approx(2.493528315910829)
    assert flux_error is None

    bessell_BVR = ac.FilterSet.get(
        'Generic/Bessell.B', 'Generic/Bessell.V', 'Generic/Bessell.R'
    )
    photospectrum_BVR = ac.Photospectrum(
        filter_set=bessell_BVR, spectral_dist=[1, 2, 3]
    )
    sloan_gr = ac.FilterSet.get('SLOAN/SDSS.g', 'SLOAN/SDSS.r')
    photospectrum_gr = ac.get_photometry(photospectrum_BVR, sloan_gr)
    np.testing.assert_allclose(
        photospectrum_gr.spectral_dist, [1.2368385244982925, 2.7141351659200836], rtol=0.001
    )

    reconstructed = ac.get_spectrometry(
        photospectrum_BVR, requested_wavelengths=[400, 700]
    )
    assert isinstance(reconstructed, ac.Spectrum)
    assert 400 in reconstructed.wavelength_nm
    assert 700 in reconstructed.wavelength_nm


def test_true_color_estimation():
    hyperion = ac.CelestialObject(
        name='Hyperion',
        filter_set='Generic/Bessell',
        color_indices={'B-V': [0.798, 0.030], 'V-R': [0.438, 0.031]},
        calibration_system='Vega',
        is_reflecting_sunlight=True,
    )
    photometry, estimated = hyperion.get_spectral_data()
    assert isinstance(photometry, ac.Photospectrum)
    assert estimated is None

    color = ac.get_color(photometry)
    assert isinstance(color, ac.ColorPoint)
    rgb, uncertainty = color.render()
    assert uncertainty is not None
    np.testing.assert_allclose(
        rgb, [1.0, 0.9689285164015472, 0.9233246288465247], rtol=1e-6
    )
    np.testing.assert_allclose(
        uncertainty.standard_deviation,
        [0.008134029895647009, 0.010705984175089871, 0.00970583964165087],
        rtol=1e-6,
    )


def test_celestial_objects():
    mercury = ac.CelestialObject(
        name='Mercury',
        filter_set='Generic/Bessell',
        filters=['U', 'B', 'V', 'R'],
        sd_geometric=[0.087, 0.105, 0.142, 0.172],
        spherical_albedo=['Generic/Bessell.V', 0.07],
    )
    geometric, estimated = mercury.get_spectral_data('geometric')
    assert isinstance(geometric, ac.Photospectrum)
    assert estimated is False
    flux, _ = ac.get_photometry(geometric, ac.Filter.get('Generic/Bessell.V'))
    assert flux == pytest.approx(0.142, abs=0.001)


def test_color_output():
    color = ac.get_color(ac.get_standard_spectrum('Sun'))
    rgb, uncertainty = color.render()
    assert rgb.shape == (3,)
    assert uncertainty is None
    assert color.to_html() == '#ecfeff'


def test_standard_spectra():
    sun = ac.get_standard_spectrum('Sun')
    vega = ac.get_standard_spectrum('Vega')
    assert sun.name == 'Sun [TSIS-1 HSRS]'
    assert vega.name == 'Vega [CALSPEC]'
    assert sun is not ac.get_standard_spectrum('Sun')
