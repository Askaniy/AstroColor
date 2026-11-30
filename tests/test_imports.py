import inspect
import subprocess
import sys
from typing import get_type_hints

import astrocolor as ac


def test_public_namespace_rule():
    """ Core data types are at the root; specialized families live in submodules. """
    core = (
        'Spectrum', 'SpectralSet', 'SpectralCube',
        'Photospectrum', 'PhotospectralSet', 'PhotospectralCube',
        'Filter', 'FilterSet',
        'ColorPoint', 'ColorLine', 'ColorImage',
    )
    modules = ('physical_models', 'photometric_models', 'transfer_functions')
    assert set(core) <= set(ac.__all__)
    assert set(modules) <= set(ac.__all__)
    for module in (ac.physical_models, ac.photometric_models, ac.transfer_functions):
        assert inspect.ismodule(module)
    assert not hasattr(ac, 'BlackBodyModel')
    assert not hasattr(ac, 'TransferFunction')


def test_star_import_exposes_modules_but_not_model_classes():
    namespace: dict[str, object] = {}
    exec('from astrocolor import *', namespace)  # noqa: S102
    assert namespace['physical_models'] is ac.physical_models
    assert 'BlackBodyModel' not in namespace
    assert 'TransferFunction' not in namespace


def test_lazy_color_data_is_importable():
    from astrocolor import visible_range, xyz_cmf

    assert visible_range is xyz_cmf.wavelength_nm


def test_fresh_import_imports_modules_without_reading_data_or_computing_matrices():
    code = """
from pathlib import Path
import numpy as np

loaded = []
original_load = np.load
original_loadtxt = np.loadtxt
inversions = []
original_inv = np.linalg.inv

def tracking_load(file, *args, **kwargs):
    loaded.append(Path(str(file)).name)
    return original_load(file, *args, **kwargs)

def tracking_loadtxt(file, *args, **kwargs):
    loaded.append(Path(str(file)).name)
    return original_loadtxt(file, *args, **kwargs)

def tracking_inv(matrix):
    inversions.append(matrix.shape)
    return original_inv(matrix)

np.load = tracking_load
np.loadtxt = tracking_loadtxt
np.linalg.inv = tracking_inv

import astrocolor
import astrocolor.measurements
import astrocolor.photometric_models
import astrocolor.spectral_reconstruction
import astrocolor.transfer_functions

standard_files = {'Sun_CALSPEC.npz', 'Sun_TSIS-1_HSRS.npz', 'Vega_CALSPEC.npz'}
cmf_files = {'1931_2deg.x.txt', '1931_2deg.y.txt', '1931_2deg.z.txt'}
assert not standard_files.intersection(loaded), loaded
assert not cmf_files.intersection(loaded), loaded
assert not inversions, inversions

# The CMF is loaded only when the public data attributes are used.
assert astrocolor.xyz_cmf is astrocolor.xyz_cmf
assert cmf_files <= set(loaded), loaded
assert astrocolor.visible_range is astrocolor.xyz_cmf.wavelength_nm
assert not inversions, inversions

# The white-point registry stays lazy; deriving Sun needs the CMF and the
# bundled spectrum, but must not compute color matrices.
supported = astrocolor.ColorSystem.supported_white_points
assert 'Sun' in supported
assert 'Vega' in supported
assert 'Illuminant E' in supported
assert not standard_files.intersection(loaded), loaded
supported['Sun']
assert 'Sun_TSIS-1_HSRS.npz' in loaded, loaded
assert not inversions, inversions

# Color systems are cheap until their matrices are actually needed.
assert astrocolor.default_color_system is not None
assert astrocolor.xyz_color_system is not None
assert not inversions, inversions
default_matrix = astrocolor.default_color_system.matrix
assert inversions, inversions
assert default_matrix is astrocolor.default_color_system.matrix
assert astrocolor.default_color_system.inv_matrix is astrocolor.default_color_system.inv_matrix
inversion_count = len(inversions)
assert astrocolor.xyz_color_system.inv_matrix is astrocolor.xyz_color_system.inv_matrix
assert len(inversions) == inversion_count + 1
"""
    result = subprocess.run(
        [sys.executable, '-c', code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_get_spectrometry_annotations_are_resolvable_at_runtime():
    hints = get_type_hints(ac.get_spectrometry)
    assert 'return' in hints

def test_standard_spectra_are_exposed_only_through_the_getter():
    assert 'get_standard_spectrum' in ac.__all__
    assert hasattr(ac, 'standard_spectra')
    for name in ('sun_calspec', 'sun_tsis1_hsrs', 'vega_calspec'):
        assert name not in ac.__all__
        assert not hasattr(ac, name)
