# AstroColor

A Python library for general-purpose photometric conversions, image processing and color calculation.

Key features:
- classes for data of different dimensions (1D/2D/3D, up to spectral cubes)
- algebraic interactions between classes
- error processing (standard deviations or covariance matrices)
- built-in "true" color calculation
- filter profiles auto-loading ([>11K available](https://svo2.cab.inta-csic.es/svo/theory/fps3/index.php?mode=browse))
- filter catalog discovery by facility, instrument and band (`get_facilities`, `get_instruments`, `get_bands`)
- lightweight: absolute minimal dependencies
- complete typification (basedpyright)
- photometric models (`HG`, `HG1G2`, `Exponentials`, `Hapke`, `PhaseCoefficient`)
- spectral database parsing ([TrueColorTools](https://github.com/Askaniy/TrueColorTools) formatting) through `CelestialObject`

Spectral reconstruction is performed using Tikhonov regularization under the assumptions that the result is smooth and nonnegative.
It works for planets, moons, small bodies, and any other objects with continuum-dominated spectra that differ from the standard stars usually used in photometric transformations.
Further improvements to the method are planned.


## Installation

To use the latest stable release from PyPI:
```sh
pip install astrocolor
```

To use the latest development version from GitHub:
```sh
pip install git+https://github.com/Askaniy/AstroColor.git
```

### Supplementary notes

Using a virtual environment:
```sh
python3 -m venv .venv
.venv/bin/pip install astrocolor
```

Adding to a [uv](https://github.com/astral-sh/uv) project:
```sh
uv add astrocolor
```


## Examples

- Synthetic photometry
```py
import astrocolor as ac
spectrum = ac.Spectrum(
    wavelength_nm=[400, 500, 600, 700],
    spectral_dist=[1, 2, 3, 4]
)
bessell_V = ac.Filter.get('Generic/Bessell.V')
flux_value, flux_error = ac.get_photometry(spectrum, bessell_V)
```

- Photometry to photometry
```py
bessell_BVR = ac.FilterSet.get('Generic/Bessell.B', 'Generic/Bessell.V', 'Generic/Bessell.R')
photospectrum_BVR = ac.Photospectrum(
    filter_set=bessell_BVR,
    spectral_dist=[1, 2, 3]
)
sloan_gr = ac.FilterSet.get('SLOAN/SDSS.g', 'SLOAN/SDSS.r')
photospectrum = ac.get_photometry(photospectrum_BVR, sloan_gr)
```

- Direct spectral reconstruction
```py
spectrum = ac.get_spectrometry(photospectrum_BVR, requested_wavelengths=[400, 700])
```

- Models
```py
bb_7000K = ac.get_spectrometry(ac.physical_models.BlackBodyModel(7000), [400, 450])
```

- Color calculations
```py
# sRGB + illuminant E chromatic adaptation by default
color = ac.get_color(ac.get_standard_spectrum('Sun'))
color_html = color.to_html()  # '#ecfeff'
```

- End-to-end true color estimation
```py
hyperion = ac.CelestialObject(
    name='Hyperion',
    filter_set='Generic/Bessell',
    color_indices={
        'B-V': [0.798, 0.030], # [value, standard deviation]
        'V-R': [0.438, 0.031],
    },
    calibration_system='Vega',
    is_reflecting_sunlight=True,
)
photometry, _ = hyperion.get_spectral_data()   # Photospectrum in B, V, R
color = ac.get_color(photometry)               # linear sRGB/E

rgb, uncertainty = color.render()              # sRGB/E + gamma + maximize
rgb_std = uncertainty.standard_deviation       # errors of the display values
# rgb     ≈ [1.0, 0.9696, 0.9242]
# rgb_std ≈ [0.0081, 0.0107, 0.0097]
```


## Object dimensions

The first axis of `spectral_dist` is always the spectral, filter, or color-channel axis; all remaining axes are spatial. Here 1D means a single spectrum, filter profile, or color point; 2D means a set/line; 3D means a cube/image.

| Object family | 1D | 2D | 3D |
|---|---|---|---|
| Spectral | `Spectrum` | `SpectralSet` | `SpectralCube` |
| Photospectral | `Photospectrum` | `PhotospectralSet` | `PhotospectralCube` |
| Filter | `Filter` | `FilterSet` | — |
| Color | `ColorPoint` | `ColorLine` | `ColorImage` |

- **Spectral** objects store continuous spectral distributions.
- **Photospectral** objects store measurements through a filter set.
- **Filter** objects store normalized transmission profiles.
- **Color** objects store exactly three color channels (RGB/XYZ), with optional spatial axes.

Internal `Item`, `Set`, and `Cube` bases encode the 1D/2D/3D behaviour shared by the spectral, photospectral and filter families. Color objects intentionally stay outside the spectral arithmetic, but implement the same dimensional metrics: `ndim`, `spectral_size`, `spatial_shape` and `spatial_size` (the number of spectra or pixels).


## Arithmetic

Spectral, photospectral and filter objects support `+`, `-`, `*` and `/` with scalars, arrays and other objects. The higher-dimensional operand determines the result class, so `Spectrum + SpectralSet` is a `SpectralSet` and `Filter * SpectralCube` is a `SpectralCube`. Scalars and arrays also work on the left, for example `2 * spectrum` or `weights + spectrum`.

When families are mixed, photospectral wins over plain spectral: `Photospectrum * Spectrum` is a `Photospectrum`. `Filter` and `FilterSet` participate as ordinary spectra, so arithmetic leaves the filter family. Addition and subtraction are element-wise; multiplication and division involving photospectral objects work on reconstructed continuous spectra and are measured back through the filter set.

| Expression | Result |
|---|---|
| `Spectrum + Spectrum` | `Spectrum` |
| `SpectralSet * Filter` | `SpectralSet` |
| `Spectrum + Photospectrum` | `Photospectrum` |
| `Filter * SpectralCube` | `SpectralCube` |

Array operands are aligned along the first (spectral) axis: a leading shape match is reshaped with trailing singleton axes, while other shapes follow NumPy broadcasting. When both interpretations are possible the spectral one wins; pass an explicit spatial shape such as `(1, width)` for a set to scale pixels.

```py
import numpy as np

spectrum = ac.Spectrum([400, 405, 410], [1., 2., 3.])
doubled = 2 * spectrum
weighted = spectrum * np.array([1., 2., 3.])
```


## Filters

Filter IDs follow the Spanish Virtual Observatory Filter Profile Service naming convention `Facility/Instrument.Band`. Three functions expose everything that is available locally and on the SVO FPS server:

```py
facilities = ac.get_facilities()              # ['CIE', 'Generic', 'HST', 'SLOAN', ...]
instruments = ac.get_instruments('Generic')   # ['Bessell', 'Cousins', 'Johnson', ...]
bands = ac.get_bands('Generic', 'Bessell')    # ['B', 'I', 'R', 'U', 'V']
```

The catalog scans bundled filters, the custom filters folder, downloaded filter profiles and the SVO FPS server. The server part is cached on disk (as `filter_catalog.json` in `Config.get_cached_filters_folder()`); its `Last update` date is checked at most once per day, so the network is not used on every call. Network failures fall back to the locally available profiles. Filter IDs that exist locally are always included, even when the server has no matching entry.

Filter profiles are normalized to unit integral at creation, so synthetic photometry reduces to a simple integral of the product of the spectral distributions; the filter integral is applied once, not on every `get_photometry()` call, saving computational resources on large sets and cubes. Constructors, `Filter.get()`/`FilterSet.get()` and `normalized()` preserve this normalization: `FilterSet[i]` returns a `Filter`, `FilterSet[a:b]` returns a `FilterSet`, and `filter_set[i]` equals `Filter.get(filter_id)` because packing does not renormalize the profiles.

Arithmetic keeps the mathematical result and leaves the filter family: `+`, `-`, `*` and `/` return ordinary spectral objects rather than normalized profiles. For example, `filter * 2` is a `Spectrum`; wrap it in `Filter(...)` or call `.normalized()` to normalize it again, because `get_photometry()` expects a normalized `Filter` or `FilterSet`.

Photon-counting profiles are converted on load when the SVO FPS detector type is 1: the curve is weighted by wavelength and then normalized, so the effective energy response is λ∙T(λ). Normalization only fixes the arbitrary scale and must follow the weighting. `Filter.convert_for_photon_counter()` performs the same conversion explicitly.


## Standard spectra

Bundled reference spectra of the Sun and Vega are available through `ac.get_standard_spectrum()`:

```py
sun_calspec = ac.get_standard_spectrum('Sun', 'CALSPEC')
sun_tsis1 = ac.get_standard_spectrum('Sun', 'TSIS-1 HSRS')
vega = ac.get_standard_spectrum('Vega')  # CALSPEC by default
```

Names and sources are case-insensitive. The Sun defaults to TSIS-1 HSRS and Vega to CALSPEC. Every call returns a new `Spectrum` from the bundled package data, so modifying the result cannot change the standards used by white points, color calculations and `CelestialObject`. The data is loaded lazily on first use.


## Uncertainty

Spectral objects, photospectral objects and color objects accept either standard deviations or a covariance matrix. They store an `Uncertainty` in the `uncertainty` attribute, keeping only diagonal variances while spectral points are uncorrelated. A shared `(n, n)` covariance matrix is stored once and broadcast over spatial axes.

`standard_deviation` and `covariance_matrix` are read-only properties. `covariance_matrix` materializes a full array on access, but does not change the compact representation.

`mean_spectrum()` keeps the uncertainty of a set or cube that carries one, treating spatial elements as independent: `C_mean = mean_p(C_p) / P`. `median_spectrum()` preserves it for a single spatial element; for larger sets and cubes the median is nonlinear, so the uncertainty is dropped with a warning.

`scale_to_match_value()` accepts `[value, std]` and propagates `std` as a fully correlated (rank-one) covariance component: a common multiplicative error of the scaled spectrum. Such an error cancels in scale-invariant quantities, including color indices, but contributes to absolute brightness. Albedo constraints in `CelestialObject` use the same path, so `bond_albedo=[value, std]` adds a common multiplicative component to the resulting covariance.

`ColorObject.render()` returns display values together with their `Uncertainty` (`None` when the object has none). Covariance is propagated through the color-system conversion, brightness normalization, scaling and the transfer function; the normalization factor is treated as a constant.

Setting `Config.ignore_correlations = True` disables correlation handling: covariance inputs are reduced to their diagonal at construction, and operations on an existing full-covariance object produce compact results. The existing object itself is not modified. Explicit `covariance_matrix` access still materializes the matrix.


## Celestial objects

`CelestialObject` is the high-level representation of a celestial body and the entry point for spectral database parsing. It accepts the parameters of a [TrueColorTools](https://github.com/Askaniy/TrueColorTools) spectral database entry, except the `tags` and `file` metadata keys.

The source can be a continuous spectrum (`wavelength_nm` + `spectral_dist`), photometry (`filters` with `filter_set` and `spectral_dist`, `magnitudes`, or `color_indices`), or a compact description (`nm_range` or `spectral_slope`). Albedo constraints (`geometric_albedo`, `spherical_albedo`, `albedo`, `bond_albedo`) scale the data and allow the missing albedo to be derived. `calibration_system` selects `'Vega'` or `'AB'` calibration, `is_reflecting_sunlight` divides by the normalized Solar spectrum, and `is_photon_counter` converts photon spectral density to energy spectral density.

`get_spectral_data(albedo_type)` returns the requested data and an estimation flag. Use `'geometric'` or `'spherical'` for a specific albedo; without an argument, unscaled data is preferred, then geometric, then spherical albedo. The flag is `False` for a directly known or calculated albedo, `True` for a model estimate, and `None` when no specific albedo was requested, the requested albedo is unavailable, or the data are not an albedo.

```py
mercury = ac.CelestialObject(
    name='Mercury',
    filter_set='Generic/Bessell',
    filters=['U', 'B', 'V', 'R'],
    sd_geometric=[0.087, 0.105, 0.142, 0.172],
    spherical_albedo=['Generic/Bessell.V', 0.07],
)
geometric, estimated = mercury.get_spectral_data('geometric')
```


## Photometric models

Photometric models are part of the public API and are used by `CelestialObject` to describe phase-dependent brightness and convert between geometric and spherical albedo. Pass a model through `phase_function` as `[model_name, parameters]` or `[filter_or_wavelength, model_name, parameters]`; the supported names are `'phase coefficient'`, `'exponentials'`, `'HG'`, `'HG1G2'`, and `'Hapke'`. `phase_integral` overrides the value computed by the model.

Each model provides `phase_function(alpha)` with the phase angle in radians, a `phase_integral` where it is defined, and, where the model parameters allow it, geometric and spherical albedo estimates.

```py
hg = ac.photometric_models.HG({'G': 0.2})
q, q_std = hg.phase_integral  # 0.4268, None
spherical, estimated = hg.estimate_spherical_albedo((0.14, 0.01))
```


## Color output

`get_color()` returns linear color data in the recommended sRGB color space with a chromatic adaptation to illuminant E white point (`ac.default_color_system`). It accepts (photo)spectral data and returns the matching `ColorPoint`, `ColorLine` or `ColorImage`.
`ColorPoint.from_spectral_data()` keeps the scientific default, linear CIE 1931 XYZ, but `render()` and `to_html()` convert to the default (or selected) color system automatically.

Display processing is controlled by `DisplaySettings`:

- `color_system` is the output color system (sRGB + Illuminant E by default).
- `gamma_correction` applies the transfer function of that color system: the piecewise sRGB curve, Adobe RGB gamma 2.2, ProPhoto RGB, HDTV (Rec. 709), UHDTV (Rec. 2020), or the identity for linear spaces.
- `maximize_brightness` normalizes the output to its brightest value.
- `scale_factor` multiplies the result by a non-negative constant.

`DEFAULT_SETTINGS` is the recommended display preset; `LINEAR_SETTINGS` disables both the transfer function and brightness normalization. Processing order is: color-system conversion, brightness normalization, scaling, then the transfer function.

`render()` returns `(values, uncertainty)`. The uncertainty is propagated through every step by first-order linearization; the brightest value used by `maximize_brightness` is treated as a fixed constant. If display scaling makes the values non-finite, the scaled uncertainty overflows, or the transfer function does not provide an analytic derivative, a warning is emitted and `uncertainty` is `None`. It is also `None` when the color object has no uncertainty. `to_bit()` and `to_html()` use only the values. Examples:

```py
color_obj = ac.get_color(ac.get_standard_spectrum('Sun'))
linear_rgb = color_obj.spectral_dist  # internal linear sRGB/E
display_rgb, display_uncertainty = color_obj.render()  # sRGB/E + gamma + maximize

display_settings = ac.DisplaySettings(
    color_system=ac.ColorSystem('sRGB', 'Sun'),
    maximize_brightness=False,
    scale_factor=0.5
)
display_rgb, display_uncertainty = color_obj.render(display_settings)
```

Custom white points and color spaces can be passed to `ColorSystem` directly. A white point can be defined by CIE xy coordinates or derived from a spectrum:

```py
custom_white = ac.WhitePoint.from_xy('Custom D50', 0.34567, 0.35850)
spectral_white = ac.WhitePoint.from_spectrum('Sun-like', ac.get_standard_spectrum('Sun'))
custom_space = ac.ColorSpace(
    name='Custom sRGB',
    primaries=ac.ColorSystem.supported_color_spaces['sRGB'].primaries,
    white_point=custom_white,
    transfer_function=ac.transfer_functions.srgb,
)
custom_system = ac.ColorSystem(custom_space)
```

`spectral_dist` of a color object is always linear. If the input already carries a transfer function, pass `gamma_corrected=True` to the constructor; the values are decoded immediately, and `to_color_system()` then performs only the linear matrix conversion. An uncertainty passed together with gamma-corrected values is propagated through the curve by first-order (delta-method) linearization.

```py
srgb_d65 = ac.ColorSystem('sRGB')
srgb_e = ac.ColorSystem('sRGB', 'Illuminant E')
encoded_color = ac.ColorPoint(
    [0.5, 0.25, 0.1],
    color_system=srgb_d65,
    gamma_corrected=True,
)
linear_rgb = encoded_color.to_color_system(srgb_e).spectral_dist
display_rgb = srgb_e.encode(linear_rgb)
```


## History

[TrueColorTools](https://github.com/Askaniy/TrueColorTools) were created in 2020 to resolve disputes regarding the color of celestial bodies.
It features a graphical user interface and a user-expandable spectral database.
Over time, the core of the program became self-contained enough to be spun off into a library.
The refactoring took place in 2026; it opens up a general astronomical application.


## For developers

`uv sync --group dev` to set the environment and build the library.

`uv run pytest` and `uv run pytest benchmarks --benchmark-only` for testing and benchmarks.

`dev` folder for local experiments.

Any changes suggested by AI must be thoroughly reviewed by the person who generated them. The responsibility always lies with the person.


## Acknowledgments

This research has made use of the SVO Filter Profile Service "Carlos Rodrigo", funded by MCIN/AEI/10.13039/501100011033/ through grant PID2023-146210NB-I00
