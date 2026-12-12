"""
Analytic physical spectrum models.

`BlackBodyModel` evaluates Planck radiance on a requested wavelength grid,
with optional Doppler and gravitational redshift factors.
"""

from typing import Final, override

import numpy as np
import numpy.typing as npt
from scipy.constants import c, h, k

from .core import UniformSpectralGrid
from .spectral_objects import Spectrum

__all__ = ('BlackBodyModel',)

# Planck-law factors, cached at import: 2hc² and hc/k.
_PLANCK_C1: Final[float] = 2 * h * c**2
_PLANCK_C2: Final[float] = h * c / k

# TODO: StellarModel, RayleighModel, SynchrotronModel, ...

class PhysicalModel(UniformSpectralGrid):
    """
    Internal class for inheriting common physical model methods.
    """

    def determine_at_trusted_wavelengths(
        self,
        requested_wavelengths: npt.NDArray[np.integer]  # pyright: ignore[reportUnusedParameter]
    ) -> Spectrum:
        """
        Directly uses the provided wavelength grid to create a new object. Does not clip the result.
        See `get_spectrometry()` for the general case.
        Implemented in the inherited classes.
        """
        raise NotImplementedError('Implemented in the inherited classes.')


class BlackBodyModel(PhysicalModel):
    """ Planck-law spectrum with optional Doppler and gravitational redshift factors. """

    def __init__(self, temperature: float, velocity: float = 0., vII: float = 0.) -> None:
        self.T: float = temperature
        self.v: float = velocity
        self.vII: float = vII

    def planck_radiance(
        self,
        nm: float | npt.NDArray[np.integer | np.floating]
    ) -> float | npt.NDArray[np.floating]:
        """ Planck spectral radiance at wavelengths in nanometers, per nanometer. """
        lam = nm * 1e-9
        x = _PLANCK_C2 / (lam * self.T)
        # expm1 avoids cancellation in the Rayleigh-Jeans tail: at x = 1e-6,
        # the naive exp(x) - 1 loses ~10 significant digits.
        radiance = _PLANCK_C1 / (lam**5 * np.expm1(x))
        return radiance * 1e-9 # per m -> per nm

    @override
    def determine_at_trusted_wavelengths(
        self,
        requested_wavelengths: npt.NDArray[np.integer]
    ) -> Spectrum:
        """
        Directly uses the provided wavelength grid to create a new object. Does not clip the result.
        See `get_spectrometry()` for the general case.
        """
        name = f'BB with T={round(self.T)} K'
        if self.T == 0 or abs(self.v) == 1 or self.vII == 1:
            return Spectrum(requested_wavelengths, np.zeros(requested_wavelengths.size), name=name)

        doppler = np.sqrt((1 - self.v) / (1 + self.v)) if self.v != 0 else 1
        grav = np.exp(-0.5 * self.vII**2) if self.vII != 0 else 1
        br = self.planck_radiance(requested_wavelengths * doppler * grav)
        return Spectrum(requested_wavelengths, br, name=name)
