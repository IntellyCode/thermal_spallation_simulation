import numpy as np
from scipy import integrate

from .beam import UniformGaussianBeam
from .config import RockConfig


def centre_temperature(t, beam: UniformGaussianBeam, rock: RockConfig):
    """
    Centre surface temperature T(0, 0, t) from Bäuerle (2011) Eq (7.5.2).

    Semi-infinite half-space, static CW Gaussian beam, surface absorption
    limit alpha* -> infinity. The 1/e intensity radius is w0 = R/sqrt(2)
    (Bäuerle Eq 6.4.1), converting Han's 1/e^2 radius to Bäuerle's convention.

    Parameters
    ----------
    t : float or np.ndarray
        Time [s]. Vectorised over numpy arrays.
    beam : UniformGaussianBeam
        Provides I0 [W/m^2] and beam radius R [m].
    rock : RockConfig
        Provides thermal conductivity, thermal diffusivity, and initial T.

    Returns
    -------
    float or np.ndarray
        Temperature [°C], same units as rock.initial_temperature.
    """
    w0 = beam.cfg.beam_radius_m / np.sqrt(2.0)
    u = np.sqrt(4.0 * rock.thermal_diffusivity * t) / w0
    return rock.initial_temperature + beam.I0 * w0 * np.arctan(u) / (
        rock.thermal_conductivity * np.sqrt(np.pi)
    )


def field_temperature(r: float, z: float, t: float,
                      beam: UniformGaussianBeam, rock: RockConfig) -> float:
    """
    Temperature T(r, z, t) from Bäuerle (2011) Eq (6.2.2).

    Semi-infinite half-space, static CW Gaussian beam, surface absorption
    limit alpha* -> infinity. The 1/e intensity radius is w0 = R/sqrt(2)
    (Bäuerle Eq 6.4.1). At (r=0, z=0) this reduces to Eq (7.5.2)

    Parameters
    ----------
    r, z : float
        Radial and depth coordinates [m].
    t : float
        Time [s].
    beam : UniformGaussianBeam
        Provides I0 [W/m^2] and beam radius R [m].
    rock : RockConfig
        Provides thermal conductivity, thermal diffusivity, and initial T.

    Returns
    -------
    float
        Temperature [°C], same units as rock.initial_temperature.
    """
    w0 = beam.cfg.beam_radius_m / np.sqrt(2.0)
    t_star = rock.thermal_diffusivity * t / w0**2
    r_star = r / w0
    z_star = z / w0

    prefactor = w0 * beam.I0 / rock.thermal_conductivity

    def integrand(t1):
        if t1 < 1e-15:
            return 0.0
        G = np.exp(-r_star**2 / (1 + 4 * t1)) / (1 + 4 * t1)
        F = np.exp(-z_star**2 / (4 * t1)) / np.sqrt(np.pi * t1)
        return G * F

    result, _ = integrate.quad(integrand, 0, t_star, limit=400)
    return rock.initial_temperature + prefactor * result
