import numpy as np
from scipy import integrate

from .beam import UniformGaussianBeam
from .config import RockConfig, RockMechConfig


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


# Kant (2017) Eq 13: numerical value of the f_K weight-function integral over [0, 1].
_FK_INTEGRAL = integrate.quad(
    lambda xi: (1.3 - 0.3 * xi**1.25) / np.sqrt(1.0 - xi**2),
    0.0, 1.0, limit=200,
)[0]


def spallation_onset_temperature(rock_mech: RockMechConfig, p: float = 0.0) -> float:
    """Kant (2017) Eq 15. Returns Theta = T - T_i [K] at which K_I = K_IC for uniform heating.

    Parameters
    ----------
    rock_mech : RockMechConfig
        E, nu, KIC, a, alpha.
    p : float
        Confining pressure parallel to crack [Pa].
    """
    E = rock_mech.youngs_modulus
    nu = rock_mech.poisson_ratio
    KIC = rock_mech.fracture_toughness
    a = rock_mech.crack_length
    alpha = rock_mech.thermal_expansion

    Theta_thermal = (1.0 - nu) / (E * alpha) * KIC * np.sqrt(np.pi / (4.0 * a)) / _FK_INTEGRAL
    return Theta_thermal - p * nu / (E * alpha)


def stress_intensity_factor(sigma_xx_of_z, a: float) -> float:
    """
    Stress intensity factor at the tip of a plane-strain edge crack (Kant 2017, Eq 6).

    K_I = 2 sqrt(a / pi) integral_0^1 [-sigma_xx(z = a xi)] * fK(xi) d xi,
    with fK(xi) = (1.3 - 0.3 xi^{5/4}) / sqrt(1 - xi^2). The integrand is
    weighted toward the crack tip (xi -> 1) — that is where the
    integrable singularity sits.

    Parameters
    ----------
    sigma_xx_of_z : Callable[[float], float]
        Returns sigma_xx [Pa] at depth z [m]. Sign convention: compressive
        thermal stress is negative (-sigma_xx is positive and drives the
        crack open).
    a : float
        Crack length [m].

    Returns
    -------
    float
        K_I [Pa m^{1/2}].
    """
    def integrand(xi):
        sxx = sigma_xx_of_z(a * xi)
        fK = (1.3 - 0.3 * xi**1.25) / np.sqrt(1.0 - xi**2)
        return -sxx * fK
    val, _ = integrate.quad(integrand, 0.0, 1.0, limit=400)
    return 2.0 * np.sqrt(a / np.pi) * val


def spallability(sigma_xx_of_z, rock_mech: RockMechConfig) -> float:
    """
    Spallability number Sp = K_I / K_IC (Kant 2017, §2.3).

    Sp >= 1 marks the onset of crack propagation.
    """
    K_I = stress_intensity_factor(sigma_xx_of_z, rock_mech.crack_length)
    return K_I / rock_mech.fracture_toughness


def kant_sigma_xx_uniform(Theta: float, rock_mech: RockMechConfig, p: float = 0.0) -> float:
    """
    Plane-strain thermal stress for uniform temperature jump (Kant 2017, Eq 5).

    sigma_xx = -E alpha / (1 - nu) Theta - nu / (1 - nu) p.

    Returns a single value (uniform Theta makes the stress depth-independent).
    """
    E = rock_mech.youngs_modulus
    nu = rock_mech.poisson_ratio
    alpha = rock_mech.thermal_expansion
    return -E * alpha * Theta / (1.0 - nu) - nu * p / (1.0 - nu)
