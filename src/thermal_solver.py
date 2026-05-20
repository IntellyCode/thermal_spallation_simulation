"""Axisymmetric transient heat equation solver for the M1 thermal model."""
import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc

from .beam import UniformGaussianBeam
from .config import RockConfig
from .domain import Domain


class ThermalSolver:
    """
    Backward-Euler solver for axisymmetric transient heat conduction (Bäuerle 2011, §7.5).

    r-weighted weak form with Gaussian Neumann flux on ds_top (surface-absorption limit).
    `dt` is locked at construction — rebuild to change it.

    Parameters
    ----------
    domain : Domain
    rock : RockConfig
    beam : UniformGaussianBeam
    dt : float
        Timestep [s].

    Attributes
    ----------
    T : fem.Function
        Current temperature field [degrees C], updated by `step()`.
    """

    def __init__(self, domain: Domain, rock: RockConfig,
                 beam: UniformGaussianBeam, dt: float):
        self.domain = domain
        self.rock = rock
        self.beam = beam
        self.dt = dt

        V = domain.V
        T_trial = ufl.TrialFunction(V)
        v = ufl.TestFunction(V)

        self._T_n = fem.Function(V)
        self._T_n.interpolate(lambda x: np.full_like(x[0], rock.initial_temperature))

        self.T = fem.Function(V)
        self.T.x.array[:] = self._T_n.x.array[:]

        r = domain.r
        R = beam.cfg.beam_radius_m
        q_r = beam.I0 * ufl.exp(-2.0 * r**2 / R**2)

        F = (r * rock.density * rock.specific_heat * (T_trial - self._T_n) / dt * v * ufl.dx
             + r * rock.thermal_conductivity * ufl.dot(ufl.grad(T_trial), ufl.grad(v)) * ufl.dx
             - r * q_r * v * domain.ds_top)

        a, L = ufl.system(F)

        self._problem = fem_petsc.LinearProblem(
            a, L, bcs=[domain.bc], petsc_options_prefix="thermal_solver",
            petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        )

    def step(self) -> fem.Function:
        """Advance one timestep. Returns the updated temperature field."""
        T_h = self._problem.solve()
        self.T.x.array[:] = T_h.x.array[:]
        self._T_n.x.array[:] = T_h.x.array[:]
        return self.T
