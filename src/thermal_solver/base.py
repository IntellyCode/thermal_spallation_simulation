"""Base backward-Euler transient heat solver shared by M1 and M3."""
import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc

from ..beam import UniformGaussianBeam
from ..config import RockConfig


class ThermalSolver:
    """
    Base solver for transient heat conduction with a Gaussian surface flux.

    Subclasses provide the domain, the weak-form r-weighting (axisymmetric vs
    Cartesian), and the radial coordinate used by the Gaussian flux term.
    `dt` is locked at construction — rebuild to change it.

    Parameters
    ----------
    domain : Domain or LocalisedDomain
        Must expose .mesh, .V, .bc, .ds_top.
    rock : RockConfig
    beam : UniformGaussianBeam
    dt : float
        Timestep [s].

    Attributes
    ----------
    T : fem.Function
        Current temperature field [degrees C], updated by step().
    """

    def __init__(self, domain, rock: RockConfig,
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

        F = self._build_weak_form(T_trial, v)
        a, L = ufl.system(F)

        self._problem = fem_petsc.LinearProblem(
            a, L, bcs=[domain.bc], petsc_options_prefix="thermal_solver",
            petsc_options={
                "ksp_type": "cg",
                "pc_type": "hypre",
                "pc_hypre_type": "boomeramg",
                "ksp_rtol": "1e-10",
                "ksp_atol": "1e-12",
            },
        )

    def _build_weak_form(self, T_trial, v):
        """Return UFL weak form F (a - L). Subclasses must override."""
        raise NotImplementedError

    def step(self) -> fem.Function:
        """Advance one timestep. Returns the updated temperature field."""
        T_h = self._problem.solve()
        self.T.x.array[:] = T_h.x.array[:]
        self._T_n.x.array[:] = T_h.x.array[:]
        return self.T
