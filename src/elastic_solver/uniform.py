"""Uniform-Theta thermoelastic solver for the M2 model (Kant 2017, §2.2)."""
import numpy as np
import ufl
from dolfinx import fem, default_scalar_type

from ..config import RockMechConfig
from ..domain import ElasticDomain
from .base import ElasticSolver


class UniformElasticSolver(ElasticSolver):
    """
    M2 thermoelastic solver: uniform temperature jump Theta (Kant 2017, Eq 5).

    Theta is held as a fem.Constant; solve(Theta) updates its value and returns
    sigma_xx [Pa] at every element centroid.

    Parameters
    ----------
    domain : ElasticDomain
    rock_mech : RockMechConfig
    """

    def __init__(self, domain: ElasticDomain, rock_mech: RockMechConfig):
        Theta = fem.Constant(domain.mesh, default_scalar_type(0.0))
        super().__init__(domain, rock_mech, Theta)
        self._sxx_expr = fem.Expression(
            self._sigma_xx_expr(), self._V_s.element.interpolation_points)

    def solve(self, Theta: float) -> np.ndarray:
        """Solve at uniform Theta [K]. Returns sigma_xx [Pa] at every element centroid."""
        self.Theta.value = Theta
        self._problem.solve()
        sxx_fn = fem.Function(self._V_s)
        sxx_fn.interpolate(self._sxx_expr)
        return sxx_fn.x.array.copy()

    def _sigma_xx_expr(self):
        """UFL expression for sigma_xx (Kant 2017, Eq 4)."""
        eps = ufl.sym(ufl.grad(self.u))
        return (self._lam * ufl.tr(eps) + 2.0 * self._mu * eps[0, 0]
                - self._beta * self.Theta)
