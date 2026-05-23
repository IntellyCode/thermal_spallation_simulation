"""Plane-strain thermoelastic solver for the M2 model (Kant 2017, §2.2)."""
import numpy as np
import ufl
from dolfinx import fem, default_scalar_type
from dolfinx.fem import petsc as fem_petsc

from .config import RockMechConfig
from .elastic_domain import ElasticDomain


class ElasticSolver:
    """
    Quasi-static 2D plane-strain thermoelastic solver (Landau Vol 7 §6, Kant 2017 §2.2).

    Solves div sigma = 0 with sigma_ij = lambda eps_kk delta_ij + 2 mu eps_ij
    - (E alpha / (1 - 2 nu)) Theta delta_ij on Kant Fig 2 geometry. BCs:
    u_x = 0 on left/right, u_z = 0 on bottom, traction-free top.

    Parameters
    ----------
    domain : ElasticDomain
    rock_mech : RockMechConfig
    """

    def __init__(self, domain: ElasticDomain, rock_mech: RockMechConfig):
        self.rock_mech = rock_mech
        self.mesh = domain.mesh

        E = rock_mech.youngs_modulus
        nu = rock_mech.poisson_ratio
        alpha = rock_mech.thermal_expansion
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        beta = E * alpha / (1.0 - 2.0 * nu)
        self._lam, self._mu, self._beta = lam, mu, beta

        V_u = fem.functionspace(self.mesh, ("Lagrange", 1, (2,)))
        self.V_u = V_u
        self.Theta = fem.Constant(self.mesh, default_scalar_type(0.0))

        u = ufl.TrialFunction(V_u)
        v = ufl.TestFunction(V_u)

        def eps(w):
            return ufl.sym(ufl.grad(w))

        def sigma_iso(w):
            return lam * ufl.tr(eps(w)) * ufl.Identity(2) + 2.0 * mu * eps(w)

        a = ufl.inner(sigma_iso(u), eps(v)) * ufl.dx
        L = beta * self.Theta * ufl.tr(eps(v)) * ufl.dx

        V_ux, _ = V_u.sub(0).collapse()
        V_uz, _ = V_u.sub(1).collapse()

        left_dofs = fem.locate_dofs_geometrical(
            (V_u.sub(0), V_ux), lambda x: np.isclose(x[0], 0.0))
        right_dofs = fem.locate_dofs_geometrical(
            (V_u.sub(0), V_ux), lambda x: np.isclose(x[0], domain.r_max))
        bottom_dofs = fem.locate_dofs_geometrical(
            (V_u.sub(1), V_uz), lambda x: np.isclose(x[1], domain.z_max))

        zero_x = fem.Function(V_ux)
        zero_z = fem.Function(V_uz)
        bcs = [
            fem.dirichletbc(zero_x, left_dofs, V_u.sub(0)),
            fem.dirichletbc(zero_x, right_dofs, V_u.sub(0)),
            fem.dirichletbc(zero_z, bottom_dofs, V_u.sub(1)),
        ]

        self.u = fem.Function(V_u)
        self._problem = fem_petsc.LinearProblem(
            a, L, u=self.u, bcs=bcs,
            petsc_options_prefix="elastic_solver",
            petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        )

        # DG0 space for post-processing sigma_xx as a piecewise-constant field.
        self._V_s = fem.functionspace(self.mesh, ("DG", 0))
        self._sxx_expr = fem.Expression(
            self.sigma_xx_expr(), self._V_s.element.interpolation_points)

    def solve(self, Theta: float) -> np.ndarray:
        """Solve at uniform Theta [K]. Returns sigma_xx [Pa] at every element centroid."""
        self.Theta.value = Theta
        self._problem.solve()
        sxx_fn = fem.Function(self._V_s)
        sxx_fn.interpolate(self._sxx_expr)
        return sxx_fn.x.array.copy()

    def sigma_xx_expr(self) -> ufl.core.expr.Expr:
        """UFL expression for sigma_xx (Kant 2017, Eq 4 / Landau Vol 7 §6)."""
        eps = ufl.sym(ufl.grad(self.u))
        return (self._lam * ufl.tr(eps) + 2.0 * self._mu * eps[0, 0]
                - self._beta * self.Theta)
