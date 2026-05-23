"""Axisymmetric thermoelastic solver (Kant 2017, §2.2 / Landau Vol 7 §6 in cylindrical coordinates)."""
import numpy as np
import ufl
from dolfinx import fem, default_scalar_type
from dolfinx.fem import petsc as fem_petsc

from ..config import RockMechConfig


class AxisymmetricElasticSolver:
    """
    Quasi-static axisymmetric thermoelastic solver with Theta declared by type at init and passed by value at solve.

    Solves div sigma = 0 with unknowns (u_r, u_z) and four non-zero strain
    components — eps_rr, eps_zz, eps_rz, eps_theta_theta = u_r / r — using the
    Duhamel-Neumann constitutive law sigma_ij = lambda eps_kk delta_ij
    + 2 mu eps_ij - (E alpha / (1 - 2 nu)) Theta delta_ij. The weak form is
    r-weighted to account for the cylindrical Jacobian. For theta_type="constant",
    Theta is a fem.Constant; solve(value: float) updates it. For
    theta_type="field", Theta is a fem.Function on the thermal scalar space
    domain.V; solve(field: fem.Function) copies its dof array in. The variational
    form is identical in both cases — Theta enters through
    r * beta * Theta * tr_eps(v) * dx. In the uniform-Theta limit,
    sigma_theta_theta = -E alpha Theta / (1 - nu) (Kant Eq 5, axisymmetric form).

    Parameters
    ----------
    domain : AxisymmetricElasticDomain or GradedAxisymmetricDomain
        Must expose .mesh, .V_u, .bcs, .r, and (for theta_type="field") .V.
    rock_mech : RockMechConfig
    theta_type : {"constant", "field"}
    """

    def __init__(self, domain, rock_mech: RockMechConfig, theta_type: str = "constant"):
        if theta_type == "constant":
            Theta = fem.Constant(domain.mesh, default_scalar_type(0.0))
        elif theta_type == "field":
            Theta = fem.Function(domain.V)
        else:
            raise ValueError(f"theta_type must be 'constant' or 'field', got {theta_type!r}")
        self._theta_type = theta_type

        self.rock_mech = rock_mech
        self.mesh = domain.mesh
        self.r = domain.r

        E = rock_mech.youngs_modulus
        nu = rock_mech.poisson_ratio
        alpha = rock_mech.thermal_expansion
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        beta = E * alpha / (1.0 - 2.0 * nu)
        self._lam, self._mu, self._beta = lam, mu, beta

        V_u = domain.V_u
        self.V_u = V_u
        self.Theta = Theta

        u = ufl.TrialFunction(V_u)
        v = ufl.TestFunction(V_u)
        r = self.r

        def eps_rr(w): return w[0].dx(0)
        def eps_zz(w): return w[1].dx(1)
        def eps_rz(w): return 0.5 * (w[0].dx(1) + w[1].dx(0))
        def eps_tt(w): return w[0] / r
        def tr_eps(w): return eps_rr(w) + eps_zz(w) + eps_tt(w)

        def inner_strain(u, v):
            return (eps_rr(u) * eps_rr(v) + eps_zz(u) * eps_zz(v)
                    + eps_tt(u) * eps_tt(v) + 2.0 * eps_rz(u) * eps_rz(v))

        a = r * (lam * tr_eps(u) * tr_eps(v) + 2.0 * mu * inner_strain(u, v)) * ufl.dx
        L = r * beta * self.Theta * tr_eps(v) * ufl.dx

        self.u = fem.Function(V_u)
        self._problem = fem_petsc.LinearProblem(
            a, L, u=self.u, bcs=domain.bcs,
            petsc_options_prefix="axisymmetric_elastic_solver",
            petsc_options={
                "ksp_type": "cg",
                "pc_type": "gamg",
                "ksp_rtol": "1e-10",
                "ksp_atol": "1e-12",
            },
        )

        self._V_s = fem.functionspace(self.mesh, ("DG", 0))
        self._eps_rr = eps_rr
        self._eps_zz = eps_zz
        self._eps_tt = eps_tt
        self._tr_eps = tr_eps

        self._stt_expr = fem.Expression(
            self._sigma_tt_expr(), self._V_s.element.interpolation_points)
        self._srr_expr = fem.Expression(
            self._sigma_rr_expr(), self._V_s.element.interpolation_points)
        self._szz_expr = fem.Expression(
            self._sigma_zz_expr(), self._V_s.element.interpolation_points)
        self._srz_expr = fem.Expression(
            self._sigma_rz_expr(), self._V_s.element.interpolation_points)

        self.sigma_tt = fem.Function(self._V_s)

    def solve(self, Theta) -> np.ndarray:
        """Solve at the given Theta. Returns sigma_theta_theta [Pa] at every element centroid.

        Parameters
        ----------
        Theta : float (theta_type="constant") or fem.Function (theta_type="field")
        """
        if self._theta_type == "constant":
            self.Theta.value = Theta
        else:
            self.Theta.x.array[:] = Theta.x.array[:]
        self._problem.solve()
        self.sigma_tt.interpolate(self._stt_expr)
        return self.sigma_tt.x.array.copy()

    def stress_components(self) -> dict:
        """Return sigma_rr, sigma_theta_theta, sigma_zz, sigma_rz [Pa] at every element centroid."""
        out = {}
        for name, expr in (("rr", self._srr_expr), ("tt", self._stt_expr),
                            ("zz", self._szz_expr), ("rz", self._srz_expr)):
            fn = fem.Function(self._V_s)
            fn.interpolate(expr)
            out[name] = fn.x.array.copy()
        return out

    def _sigma_tt_expr(self):
        """sigma_theta_theta (Kant 2017, Eq 4 in cylindrical coordinates)."""
        return (self._lam * self._tr_eps(self.u)
                + 2.0 * self._mu * self._eps_tt(self.u)
                - self._beta * self.Theta)

    def _sigma_rr_expr(self):
        return (self._lam * self._tr_eps(self.u)
                + 2.0 * self._mu * self._eps_rr(self.u)
                - self._beta * self.Theta)

    def _sigma_zz_expr(self):
        return (self._lam * self._tr_eps(self.u)
                + 2.0 * self._mu * self._eps_zz(self.u)
                - self._beta * self.Theta)

    def _sigma_rz_expr(self):
        return 2.0 * self._mu * 0.5 * (self.u[0].dx(1) + self.u[1].dx(0))
