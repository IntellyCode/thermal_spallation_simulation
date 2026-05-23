"""Base plane-strain thermoelastic solver (Kant 2017, §2.2 / Landau Vol 7 §6)."""
import ufl
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc

from ..config import RockMechConfig


class ElasticSolver:
    """
    Quasi-static 2D plane-strain thermoelastic base solver (Kant 2017, §2.2).

    Solves div sigma = 0 with sigma_ij = lambda eps_kk delta_ij + 2 mu eps_ij
    - (E alpha / (1 - 2 nu)) Theta delta_ij. The domain owns the displacement
    function space and the kinematic Dirichlet BCs; the subclass owns the
    Theta object (Constant or Function) and the stress post-processing.

    Parameters
    ----------
    domain : ElasticDomain or LocalisedDomain
        Must expose .mesh, .V_u, .bcs.
    rock_mech : RockMechConfig
    Theta : fem.Constant or fem.Function
        Temperature jump term in the load form.
    """

    def __init__(self, domain, rock_mech: RockMechConfig, Theta):
        self.rock_mech = rock_mech
        self.mesh = domain.mesh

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

        def eps(w):
            return ufl.sym(ufl.grad(w))

        def sigma_iso(w):
            return lam * ufl.tr(eps(w)) * ufl.Identity(2) + 2.0 * mu * eps(w)

        a = ufl.inner(sigma_iso(u), eps(v)) * ufl.dx
        L = beta * self.Theta * ufl.tr(eps(v)) * ufl.dx

        self.u = fem.Function(V_u)
        self._problem = fem_petsc.LinearProblem(
            a, L, u=self.u, bcs=domain.bcs,
            petsc_options_prefix="elastic_solver",
            petsc_options={
                "ksp_type": "cg",
                "pc_type": "gamg",
                "ksp_rtol": "1e-10",
                "ksp_atol": "1e-12",
            },
        )

        self._V_s = fem.functionspace(self.mesh, ("DG", 0))
