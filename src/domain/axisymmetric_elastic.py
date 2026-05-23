"""Axisymmetric (r, z) mesh for the M2.5 thermoelastic model (Kant 2017, §2.2 in cylindrical form)."""
import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import fem, mesh

from ..config import SimulationConfig


class AxisymmetricElasticDomain:
    """
    Axisymmetric (r, z) rectangle for thermoelastic problems with lateral isotropy.

    r in [0, r_max], z in [0, z_max]. Surface at z = 0 (traction-free top),
    deep boundary at z = z_max (fixed u_z). u_r = 0 on the axis (r = 0) and on
    the far-radial boundary (r = r_max) — the latter enforces Kant's lateral
    confinement assumption (eps_xx = eps_yy = 0 around the crack, here mapped
    to eps_rr = eps_theta_theta confinement via u_r = 0).

    Parameters
    ----------
    sim_cfg : SimulationConfig

    Attributes
    ----------
    mesh, V_u, bcs, r, r_max, z_max
    """

    def __init__(self, sim_cfg: SimulationConfig):
        self.mesh = mesh.create_rectangle(
            MPI.COMM_WORLD,
            [[0.0, 0.0], [sim_cfg.r_max, sim_cfg.z_max]],
            [sim_cfg.n_r, sim_cfg.n_z],
            cell_type=mesh.CellType.triangle,
        )
        self.r_max = sim_cfg.r_max
        self.z_max = sim_cfg.z_max

        V_u = fem.functionspace(self.mesh, ("Lagrange", 1, (2,)))
        self.V_u = V_u

        V_ur, _ = V_u.sub(0).collapse()
        V_uz, _ = V_u.sub(1).collapse()

        axis_dofs = fem.locate_dofs_geometrical(
            (V_u.sub(0), V_ur), lambda x: np.isclose(x[0], 0.0))
        far_radial_dofs = fem.locate_dofs_geometrical(
            (V_u.sub(0), V_ur), lambda x: np.isclose(x[0], sim_cfg.r_max))
        bottom_dofs = fem.locate_dofs_geometrical(
            (V_u.sub(1), V_uz), lambda x: np.isclose(x[1], sim_cfg.z_max))

        zero_r = fem.Function(V_ur)
        zero_z = fem.Function(V_uz)
        self.bcs = [
            fem.dirichletbc(zero_r, axis_dofs, V_u.sub(0)),
            fem.dirichletbc(zero_r, far_radial_dofs, V_u.sub(0)),
            fem.dirichletbc(zero_z, bottom_dofs, V_u.sub(1)),
        ]

        self.r = ufl.SpatialCoordinate(self.mesh)[0]
