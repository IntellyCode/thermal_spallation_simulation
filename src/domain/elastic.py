"""2D plane-strain Cartesian mesh for the M2 elastic model (Kant 2017, Fig 2)."""
import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh

from ..config import SimulationConfig


class ElasticDomain:
    """
    2D Cartesian rectangle for plane-strain thermoelastic problems (Kant 2017, Fig 2).

    x ∈ [0, r_max], z ∈ [0, z_max]. Surface at z = 0 (traction-free top),
    deep boundary at z = z_max (fixed u_z). Left/right boundaries fixed u_x.
    Owns the displacement function space V_u and the kinematic Dirichlet BCs;
    leaks no rock or solver state.

    Parameters
    ----------
    sim_cfg : SimulationConfig

    Attributes
    ----------
    mesh, V_u, bcs, r_max, z_max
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

        V_ux, _ = V_u.sub(0).collapse()
        V_uz, _ = V_u.sub(1).collapse()

        left_dofs = fem.locate_dofs_geometrical(
            (V_u.sub(0), V_ux), lambda x: np.isclose(x[0], 0.0))
        right_dofs = fem.locate_dofs_geometrical(
            (V_u.sub(0), V_ux), lambda x: np.isclose(x[0], sim_cfg.r_max))
        bottom_dofs = fem.locate_dofs_geometrical(
            (V_u.sub(1), V_uz), lambda x: np.isclose(x[1], sim_cfg.z_max))

        zero_x = fem.Function(V_ux)
        zero_z = fem.Function(V_uz)
        self.bcs = [
            fem.dirichletbc(zero_x, left_dofs, V_u.sub(0)),
            fem.dirichletbc(zero_x, right_dofs, V_u.sub(0)),
            fem.dirichletbc(zero_z, bottom_dofs, V_u.sub(1)),
        ]
