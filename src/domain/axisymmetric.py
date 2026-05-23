"""Axisymmetric rectangular FEM domain for the M1 thermal model."""
import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import fem, mesh

from ..config import SimulationConfig


class Domain:
    """
    Axisymmetric (r, z) rectangle with Lagrange-1 space and boundary conditions (Han et al. 2017, §2).

    Parameters
    ----------
    sim_cfg : SimulationConfig
    T_init : float
        Far-field temperature [degrees C] for the Dirichlet BC.

    Attributes
    ----------
    mesh, V, bc, ds_top, r
    """

    def __init__(self, sim_cfg: SimulationConfig, T_init: float):
        self.mesh = mesh.create_rectangle(
            MPI.COMM_WORLD,
            [[0.0, 0.0], [sim_cfg.r_max, sim_cfg.z_max]],
            [sim_cfg.n_r, sim_cfg.n_z],
            cell_type=mesh.CellType.triangle,
        )
        self.V = fem.functionspace(self.mesh, ("Lagrange", 1))

        def far_field(x):
            return np.logical_or(np.isclose(x[1], sim_cfg.z_max),
                                 np.isclose(x[0], sim_cfg.r_max))

        self.bc = fem.dirichletbc(
            fem.Constant(self.mesh, T_init),
            fem.locate_dofs_geometrical(self.V, far_field),
            self.V,
        )

        fdim = self.mesh.topology.dim - 1
        top_facets = mesh.locate_entities_boundary(
            self.mesh, fdim, lambda x: np.isclose(x[1], 0.0))
        nf = self.mesh.topology.index_map(fdim).size_local
        markers = np.zeros(nf, dtype=np.int32)
        markers[top_facets] = 1
        ft = mesh.meshtags(self.mesh, fdim, np.arange(nf, dtype=np.int32), markers)
        self.ds_top = ufl.Measure("ds", domain=self.mesh, subdomain_data=ft, subdomain_id=1)

        self.r = ufl.SpatialCoordinate(self.mesh)[0]
