"""2D plane-strain Cartesian mesh for the M2 elastic model (Kant 2017, Fig 2)."""
from mpi4py import MPI
from dolfinx import mesh

from .config import SimulationConfig


class ElasticDomain:
    """
    2D Cartesian rectangle for plane-strain thermoelastic problems (Kant 2017, Fig 2).

    x ∈ [0, r_max], z ∈ [0, z_max]. Surface at z = 0 (traction-free top),
    deep boundary at z = z_max (fixed u_z). Left/right boundaries fixed u_x.

    Parameters
    ----------
    sim_cfg : SimulationConfig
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
