"""Probe grid for sampling FEM solutions at fixed (r, z) points."""
import numpy as np
import dolfinx.geometry as geom
from dolfinx import fem

from .domain import Domain


class ProbeGrid:
    """
    Regular (r, z) grid with pre-located mesh cells for cheap per-step eval.

    Parameters
    ----------
    domain : Domain
    n_r, n_z : int
        Number of probe points along each axis.
    r_max, z_max : float
        Grid extent [m].

    Attributes
    ----------
    pts : ndarray, shape (n_r * n_z, 3)
    cells : ndarray, shape (n_r * n_z,)
    shape : tuple[int, int]
        (n_z, n_r) for reshaping a flat eval to a 2D field.
    r, z : ndarray
        1D coordinate arrays [m].
    """

    def __init__(self, domain: Domain, n_r: int, n_z: int,
                 r_max: float, z_max: float):
        self.r = np.linspace(0.0, r_max, n_r)
        self.z = np.linspace(0.0, z_max, n_z)
        R_grid, Z_grid = np.meshgrid(self.r, self.z, indexing='xy')
        self.pts = np.column_stack([R_grid.ravel(), Z_grid.ravel(),
                                    np.zeros(n_r * n_z)])
        self.shape = (n_z, n_r)

        msh = domain.mesh
        bb_tree = geom.bb_tree(msh, msh.topology.dim)
        cand = geom.compute_collisions_points(bb_tree, self.pts)
        colliding = geom.compute_colliding_cells(msh, cand, self.pts)
        self.cells = np.array([colliding.links(i)[0]
                               for i in range(self.pts.shape[0])])

    def eval(self, T_h: fem.Function) -> np.ndarray:
        """Sample `T_h` at every probe point. Returns a flat array."""
        return T_h.eval(self.pts, self.cells).ravel()
