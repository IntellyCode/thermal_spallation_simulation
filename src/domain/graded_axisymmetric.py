"""Block-structured axisymmetric (r, z) mesh for the M3 coupled thermal-elastic model."""
import numpy as np
import ufl
import gmsh
from mpi4py import MPI
from dolfinx import fem, mesh
from dolfinx.io.gmsh import model_to_mesh

from ..config import SimulationConfig


class GradedAxisymmetricDomain:
    """
    Axisymmetric (r, z) mesh shared by the M3 thermal and elastic solvers.

    Fine sub-rectangle A = [0, R_FINE] x [0, Z_FINE] is transfinite at H_FINE
    (2 um) with "Left" diagonals, so every axis-row triangle has an edge on
    r = 0. The rest of the domain is meshed by Delaunay with a Distance +
    Threshold size field that grows the cell size from H_FINE near A to
    H_COARSE far from it, with Mesh.MeshSizeExtendFromBoundary = 0 to stop
    A's 501 boundary nodes from forcing fine cells throughout the
    Delaunay region (gmsh tutorial t10). The same mesh feeds the
    axisymmetric thermal solver (V, bc, ds_top, r) and the axisymmetric
    elastic solver (V_u, bcs, r).

    Parameters
    ----------
    sim_cfg : SimulationConfig
        Only r_max and z_max are read.
    T_init : float
        Far-field temperature [degrees C] for the thermal Dirichlet BC.

    Attributes
    ----------
    mesh, r, V, bc, ds_top, V_u, bcs, r_max, z_max
    """

    H_FINE = 2.0e-6
    H_COARSE = 3.0e-3
    R_FINE = 1.0e-3
    Z_FINE = 3.0e-5
    RAMP = 5.0e-3

    def __init__(self, sim_cfg: SimulationConfig, T_init: float):
        r_max = sim_cfg.r_max
        z_max = sim_cfg.z_max

        n_r_fine = int(round(self.R_FINE / self.H_FINE)) + 1
        n_z_fine = int(round(self.Z_FINE / self.H_FINE)) + 1

        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("graded_axisymmetric")

        rect_A = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, self.R_FINE, self.Z_FINE)
        rect_outer = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, r_max, z_max)
        gmsh.model.occ.synchronize()

        out, _ = gmsh.model.occ.cut([(2, rect_outer)], [(2, rect_A)],
                                    removeObject=True, removeTool=False)
        gmsh.model.occ.synchronize()

        gmsh.model.occ.fragment([(2, rect_A)], out)
        gmsh.model.occ.synchronize()

        surfaces = gmsh.model.getEntities(2)
        a_tag = None
        outer_tags = []
        for _, tag in surfaces:
            cx, cy, _ = gmsh.model.occ.getCenterOfMass(2, tag)
            if cx < self.R_FINE and cy < self.Z_FINE:
                a_tag = tag
            else:
                outer_tags.append(tag)

        a_edges = [t for _, t in gmsh.model.getBoundary([(2, a_tag)], oriented=False)]
        a_bottom = a_top = a_left = a_right = None
        for et in a_edges:
            cx, cy, _ = gmsh.model.occ.getCenterOfMass(1, et)
            if np.isclose(cy, 0.0): a_bottom = et
            elif np.isclose(cy, self.Z_FINE): a_top = et
            elif np.isclose(cx, 0.0): a_left = et
            elif np.isclose(cx, self.R_FINE): a_right = et

        gmsh.model.mesh.setTransfiniteCurve(a_bottom, n_r_fine)
        gmsh.model.mesh.setTransfiniteCurve(a_top, n_r_fine)
        gmsh.model.mesh.setTransfiniteCurve(a_left, n_z_fine)
        gmsh.model.mesh.setTransfiniteCurve(a_right, n_z_fine)
        gmsh.model.mesh.setTransfiniteSurface(a_tag, "Left")

        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", [a_top, a_right])
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 500)

        f_thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thr, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMin", self.H_FINE)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMax", self.H_COARSE)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMin", 0.0)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMax", self.RAMP)
        gmsh.model.mesh.field.setAsBackgroundMesh(f_thr)

        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 5)

        gmsh.model.addPhysicalGroup(2, [a_tag] + outer_tags, tag=1)
        gmsh.model.mesh.generate(2)

        self.mesh = model_to_mesh(gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2).mesh
        gmsh.finalize()

        self.r_max = r_max
        self.z_max = z_max

        self.V = fem.functionspace(self.mesh, ("Lagrange", 1))

        def far_field(x):
            return np.logical_or(np.isclose(x[1], z_max), np.isclose(x[0], r_max))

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

        self.V_u = fem.functionspace(self.mesh, ("Lagrange", 1, (2,)))
        V_ur, _ = self.V_u.sub(0).collapse()
        V_uz, _ = self.V_u.sub(1).collapse()

        axis_dofs = fem.locate_dofs_geometrical(
            (self.V_u.sub(0), V_ur), lambda x: np.isclose(x[0], 0.0))
        far_radial_dofs = fem.locate_dofs_geometrical(
            (self.V_u.sub(0), V_ur), lambda x: np.isclose(x[0], r_max))
        bottom_dofs = fem.locate_dofs_geometrical(
            (self.V_u.sub(1), V_uz), lambda x: np.isclose(x[1], z_max))

        zero_r = fem.Function(V_ur)
        zero_z = fem.Function(V_uz)
        self.bcs = [
            fem.dirichletbc(zero_r, axis_dofs, self.V_u.sub(0)),
            fem.dirichletbc(zero_r, far_radial_dofs, self.V_u.sub(0)),
            fem.dirichletbc(zero_z, bottom_dofs, self.V_u.sub(1)),
        ]
