"""Axisymmetric (r, z) thermal solver for the M1 model (Bäuerle 2011, §7.5)."""
import ufl

from .base import ThermalSolver


class AxisymmetricThermalSolver(ThermalSolver):
    """
    M1 backward-Euler solver for axisymmetric transient heat conduction (Bäuerle 2011, §7.5).

    r-weighted weak form with Gaussian Neumann flux on ds_top (surface-absorption limit).
    """

    def _build_weak_form(self, T_trial, v):
        rock = self.rock
        r = self.domain.r
        R = self.beam.cfg.beam_radius_m
        q_r = self.beam.I0 * ufl.exp(-2.0 * r**2 / R**2)

        return (r * rock.density * rock.specific_heat * (T_trial - self._T_n) / self.dt * v * ufl.dx
                + r * rock.thermal_conductivity * ufl.dot(ufl.grad(T_trial), ufl.grad(v)) * ufl.dx
                - r * q_r * v * self.domain.ds_top)
