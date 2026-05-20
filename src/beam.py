"""Gaussian laser beam intensity model (Han et al. 2017)."""
import numpy as np

from .config import LaserConfig


class UniformGaussianBeam:
    """Single-spot TEM00 Gaussian beam with no temporal modulation."""

    def __init__(self, cfg: LaserConfig):
        """Store the laser configuration."""
        self.cfg = cfg

    @property
    def I0(self) -> float:
        """On-axis peak intensity (Han et al. 2017 Eq 2)."""
        return 2.0 * self.cfg.power_W / (np.pi * self.cfg.beam_radius_m**2)

    def intensity(self, r):
        """Radial Gaussian intensity profile (Han et al. 2017 Eq 1)."""
        return self.I0 * np.exp(-2.0 * r**2 / self.cfg.beam_radius_m**2)
