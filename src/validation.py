"""Validation helpers comparing FEM solutions against analytical fields."""
from typing import Callable
import numpy as np
from dolfinx import fem

from .probes import ProbeGrid


class FieldErrorAccumulator:
    """
    Per-timestep L2 (RMS over probes) and max-norm error vs an analytical field.

    Parameters
    ----------
    probes : ProbeGrid
    analytical_fn : Callable[[float, float, float], float]
        Pointwise reference temperature ``f(r, z, t) -> float`` [degrees C].

    Attributes
    ----------
    t, T_centre, l2, max_err : ndarray
        Recorded time, beam-centre FEM temperature, RMS error, max error.
    """

    def __init__(self, probes: ProbeGrid,
                 analytical_fn: Callable[[float, float, float], float]):
        self.probes = probes
        self.analytical_fn = analytical_fn
        self._t, self._T_centre, self._l2, self._max = [], [], [], []

    def record(self, t: float, T_h: fem.Function):
        """Append L2 and max error at time `t`."""
        T_fem = self.probes.eval(T_h)
        T_ana = np.array([self.analytical_fn(self.probes.pts[i, 0],
                                             self.probes.pts[i, 1], t)
                          for i in range(self.probes.pts.shape[0])])
        diff = T_fem - T_ana
        self._t.append(t)
        self._T_centre.append(T_fem[0])
        self._l2.append(np.sqrt(np.mean(diff**2)))
        self._max.append(np.max(np.abs(diff)))

    @property
    def t(self): return np.asarray(self._t)

    @property
    def T_centre(self): return np.asarray(self._T_centre)

    @property
    def l2(self): return np.asarray(self._l2)

    @property
    def max_err(self): return np.asarray(self._max)
