"""Configuration dataclasses loaded from JSON."""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LaserConfig:
    """Gaussian laser source parameters."""
    power_W: float
    beam_radius_m: float


@dataclass(frozen=True)
class RockConfig:
    """Thermal and mechanical rock properties."""
    density: float
    specific_heat: float
    thermal_conductivity: float
    initial_temperature: float

    @property
    def thermal_diffusivity(self) -> float:
        """
        Thermal diffusivity D = k / (rho * Cv) [m^2/s] (Bauerle 2011, Ch. 2).
        """
        return self.thermal_conductivity / (self.density * self.specific_heat)


@dataclass(frozen=True)
class SimulationConfig:
    """Mesh extent, resolution, and time-stepping controls."""
    r_max: float
    z_max: float
    n_r: int
    n_z: int
    t_final: float
    dt: float


@dataclass(frozen=True)
class Config:
    """Top-level simulation configuration."""
    laser: LaserConfig
    rock: RockConfig
    simulation: SimulationConfig

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        with open(path) as f:
            d = json.load(f)
        return cls(
            laser=LaserConfig(**d["laser"]),
            rock=RockConfig(**d["rock"]),
            simulation=SimulationConfig(**d["simulation"]),
        )
