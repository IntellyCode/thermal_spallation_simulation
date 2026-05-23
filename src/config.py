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
class RockMechConfig:
    """
    Thermoelastic + fracture properties for a single rock (Kant 2017, Table 1).

    Property ranges come from Kant et al. (2017) Table 1 for Central Aare
    granite. All values evaluated at room temperature — Kant explicitly
    assumes them constant (§2.1).
    """
    youngs_modulus: float       # E   [Pa]
    poisson_ratio: float        # nu  [-]
    fracture_toughness: float   # KIC [Pa m^{1/2}]
    crack_length: float         # a   [m]
    thermal_expansion: float    # alpha [1/K]


@dataclass(frozen=True)
class SimulationConfig:
    """Mesh extent, resolution, and time-stepping controls."""
    r_max: float
    z_max: float
    n_r: int = 0
    n_z: int = 0
    t_final: float = 0.0
    dt: float = 0.0
    h_fine: float = 0.0
    h_coarse: float = 0.0
    r_fine: float = 0.0
    z_fine: float = 0.0


@dataclass(frozen=True)
class Config:
    """
    Top-level simulation configuration.

    `laser` and `rock` are required for M1 thermal work. `rock_mech` is
    optional and only populated for M2+ (thermoelastic / fracture).
    """
    laser: LaserConfig
    rock: RockConfig
    simulation: SimulationConfig
    rock_mech: RockMechConfig | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        with open(path) as f:
            d = json.load(f)
        return cls(
            laser=LaserConfig(**d["laser"]),
            rock=RockConfig(**d["rock"]),
            simulation=SimulationConfig(**d["simulation"]),
            rock_mech=RockMechConfig(**d["rock_mech"]) if "rock_mech" in d else None,
        )
