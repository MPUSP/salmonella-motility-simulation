# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
from dataclasses import dataclass
import numpy as np  # pyright: ignore[reportMissingImports]


@dataclass(frozen=True)
class MotilityParameters:
    """Phenotype- and medium-specific model parameters loaded from CSV.

    ``stall_probability`` is the chance that one contact with one obstacle ends
    in a stall, as `README.md` describes it. Set
    ``dynamics.stall_draw_per_contact`` to ``false`` to restore the release
    1.0.0 reading, where the same number was a per-time-step probability.

    ``reorientation_duration_s`` is a legacy parameter. The default dynamics
    reorient instantaneously, so nothing reads it. It is only used when
    ``dynamics.instantaneous_reorientation`` is ``false``, and it is therefore
    optional in the parameter CSV.
    """

    phenotype: str
    medium: str
    color: str
    motile_fraction: float
    run_speed_um_s: float
    rotational_diffusion_rad2_s: float
    reorientation_rate_s: float
    turn_angle_sd_rad: float
    passive_diffusion_um2_s: float
    stall_probability: float
    stall_mean_duration_s: float
    reorientation_duration_s: float = 0.0


@dataclass(frozen=True)
class ObstacleField:
    """Simple non-overlapping disk field used for the agarose-like mesh."""

    x_um: np.ndarray
    y_um: np.ndarray
    r_um: np.ndarray

    @property
    def n_obstacles(self) -> int:
        return int(self.x_um.size)
