"""Room-unit data exchanged with a quad response model."""

from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass
class QuadOut:
    """Room-frame state and the optional runner-format inputs and outputs of a tick."""

    truth_pos: torch.Tensor
    truth_vel: torch.Tensor
    est_pos: torch.Tensor
    est_vel: torch.Tensor
    status: torch.Tensor
    truth_rpy: torch.Tensor | None = None
    telemetry: torch.Tensor | None = None
    last_action: torch.Tensor | None = None
    sample_age: torch.Tensor | None = None
    telemetry_source: str | None = None

    @property
    def est_rpy(self) -> torch.Tensor | None:
        """Telemetry roll, legacy pitch (-theta, nose up positive), and yaw in degrees.

        Roll is positive right side down. Yaw is positive toward room +y from takeoff +x.
        """
        return None if self.telemetry is None else self.telemetry[:, 6:9]

    @property
    def gyro(self) -> torch.Tensor | None:
        """Telemetry body x, y, z rates in degrees per second (forward, left, up)."""
        return None if self.telemetry is None else self.telemetry[:, 9:12]

    @property
    def vbat(self) -> torch.Tensor | None:
        """Telemetry terminal battery voltage in volts."""
        return None if self.telemetry is None else self.telemetry[:, 12]


class EpisodeRandom(Protocol):
    def uniform(self, count: int) -> torch.Tensor: ...
    def normal(self, count: int) -> torch.Tensor: ...


class QuadModel(Protocol):
    version: str
    hash: str

    def reset(self, mask, start_pos, start_vel, rng: EpisodeRandom) -> QuadOut: ...
    def step(self, target) -> QuadOut: ...
