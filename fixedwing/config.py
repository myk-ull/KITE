from dataclasses import dataclass


@dataclass(frozen=True)
class PoolConfig:
    # OPEN: no source. Startup batch size bounds peak transient deck-build memory.
    build_batch_size: int = 256
    allow_surrogate_decks: bool = False  # plan-aerodeck §8.5: experiment opt-in.


@dataclass(frozen=True)
class PilotConfig:
    # OPEN: no source. Baseline guidance time constants pending teacher calibration.
    position_time_s: float = 8.0
    heading_time_s: float = 3.0
    climb_time_s: float = 8.0
