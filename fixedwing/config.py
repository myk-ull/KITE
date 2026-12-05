from dataclasses import dataclass


@dataclass(frozen=True)
class PoolConfig:
    # OPEN: no source. Startup batch size bounds peak transient deck-build memory.
    build_batch_size: int = 256
    allow_surrogate_decks: bool = False  # plan-aerodeck §8.5: experiment opt-in.


@dataclass(frozen=True)
class PilotConfig:
    # OPEN: no source. Historical baseline for comparison and unmodified pools.
    position_time_s: float = 8.0
    heading_time_s: float = 3.0
    climb_time_s: float = 8.0
    # Beard & McLain (2012), pp. 96–97, give 5–10× between successive loops.
    bandwidth_separation: float = 5.0
