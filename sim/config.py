"""Frozen build-scope configuration for the v0 simulation."""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from contracts.api import RoomConfig, room_to_game
from fixedwing.api import LOAD_MAX, LOAD_MIN, PilotConfig, PoolConfig
from quadcopter.api import StubQuadConfig


@dataclass(frozen=True)
class Clock:
    hz: int = 100  # Real MLP #2 runner, plan-sim §5.
    ticks_per_step: int = 10  # P3, plan-sim §5.

    @property
    def dt(self):
        return 1 / self.hz

    @property
    def brain_dt(self):
        return self.ticks_per_step / self.hz


@dataclass(frozen=True)
class World:
    room: RoomConfig = field(default_factory=RoomConfig)
    terrain_path: str = "sim/terrain/blue_mountains.pt"  # S2.
    flat_ground: bool = False  # Spec §§0, 8.5.
    marker_z_m: float = 0.0  # Plan-sim §8.1, marker at the terrain datum.


@dataclass(frozen=True)
class Start:
    range_min_m: float = 160.0  # OPEN: no source. S4 calibration; §8.4 geometric lower bound applies.
    range_max_m: float = 250.0  # OPEN: no source. S4 calibration.
    height_agl_m: float = 90.0  # OPEN: no source. S4 calibration.
    heading_spread_deg: float = 10.0  # OPEN: no source. S4 calibration.


@dataclass(frozen=True)
class Rules:
    reach_m: float = room_to_game(0.15)  # P2 and plan-sim §10.2.
    tag_m: float = room_to_game(0.5)  # P2 and plan-sim §10.2.
    start_nogo_m: float = room_to_game(0.8)  # P2, view metadata only.
    min_load: float = LOAD_MIN  # 14 CFR 23.337(b), agreed S7.
    max_load: float = LOAD_MAX  # 14 CFR 23.337(a), agreed S7.
    terminate_reached: bool = True  # Build scope §0.
    terminate_tagged: bool = True  # Build scope §0.
    timeout_s: float | None = None  # If absent, compute the §8.4 time budget from the initial bank.


@dataclass(frozen=True)
class Logging:
    hz: int = 10  # Plan-sim §12. Set to 100 for per-physics-tick samples.


@dataclass(frozen=True)
class SimConfig:
    clock: Clock = field(default_factory=Clock)
    world: World = field(default_factory=World)
    start: Start = field(default_factory=Start)
    rules: Rules = field(default_factory=Rules)
    logging: Logging = field(default_factory=Logging)
    pool: PoolConfig = field(default_factory=PoolConfig)
    pilot: PilotConfig = field(default_factory=PilotConfig)
    quad: StubQuadConfig = field(default_factory=StubQuadConfig)
    fallback: str = "error"  # S19, use "bank" to flag and replace rejected rows.

    def __post_init__(self):
        if self.clock != Clock() or self.quad.dt != self.clock.dt:
            raise ValueError("v0 uses a 100 Hz tick and ten ticks per step")
        room = self.world.room
        if not (room.half_width_m > 0 and 0 < room.min_z_m < room.max_z_m):
            raise ValueError("room box and quad band are invalid")
        rules, start = self.rules, self.start
        lower_bound = math.sqrt(2) * room_to_game(room.half_width_m) + rules.tag_m
        if not (
            lower_bound < start.range_min_m <= start.range_max_m < math.inf
            and 0 < start.height_agl_m < math.inf
            and 0 <= start.heading_spread_deg <= 180
        ):
            raise ValueError("start geometry must be finite and start beyond the box diagonal plus tag radius")
        if not (0 < rules.reach_m and 0 < rules.tag_m and rules.min_load < 0 and rules.max_load > 1):
            raise ValueError("invalid physical rule settings")
        if rules.timeout_s is not None and not 0 < rules.timeout_s < math.inf:
            raise ValueError("timeout must be positive and finite")
        if self.logging.hz not in (self.clock.hz // self.clock.ticks_per_step, self.clock.hz):
            raise ValueError("logging runs at either the brain clock or physics clock")
        if self.fallback not in ("error", "bank"):
            raise ValueError("fallback must be 'error' or 'bank'")


def config_dict(cfg):
    return asdict(cfg)


def load_config(path):
    return config_from_dict(json.loads(Path(path).read_text()))


def config_from_dict(data):
    data = dict(data)
    sections = {
        "clock": Clock,
        "start": Start,
        "rules": Rules,
        "logging": Logging,
        "pool": PoolConfig,
        "pilot": PilotConfig,
        "quad": StubQuadConfig,
    }
    for key, cls in sections.items():
        if key in data:
            data[key] = cls(**data[key])
    if "world" in data:
        world = dict(data["world"])
        if "room" in world:
            world["room"] = RoomConfig(**world["room"])
        data["world"] = World(**world)
    return SimConfig(**data)
