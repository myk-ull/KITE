"""Frozen build-scope configuration for the v0 simulation."""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from contracts.api import RoomConfig, room_to_game
from fixedwing.api import LOAD_MAX, LOAD_MIN, SPEED_MAX, PilotConfig, PoolConfig
from quadcopter.api import StubQuadConfig

# Stage 0 room height (external/cfsim/docs/deploy.md §2.4) minus the top
# margin in external/cfsim/deploy/safety.py RoomConfig.fence_for.
SIM_ROOM_CEILING_M = 2.5 - 0.5
GRAVITY = 9.80665  # BIPM conventional standard gravity, also used by aerodeck.
TELLO_PATH_FLOOR_ROOM_M = 1.3  # P2, plan-tasks §2 and the Tello player's MIN_PATH_HEIGHT_M.
# Upper end of the project design span range, plan-aerodeck §15 O1.
MAX_DESIGN_HALF_SPAN_M = 6.0 / 2

# Bitcraze Crazyflie 2.1+ datasheet §8 reports 92 mm motor-to-motor.
# https://www.bitcraze.io/documentation/hardware/crazyflie_2_1_plus/crazyflie_2_1_plus-datasheet.pdf
# Bitcraze Propeller 47-17 (black) datasheet §1 gives a 47 mm diameter.
# https://www.bitcraze.io/documentation/hardware/propellers_47_17_black/propellers_47_17_black-datasheet.pdf
QUAD_COLLISION_RADIUS_M = room_to_game((0.092 + 0.047) / 2)
# Plan-quad §2, MLP #2's mean position-estimate error in cfsim (estimate).
QUAD_MARKER_ESTIMATE_MARGIN_M = room_to_game(0.13)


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
    room: RoomConfig = field(default_factory=lambda: RoomConfig(max_z_m=SIM_ROOM_CEILING_M))
    terrain_path: str = "sim/terrain/blue_mountains.pt"  # S2.
    flat_ground: bool = False  # Spec §§0, 8.5.
    marker_z_m: float = 0.0  # Fixed height used by legacy manifests and the current reset path.


@dataclass(frozen=True)
class Start:
    range_min_m: float = 160.0  # OPEN: no source. S4 calibration; §8.4 geometric lower bound applies.
    range_max_m: float = 250.0  # OPEN: no source. S4 calibration.
    height_agl_m: float = 90.0  # OPEN: no source. S4 calibration.
    heading_spread_deg: float = 10.0  # OPEN: no source. S4 calibration.
    # Plan-sim §8.4: sample the room box, excluding the square around the
    # no-go disk when the rule is on. Overrides are S3 calibration geometry.
    quad_inner_game_m: float | None = None
    quad_outer_game_m: float | None = None
    # OPEN: no source. Optional unsigned angular range from the fixed-wing start bearing.
    quad_relative_bearing_deg: tuple[float, float] | None = None
    tello_stage: bool = False  # Job AC: indoor launch and marker geometry for Tello playback.


@dataclass(frozen=True)
class Rules:
    reach_m: float = room_to_game(0.15)  # P2 and plan-sim §10.2.
    tag_m: float = room_to_game(0.5)  # P2 and plan-sim §10.2.
    start_nogo_m: float = room_to_game(0.8)  # P2 / architecture D4, plan-sim §10.2.
    min_load: float = LOAD_MIN  # 14 CFR 23.337(b), agreed S7.
    max_load: float = LOAD_MAX  # 14 CFR 23.337(a), agreed S7.
    terminate_reached: bool = True  # Build scope §0.
    terminate_tagged: bool = True  # Build scope §0.
    timeout_s: float | None = None  # If absent, compute the §8.4 time budget from the initial bank.
    enforce_quad_nogo: bool = True  # Plan-sim §10.2, enabled for G1 onward.
    reach_in_3d: bool = True  # Reach sphere at a sampled height (user, 2026-12-05), plan-sim §10.2.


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
    goal_safety: bool = True  # S23. Disable to replay pre-S23 flights.
    # OPEN: no source. Half the load increment from level flight; shared
    # by the fixed-wing reference guard, teacher and proximity cost.
    load_reserve_fraction: float = 0.5

    @property
    def quad_start_bounds_m(self):
        inner = self.start.quad_inner_game_m
        outer = self.start.quad_outer_game_m
        if inner is None:
            inner = self.rules.start_nogo_m if self.rules.enforce_quad_nogo else 0.0
        if outer is None:
            outer = room_to_game(self.world.room.half_width_m)
        return inner, outer

    @property
    def marker_ceiling_m(self):
        # Plan-sim §8.4: room fence top ×50 less the estimated quad position margin.
        reserve = QUAD_MARKER_ESTIMATE_MARGIN_M
        if self.start.tello_stage:
            # Keep the entire reach sphere below the simulated fence top.
            reserve = max(reserve, self.rules.reach_m)
        return room_to_game(self.world.room.max_z_m) - reserve

    @property
    def marker_floor_m(self):
        floor = room_to_game(self.world.room.min_z_m)
        if self.start.tello_stage:
            # Job AC: the bottom of the reach sphere must respect the player floor.
            floor = max(floor, room_to_game(TELLO_PATH_FLOOR_ROOM_M) + self.rules.reach_m)
        return floor

    @property
    def quad_launch_ceiling_room_m(self):
        ceiling = self.world.room.max_z_m
        if self.start.tello_stage:
            ceiling = min(ceiling, RoomConfig().max_z_m)  # P2 launch band only.
        return ceiling

    def limit_turn_radius_m(self, speed):
        # Plan-sim §8.4: a coordinated level turn at the S7 structural limit.
        return speed**2 / (GRAVITY * math.sqrt(self.rules.max_load**2 - 1))

    def __post_init__(self):
        if self.clock != Clock() or self.quad.dt != self.clock.dt:
            raise ValueError("v0 uses a 100 Hz tick and ten ticks per step")
        room = self.world.room
        if not (room.half_width_m > 0 and 0 < room.min_z_m < room.max_z_m):
            raise ValueError("room box and quad band are invalid")
        rules, start = self.rules, self.start
        if not (
            0 < rules.reach_m
            and 0 < rules.tag_m
            and 0 < rules.start_nogo_m < math.inf
            and rules.min_load < 0
            and rules.max_load > 1
        ):
            raise ValueError("invalid physical rule settings")
        if not (
            0 < start.range_min_m <= start.range_max_m < math.inf
            and 0 < start.height_agl_m < math.inf
            and 0 <= start.heading_spread_deg <= 180
        ):
            raise ValueError("start geometry must be finite and ordered")
        contact = MAX_DESIGN_HALF_SPAN_M + QUAD_COLLISION_RADIUS_M
        half_width = room_to_game(room.half_width_m)
        if start.tello_stage:
            if not self.world.flat_ground or not rules.reach_in_3d:
                raise ValueError("Tello stage starts need flat ground and a reach sphere")
            if room.half_width_m > RoomConfig().half_width_m or room.max_z_m > SIM_ROOM_CEILING_M:
                raise ValueError("Tello stage room must fit the player fence and sim fence top")
            if not rules.reach_m < start.range_min_m <= half_width - self.limit_turn_radius_m(SPEED_MAX):
                raise ValueError("stage launch annulus must fit outside reach with a limit-turn radius to the fence")
            quad_top = self.quad_launch_ceiling_room_m
            if quad_top < room.min_z_m or not (
                max(room_to_game(TELLO_PATH_FLOOR_ROOM_M), room_to_game(quad_top) + contact)
                < start.height_agl_m < room_to_game(room.max_z_m)
            ):
                raise ValueError("stage launch needs altitude clearance over the player floor and both collision spheres")
        elif start.range_min_m <= math.sqrt(2) * half_width + contact:
            raise ValueError("start must be beyond the box diagonal plus the combined collision radii")
        if not math.isfinite(self.world.marker_z_m):
            raise ValueError("fixed marker height must be finite")
        if rules.reach_in_3d and self.marker_floor_m >= self.marker_ceiling_m:
            raise ValueError("sampled marker height band must fit below the quad's reserved fence top")
        inner, outer = self.quad_start_bounds_m
        no_go = rules.start_nogo_m if rules.enforce_quad_nogo else 0
        if not no_go <= inner < outer <= room_to_game(room.half_width_m):
            raise ValueError("quad start square ring must fit between the no-go disk and room box")
        if start.quad_relative_bearing_deg is not None:
            lower, upper = start.quad_relative_bearing_deg
            if not 0 <= lower <= upper <= 180:
                raise ValueError("relative bearings must be an ordered range within [0, 180] degrees")
        if rules.timeout_s is not None and not 0 < rules.timeout_s < math.inf:
            raise ValueError("timeout must be positive and finite")
        if self.logging.hz not in (self.clock.hz // self.clock.ticks_per_step, self.clock.hz):
            raise ValueError("logging runs at either the brain clock or physics clock")
        if self.fallback not in ("error", "bank"):
            raise ValueError("fallback must be 'error' or 'bank'")
        if not 0 < self.load_reserve_fraction < 1:
            raise ValueError("load reserve fraction must be in (0, 1)")


def config_dict(cfg):
    return asdict(cfg)


def load_config(path):
    return config_from_dict(json.loads(Path(path).read_text()), default_quad_nogo=True, default_goal_safety=True)


def config_from_dict(data, *, default_quad_nogo=False, default_goal_safety=False):
    data = dict(data)
    data.setdefault("goal_safety", default_goal_safety)
    # Historical episode manifests predate the field. Replay the old rules
    # when hydrating those snapshots. Fresh configuration defaults to on.
    rules = dict(data.get("rules", {}))
    rules.setdefault("enforce_quad_nogo", default_quad_nogo)
    data["rules"] = rules
    if "start" in data and data["start"].get("quad_relative_bearing_deg") is not None:
        start = dict(data["start"])
        start["quad_relative_bearing_deg"] = tuple(start["quad_relative_bearing_deg"])
        data["start"] = start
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
