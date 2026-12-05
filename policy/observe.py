"""Build heading-frame actor tokens and a separate privileged critic input."""

from dataclasses import dataclass, fields
from hashlib import sha256
from json import dumps
from math import pi
from typing import Any

import torch

from contracts.api import QUAD_GOAL_SPEED_MPS, RoomConfig, messages, room_to_game, room_velocity_to_game, track

DEFAULT_ROOM = RoomConfig()
BRAIN_DT_S = 0.1  # P3, plan-sim §5.
PHYSICS_DT_S = 0.01  # MLP #2 runner, plan-sim §5.
HISTORY_SAMPLES = round(BRAIN_DT_S / PHYSICS_DT_S)
SIDE_NAMES = ("fixedwing", "quad")
LAYOUTS = ("conventional", "twin-fin", "tandem", "v-tail", "canard", "tailless")  # DeckSlots.layout.
GRAVITY = 9.80665  # BIPM standard gravity, plan-sim §8.4.

SCALES = {
    "room_width": room_to_game(DEFAULT_ROOM.half_width_m),  # Contract's default MLP #2 target volume.
    "reach": room_to_game(0.15),  # P2, plan-sim §10.2.
    "tag": room_to_game(0.5),  # P2, plan-sim §10.2.
    "nogo": room_to_game(0.8),  # P2, plan-sim §10.2.
    "fixedwing_speed": 32.0,  # Plan-sim §6.5, aerodeck A.2.
    "quad_speed": QUAD_GOAL_SPEED_MPS,  # A5, MLP #2 trained speed limit.
    "load": 3.8,  # S7, 14 CFR 23.337(a).
    "mass": 25.0,  # Aerodeck O1 aircraft class maximum takeoff mass, analytic/mass.py.
    "span": 6.0,  # Aerodeck §15 O1 and grammar/design.py wing_span.
    "beta": 20.0 * pi / 180,  # Plan-sim §6.5, aerodeck A.2.
    "vbat": 3.8,  # MLP #2 nominal hover reference, cfsim runtime/obs.py.
    "gyro": 90.0,  # MLP #2 yaw-rate command reference, cfsim runtime/obs.py.
    "action": (20.0, 20.0, 90.0, 22500.0),  # MLP #2 previous-action scales, cfsim runtime/obs.py.
    "action_offset": (0.0, 0.0, 0.0, 37500.0),  # MLP #2 previous-action offsets, cfsim runtime/obs.py.
}
_ACTION_NORMALIZATION = torch.tensor((SCALES["action_offset"], SCALES["action"]), dtype=torch.float32, device="cpu")
FAN_RANK = 2  # Bearings and ranges, plan-policy §2.2.
DEFAULT_TERRAIN_SAMPLES = 3 * 3  # Dimensions of the default OPEN fan in sim/views.py.
HISTORY_FIELDS = (
    "relative_pos_x", "relative_pos_y", "relative_pos_z", "vx", "vy", "vz", "roll",
    "legacy_pitch", "sin_yaw_delta", "cos_yaw_delta", "gyro_x", "gyro_y", "gyro_z", "vbat", "valid",
)
CAPABILITY_FIELDS = (
    "v_s", "v_omin", "v_omax", "sustained_load", "turn_radius", "climb_rate", "mass", "span", *LAYOUTS,
)
GAME_FIELDS = (
    ("marker_relative", 3), ("time_remaining", 1), ("last_goal_relative", 3), ("last_goal_velocity", 3),
    ("quad_half_width", 1), ("quad_band", 2), ("no_go_radius", 1), ("reach_radius", 1), ("tag_radius", 1),
)
COMMON_FIELDS = (
    ("heading", 2), ("position", 3), ("velocity", 3), ("other_relative_position", 3),
    ("other_velocity", 3), ("other_valid", 1), *GAME_FIELDS,
)
ACTOR_FIELDS = {
    "fixedwing": (
        *COMMON_FIELDS, ("gravity", 3), ("bank_pitch", 2), ("airspeed_alpha_beta_load_agl_energy_battery", 7),
        ("rates", 3), ("surfaces_throttle", 7), ("terrain_normal", 3),
    ),
    "quad": (
        *COMMON_FIELDS, ("attitude_gyro_vbat", 6), ("last_action", 4), ("sample_age", 1),
        ("runner_present", 1), ("other_acceleration", 3), ("other_heading", 2), ("other_bank", 1),
        ("other_acceleration_valid", 1), ("history", HISTORY_SAMPLES * len(HISTORY_FIELDS)),
    ),
}
CRITIC_FIELDS = (
    ("fixedwing_pos_vel_valid", 7), ("quad_pos_vel_valid", 7), ("fixedwing_quat", 4),
    ("fixedwing_rates", 3), ("fixedwing_accel", 3), ("fixedwing_load", 1), ("fixedwing_controls", 7),
    ("quad_attitude", 3), ("quad_attitude_valid", 1), ("capability", len(CAPABILITY_FIELDS)),
    ("marker", 3), ("time_remaining", 1), ("quad_half_width_band_no_go_reach_tag", 6),
)


def feature_sizes(side, terrain_samples=DEFAULT_TERRAIN_SAMPLES):
    tick = sum(width for _, width in ACTOR_FIELDS[side])
    static = len(CAPABILITY_FIELDS) if side == "fixedwing" else 1
    critic = sum(width for _, width in CRITIC_FIELDS) + 2 * terrain_samples
    return tick + (2 * terrain_samples if side == "fixedwing" else 0), static, critic


def feature_spec_hash(terrain_samples=DEFAULT_TERRAIN_SAMPLES):
    spec = {
        "version": 1,
        "actor": ACTOR_FIELDS,
        "critic": CRITIC_FIELDS,
        "static": {"fixedwing": CAPABILITY_FIELDS, "quad": ("role",)},
        "scales": SCALES,
        "gravity": GRAVITY,
        "brain_dt": BRAIN_DT_S,
        "physics_dt": PHYSICS_DT_S,
        "history_fields": HISTORY_FIELDS,
        "history_samples": HISTORY_SAMPLES,
        "terrain": ("bearing-major fan clearance", "bearing-major fan validity", terrain_samples),
    }
    return sha256(dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


FEATURE_SPEC_HASH = feature_spec_hash()


@dataclass(frozen=True)
class Tokens:
    """A batch of one tick per lane, one static token and optional critic input."""

    side: str
    tick: torch.Tensor
    static: torch.Tensor
    critic: torch.Tensor | None
    episode_start: torch.Tensor
    position: torch.Tensor
    heading: torch.Tensor
    speed_min: torch.Tensor | None
    speed_max: torch.Tensor | None
    goal_dt_s: float
    room: RoomConfig
    view: dict[str, Any]

    def select(self, index):
        """Select the same lanes throughout the token batch and raw teacher view."""
        def select(value):
            if isinstance(value, torch.Tensor):
                return value[index]
            if isinstance(value, dict):
                return {key: select(entry) for key, entry in value.items()}
            return value

        return Tokens(**{field.name: select(getattr(self, field.name)) for field in fields(self)})


def rotate_z(vector, angle):
    return _rotate_z(vector, (angle.cos(), angle.sin()))


def _rotate_z(vector, rotation):
    x, y, z = vector.unbind(-1)
    c, s = rotation
    return torch.stack((c * x - s * y, s * x + c * y, z), -1)


def _heading_angle(angle):
    return torch.stack((angle.cos(), angle.sin()), -1)


def _clean(x):
    return x.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)


def _stack(*columns):
    return torch.stack(columns, -1)


def _as_like(value, like):
    if isinstance(value, (bool, float, int)):
        return like.new_full((), value)
    return torch.as_tensor(value, device=like.device, dtype=like.dtype)


def _column(value, like):
    return _as_like(value, like).expand_as(like)[..., None]


def _capability(caps):
    speed = SCALES["fixedwing_speed"]
    radius_scale = speed**2 / (GRAVITY * (SCALES["load"]**2 - 1)**0.5)
    values = _stack(
        caps["v_s"] / speed, caps["v_omin"] / speed, caps["v_omax"] / speed,
        caps["sustained_load"] / SCALES["load"], caps["turn_radius"] / radius_scale, caps["climb_rate"] / speed,
        caps["mass"] / SCALES["mass"], caps["span"] / SCALES["span"],
    )
    return torch.cat((values, caps["layout"]), -1)


def _game(view, position, rotation, speed):
    template = position[..., 0]
    low, high = view["quad_band_m"]
    room_limit = SCALES["room_width"]
    marker = _rotate_z(view["marker"] - position, rotation) / SCALES["reach"]
    last_pos = _rotate_z(view["last_goal"][..., :3] - position, rotation) / room_limit
    last_vel = _rotate_z(view["last_goal"][..., 3:], rotation) / speed
    return (
        marker, _column(view["time_left_s"] / view["episode_horizon_s"], template), last_pos, last_vel,
        _column(view["quad_half_width_m"] / room_limit, template), _column(low / room_limit, template),
        _column(high / room_limit, template), _column(view["no_go_radius_m"] / SCALES["nogo"], template),
        _column(view["reach_radius_m"] / SCALES["reach"], template), _column(view["tag_radius_m"] / SCALES["tag"], template),
    )


def _fan(view):
    height = view["terrain_fan"].flatten(-FAN_RANK)
    valid = view["terrain_fan_valid"].flatten(-FAN_RANK)
    scaled = torch.where(valid, height / SCALES["room_width"], 0)
    return scaled, valid.to(height.dtype)


def _fixedwing(view, rotation):
    v_max = view["capability"]["v_omax"]
    rate_scale = GRAVITY / view["capability"]["trim_speed"]  # Coordinated-turn rate at unit lateral g.
    # Specific mechanical energy relative to the map datum, scaled by the deck speed-grid energy.
    energy_scale = 0.5 * SCALES["fixedwing_speed"]**2
    scalars = _stack(
        view["airspeed"] / v_max, view["alpha"] / (pi / 2), view["beta"] / SCALES["beta"],
        view["load_factor"] / SCALES["load"], view["agl"] / SCALES["room_width"], view["energy"] / energy_scale,
        view["battery_used"] / view["battery_capacity"],
    )
    limits = view["surface_limits"]
    surfaces = view["surfaces"] / torch.where(limits > 0, limits, 1)
    return (
        view["gravity"], _stack(view["bank"], view["pitch"]) / pi, scalars, view["rates"] / rate_scale[..., None],
        surfaces, view["throttle"][..., None], _rotate_z(view["terrain_normal"], rotation), *_fan(view),
    )


def _runner_frame(view, record):
    fixed = record[..., :3]
    yaw = _as_like(view.get("takeoff_yaw_rad", 0.0), fixed)
    origin = view.get("takeoff_pos_room")
    if record.ndim == 3:
        yaw = yaw[..., None]
    rotation = yaw.cos(), yaw.sin()
    if origin is None:
        # An adapter may supply the latest record without its takeoff datum.
        # Use the current game-frame Track for position in that case.
        position = view["self"][..., :3]
        if record.ndim == 3:
            position = position[:, None]
    else:
        origin = torch.as_tensor(origin, dtype=fixed.dtype, device=fixed.device)
        if record.ndim == 3:
            origin = origin[..., None, :]
        position = room_to_game(_rotate_z(fixed, rotation) + origin)
    velocity = room_velocity_to_game(_rotate_z(record[..., 3:6], rotation))
    return position, velocity, record[..., 8].deg2rad() + yaw


def _history(view, position, heading, rotation):
    rows = view.get("telemetry_history")
    valid = view.get("history_valid")
    if rows is None:
        rows = view["telemetry"][:, None]
    if valid is None:
        valid = torch.isfinite(rows).all(-1)
    rows, valid = rows[:, -HISTORY_SAMPLES:], valid[:, -HISTORY_SAMPLES:]
    p, v, yaw = _runner_frame(view, rows)
    delta_yaw = yaw - heading[:, None]
    history_rotation = tuple(component[:, None] for component in rotation)
    parts = (
        _rotate_z(p - position[:, None], history_rotation) / SCALES["tag"],
        _rotate_z(v, history_rotation) / SCALES["quad_speed"],
        rows[..., 6:8] / 180,  # Half-turn in degrees, runner attitude convention.
        delta_yaw.sin()[..., None],
        delta_yaw.cos()[..., None],
        rows[..., 9:12] / SCALES["gyro"],
        (rows[..., 12:13] - SCALES["vbat"]) / SCALES["vbat"],
        valid[..., None].to(rows.dtype),
    )
    samples = torch.where(valid[..., None], torch.cat(parts, -1), 0)
    pad = HISTORY_SAMPLES - samples.shape[1]
    if pad:
        samples = torch.nn.functional.pad(samples, (0, 0, pad, 0))
    return samples.flatten(1)


def _quad(view, position, heading, rotation, telemetry_ok):
    telemetry = view.get("telemetry")
    n = len(position)
    if telemetry is None or view.get("last_action") is None or view.get("sample_age") is None:
        self_record = position.new_zeros((n, 12))
        history = position.new_zeros((n, HISTORY_SAMPLES * len(HISTORY_FIELDS)))
    else:
        offset, scale = _ACTION_NORMALIZATION.to(
            device=position.device, dtype=position.dtype, non_blocking=True,
        ).unbind(0)
        commands = (view["last_action"] - offset) / scale
        self_record = torch.cat((
            telemetry[..., 6:8] / 180, telemetry[..., 9:12] / SCALES["gyro"],
            (telemetry[..., 12:13] - SCALES["vbat"]) / SCALES["vbat"], commands,
            view["sample_age"][..., None] / PHYSICS_DT_S, telemetry_ok[..., None].to(position.dtype),
        ), -1)
        self_record = torch.where(telemetry_ok[..., None], self_record, 0)
        history = _history(view, position, heading, rotation)
    other = (
        _rotate_z(view["other_accel"], rotation) / GRAVITY, _heading_angle(view["other_heading"] - heading),
        view["other_bank"][..., None] / pi, view["other_accel_valid"][..., None].to(position.dtype),
    )
    return self_record, *other, history


def _critic(view, truth):
    template = truth["fixedwing"][..., 0]
    room = SCALES["room_width"]
    low, high = view["quad_band_m"]
    quad_attitude = truth["quad_attitude"]
    known = quad_attitude is not None
    if quad_attitude is None:
        quad_attitude = truth["quad"][..., :3].new_zeros((*template.shape, 3))

    def true_track(side):
        row = truth[side]
        return row[..., :3] / room, row[..., 3:6] / SCALES[f"{side}_speed"], row[..., 6:7]

    columns = (
        *true_track("fixedwing"), *true_track("quad"), truth["fixedwing_attitude"],
        truth["fixedwing_rates"] / (GRAVITY / truth["capability"]["trim_speed"][..., None]),
        truth["fixedwing_accel"] / GRAVITY, truth["fixedwing_load"][..., None] / SCALES["load"],
        truth["fixedwing_controls"], quad_attitude / pi, _column(known, template),
        _capability(truth["capability"]), view["marker"] / room,
        _column(view["time_left_s"] / view["episode_horizon_s"], template),
        _column(view["quad_half_width_m"] / room, template), _column(low / room, template), _column(high / room, template),
        _column(view["no_go_radius_m"] / SCALES["nogo"], template),
        _column(view["reach_radius_m"] / SCALES["reach"], template),
        _column(view["tag_radius_m"] / SCALES["tag"], template), *_fan(truth),
    )
    return _clean(torch.cat(columns, -1))


def observe(views, side) -> Tokens:
    """Accept a sim views mapping or a stage mapping from quad_stage_view."""
    if side not in SIDE_NAMES:
        raise ValueError(f"unknown policy side {side!r}")
    view = views[side]
    own, other = view["self"], view["other"]
    position, velocity = own[..., :3], own[..., 3:6]
    caps = None
    telemetry_ok = None
    if side == "fixedwing":
        heading = view["heading"]
        caps = view["capability"]
        speed = caps["v_omax"][..., None]
    else:
        heading = torch.atan2(velocity[..., 1], velocity[..., 0])
        telemetry = view.get("telemetry")
        if telemetry is not None:
            p, v, yaw = _runner_frame(view, telemetry)
            telemetry_ok = torch.isfinite(telemetry).all(-1)
            position = torch.where(telemetry_ok[..., None], p, position)
            velocity = torch.where(telemetry_ok[..., None], v, velocity)
            heading = torch.where(telemetry_ok, yaw, heading)
        speed = SCALES["quad_speed"]

    other_side = "quad" if side == "fixedwing" else "fixedwing"
    inverse_heading = -heading
    rotation = inverse_heading.cos(), inverse_heading.sin()
    common = (
        _heading_angle(heading), _rotate_z(position, rotation) / SCALES["room_width"],
        _rotate_z(velocity, rotation) / speed,
        _rotate_z(other[..., :3] - position, rotation) / SCALES["tag"],
        _rotate_z(other[..., 3:6], rotation) / SCALES[f"{other_side}_speed"], other[..., 6:7],
        *_game(view, position, rotation, speed),
    )
    extra = _fixedwing(view, rotation) if side == "fixedwing" else _quad(view, position, heading, rotation, telemetry_ok)
    static = _capability(caps) if caps is not None else torch.ones_like(position[..., :1])
    truth = views.get("critic")
    return Tokens(
        side, _clean(torch.cat((*common, *extra), -1)), _clean(static),
        None if truth is None else _critic(view, truth), view["episode_start"], _clean(position), _clean(heading),
        None if caps is None else caps["v_omin"], None if caps is None else caps["v_omax"],
        view["goal_dt_s"], view["room"], view,
    )


def quad_stage_view(
    *,
    telemetry,
    last_action,
    sample_age,
    takeoff_pos_room,
    plan_track_room,
    plan_accel_room,
    plan_heading_rad,
    plan_bank_rad,
    marker_game,
    time_left_s,
    episode_horizon_s,
    last_goal,
    room=DEFAULT_ROOM,
    takeoff_yaw_rad=0.0,
    telemetry_history=None,
    history_valid=None,
    episode_start=None,
    goal_dt_s=BRAIN_DT_S,
    no_go_radius_m=SCALES["nogo"],
    reach_radius_m=SCALES["reach"],
    tag_radius_m=SCALES["tag"],
):
    """Pack runner telemetry and the Tello plan in room axes for the common builder.

    The latest runner log is a (N,13) tensor, action (N,4), age (N,), and
    optional log history (N,T,13) ordered oldest first. The plan track uses
    contracts.Track layout with room position and velocity. The plan's
    acceleration, heading and bank are sampled at the same trajectory time.
    Marker and last guarded Goal are already in game ENU.
    """
    if episode_horizon_s <= 0 or goal_dt_s <= 0:
        raise ValueError("episode horizon and Goal interval must be positive")
    view = {
        "telemetry": telemetry, "last_action": last_action, "sample_age": sample_age, "telemetry_source": "runner",
        "takeoff_pos_room": takeoff_pos_room, "takeoff_yaw_rad": takeoff_yaw_rad,
        "telemetry_history": telemetry_history, "history_valid": history_valid,
        "other": track(
            room_to_game(plan_track_room[..., messages.TRACK_POS]),
            room_velocity_to_game(plan_track_room[..., messages.TRACK_VEL]),
            plan_track_room[..., messages.TRACK_VALID].bool(), plan_track_room[..., messages.TRACK_AGE_S],
        ),
        "other_accel": room_velocity_to_game(plan_accel_room),  # TIME_SCALE is one (P1).
        "other_accel_valid": torch.isfinite(plan_accel_room).all(-1),
        "other_heading": plan_heading_rad, "other_bank": plan_bank_rad,
        "marker": marker_game,
        "time_left_s": torch.as_tensor(time_left_s, device=sample_age.device, dtype=sample_age.dtype).expand_as(sample_age),
        "episode_horizon_s": episode_horizon_s,
        "last_goal": last_goal, "room": room, "quad_half_width_m": room_to_game(room.half_width_m),
        "quad_band_m": (room_to_game(room.min_z_m), room_to_game(room.max_z_m)), "no_go_radius_m": no_go_radius_m,
        "reach_radius_m": reach_radius_m, "tag_radius_m": tag_radius_m, "goal_dt_s": goal_dt_s,
        "episode_start": torch.zeros_like(sample_age, dtype=torch.bool) if episode_start is None else episode_start,
        # Stage self state is reconstructed inside observe from the original runner record.
        "self": telemetry.new_zeros((*telemetry.shape[:-1], messages.TRACK_SIZE)),
    }
    return {"quad": view}
