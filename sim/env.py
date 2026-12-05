"""Batched environment orchestration, clock, and reset semantics."""

import warnings
from math import radians
from pathlib import Path

import torch

from contracts.api import extrapolate, game_goal_to_room, game_to_room, goal_guard, room_to_game, room_velocity_to_game
from contracts.api import messages as msg
from fixedwing.api import (
    GATE_NAMES,
    MODEL_EXIT_NAMES,
    DeckPool,
    DeckSlots,
    DesignRejected,
    FixedWing,
    LQRPilot,
    limit_goal,
)
from quadcopter.api import StubQuad

from .config import SimConfig
from .monitors import Monitors
from .rewards import GameRewards, boundary_proximity, own_failures
from .rng import EpisodeRNG
from .rules import fixedwing_collision_radius_m, judge
from .start import marker_height_band, required_half_width, sample_marker, sample_start, timeout_ticks
from .state import GameState, merge_quad, to_game_quad
from .version import manifest
from .views import TerrainFanConfig, ViewHistory, raw_views
from .world.atmosphere import isa_rho, rho
from .world.terrain import FlatGround, Heightmap

NAMES = {
    "events": msg.EVENT_NAMES,
    "outcome": msg.OUTCOME_NAMES,
    "winner": msg.WINNER_NAMES,
    "reason": msg.REASON_NAMES,
    "model_exit": MODEL_EXIT_NAMES,
    "deck_gate": GATE_NAMES,
}


def load_terrain(cfg, device):
    path = Path(cfg.world.terrain_path)
    if cfg.world.flat_ground:
        return FlatGround()
    if path.is_file():
        return Heightmap.load(path, device)
    warnings.warn(f"{path} is unavailable. Using FlatGround.", RuntimeWarning, stacklevel=2)
    return FlatGround()


class GameEnv:
    def __init__(
        self,
        cfg: SimConfig,
        n: int,
        device,
        seed: int = 0,
        pool=None,
        quad=None,
        pilot=None,
        terrain=None,
        auto_reset=True,
        log_mask=None,
        *,
        log_dir=None,
        env_indices=None,
        episode_offsets=None,
        timeout_tick=None,
        compile_physics=False,
    ):
        if n < 1:
            raise ValueError("GameEnv requires at least one environment")
        self.cfg = cfg
        self.n = n
        self.device = torch.device(device)
        self.seed = seed
        self.auto_reset = auto_reset
        torch.backends.cuda.matmul.allow_tf32 = False  # SIM H5.
        self.terrain = load_terrain(cfg, self.device) if terrain is None else terrain
        site_rho = isa_rho(self.terrain.datum_m)
        self.pool = DeckPool.load(device, rho=site_rho, dt=cfg.clock.dt, cfg=cfg.pool) if pool is None else pool
        if self.pool.device != torch.empty(0, device=self.device).device or self.pool.dt != cfg.clock.dt:
            raise ValueError("DeckPool device and timestep must match GameEnv")
        self.timeout_tick = timeout_ticks(cfg, self.pool) if timeout_tick is None else timeout_tick
        if not isinstance(self.timeout_tick, int) or self.timeout_tick <= 0:
            raise ValueError("timeout_tick must be a positive integer")
        required = required_half_width(cfg, self.timeout_tick)
        if self.terrain.half_width_m < required:
            raise ValueError(f"terrain half-width {self.terrain.half_width_m:g} m cannot cover {required:g} m")
        self.slots = DeckSlots(self.pool, n, goal_load_fraction=cfg.load_reserve_fraction if cfg.goal_safety else None)
        self.fw = FixedWing(
            self.slots, self.device, terrain=self.terrain, density=rho, dt=cfg.clock.dt,
            compile_physics=compile_physics,
        )
        # Marker sphere height band, resolved once (plan-sim §8.4).
        self._marker_band = marker_height_band(cfg, self.terrain, self.pool)
        self.quad = StubQuad(cfg.quad, n, device) if quad is None else quad
        self.pilot = LQRPilot(cfg.pilot, max_load=cfg.rules.max_load) if pilot is None else pilot
        self._quad_out = None
        self._history = ViewHistory(cfg)
        zeros = torch.zeros(n, dtype=torch.int64, device=self.device)
        env = (
            torch.arange(n, device=self.device)
            if env_indices is None
            else torch.as_tensor(env_indices, dtype=torch.int64, device=self.device)
        )
        starts = (
            zeros
            if episode_offsets is None
            else torch.as_tensor(episode_offsets, dtype=torch.int64, device=self.device)
        )
        if env.shape != (n,) or starts.shape != (n,) or (env < 0).any() or (starts < 0).any():
            raise ValueError("expected nonnegative lane IDs and initial episode counters")
        position = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._terrain_fan = TerrainFanConfig()
        self._fan_coordinates = self._terrain_fan.coordinates(position)
        marker = position.clone()
        marker[:, 2] = cfg.world.marker_z_m
        goal = position.new_zeros((n, msg.GOAL_SIZE))
        flags = torch.ones((n, len(GATE_NAMES)), dtype=torch.bool, device=self.device)
        self.state = GameState(
            env, starts - 1, zeros, marker, zeros, zeros, zeros, zeros, zeros.bool(), flags, goal, goal, goal, goal
        )
        self._fw_raw = goal
        self.monitors = Monitors(cfg.clock, position[:, 0])
        self.events = torch.zeros((n, len(msg.EVENT_NAMES)), dtype=torch.bool, device=self.device)
        self.reward = position.new_zeros((n, 2))
        self._rewards = GameRewards(cfg, self.timeout_tick, self.device, n)
        self.info = {}
        self._ready = False
        self._names_sent = False
        self.log = None
        if log_mask is not None:
            from .logging import DeviceLog

            self.log = DeviceLog(self, self._mask(log_mask), log_dir)

    def manifest(self):
        return manifest(
            self.cfg,
            pool=self.pool,
            pilot=self.pilot,
            quad=self.quad,
            terrain=self.terrain,
            timeout_tick=self.timeout_tick,
            compile_physics=self.fw.compile_physics,
        )

    def _mask(self, mask):
        if mask is None:
            return torch.ones_like(self.state.tick, dtype=torch.bool)
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        if mask.shape != (self.n,):
            raise ValueError("mask must have shape (N,)")
        return mask

    def _resolve_designs(self, designs, selected):
        value = torch.as_tensor(designs, device=self.device)
        if value.ndim == 1 and value.dtype in (torch.int32, torch.int64):
            rows = value.long()
            valid = (rows >= 0) & (rows < len(self.pool.hashes))
            flags = valid[:, None].expand(-1, len(GATE_NAMES))
        else:
            rows, flags = self.pool.register(value)
        if len(rows) != len(selected):
            raise ValueError("supply one design or pool index for each selected reset row")
        return rows, flags

    @torch.no_grad()
    def reset(self, designs=None, mask=None):
        full_batch = mask is None
        mask = self._mask(mask)
        if not self._ready and not full_batch and not bool(mask.all()):
            raise ValueError("the first reset must initialize every environment")
        if full_batch:
            selected = None if designs is None else torch.arange(self.n, device=self.device)
        else:
            selected = torch.nonzero(mask).flatten()
        rows = flags = None
        if designs is not None:
            rows, flags = self._resolve_designs(designs, selected)
            rejected = ~flags.all(-1)
            if self.cfg.fallback == "error" and rejected.any():
                rejected_rows = torch.zeros_like(self.state.design_rejected).index_copy_(0, selected, rejected)
                gate_flags = self.state.design_flags.clone().index_copy_(0, selected, flags)
                details = {"mask": rejected_rows, "flags": gate_flags}
                self.info = {"design_rejected": details, "names": NAMES}
                raise DesignRejected(details)
        self._reset_lanes(mask, selected=selected, rows=rows, flags=flags)
        self._ready = True
        views = self._views()
        self.info = self._info(self.state.outcome != msg.ONGOING, self.events)
        return views

    def _reset_lanes(self, mask, *, selected=None, rows=None, flags=None):
        state = self.state
        state.episode = state.episode + mask
        rng = EpisodeRNG(self.seed, state.env, state.episode)
        drawn = self.pool.draw(rng.uniform(1).squeeze(-1))
        if selected is None:
            self.slots.assign(drawn, mask)
            state.design_flags = torch.where(mask[:, None], True, state.design_flags)
        elif rows is None:
            self.slots.assign(drawn[selected], mask, selected)
            state.design_flags = torch.where(mask[:, None], True, state.design_flags)
        else:
            accepted = flags.all(-1)
            self.slots.assign(torch.where(accepted, rows, drawn[selected]), mask, selected)
            state.design_flags = state.design_flags.clone().index_copy_(0, selected, flags)
        state.design_rejected = ~state.design_flags.all(-1)

        pos, heading, trim, quad_pos = sample_start(self.cfg, self.terrain, rng, self.slots)
        marker = sample_marker(self.seed, state.env, state.episode, pos, self._marker_band)
        state.marker = torch.where(mask[:, None], marker, state.marker)
        fw = self.fw.reset(mask, pos, heading, trim)
        inner, outer = map(game_to_room, self.cfg.quad_start_bounds_m)
        half_width = self.cfg.world.room.half_width_m
        bearings = self.cfg.start.quad_relative_bearing_deg
        if inner > 0 or outer != half_width or bearings is not None:
            xy = quad_pos[:, :2] / half_width
            major = xy.abs().amax(-1, keepdim=True)
            # In a uniform square, the largest absolute coordinate has
            # CDF r². Remap that quantile to the selected square ring.
            radius = (inner**2 + (outer**2 - inner**2) * major.square()).sqrt()
            direction = xy / torch.where(major > 0, major, 1)
            direction = torch.where(major > 0, direction, 1)
            if bearings is not None:
                angle, side = rng.uniform(2).unbind(-1)
                low, high = map(radians, bearings)
                bearing = torch.atan2(pos[:, 1], pos[:, 0])
                bearing = bearing + (low + (high - low) * angle) * torch.where(side < 0.5, -1, 1)
                direction = torch.stack((bearing.cos(), bearing.sin()), -1)
                direction = direction / direction.abs().amax(-1, keepdim=True)
            quad_pos = torch.cat((direction * radius, quad_pos[:, 2:]), -1)
        quad_room = self.quad.reset(mask, quad_pos, torch.zeros_like(quad_pos), rng)
        self._history.reset(quad_room, mask)
        quad = to_game_quad(quad_room)
        self._quad_out = merge_quad(self._quad_out, quad, mask)
        self.pilot.reset(mask)
        state.tick = torch.where(mask, 0, state.tick)
        state.outcome = torch.where(mask, msg.ONGOING, state.outcome)
        state.winner = torch.where(mask, msg.NONE, state.winner)
        state.reason = torch.where(mask, 0, state.reason)
        state.outcome_est = torch.where(mask, msg.ONGOING, state.outcome_est)
        self.events = torch.where(mask[:, None], False, self.events)
        state.fw_goal = torch.where(mask[:, None], torch.cat((fw.pos, fw.vel), -1), state.fw_goal)
        self._fw_raw = torch.where(mask[:, None], state.fw_goal, self._fw_raw)
        hover = torch.cat((self._quad_out.est_pos, torch.zeros_like(self._quad_out.est_vel)), -1)
        state.quad_raw = torch.where(mask[:, None], hover, state.quad_raw)
        guarded = goal_guard(hover, self._quad_out.est_pos, room=self.cfg.world.room)
        state.quad_guarded = torch.where(mask[:, None], guarded, state.quad_guarded)
        state.quad_target = torch.where(mask[:, None], guarded, state.quad_target)
        self.monitors.reset(mask, fw, self._quad_out)
        if self.log is not None:
            self.log.record(self, mask, state.fw_goal)

    def _goal(self, goal):
        goal = torch.as_tensor(goal, dtype=torch.float32, device=self.device)
        if goal.shape != (self.n, msg.GOAL_SIZE):
            raise ValueError("goals must have shape (N, 6)")
        return goal

    def _guard_quad(self, goal):
        cfg, quad = self.cfg, self._quad_out
        if not cfg.goal_safety:
            return goal_guard(goal, quad.est_pos, cfg.clock.brain_dt, cfg.world.room)
        velocity = quad.est_vel
        displacement = None
        telemetry = self._history.telemetry
        if telemetry is not None:
            valid = torch.isfinite(telemetry).all(-1, keepdim=True)
            velocity = torch.where(valid, room_velocity_to_game(telemetry[:, 3:6]), velocity)
            displacement = torch.where(valid, telemetry[:, :2], 0)
        return goal_guard(
            goal, quad.est_pos, cfg.clock.brain_dt, cfg.world.room,
            estimate_vel=velocity, marker=self.state.marker,
            no_go_radius_m=cfg.rules.start_nogo_m if cfg.rules.enforce_quad_nogo else 0.0,
            flow_displacement_room=displacement,
        )

    @torch.no_grad()
    def step(self, fw_goal, quad_goal, shaping_scale=1.0):
        if not self._ready:
            raise RuntimeError("reset the environment before stepping")
        if self.log is not None:
            self.log.poll()
        state = self.state
        initially_live = state.outcome == msg.ONGOING
        tick_before = state.tick
        previous_potential = self._rewards.potential(self.fw.state.pos, self._quad_out.truth_pos, state.marker)
        fw_input, quad_input = self._goal(fw_goal), self._goal(quad_goal)
        finite_fw = torch.isfinite(fw_input).all(-1)
        finite_quad = torch.isfinite(quad_input).all(-1)
        cfg = self.cfg
        room = cfg.world.room
        self._fw_raw = torch.where(initially_live[:, None], fw_input, self._fw_raw)
        if cfg.goal_safety:
            request = torch.where(finite_fw[:, None], fw_input, state.fw_goal)
            fw_input_guarded = limit_goal(
                self.slots, self.fw.state, request, state.fw_goal, cfg.clock.brain_dt,
                load_fraction=cfg.load_reserve_fraction, max_load=cfg.rules.max_load, pilot_cfg=cfg.pilot,
            )
        else:
            fw_input_guarded = fw_input
        state.fw_goal = torch.where((initially_live & finite_fw)[:, None], fw_input_guarded, state.fw_goal)
        state.quad_raw = torch.where(initially_live[:, None], quad_input, state.quad_raw)
        quad_out = self._quad_out
        guarded = self._guard_quad(quad_input)
        expected_pos = quad_out.est_pos + quad_input[:, 3:] * cfg.clock.brain_dt
        clamped = ((guarded[:, :3] != expected_pos) | (guarded[:, 3:] != quad_input[:, 3:])).any(-1)
        self.monitors.guidance(initially_live, clamped, ~finite_fw, ~finite_quad)
        state.quad_guarded = torch.where(initially_live[:, None], guarded, state.quad_guarded)
        state.quad_target = torch.where(initially_live[:, None], guarded, state.quad_target)
        step_events = torch.zeros_like(self.events)
        self._history.begin_step()
        # Collision radii (plan-sim §10.2): deck refs are (area, span, chord, x_ref).
        fw_radius = fixedwing_collision_radius_m(self.slots.deck.refs[:, 1])
        quad_ceiling = room_to_game(cfg.world.room.max_z_m)
        boundary = torch.zeros((self.n, 2), device=self.device)
        for _ in range(cfg.clock.ticks_per_step):
            active = state.outcome == msg.ONGOING
            before = self.fw.state
            control = self.pilot.act(self.slots, before, state.fw_goal)
            fw = self.fw.step(control, active)
            quad_room = self.quad.step(game_goal_to_room(state.quad_target))
            self._history.record(before, fw, quad_room, active)
            quad_out = merge_quad(quad_out, to_game_quad(quad_room), active)
            self._quad_out = quad_out
            state.tick = state.tick + active
            result = judge(
                cfg.rules, self.timeout_tick, state, fw, quad_out, active, fw.battery_empty & ~before.battery_empty,
                fixedwing_radius_m=fw_radius, quad_ceiling_m=quad_ceiling,
            )
            step_events |= result.events
            # Soft guards: the worst limit proximity over the brain step, each side.
            near = boundary_proximity(
                fw, quad_out.truth_pos, state.marker, max_load=cfg.rules.max_load, min_load=cfg.rules.min_load,
                ceiling_m=quad_ceiling, nogo_m=cfg.rules.start_nogo_m if cfg.rules.enforce_quad_nogo else 0.0,
                brain_dt=cfg.clock.brain_dt, load_fraction=cfg.load_reserve_fraction,
            )
            boundary = torch.where(active[:, None], torch.maximum(boundary, near), boundary)
            state.outcome = torch.where(active, result.outcome, state.outcome)
            state.winner = torch.where(active, result.winner, state.winner)
            state.reason = torch.where(active, result.reason, state.reason)
            state.outcome_est = torch.where(
                active & (state.outcome_est == msg.ONGOING), result.outcome_est, state.outcome_est
            )
            self.monitors.step(fw, active, result.truth_sep_3d)  # contact is judged in 3D (S20)
            if self.log is not None:
                self.log.record_events(self, active, result.events)
                if cfg.logging.hz == cfg.clock.hz:
                    self.log.record(self, active, fw_input)
            next_target = extrapolate(state.quad_target, cfg.clock.dt, room)
            state.quad_target = torch.where(active[:, None], next_target, state.quad_target)

        self.events = self.events | step_events
        done = state.outcome != msg.ONGOING
        ended = done & initially_live
        self.reward = self._rewards.step(
            tick_before=tick_before,
            tick_after=state.tick,
            active=initially_live,
            outcome=state.outcome,
            previous_potential=previous_potential,
            next_potential=self._rewards.potential(fw.pos, quad_out.truth_pos, state.marker),
            fw_goal=state.fw_goal,
            quad_goal=state.quad_guarded,
            own_failure=own_failures(fw, quad_out, step_events),
            shaping_scale=shaping_scale,
            boundary=boundary,
        )
        info = self._info(done, step_events)
        views = self._views()
        if self.log is not None:
            if cfg.logging.hz != cfg.clock.hz:
                self.log.record(self, initially_live, fw_input)
            self.log.finish(self, ended, info)
        if self.auto_reset:
            info["final"] = {
                "mask": ended,
                "views": views,
                "outcome": info["outcome"],
                "outcome_est": info["outcome_est"],
                "winner": info["winner"],
                "reason": info["reason"],
                "tick": state.tick,
                "episode_id": info["episode_id"],
                "episode_stats": info["episode_stats"],
                "truth": info["truth"],
                "quad_est": info["quad_est"],
                "design": info["design"],
            }
            if self.device.type != "cpu" or bool(ended.any()):
                self._reset_lanes(ended)
                views = self._views()
        self.info = info
        return views, self.reward.clone(), done, info

    def _views(self):
        views = raw_views(
            self.cfg, self.timeout_tick, self.state, self.fw.state, self._quad_out, self.slots, self.terrain,
            history=self._history, terrain_fan=self._terrain_fan, fan_coordinates=self._fan_coordinates,
        )
        views["fixedwing"]["load_reserve_fraction"] = self.cfg.load_reserve_fraction
        return views

    def _info(self, done, step_events):
        s, fw, q = self.state, self.fw.state, self._quad_out
        stats = self.monitors.summary(s, fw, self.slots, self.events, done, self.pool.gate_totals)
        stats["quad_nogo"] = done & self.events[:, msg.EV_QUAD_NOGO]
        time = s.tick * self.cfg.clock.dt
        info = {
            "t": s.tick,
            "tick": s.tick,
            "time_s": time,
            "episode_id": torch.stack((s.env, s.episode), -1),
            "events": step_events,
            "outcome": s.outcome,
            "winner": s.winner,
            "reason": s.reason,
            "outcome_est": s.outcome_est,
            "outcome_message": torch.stack(
                (s.winner.to(time.dtype), s.reason.to(time.dtype), time, self.monitors.min_sep), -1
            ),
            "truth": {
                "fw": {
                    "pos": fw.pos,
                    "vel": fw.vel,
                    "quat": fw.quat,
                    "airspeed": fw.speed,
                    "alpha": fw.alpha,
                    "beta": fw.beta,
                    "n": fw.load,
                    "agl": fw.agl,
                    "battery_used": fw.battery_used,
                    "controls_actual": fw.controls,
                    "model_exit_axes": fw.exit_axes,
                    "off_map": fw.off_map,
                },
                "quad": {"pos": q.truth_pos, "vel": q.truth_vel},
            },
            "quad_est": {"pos": q.est_pos, "vel": q.est_vel},
            "goals": {
                "fw": s.fw_goal,
                "fw_raw": self._fw_raw,
                "fw_guarded": s.fw_goal,
                "quad_raw": s.quad_raw,
                "quad_guarded": s.quad_guarded,
                "quad_target": s.quad_target,
            },
            "design": {"pool_row": self.slots.row.clone(), "hash_index": self.slots.row.clone()},
            "design_rejected": {"mask": s.design_rejected, "flags": s.design_flags},
            "episode_stats": stats,
            "terminated": done,
            "truncated": torch.zeros_like(done),
        }
        if not self._names_sent:
            info["names"] = NAMES
            self._names_sent = True
        return info

    def close(self):
        """Flush logging and surface any asynchronous write errors."""
        if self.log is not None:
            self.log.close()
