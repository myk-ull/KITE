"""SkyEnv: N parallel UAV flights to a marker, plus `simulate_episode` (UI trajectory) and `batch_evaluate`.

One control step (default 50 Hz) = `physics_hz / control_hz` physics substeps (default 2 x 0.01 s). Each
substep, for all N envs at once:

    air  = atmosphere.air_properties(z, cond)             # rho, T, p, humidity, cloud at the aircraft
    wind = weather.step(dt, pos, tas)                     # mean + thermals + gusts + turbulence
    aircraft.step(state, params, action, wind, rho, T, icing_rate(air, tas), dt)
    termination checks (reached / crashed / out_of_bounds)

At the end of the control step the sensors are read ONCE (50 Hz) and the policy only ever sees that
sensor observation (`obs` dict, or `SkyEnv.obs_vector(obs)` for RL). Ground truth goes in `info`.

Per-env auto-reset: envs that finished are re-sampled (new conditions, airframe, start, marker,
weather) inside `step`, and the returned obs is already the first obs of their next episode
(gymnasium vector-env convention). The final statistics of the finished episodes are in
`info["final"]` (valid where `info["done"]`). Callers that keep per-env controller state (e.g. the
autopilot) must reset it for `info["done"]` envs.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from . import aircraft as ac
from .atmosphere import air_properties, icing_rate
from .autopilot import Autopilot
from .config import SPEC_BY_NAME, Conditions, sample_conditions
from .sensors import SensorSuite, to_vector
from .weather import Weather, mean_wind, mean_wind_at_height

# --- arena / task ---------------------------------------------------------------------------------
ARENA_HALF = 500.0
ARENA_CEIL = 400.0
ARENA = {"x": [-ARENA_HALF, ARENA_HALF], "y": [-ARENA_HALF, ARENA_HALF], "z": [0.0, ARENA_CEIL]}
MARKER_RADIUS = 10.0
MARKER_MARGIN = 50.0
MARKER_Z = (30.0, 200.0)
START_HALF = 400.0                  # start x, y in [-400, 400] (100 m from the walls)
START_Z = (60.0, 150.0)
START_MIN_DIST = 400.0
START_AIRSPEED = 18.0
STALL_PENALTY = 0.01                # reward per control step spent stalled (0.5 per second at 50 Hz)
STALL_SEQ_GAP_S = 6.0               # stalls closer together than this belong to one stall sequence
GUST_STALL_DCL = 0.08               # gust AoA contribution (CLalpha * dalpha) above which a stall is "gust-induced"

# --- outcome codes --------------------------------------------------------------------------------
RUNNING, REACHED, CRASHED, OUT_OF_BOUNDS, TIMEOUT = 0, 1, 2, 3, 4
OUTCOMES = ("running", "reached", "crashed", "out_of_bounds", "timeout")

# --- failure / outcome reasons (short codes -> human readable) ---------------------------------------
REASONS = (
    "none",                                   # 0 still running
    "reached marker",                         # 1
    "stall after pitot iced over",            # 2
    "stall from airframe icing",              # 3
    "stall after battery ran flat",           # 4
    "stall in gust/turbulence",               # 5
    "stall",                                  # 6
    "battery depleted",                       # 7
    "iced up, could not hold altitude",       # 8
    "pushed into ground by sink/downdraft",   # 9
    "flew into terrain",                      # 10
    "climbed through arena ceiling",          # 11
    "blown out of arena by wind",             # 12
    "left arena boundary",                    # 13
    "wind too strong to make progress",       # 14
    "ran out of time before reaching marker", # 15
    "iced up, too slow to climb/reach marker",# 16
)

# --- aircraft overrides accepted next to Conditions fields ----------------------------------------
AIRCRAFT_FIELDS = set(ac.AircraftParams.__dataclass_fields__)
AIRCRAFT_ALIASES = {"mass": "mass_kg", "payload_mass_kg": "mass_kg", "heater": "pitot_heater",
                    "battery_soc": "soc_start", "soc": "soc_start"}


def split_overrides(scenario: str | None = None, overrides: dict | None = None) -> tuple[dict, dict]:
    """Merge a named scenario's overrides with user overrides and route each key to the right sampler.

    Returns (condition_overrides, aircraft_overrides). Unknown keys raise ValueError listing valid keys.
    """
    merged: dict = {}
    if scenario:
        from .scenarios import SCENARIOS  # local import: scenarios imports nothing from env
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario '{scenario}'; valid: {sorted(SCENARIOS)}")
        merged.update(SCENARIOS[scenario]["overrides"])
    merged.update(overrides or {})
    cond_ov, ac_ov = {}, {}
    for k, v in merged.items():
        if v is None:
            continue
        key = AIRCRAFT_ALIASES.get(k, k)
        if key in SPEC_BY_NAME:
            cond_ov[key] = float(v)
        elif key in AIRCRAFT_FIELDS:
            ac_ov[key] = bool(v) if key == "pitot_heater" else float(v)
        else:
            raise ValueError(
                f"unknown override '{k}'. Valid condition keys: {sorted(SPEC_BY_NAME)}; "
                f"valid aircraft keys: {sorted(AIRCRAFT_FIELDS | set(AIRCRAFT_ALIASES))}")
    return cond_ov, ac_ov


def _as_mask(mask, n) -> np.ndarray:
    if mask is None:
        return np.ones(n, bool)
    mask = np.asarray(mask)
    if mask.dtype == bool:
        return mask
    m = np.zeros(n, bool)
    m[mask] = True
    return m


class SkyEnv:
    """Batched fixed-wing flight-to-marker environment (N envs, NumPy, no per-env Python loops)."""

    def __init__(self, n_envs: int, seed: int = 0, scenario: str | None = None, overrides: dict | None = None,
                 max_time_s: float = 90.0, control_hz: int = 50, physics_hz: int = 100, auto_reset: bool = True):
        if physics_hz % control_hz:
            raise ValueError("physics_hz must be an integer multiple of control_hz")
        self.n = int(n_envs)
        self.seed = seed
        self.scenario = scenario
        self.cond_overrides, self.ac_overrides = split_overrides(scenario, overrides)
        self.max_time_s = float(max_time_s)
        self.dt_control = 1.0 / control_hz
        self.substeps = physics_hz // control_hz
        self.dt = 1.0 / physics_hz
        self.auto_reset = auto_reset
        # independent RNG streams so e.g. sensor noise draws don't shift the weather sequence
        ss = np.random.SeedSequence(seed)
        # (spawn(4)'s first three children are identical to spawn(3)'s -> env/weather/sensor streams unchanged)
        r_env, r_wx, r_sens, r_ac = (np.random.default_rng(s) for s in ss.spawn(4))
        self.rng = r_env
        self.rng_aircraft = r_ac        # wing-drop side/strength at stall entries
        n = self.n
        self.cond = sample_conditions(r_env, n, self.cond_overrides)
        self.params = ac.sample_aircraft_params(r_env, n, self.ac_overrides)
        self.weather = Weather(n, r_wx)
        self.sensors = SensorSuite(n, r_sens)
        self.marker = np.zeros((n, 3))
        self.t = np.zeros(n)
        self.state: ac.AircraftState | None = None
        self.air: dict = {}
        self.wind = np.zeros((n, 3))
        self.outcome = np.zeros(n, np.int64)       # latched outcome of the current/just-finished episode
        self.finished = np.zeros(n, bool)          # (auto_reset=False) episode over, waiting for reset
        self.episode_count = np.zeros(n, np.int64)
        self._init_stats()
        self.obs: dict = {}

    # ------------------------------------------------------------------------------------------------
    def _init_stats(self):
        n = self.n
        self.st_min_dist = np.full(n, np.inf)
        self.st_ever_stalled = np.zeros(n, bool)
        self.st_last_stall_t = np.full(n, -np.inf)
        self.st_stall_z = np.zeros(n)          # height at the most recent stall entry
        self.st_stall_t = np.zeros(n)          # time of the most recent stall entry
        self.st_stall_ice = np.zeros(n)
        self.st_stall_pitot = np.zeros(n, bool)
        self.st_stall_gust = np.zeros(n)       # |gust + turbulence + thermal| at stall entry
        self.st_stall_dcl = np.zeros(n)        # gust AoA contribution to CL (CLalpha * dalpha) at stall entry
        self.st_stall_dalpha = np.zeros(n)     # gust AoA increment at stall entry [rad]
        self.st_stall_nz = np.zeros(n)         # load factor just before the stall (peak of the entry step)
        self.st_stall_ias = np.zeros(n)        # IAS at stall entry
        self.st_stall_bank = np.zeros(n)       # largest |bank| during the most recent stall (wing drop)
        self.st_stall_side = np.zeros(n)       # +1 right wing dropped, -1 left
        self.st_stall_ever_gust = np.zeros(n, bool)   # any gust-induced stall this episode
        self.st_stalled_end = np.zeros(n, bool)       # still stalled when the episode ended
        self.st_stall_time = np.zeros(n)       # total seconds stalled
        self.st_seq_stalls = np.zeros(n, np.int64)    # stall entries in the most recent stall sequence
        self.st_seq_gust = np.zeros(n, bool)          # any gust-driven entry in the most recent sequence
        self.st_stall_neg = np.zeros(n, bool)         # first stall of the sequence was a negative-g stall
        self.st_last_entry_z = np.zeros(n)            # height / time of the latest stall entry
        self.st_last_entry_t = np.zeros(n)
        self.st_max_ice = np.zeros(n)
        self.st_pitot_ever = np.zeros(n, bool)
        self.st_pitot_t = np.full(n, np.nan)   # time the pitot first blocked
        self.st_cloud_time = np.zeros(n)
        self.st_min_soc = np.ones(n)
        self.st_end_wind_z = np.zeros(n)
        self.st_reason = np.zeros(n, np.int64)
        self.st_end_time = np.zeros(n)
        self.st_end_pos = np.zeros((n, 3))
        self.st_wind_acc = np.zeros(n)         # sum over control steps of |mean wind| at the aircraft
        self.st_tas_acc = np.zeros(n)          # sum over control steps of TAS

    def _reset_stats(self, m):
        self.st_min_dist[m] = np.inf
        self.st_ever_stalled[m] = False
        self.st_last_stall_t[m] = -np.inf
        self.st_stall_z[m] = 0.0
        self.st_stall_t[m] = 0.0
        self.st_stall_ice[m] = 0.0
        self.st_stall_pitot[m] = False
        self.st_stall_gust[m] = 0.0
        self.st_stall_dcl[m] = 0.0
        self.st_stall_dalpha[m] = 0.0
        self.st_stall_nz[m] = 0.0
        self.st_stall_ias[m] = 0.0
        self.st_stall_bank[m] = 0.0
        self.st_stall_side[m] = 0.0
        self.st_stall_ever_gust[m] = False
        self.st_stalled_end[m] = False
        self.st_stall_time[m] = 0.0
        self.st_seq_stalls[m] = 0
        self.st_seq_gust[m] = False
        self.st_stall_neg[m] = False
        self.st_last_entry_z[m] = 0.0
        self.st_last_entry_t[m] = 0.0
        self.st_max_ice[m] = 0.0
        self.st_pitot_ever[m] = False
        self.st_pitot_t[m] = np.nan
        self.st_cloud_time[m] = 0.0
        self.st_min_soc[m] = 1.0
        self.st_end_wind_z[m] = 0.0
        self.st_reason[m] = 0
        self.st_wind_acc[m] = 0.0
        self.st_tas_acc[m] = 0.0

    # ------------------------------------------------------------------------------------------------
    def _sample_task(self, k: int):
        """Marker and start (position, heading) for k new episodes."""
        rng = self.rng
        lim = ARENA_HALF - MARKER_MARGIN
        marker = np.stack([rng.uniform(-lim, lim, k), rng.uniform(-lim, lim, k),
                           rng.uniform(*MARKER_Z, k)], axis=1)
        # start: up to 16 candidates, first one >= 400 m (horizontally) from the marker, else the farthest
        cand = rng.uniform(-START_HALF, START_HALF, (k, 16, 2))
        d = np.hypot(cand[..., 0] - marker[:, None, 0], cand[..., 1] - marker[:, None, 1])
        ok = d >= START_MIN_DIST
        pick = np.where(ok.any(axis=1), ok.argmax(axis=1), d.argmax(axis=1))
        xy = cand[np.arange(k), pick]
        z = rng.uniform(*START_Z, k)
        hdg = rng.uniform(0.0, 2 * np.pi, k)
        return marker, np.column_stack([xy, z]), hdg

    def reset(self, mask=None) -> dict:
        """Reset envs in `mask` (all if None); returns the obs dict for ALL envs."""
        m = _as_mask(mask, self.n)
        self._reset_envs(m)
        self.air = air_properties(self.state.pos[:, 2], self.cond)
        self.obs = self._read_sensors()
        return self.obs

    def _reset_envs(self, m: np.ndarray):
        k = int(m.sum())
        if k == 0:
            return
        rng = self.rng
        self.cond.assign(m, sample_conditions(rng, k, self.cond_overrides))
        self.params.assign(m, ac.sample_aircraft_params(rng, k, self.ac_overrides))
        marker, pos, hdg = self._sample_task(k)
        self.marker[m] = marker
        cond_k = self.cond.subset(m)
        wind0 = mean_wind(pos, cond_k)
        rho0 = air_properties(pos[:, 2], cond_k)["rho"]
        v_air = START_AIRSPEED * np.column_stack([np.cos(hdg), np.sin(hdg), np.zeros(k)])
        new = ac.init_state(self.params.subset(m), pos, v_air + wind0, wind0, rho0, throttle=0.4)
        if self.state is None:
            if k != self.n:
                raise RuntimeError("the first reset() must reset all envs")
            self.state = new
        else:
            self.state.assign(m, new)
        self.weather.reset(m, self.cond)
        self.sensors.reset(m)
        self.wind[m] = wind0
        self.t[m] = 0.0
        self.outcome[m] = RUNNING
        self.finished[m] = False
        self.episode_count[m] += 1
        self._reset_stats(m)

    def _read_sensors(self) -> dict:
        return self.sensors.read(self.state, self.air, self.cond, self.t, self.params.pitot_heater, self.marker)

    @staticmethod
    def obs_vector(obs: dict) -> np.ndarray:
        """Flat (N, 20) float32 observation for RL (see sensors.OBS_VECTOR_FIELDS): marker-relative geometry,
        GPS velocity, IAS, attitude, baro height, OAT + static pressure (density altitude), battery SoC,
        accelerometer load factor, ice detector, baro-minus-GPS height (baro bias)."""
        return to_vector(obs, obs["marker"])

    # ------------------------------------------------------------------------------------------------
    def step(self, action):
        """Advance one control step. Returns (obs, reward, terminated, truncated, info)."""
        if self.state is None:
            raise RuntimeError("call reset() first")
        n = self.n
        s, p, cond = self.state, self.params, self.cond
        action = np.asarray(action, float).reshape(n, 3)
        live = ~self.finished
        new_out = np.zeros(n, np.int64)
        d_prev = np.linalg.norm(self.marker - s.pos, axis=1)
        stall_steps = np.zeros(n)
        air = self.air                                    # air at the current position (from last step)
        for k in range(self.substeps):
            if k > 0:
                air = air_properties(s.pos[:, 2], cond)
            wind = self.weather.step(self.dt, s.pos, s.tas)
            ice_rate = icing_rate(air, s.tas)
            p_old = s.pos.copy()
            stalled_before = s.stalled.copy()
            nz_before = s.load_factor.copy()
            ac.step(s, p, action, wind, air["rho"], air["temp_k"], ice_rate, self.dt, self.rng_aircraft)
            t_now = self.t + (k + 1) * self.dt
            # closest approach of this substep's segment to the marker
            seg = s.pos - p_old
            w = self.marker - p_old
            u = np.clip(np.einsum("ij,ij->i", w, seg) / np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-12), 0.0, 1.0)
            dist = np.linalg.norm(p_old + u[:, None] * seg - self.marker, axis=1)
            run = live & (new_out == RUNNING)
            self.st_min_dist = np.where(run, np.minimum(self.st_min_dist, dist), self.st_min_dist)
            # stall bookkeeping
            entry = run & s.stalled & ~stalled_before
            if entry.any():
                # Stall *sequence* bookkeeping: a sequence starts with a stall entry after >= 6 s of normal
                # flight; re-stalls (chattering in turbulence, secondary stalls in a botched recovery) are
                # folded into it, so the outcome story describes the stall that started the chain.
                comps = self.weather.components()
                dev = np.linalg.norm(comps["gust"] + comps["turb"] + comps["thermal"], axis=1)
                dcl = p.cl_alpha * s.dalpha
                seq = entry & (t_now - self.st_last_stall_t > STALL_SEQ_GAP_S)
                again = entry & ~seq

                def upd(old, new, combine):
                    return np.where(seq, new, np.where(again, combine(old, new), old))
                keep = lambda o, n_: o  # noqa: E731
                self.st_stall_z = upd(self.st_stall_z, s.pos[:, 2], keep)
                self.st_stall_t = upd(self.st_stall_t, t_now, keep)
                self.st_stall_ias = upd(self.st_stall_ias, s.ias, keep)
                self.st_stall_side = upd(self.st_stall_side, np.sign(s.wing_drop), keep)
                self.st_stall_ice = upd(self.st_stall_ice, s.ice, np.maximum)
                self.st_stall_pitot = upd(self.st_stall_pitot, self.sensors.pitot_blocked, np.logical_or)
                self.st_stall_gust = upd(self.st_stall_gust, dev, np.maximum)
                # what triggered it: the first stall of the sequence (its gust AoA, load factor, CL sign)
                self.st_stall_dalpha = upd(self.st_stall_dalpha, s.dalpha, keep)
                self.st_stall_nz = upd(self.st_stall_nz, nz_before, keep)
                self.st_stall_dcl = upd(self.st_stall_dcl, dcl, keep)
                self.st_stall_neg = upd(self.st_stall_neg, s.cl_demand < 0.0, keep)
                gust_entry = entry & (np.abs(dcl) > GUST_STALL_DCL)
                self.st_seq_gust = np.where(seq, gust_entry, self.st_seq_gust | gust_entry)
                self.st_stall_bank = np.where(seq, 0.0, self.st_stall_bank)
                self.st_seq_stalls = np.where(seq, 1, self.st_seq_stalls + again)
                self.st_last_entry_z = np.where(entry, s.pos[:, 2], self.st_last_entry_z)
                self.st_last_entry_t = np.where(entry, t_now, self.st_last_entry_t)
                self.st_stall_ever_gust |= gust_entry
            st_now = run & s.stalled
            self.st_ever_stalled |= st_now
            self.st_last_stall_t = np.where(st_now, t_now, self.st_last_stall_t)
            self.st_stall_bank = np.where(st_now, np.maximum(self.st_stall_bank, np.abs(s.bank)), self.st_stall_bank)
            self.st_stall_time += np.where(st_now, self.dt, 0.0)
            stall_steps += st_now
            self.st_cloud_time += np.where(run & air["in_cloud"], self.dt, 0.0)
            # termination (priority: reached > crashed > out of bounds)
            finite = np.all(np.isfinite(s.pos), axis=1) & np.all(np.isfinite(s.vel), axis=1)
            hit = run & (dist <= MARKER_RADIUS)
            crash = run & ~hit & ((s.pos[:, 2] <= 0.0) | ~finite)
            oob = run & ~hit & ~crash & ((np.abs(s.pos[:, 0]) > ARENA_HALF) | (np.abs(s.pos[:, 1]) > ARENA_HALF)
                                         | (s.pos[:, 2] > ARENA_CEIL))
            ended = hit | crash | oob
            if ended.any():
                new_out = np.where(hit, REACHED, np.where(crash, CRASHED, np.where(oob, OUT_OF_BOUNDS, new_out)))
                self.st_end_time = np.where(ended, t_now, self.st_end_time)
                self.st_end_pos = np.where(ended[:, None], s.pos, self.st_end_pos)
                self.st_end_wind_z = np.where(ended, wind[:, 2], self.st_end_wind_z)
                self.st_stalled_end = np.where(ended, s.stalled, self.st_stalled_end)
        self.wind = wind
        self.t = self.t + self.dt_control
        self.st_max_ice = np.where(live, np.maximum(self.st_max_ice, s.ice), self.st_max_ice)
        mw_now = self.weather.components()["mean"]
        self.st_wind_acc += np.where(live, np.hypot(mw_now[:, 0], mw_now[:, 1]), 0.0)
        self.st_tas_acc += np.where(live, s.tas, 0.0)
        self.st_min_soc = np.where(live, np.minimum(self.st_min_soc, s.soc), self.st_min_soc)
        blk = self.sensors.pitot_blocked & ~self.st_pitot_ever & live
        self.st_pitot_t = np.where(blk, self.t, self.st_pitot_t)
        self.st_pitot_ever |= self.sensors.pitot_blocked & live

        terminated = new_out != RUNNING
        truncated = live & ~terminated & (self.t >= self.max_time_s - 1e-9)
        new_out = np.where(truncated, TIMEOUT, new_out)
        self.st_end_time = np.where(truncated, self.t, self.st_end_time)
        self.st_end_pos = np.where(truncated[:, None], s.pos, self.st_end_pos)
        self.st_stalled_end = np.where(truncated, s.stalled, self.st_stalled_end)
        done = terminated | truncated
        self.outcome = np.where(done, new_out, self.outcome)

        # placeholder RL reward: progress toward the marker + terminal bonus / penalty, and a small
        # penalty for time spent stalled (so a policy learns stalls are bad before they become crashes)
        d_new = np.linalg.norm(self.marker - s.pos, axis=1)
        reward = np.where(live, (d_prev - d_new) / 100.0, 0.0)
        reward -= np.where(live, STALL_PENALTY * stall_steps / self.substeps, 0.0)
        reward += np.where(new_out == REACHED, 10.0, 0.0)
        reward -= np.where((new_out == CRASHED) | (new_out == OUT_OF_BOUNDS), 10.0, 0.0)

        final = None
        if done.any():
            self.st_reason = np.where(done, self._classify(new_out), self.st_reason)
            final = self.episode_stats(done)
            final["outcome"] = new_out.copy()

        info = {
            "done": done, "outcome": new_out, "outcome_name": OUTCOMES,
            "t": self.t.copy(), "final": final,
            # truth at the END of this step, before any auto-reset (copies)
            "truth": {"pos": s.pos.copy(), "vel": s.vel.copy(), "tas": s.tas.copy(), "ias": s.ias.copy(),
                      "bank": s.bank.copy(), "load_factor": s.load_factor.copy(), "throttle": s.throttle.copy(),
                      "stalled": s.stalled.copy(), "stall_events": s.stall_events.copy(), "ice": s.ice.copy(),
                      "soc": s.soc.copy(), "pitot_blocked": self.sensors.pitot_blocked.copy()},
            "marker": self.marker.copy(),
            "wind": self.weather.components(),
            "conditions": cond.copy(),     # copy: auto-reset below re-samples self.cond in place
        }

        if self.auto_reset and done.any():
            self._reset_envs(done)
        elif not self.auto_reset:
            self.finished |= done
        self.air = air_properties(s.pos[:, 2], cond)
        info["air"] = self.air
        self.obs = self._read_sensors()
        return self.obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------------------------------------
    def episode_stats(self, mask=None) -> dict:
        """Copies of the per-episode statistics (full-N arrays; meaningful where `mask`)."""
        return {
            "time_s": self.st_end_time.copy(), "end_pos": self.st_end_pos.copy(),
            "min_dist": self.st_min_dist.copy(), "ever_stalled": self.st_ever_stalled.copy(),
            "stall_events": self.state.stall_events.copy(), "stall_z": self.st_stall_z.copy(),
            "stall_t": self.st_stall_t.copy(), "stall_ice": self.st_stall_ice.copy(),
            "stall_pitot": self.st_stall_pitot.copy(), "stall_gust": self.st_stall_gust.copy(),
            "stall_dcl": self.st_stall_dcl.copy(), "stall_dalpha": self.st_stall_dalpha.copy(),
            "stall_nz": self.st_stall_nz.copy(),
            "stall_ias": self.st_stall_ias.copy(), "stall_bank": self.st_stall_bank.copy(),
            "stall_side": self.st_stall_side.copy(), "gust_stall": self.st_stall_ever_gust.copy(),
            "stalled_end": self.st_stalled_end.copy(), "stall_time": self.st_stall_time.copy(),
            "seq_stalls": self.st_seq_stalls.copy(), "seq_gust": self.st_seq_gust.copy(),
            "stall_neg": self.st_stall_neg.copy(), "last_stall_z": self.st_last_entry_z.copy(),
            "last_stall_t": self.st_last_entry_t.copy(),
            "end_bank": self.state.bank.copy(),
            "max_ice": self.st_max_ice.copy(), "ice": self.state.ice.copy(),
            "pitot_ever": self.st_pitot_ever.copy(), "pitot_t": self.st_pitot_t.copy(),
            "cloud_time": self.st_cloud_time.copy(), "min_soc": self.st_min_soc.copy(),
            "soc": self.state.soc.copy(), "reason": self.st_reason.copy(),
            "mask": _as_mask(mask, self.n).copy(),
        }

    def _classify(self, outcome: np.ndarray) -> np.ndarray:
        """Vectorised 'why did it end' code (index into REASONS) for every env given its outcome."""
        s = self.state
        t_end = self.st_end_time
        # a crash is stall-induced if the wing was still stalled at impact or stalled in the last 6 s
        # (a deep stall + wing drop costs 20-60 m of height even with a good recovery)
        recent_stall = self.st_ever_stalled & ((t_end - self.st_last_stall_t < 6.0) | self.st_stalled_end)
        gust_stall = self.st_seq_gust | (self.st_stall_gust > 3.0)
        z_end = np.maximum(self.st_end_pos[:, 2], 0.0)
        end = self.st_end_pos.copy()
        end[:, 2] = z_end
        mw = mean_wind(end, self.cond)
        mw_spd = np.hypot(mw[:, 0], mw[:, 1])
        tas = np.maximum(s.tas, 1.0)
        crash = np.select(
            [recent_stall & self.st_stall_pitot,
             recent_stall & (self.st_stall_ice > 0.25),
             recent_stall & (s.soc <= 0.02),
             recent_stall & gust_stall,
             recent_stall,
             s.soc <= 0.02,
             s.ice > 0.5,
             self.st_end_wind_z < -1.5],
            [2, 3, 4, 5, 6, 7, 8, 9], 10)
        oob = np.select([self.st_end_pos[:, 2] > ARENA_CEIL, mw_spd > 0.6 * tas], [11, 12], 13)
        windy = (mw_spd > 0.75 * tas) | (self.st_wind_acc > 0.6 * self.st_tas_acc)   # end state or episode mean
        timeout = np.select([windy, self.st_max_ice > 0.5], [14, 16], 15)
        return np.select([outcome == REACHED, outcome == CRASHED, outcome == OUT_OF_BOUNDS, outcome == TIMEOUT],
                         [1, crash, oob, timeout], 0)


# ====================================================================================================
# Human-readable outcome explanation
# ====================================================================================================
def describe_outcome(outcome: int, st: dict, i: int) -> str:
    """One-sentence explanation of how/why episode i ended (uses `SkyEnv.episode_stats` arrays)."""
    reason = int(st["reason"][i])
    t = float(st["time_s"][i])
    ice = float(st["max_ice"][i]) * 100
    stalls = int(st["stall_events"][i])
    notes = []
    if st["pitot_ever"][i]:
        notes.append(f"pitot iced over at t={float(st['pitot_t'][i]):.0f} s (flew on synthetic airspeed)")
    if ice >= 5:
        notes.append(f"airframe ice reached {ice:.0f}%")
    if stalls:
        gs_note = ", at least one triggered by a vertical gust" if st["gust_stall"][i] else ""
        notes.append(f"{stalls} stall{'s' if stalls > 1 else ''} ({float(st['stall_time'][i]):.1f} s stalled{gs_note})")
    tail = f" ({'; '.join(notes)})" if notes else ""
    if outcome == REACHED:
        return f"Reached the marker after {t:.1f} s (closest approach {float(st['min_dist'][i]):.1f} m){tail}."
    if outcome == CRASHED:
        if 2 <= reason <= 6:
            return _stall_crash_story(reason, st, i, t, tail)
        if reason == 7:
            return f"Battery depleted, glided into the ground at t={t:.1f} s{tail}."
        if reason == 8:
            return f"Too much ice ({ice:.0f}%) to hold altitude; descended into the ground at t={t:.1f} s{tail}."
        if reason == 9:
            return f"Pushed into the ground by sinking air/downdraft at t={t:.1f} s{tail}."
        return f"Flew into the ground at t={t:.1f} s{tail}."
    if outcome == OUT_OF_BOUNDS:
        if reason == 11:
            return f"Climbed through the 400 m arena ceiling at t={t:.1f} s{tail}."
        if reason == 12:
            return f"Blown out of the arena by the wind at t={t:.1f} s{tail}."
        return f"Left the arena boundary at t={t:.1f} s{tail}."
    if outcome == TIMEOUT:
        d = float(st["min_dist"][i])
        if reason == 16:
            return (f"Ice ({ice:.0f}%) added weight and drag and cut the climb rate: the aircraft could not "
                    f"reach the marker within {t:.0f} s (closest approach {d:.0f} m){tail}.")
        if reason == 14:
            return f"Wind nearly as fast as the aircraft: no progress, timed out at {t:.0f} s (closest {d:.0f} m){tail}."
        return f"Did not reach the marker within {t:.0f} s (closest approach {d:.0f} m){tail}."
    return "Still flying."


def _stall_crash_story(reason: int, st: dict, i: int, t: float, tail: str) -> str:
    """Sentence for a stall-induced crash: where/why the wing stalled, the wing drop, how it ended."""
    z_st = float(st["stall_z"][i])
    ias = float(st["stall_ias"][i])
    nz = float(st["stall_nz"][i])
    dcl = float(st["stall_dcl"][i])
    ice_st = float(st["stall_ice"][i])
    gust = float(st["stall_gust"][i])
    if reason == 2:
        cause = (f"after the pitot iced over and the airspeed reading was lost (airframe ice "
                 f"{ice_st * 100:.0f}%)")
    elif reason == 3:
        vs_up = (np.sqrt((1.0 + 0.4 / 3.0 * ice_st) / max(1.0 - 0.35 * ice_st, 0.1)) - 1.0) * 100
        cause = f"with {ice_st * 100:.0f}% airframe ice (stall speed raised ~{vs_up:.0f}%, extra drag)"
    elif reason == 4:
        cause = "after the battery ran flat and airspeed bled away"
    elif reason == 5 and abs(dcl) > GUST_STALL_DCL:
        dalpha_deg = np.rad2deg(float(st["stall_dalpha"][i]))
        if st["stall_neg"][i]:
            cause = (f"in a negative-g stall when a downdraft/turbulence lowered the angle of attack by "
                     f"~{-dalpha_deg:.1f} deg while it was diving")
        else:
            cause = (f"when an updraft/turbulence raised the angle of attack by ~{dalpha_deg:.1f} deg "
                     f"(+{dcl:.2f} CL on top of a {nz:.1f} g manoeuvre)")
    elif reason == 5 and st["seq_gust"][i]:
        cause = (f"at low airspeed ({gust:.1f} m/s of gust/turbulence around it), and vertical gusts kept "
                 f"re-stalling the wing during the recovery")
    elif reason == 5:
        cause = f"when a {gust:.1f} m/s gust/turbulence knocked the airspeed down"
    else:
        cause = f"at low airspeed while manoeuvring (load factor {nz:.1f} g)"
    msg = f"Stalled at {z_st:.0f} m AGL and {ias:.1f} m/s IAS {cause}"
    k = int(st["seq_stalls"][i])
    if k > 1:
        msg += f", then stalled {k - 1} more time{'s' if k > 2 else ''} trying to recover"
    bank = np.rad2deg(float(st["stall_bank"][i]))
    if bank >= 20.0:
        side = "right" if float(st["stall_side"][i]) > 0 else "left"
        msg += f"; the {side} wing dropped (bank reached {bank:.0f} deg)"
    fall_s = max(t - float(st["stall_t"][i]), 0.0)
    last_dt = max(t - float(st["last_stall_t"][i]), 0.0)
    last_z = float(st["last_stall_z"][i])
    if k > 1:
        when = f"{fall_s:.1f} s after the first stall (last stall at {last_z:.0f} m AGL, {last_dt:.1f} s before impact)"
    else:
        when = f"{fall_s:.1f} s later"
    if st["stalled_end"][i]:
        msg += f"; it was still stalled when it hit the ground {when}"
    else:
        msg += f"; it had unstalled but was too low to pull out and hit the ground {when}"
    return msg + f" (t={t:.1f} s){tail}."


# ====================================================================================================
# Policies
# ====================================================================================================
BC_NAMES = ("bc", "bc_v1", "bc_gps", "bc_dagger", "bc_stack", "bc_gru")   # = "bc" + bc_policy.MODELS


def _make_policy(policy, n: int):
    """Returns (act(obs, dt) -> action, reset(mask)).

    `policy`: "autopilot" (default), "bc" (the best trained network, see bc_policy.BEST_ORDER), a named
    network "bc_v1" (models/bc_mlp.pt, 19 inputs) / "bc_gps" (models/bc_gps.pt) / "bc_dagger"
    (models/bc_dagger.pt) / "bc_stack" (models/bc_stack.pt, memory: stacked frames) / "bc_gru"
    (models/bc_gru.pt, memory: GRU), "bc:<path.pt>" (any of those checkpoint formats), an object with the
    Autopilot interface (`act(obs, dt)` + `reset(mask)`, e.g. `bc_policy.BCPolicy`,
    `bc_memory.GRUPolicy`), or a callable obs -> action.
    """
    if policy == "autopilot" or policy is None:
        ap = Autopilot(n)
        return ap.act, ap.reset
    if isinstance(policy, str) and (policy in BC_NAMES or policy.startswith("bc:")):
        from .bc_memory import load_policy  # lazy: only BC users need torch (to read the checkpoint)
        bc = load_policy(policy[3:] if policy.startswith("bc:") else policy, n=n)
        return bc.act, bc.reset
    if hasattr(policy, "act") and hasattr(policy, "reset"):
        return policy.act, policy.reset
    if callable(policy):
        return (lambda obs, dt: policy(obs)), (lambda mask: None)
    raise ValueError(f"unknown policy {policy!r} (use 'autopilot', {', '.join(repr(b) for b in BC_NAMES)}, "
                     f"'bc:<path>' or a callable obs -> action)")


def _f(x, nd=4):
    v = float(x)
    return round(v, nd) if math.isfinite(v) else None


def _vec(a, nd=3):
    return [_f(v, nd) for v in a]


# ====================================================================================================
# simulate_episode: one flight -> trajectory JSON for the UI
# ====================================================================================================
def simulate_episode(scenario: str | None = None, overrides: dict | None = None, seed: int = 0,
                     policy="autopilot", max_time_s: float = 90.0, frame_hz: float = 25.0) -> dict:
    """Fly one episode and return the plan.md trajectory dict (plain Python types, json.dumps-able)."""
    env = SkyEnv(1, seed=seed, scenario=scenario, overrides=overrides, max_time_s=max_time_s, auto_reset=False)
    obs = env.reset()
    act, _ = _make_policy(policy, 1)
    every = max(int(round(1.0 / (frame_hz * env.dt_control))), 1)
    F = {k: [] for k in ("t", "pos", "vel", "bank", "tas", "ias", "ias_measured", "wind", "rho", "density_altitude",
                         "in_cloud", "ice", "stalled", "throttle", "soc", "load_factor", "temp_c", "pitot_blocked",
                         "gust_aoa_deg")}

    def record(obs_now):
        s, a = env.state, env.air
        pos = s.pos[0].copy()
        pos[2] = max(pos[2], 0.0)
        F["t"].append(_f(env.t[0], 3))
        F["pos"].append(_vec(pos, 2))
        F["vel"].append(_vec(s.vel[0], 3))
        F["bank"].append(_f(s.bank[0]))
        F["tas"].append(_f(s.tas[0], 3))
        F["ias"].append(_f(s.ias[0], 3))
        F["ias_measured"].append(_f(obs_now["ias"][0], 3))
        F["wind"].append(_vec(env.wind[0], 3))
        F["rho"].append(_f(a["rho"][0], 5))
        F["density_altitude"].append(_f(a["density_altitude_m"][0], 1))
        F["in_cloud"].append(bool(a["in_cloud"][0]))
        F["ice"].append(_f(s.ice[0]))
        F["stalled"].append(bool(s.stalled[0]))
        F["throttle"].append(_f(s.throttle[0]))
        F["soc"].append(_f(s.soc[0], 5))
        F["load_factor"].append(_f(s.load_factor[0]))
        F["temp_c"].append(_f(a["temp_c"][0], 2))
        F["pitot_blocked"].append(bool(env.sensors.pitot_blocked[0]))
        F["gust_aoa_deg"].append(_f(np.rad2deg(s.dalpha[0]), 2))

    start = env.state.pos[0].copy()
    surface = air_properties(0.0, env.cond)
    mw10 = mean_wind_at_height(10.0, env.cond)[0]
    drift = mean_wind_at_height(100.0, env.cond)[0]
    thermals = [dict(th, drift=[_f(drift[0], 3), _f(drift[1], 3)]) for th in env.weather.thermal_list(0)]
    cond_d = env.cond.to_dict(0)
    ac_d = env.params.to_dict(0)
    t_s_c = cond_d["surface_temp_c"]
    lapse = cond_d["lapse_rate_k_per_m"]
    freezing = t_s_c / lapse if t_s_c > 0 else 0.0

    record(obs)
    k = 0
    info = None
    while True:
        action = act(obs, env.dt_control)
        obs, _, term, trunc, info = env.step(action)
        k += 1
        if info["done"][0]:
            record(obs)
            break
        if k % every == 0:
            record(obs)
    outcome = int(info["outcome"][0])
    st = info["final"]
    return {
        "dt": env.dt_control * every,
        "arena": {kk: list(v) for kk, v in ARENA.items()},
        "marker": _vec(env.marker[0], 2),
        "marker_radius": MARKER_RADIUS,
        "start": _vec(start, 2),
        "conditions": {**cond_d, "mass_kg": ac_d["mass_kg"], "pitot_heater": ac_d["pitot_heater"],
                       "soc_start": ac_d["soc_start"]},
        "aircraft": ac_d,
        "derived": {
            "cloud_base_agl_m": _f(surface["cloud_base_agl_m"][0], 1),
            "surface_density": _f(surface["rho"][0], 5),
            "density_altitude_m": _f(surface["density_altitude_m"][0], 1),
            "mean_wind_10m": _vec(mw10, 3),
            "freezing_level_agl_m": _f(freezing, 1),
            "stall_speed_ias_mps": _f(ac.stall_speed_ias(env.params)[0], 2),
        },
        "thermals": thermals,
        "scenario": scenario,
        "seed": seed,
        "outcome": OUTCOMES[outcome],
        "outcome_reason": REASONS[int(st["reason"][0])],
        "outcome_detail": describe_outcome(outcome, st, 0),
        "time_s": _f(st["time_s"][0], 2),
        "min_dist_m": _f(st["min_dist"][0], 2),
        "stall_count": int(st["stall_events"][0]),
        "stall_time_s": _f(st["stall_time"][0], 2),
        "gust_stall": bool(st["gust_stall"][0]),
        "max_ice": _f(st["max_ice"][0]),
        "frames": F,
    }


# ====================================================================================================
# batch_evaluate: many flights in one vectorised run -> outcome statistics
# ====================================================================================================
def batch_evaluate(scenario: str | None = None, overrides: dict | None = None, n: int = 256, seed: int = 0,
                   max_time_s: float = 90.0, policy="autopilot") -> dict:
    """Fly n independent episodes (one each, in parallel) and summarise the outcomes."""
    n = int(n)
    env = SkyEnv(n, seed=seed, scenario=scenario, overrides=overrides, max_time_s=max_time_s, auto_reset=False)
    obs = env.reset()
    act, _ = _make_policy(policy, n)
    outcome = np.zeros(n, np.int64)
    stats = None
    while True:
        obs, _, _, _, info = env.step(act(obs, env.dt_control))
        if info["final"] is not None:
            outcome = np.where(info["done"], info["outcome"], outcome)
            fin = info["final"]
            if stats is None:
                stats = {k: v.copy() for k, v in fin.items()}
            else:
                d = info["done"]
                for kk, v in fin.items():
                    stats[kk] = np.where(d.reshape((-1,) + (1,) * (v.ndim - 1)), v, stats[kk])
        if np.all(outcome != RUNNING):
            break
    counts = {name: int(np.sum(outcome == code)) for code, name in enumerate(OUTCOMES) if code != RUNNING}
    reasons: dict[str, int] = {}
    for code in np.unique(stats["reason"]):
        if code in (0, 1):
            continue
        reasons[REASONS[code]] = int(np.sum(stats["reason"] == code))
    reasons = dict(sorted(reasons.items(), key=lambda kv: -kv[1]))
    reached = outcome == REACHED
    pct = lambda c: 100.0 * c / n  # noqa: E731
    return {
        "n": n,
        "scenario": scenario,
        "counts": counts,
        "success_pct": pct(counts["reached"]),
        "crashed_pct": pct(counts["crashed"]),
        "out_of_bounds_pct": pct(counts["out_of_bounds"]),
        "timeout_pct": pct(counts["timeout"]),
        "stall_pct": pct(int(np.sum(stats["ever_stalled"]))),
        "gust_stall_pct": pct(int(np.sum(stats["gust_stall"]))),
        "stall_crash_pct": pct(int(np.sum((outcome == CRASHED) & (stats["reason"] >= 2) & (stats["reason"] <= 6)))),
        "pitot_blocked_pct": pct(int(np.sum(stats["pitot_ever"]))),
        "mean_time_to_marker_s": float(np.mean(stats["time_s"][reached])) if reached.any() else None,
        "mean_max_ice_pct": float(100.0 * np.mean(stats["max_ice"])),
        "failure_reasons": reasons,
        "top_failure_reason": next(iter(reasons), None),
    }
