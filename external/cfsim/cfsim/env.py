"""Batched Crazyflie 2.1+ environment: N drones in sealed rooms, controlled exactly like a laptop with cflib.

    env = CFEnv(n=4096, seed=0)
    obs = env.reset()                                    # (N, 13) cflib log variables (see state.OBS_FIELDS)
    obs, reward, terminated, truncated, info = env.step(action)   # action (N, 4): send_setpoint args

Action = what a Python program passes to ``cflib Commander.send_setpoint(roll_deg, pitch_deg, yawrate_deg_s,
thrust_u16)`` at ``cmd_hz`` (default 100 Hz). The env applies cflib's pitch negation exactly once (radio.uplink_send),
so +pitch = nose down = fly forward (+x), +roll = right side down = move right (-y), +yawrate = clockwise from
above (yaw decreasing), hover ~41,000 at 30.6 g. Thrust below the firmware's MIN_THRUST -> motors off and PIDs
reset: 1000 on release 2026.08 (default ``firmware``), 7000 on master; above 60000 is capped on 2026.08 (no cap on
master). A row containing ANY NaN = no packet sent this period (setpoint held, watchdog runs).
``action_check="clip"`` (default) clips like ``cfsim.deploy.sanitize_actions``: thrust to [0, 65535] then int
truncation, angles to the float32 range; ``"raise"`` raises ValueError where cflib would raise.

Observation = latest telemetry packet the laptop received (cflib log block at 100 Hz through the radio model):
stateEstimate.x/y/z [m] and vx/vy/vz [m/s] in the takeoff frame, stateEstimate.roll/pitch/yaw [deg] with the
firmware's legacy pitch sign (stateEstimate.pitch = -theta, nose up positive), gyro.x/y/z [deg/s], pm.vbat [V].
``obs_to_flu`` converts to standard FLU radians. Ground truth is in ``info["truth"]``.

Inside one step: ``1000 / cmd_hz`` ticks of the 1 kHz firmware + physics kernel (core.py).
Episodes end on crash (floor impact / wall / ceiling), supervisor lock (2 s watchdog, tumble) or ``max_time_s``.
With ``auto_reset`` finished worlds are reset at the end of ``step`` and the returned obs is the first obs of the
new episode (``info["final_obs"]`` holds the last obs of the finished one).

Multi-drone worlds: ``drones_per_world = k`` puts drones [w*k, (w+1)*k) in the same room (``world_id = i // k``):
they share the draft field, can push each other with downwash (extra ``downwash``) and reset together.
Inter-drone collisions are not modelled (game logic layer).

Radio sharing: ``drones_on_dongle`` = number of drones served by ONE Crazyradio PA (default = drones_per_world).
The user's hardware is 2 drones on 1 PA, so a SINGLE-drone training env meant for that setup should use
``CFEnv(..., drones_per_world=1, drones_on_dongle=2)`` (the other drone's traffic adds latency; research §5).

Firmware: ``firmware="2026.08"`` (default, latest release = what cfclient flashes) | "master" | "2025.12" selects the
version-dependent RPYT thrust limits and battery-compensation constants (firmware.FIRMWARE_VERSIONS). Set it to the
version flashed on the drone (docs/sim.md "Deploying to the real drone").
"""
from __future__ import annotations

import warnings

import numpy as np

from . import state as st
from ._rng import seeds as _seeds
from .config import Room, flags_array, resolve_extras
from .core import DT, MODE_SETPOINT, init_state, run_ticks
from .drafts import DraftField, downwash_forces
from .dynamics import quat_to_rpy
from .deploy import ACTION_CHECK_MODES, sanitize_actions
from .firmware import DEFAULT_GAINS, firmware_info, fw_consts
from .params import CrazyflieParams, nominal_params, sample_params
from .radio import link_utilisation


def obs_to_flu(obs: np.ndarray) -> np.ndarray:
    """cflib-log obs (N, 13) -> (N, 13) with roll/pitch/yaw in rad, standard FLU pitch (nose down > 0), gyro rad/s."""
    o = np.array(obs, float, copy=True)
    o[:, 6:9] = np.radians(o[:, 6:9])
    o[:, 7] *= -1.0
    o[:, 9:12] = np.radians(o[:, 9:12])
    return o


class CFEnv:
    def __init__(self, n: int, seed: int = 0, room: Room | dict | None = None, extras="default",
                 randomize: bool = True, rand_scale: float = 1.0, param_overrides: dict | None = None,
                 cmd_hz: int = 100, max_time_s: float = 20.0, auto_reset: bool = True, drones_per_world: int = 1,
                 radio_share: int | None = None, spawn: str = "floor", spawn_yaw: str = "random",
                 unlock_on_reset: bool = True, gains: np.ndarray | None = None, draft_sigma: float = 0.05,
                 draft_tau: float = 3.0, draft_modes: int = 0, parallel: bool | None = None,
                 firmware: str = "2026.08", drones_on_dongle: int | None = None, action_check: str = "clip",
                 spawn_air_frac: float = 0.5):
        if 1000 % cmd_hz:
            raise ValueError("cmd_hz must divide the 1 kHz firmware/physics rate")
        if n % drones_per_world:
            raise ValueError("n must be a multiple of drones_per_world")
        self.n = int(n)
        self.k = int(drones_per_world)
        self.n_worlds = self.n // self.k
        self.world_id = np.arange(self.n) // self.k
        self.cmd_hz = int(cmd_hz)
        self.dt_cmd = 1.0 / cmd_hz
        self.nsub = 1000 // cmd_hz
        self.max_time_s = float(max_time_s)
        self.auto_reset = auto_reset
        self.room = room if isinstance(room, Room) else Room(**(room or {}))
        self.room_arr = self.room.as_array()
        self.extras = resolve_extras(extras)
        self.flags = flags_array(self.extras, self.room)
        self.randomize = randomize
        self.rand_scale = rand_scale
        self.param_overrides = dict(param_overrides or {})
        if radio_share is not None and drones_on_dongle is not None and int(radio_share) != int(drones_on_dongle):
            raise ValueError("radio_share is the old name of drones_on_dongle; pass only one")
        dod = drones_on_dongle if drones_on_dongle is not None else radio_share
        self.drones_on_dongle = int(dod if dod is not None else self.k)
        if self.drones_on_dongle < 1:
            raise ValueError("drones_on_dongle must be >= 1")
        self.radio_share = self.drones_on_dongle          # backwards-compatible name
        self.fw = firmware_info(firmware)
        self.firmware = self.fw["version"]
        self.fwc = fw_consts(self.firmware)
        if action_check not in ACTION_CHECK_MODES:
            raise ValueError(f"action_check must be one of {ACTION_CHECK_MODES}")
        self.action_check = action_check
        self.metadata = {"firmware": dict(self.fw), "drones_on_dongle": self.drones_on_dongle,
                         "cmd_hz": self.cmd_hz, "action_check": action_check, "extras": dict(self.extras)}
        if spawn not in ("floor", "air", "mixed"):
            raise ValueError("spawn must be 'floor', 'air' or 'mixed'")
        self.spawn = spawn
        self.spawn_air_frac = float(spawn_air_frac)
        self.spawned_air = np.zeros(self.n, bool)       # spawn type of each drone's current episode
        self.spawn_yaw = spawn_yaw
        self.unlock_on_reset = unlock_on_reset
        self.gains = np.ascontiguousarray(DEFAULT_GAINS if gains is None else gains, dtype=np.float64)
        self.parallel = parallel
        ss = np.random.SeedSequence(seed)
        r_env, r_draft = (np.random.default_rng(s) for s in ss.spawn(2))
        self.rng = r_env
        self.drafts = DraftField(self.n_worlds, r_draft, sigma_h=draft_sigma, tau=draft_tau, n_modes=draft_modes,
                                 randomize=randomize)
        self.S = np.zeros((self.n, st.NS))
        self.P = np.zeros((self.n, nominal_params(1).arr.shape[1]))
        self.R = np.zeros(self.n, np.uint64)
        self.air = np.zeros((self.n, 3))
        self.fext = np.zeros((self.n, 3))
        self.finished = np.zeros(self.n, bool)
        self.episode_count = np.zeros(self.n, np.int64)
        self.obs = np.zeros((self.n, st.NOBS))
        self._overload = 0.0
        util = link_utilisation(self.radio_share, cmd_hz, 100.0, 0.001)
        if util > 1.0 and self.extras["radio"]:
            self._overload = (util - 1.0) / util
            warnings.warn(f"Crazyradio PA link over capacity ({self.radio_share} drones x ({cmd_hz} + 100) "
                          f"packets/s x 1 ms = {util:.2f}); adding {self._overload:.0%} packet loss")
        self._started = False

    # ------------------------------------------------------------------------------------------------
    @property
    def params(self) -> CrazyflieParams:
        return CrazyflieParams(self.P, self.firmware)

    def _world_mask(self, m: np.ndarray) -> np.ndarray:
        if self.k == 1:
            return m
        return np.repeat(m.reshape(self.n_worlds, self.k).any(axis=1), self.k)

    def reset(self, mask=None) -> np.ndarray:
        """Reset drones in ``mask`` (bool (N,) or indices; all if None; expanded to whole worlds); returns obs."""
        if mask is None:
            m = np.ones(self.n, bool)
        else:
            mask = np.asarray(mask)
            m = mask.astype(bool) if mask.dtype == bool else np.isin(np.arange(self.n), mask)
        m = self._world_mask(m)
        if not self._started and not m.all():
            raise RuntimeError("the first reset() must reset all drones")
        self._reset(m)
        self._started = True
        self.obs = self.S[:, st.OBS:st.OBS + st.NOBS].copy()
        return self.obs

    def _reset(self, m: np.ndarray):
        idx = np.flatnonzero(m)
        k = idx.size
        if k == 0:
            return
        rng = self.rng
        p = (sample_params(rng, k, self.param_overrides, self.rand_scale) if self.randomize
             else nominal_params(k, self.param_overrides))
        p.radio_share = float(self.radio_share)
        if self._overload > 0:
            p.up_loss = 1 - (1 - p.up_loss) * (1 - self._overload)
            p.down_loss = 1 - (1 - p.down_loss) * (1 - self._overload)
        P = p.arr
        rm = 0.5
        xy = np.column_stack([rng.uniform(self.room_arr[0] + rm, self.room_arr[1] - rm, k),
                              rng.uniform(self.room_arr[2] + rm, self.room_arr[3] - rm, k)])
        yaw = rng.uniform(-np.pi, np.pi, k) if self.spawn_yaw == "random" else np.full(k, float(self.spawn_yaw))
        rpy = np.column_stack([np.zeros(k), np.zeros(k), yaw])
        z_rest = P[:, 8]
        if self.spawn == "floor":
            air = np.zeros(k, bool)
        elif self.spawn == "air":
            air = np.ones(k, bool)
        elif self.spawn == "mixed":     # per drone: air with probability spawn_air_frac, else floor (FlyToTask)
            air = rng.uniform(0.0, 1.0, k) < self.spawn_air_frac
        else:
            raise ValueError("spawn must be 'floor', 'air' or 'mixed'")
        S = np.empty((k, st.NS))
        fl = ~air
        if fl.any():
            pos = np.column_stack([xy[fl], z_rest[fl]])
            S[fl] = init_state(P[fl], pos, rpy=rpy[fl], landed=np.ones(fl.sum(), bool),
                               unlocked=self.unlock_on_reset, flags=self.flags)
        if air.any():
            ka = int(air.sum())
            Pa = P[air]
            z = rng.uniform(0.5, min(2.0, self.room.height - 0.5), ka)
            pos = np.column_stack([xy[air], z])
            f_h = Pa[:, 0] * Pa[:, 7] / 4.0
            mt = np.repeat(f_h[:, None], 4, axis=1)           # rotor state = actual thrust
            hov = np.floor(p.hover_thrust_u16(self.firmware))
            hov = hov[air] if np.ndim(hov) else hov
            S[air] = init_state(Pa, pos, rpy=rpy[air], motor_thrust=mt, landed=np.zeros(ka, bool), unlocked=True,
                                sp_thrust=hov, p0=np.column_stack([xy[air], z_rest[air]]), flags=self.flags)
        self.spawned_air[idx] = air
        self.S[idx] = S
        self.P[idx] = P
        self.R[idx] = _seeds(rng, k)
        wm = np.zeros(self.n_worlds, bool)
        wm[self.world_id[idx]] = True
        self.drafts.reset(wm)
        self.finished[idx] = False
        self.episode_count[idx] += 1

    # ------------------------------------------------------------------------------------------------
    def step(self, action):
        if not self._started:
            raise RuntimeError("call reset() first")
        n = self.n
        a = np.ascontiguousarray(sanitize_actions(np.asarray(action, dtype=np.float64).reshape(n, 4),
                                                  self.action_check))
        S = self.S
        if self.extras["drafts"]:
            self.drafts.step(self.dt_cmd)
            self.air = self.drafts.velocity(self.world_id, S[:, st.POS:st.POS + 3])
        if self.extras["downwash"] and self.k > 1:
            thr = S[:, st.FAPP:st.FAPP + 4].sum(1)
            self.fext = downwash_forces(S[:, st.POS:st.POS + 3], thr, self.P[:, 0] * self.P[:, 7], self.k)
        active = ~self.finished
        run_ticks(S, self.P, self.R, self.gains, self.room_arr, self.flags, self.air, self.fext, MODE_SETPOINT, a,
                  True, self.nsub, self.fwc, active, self.parallel)
        H = S[:, :st.HOT].copy()            # one pass over the reported columns (row-major S)
        status = H[:, st.STATUS]
        code = np.where(status != 0, status, H[:, st.FW_LOCK]).astype(np.int64)
        term = (code != 0) & active
        trunc = active & ~term & (H[:, st.T] >= self.max_time_s - 1e-9)
        if self.k > 1:   # a world ends when any of its drones ends
            wt = term.reshape(self.n_worlds, self.k).any(1)
            wtr = trunc.reshape(self.n_worlds, self.k).any(1) & ~wt
            term = np.repeat(wt, self.k) & active
            trunc = np.repeat(wtr, self.k) & active
        done = term | trunc
        obs = H[:, st.OBS:st.OBS + st.NOBS].copy()
        q = H[:, st.QUAT:st.QUAT + 4]
        info = {
            "t": H[:, st.T],
            "status": code,
            "status_names": st.STATUS_NAMES,
            "firmware": self.firmware,
            "done": done,
            "world_id": self.world_id,
            "truth": {
                "pos": H[:, st.POS:st.POS + 3], "vel": H[:, st.VEL:st.VEL + 3], "quat": q,
                "rpy": quat_to_rpy(q), "omega": H[:, st.OMEGA:st.OMEGA + 3],
                "motor_thrust": H[:, st.FAPP:st.FAPP + 4], "pwm": H[:, st.PWM:st.PWM + 4],
                "vbat": H[:, st.VTERM], "soc": H[:, st.SOC], "landed": H[:, st.LANDED] > 0.5,
                "est_pos": H[:, st.EST_POS:st.EST_POS + 3], "est_vel": H[:, st.EST_VEL:st.EST_VEL + 3],
                "est_rpy": H[:, st.EST_RPY:st.EST_RPY + 3], "air_vel": self.air.copy(),
                "takeoff_pos": H[:, st.P0:st.P0 + 3], "takeoff_yaw": H[:, st.PSI0],
            },
            "obs_age": H[:, st.T] - H[:, st.OBS_T],
            "final_obs": None,
        }
        reward = np.zeros(n)
        if done.any():
            info["final_obs"] = obs.copy()
            if self.auto_reset:
                self._reset(done)
                obs[done] = S[done, st.OBS:st.OBS + st.NOBS]
            else:
                self.finished |= done
        self.obs = obs
        return obs, reward, term, trunc, info

    # ------------------------------------------------------------------------------------------------
    def truth(self) -> dict:
        S = self.S
        q = S[:, st.QUAT:st.QUAT + 4].copy()
        return {"pos": S[:, st.POS:st.POS + 3].copy(), "vel": S[:, st.VEL:st.VEL + 3].copy(), "quat": q,
                "rpy": quat_to_rpy(q), "omega": S[:, st.OMEGA:st.OMEGA + 3].copy(), "t": S[:, st.T].copy()}

    @property
    def dt(self) -> float:
        return DT
