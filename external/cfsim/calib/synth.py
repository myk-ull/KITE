"""Synthetic "real" calibration flights: cfsim with KNOWN (perturbed) parameters, all extras on (Flow-deck estimator
error model, radio latency/loss, battery, gyro noise, drafts, ground effect, PWM quantisation), flown by the SAME
``CalibPolicy`` the hardware uses, logged in the calibration ``FlightLog`` format with the tape measurements
filled in from ground truth (+ tape noise). Used by tests/test_calib*.py to check that ``calib.fit`` recovers the
perturbations.

Why not ``deploy.sim_link``: the fit of the motor time constant needs ``acc.z`` (the firmware's 30 Hz-filtered
accelerometer), which CFEnv does not expose, so this driver runs the cfsim kernel one 1 kHz tick at a time, exactly
as CFEnv does (radio -> firmware -> motors -> body -> battery -> estimator -> telemetry; commands sent at the start of
each 10 ms period), and taps the specific force every tick. ``calib.run --sim`` flies the same policy through
``deploy.sim_link`` (no acc.z) for the end-to-end path.

Flight sequence per drone (mirrors deploy/runner.py): 1 s on the ground (motors off, rest voltage) -> takeoff to the
spec height (laptop expert with a 0.5 m/s z ramp, standing in for the HL commander) -> handover: ``CalibPolicy``
until it is finished -> landing (expert, z ramp -0.3 m/s; thrust 0 below 3 cm) -> 1 s stopped.
"""
from __future__ import annotations

import numpy as np

from cfsim import state as st
from cfsim.config import Room, flags_array, resolve_extras
from cfsim.core import init_state, run_ticks, MODE_SETPOINT
from cfsim.drafts import DraftField
from cfsim.dynamics import quat_to_rpy
from cfsim.firmware import DEFAULT_GAINS, fw_consts, lpf2p_coeffs
from cfsim.params import P_UP_DELAY, P_Z_REST, apply_overrides, nominal_params, sample_params
from cfsim._rng import seeds as _seeds
from runtime.expert import PositionExpert

from .flights import CalibPolicy, FlightSpec, c2_windows, mark_windows
from .logio import PH_GROUND, PH_LAND, PH_POLICY, PH_STOPPED, PH_TAKEOFF, FlightLog

ACC_LPF_HZ = 30.0          # firmware ACCEL_LPF_CUTOFF_FREQ (sensors_bmi088: lpf2p 30 Hz at 1 kHz)


def _lpf_run(x, c):
    b0, b1, b2, a1, a2 = c
    d1 = d2 = 0.0
    out = np.empty_like(x)
    for k, v in enumerate(x):
        d0 = v - d1 * a1 - d2 * a2
        out[k] = d0 * b0 + d1 * b1 + d2 * b2
        d2, d1 = d1, d0
    return out


class SynthWorld:
    """n independent drones (one per room) on the tick-level kernel, with an accelerometer tap."""

    def __init__(self, n: int, overrides=None, seed: int = 0, extras="default", firmware: str = "2026.08",
                 nuisance_scale: float = 1.0, drones_on_dongle: int = 2, acc_noise_g: float = 0.02,
                 vbat_noise_v: float = 0.005, draft_sigma: float = 0.05, cmd_hz: int = 100,
                 acc_noise_kind: str = "white"):
        self.n = int(n)
        self.rng = np.random.default_rng(seed)
        self.extras = resolve_extras(extras)
        self.room = Room(size_x=8.0, size_y=8.0, height=3.5)
        self.flags = flags_array(self.extras, self.room)
        self.firmware = firmware
        self.fwc = fw_consts(firmware)
        self.nsub = 1000 // cmd_hz
        p = sample_params(self.rng, self.n, scale=nuisance_scale) if nuisance_scale > 0 else nominal_params(self.n)
        ov = overrides if isinstance(overrides, (list, tuple)) else [overrides or {}] * self.n
        for i, o in enumerate(ov):
            if o:
                q = nominal_params(1)
                q.arr[:] = p.arr[i]
                apply_overrides(q, o)
                p.arr[i] = q.arr[0]
        p.radio_share = float(drones_on_dongle)
        self.params = p
        self.P = p.arr
        yaw = self.rng.uniform(-np.pi, np.pi, self.n)
        z_rest = self.P[:, P_Z_REST]
        pos = np.column_stack([np.zeros(self.n), np.zeros(self.n), z_rest])
        rpy = np.column_stack([np.zeros(self.n), np.zeros(self.n), yaw])
        self.S = init_state(self.P, pos, rpy=rpy, landed=np.ones(self.n, bool), unlocked=True, flags=self.flags)
        self.R = _seeds(self.rng, self.n)
        self.drafts = DraftField(self.n, self.rng, sigma_h=draft_sigma, tau=3.0, randomize=False)
        self.air = np.zeros((self.n, 3))
        self.fext = np.zeros((self.n, 3))
        self.active = np.ones(self.n, bool)
        self.acc_noise = acc_noise_g
        # "white": N(0, acc_noise_g) added to each 100 Hz acc.z sample (after the firmware LPF);
        # "lpf": 1 kHz vibration noise that passes the firmware's 30 Hz lpf2p like the real signal (coloured at
        # 100 Hz sampling), scaled so that its sd AFTER the filter is acc_noise_g
        if acc_noise_kind not in ("white", "lpf"):
            raise ValueError(acc_noise_kind)
        self.acc_noise_kind = acc_noise_kind
        self.vbat_noise = vbat_noise_v
        b0, b1, b2, a1, a2 = lpf2p_coeffs(1000.0, ACC_LPF_HZ)
        self._acc_c = (b0, b1, b2, a1, a2)
        self._acc_d = np.zeros((self.n, 2)) + 1.0 / (b0 + b1 + b2)   # steady state at 1 g
        self._acc_hist = np.zeros((self.n, 64))           # filtered acc.z by tick (ring buffer)
        self._vib_d = np.zeros((self.n, 2))
        imp = np.zeros(4000)
        imp[0] = 1.0
        self._vib_gain = 1.0 / max(1e-9, float(np.sqrt(np.sum(_lpf_run(imp, self._acc_c) ** 2))))
        self.dt_cmd = self.nsub / 1000.0

    def _acc_filter(self, x):
        b0, b1, b2, a1, a2 = self._acc_c
        d1, d2 = self._acc_d[:, 0], self._acc_d[:, 1]
        d0 = x - d1 * a1 - d2 * a2
        y = d0 * b0 + d1 * b1 + d2 * b2
        self._acc_d[:, 1] = d1
        self._acc_d[:, 0] = d0
        return y

    def _vib_filter(self, x):
        b0, b1, b2, a1, a2 = self._acc_c
        d1, d2 = self._vib_d[:, 0], self._vib_d[:, 1]
        d0 = x - d1 * a1 - d2 * a2
        y = d0 * b0 + d1 * b1 + d2 * b2
        self._vib_d[:, 1] = d1
        self._vib_d[:, 0] = d0
        return y

    def step(self, cmd: np.ndarray):
        """Send ``cmd`` (n, 4) (NaN row = no packet) and advance one command period. Returns the new telemetry
        (obs (n,13), obs_t (n,), acc.z (n,) at obs_t)."""
        cmd = np.ascontiguousarray(np.asarray(cmd, float).reshape(self.n, 4))
        if self.extras["drafts"]:
            self.drafts.step(self.dt_cmd)
            self.air = self.drafts.velocity(np.arange(self.n), self.S[:, st.POS:st.POS + 3])
        for j in range(self.nsub):
            run_ticks(self.S, self.P, self.R, DEFAULT_GAINS, self.room.as_array(), self.flags, self.air, self.fext,
                      MODE_SETPOINT, cmd, j == 0, 1, self.fwc, self.active, False)
            tick = np.rint(self.S[:, st.TICK]).astype(int)
            a_f = self._acc_filter(self.S[:, st.ACC_SPEC + 2])
            if self.acc_noise_kind == "lpf":
                a_f = a_f + self._vib_filter(self.rng.normal(0, self.acc_noise * self._vib_gain, self.n))
            self._acc_hist[np.arange(self.n), tick % 64] = a_f
        obs = self.S[:, st.OBS:st.OBS + st.NOBS].copy()
        obs_t = self.S[:, st.OBS_T].copy()
        ot = np.rint(obs_t * 1000).astype(int)
        acc = self._acc_hist[np.arange(self.n), ot % 64]
        if self.acc_noise_kind == "white":
            acc = acc + self.rng.normal(0, self.acc_noise, self.n)
        obs[:, 12] += self.rng.normal(0, self.vbat_noise, self.n)
        return obs, obs_t, acc

    def truth(self) -> dict:
        S = self.S
        q = S[:, st.QUAT:st.QUAT + 4]
        pos = S[:, st.POS:st.POS + 3]
        d = pos - S[:, st.P0:st.P0 + 3]
        c, s = np.cos(S[:, st.PSI0]), np.sin(S[:, st.PSI0])
        pt = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]])
        return {"pos": pos.copy(), "vel": S[:, st.VEL:st.VEL + 3].copy(), "rpy": quat_to_rpy(q),
                "omega": S[:, st.OMEGA:st.OMEGA + 3].copy(), "pos_takeoff": pt,
                "thrust_n": S[:, st.FAPP:st.FAPP + 4].sum(1), "vbat": S[:, st.VTERM].copy(),
                "landed": S[:, st.LANDED].copy(), "status": S[:, st.STATUS].copy()}


def fly_synthetic(spec: FlightSpec, n: int = 1, overrides=None, seed: int = 0, extras="default",
                  firmware: str = "2026.08", tape_sigma: float = 0.01, far_sigma: float = 0.02,
                  end_sigma: float = 0.02,
                  log_acc: bool = True, nuisance_scale: float = 1.0, **world_kw) -> list[FlightLog]:
    """Fly ``spec`` with ``n`` independent synthetic drones; returns one FlightLog per drone (with ``truth`` and
    ``meta["true_params"]``; the user measurements are filled from truth + N(0, tape_sigma))."""
    w = SynthWorld(n, overrides, seed=seed, extras=extras, firmware=firmware, nuisance_scale=nuisance_scale,
                   **world_kw)
    hz = 1.0 / w.dt_cmd
    pol = CalibPolicy(n, spec, hz=hz, firmware=firmware)
    ex = PositionExpert(n, hz=hz, firmware=firmware)
    rows = {k: [] for k in ("t", "cmd", "obs", "obs_t", "target", "phase", "inject", "acc", "acc_t")}
    tr_rows: dict[str, list] = {}
    obs, obs_t, acc = w.S[:, st.OBS:st.OBS + st.NOBS].copy(), np.zeros(n), np.ones(n)
    h = spec.height
    t_takeoff = h / 0.5 + 2.0
    phase = PH_GROUND
    k_phase = 0
    k = 0
    land_start = None
    stopped_for = 0
    max_steps = int((spec.duration + t_takeoff + 30.0) * hz)
    while k < max_steps:
        tp = k_phase / hz
        tgt = np.zeros((n, 3))
        inject = np.zeros(n, int)
        if phase == PH_GROUND:
            cmd = np.zeros((n, 4))
            if tp >= 1.0 - 1e-9:
                phase, k_phase = PH_TAKEOFF, 0
                ex.reset()
                continue
        elif phase == PH_TAKEOFF:
            tgt[:, 2] = min(h, 0.5 * tp)
            cmd = ex.act(obs, tgt)
            if tp >= t_takeoff:
                phase, k_phase = PH_POLICY, 0
                pol.reset()
                continue
        elif phase == PH_POLICY:
            tgt[:] = spec.target_at(tp)
            cmd = pol.act(obs, tgt)
            inject = pol.inject_code.copy()
            if pol.finished.all():
                phase, k_phase = PH_LAND, 0
                land_start = obs[:, :3].copy()
                ex.reset()
                # (fall through: this step's command is still sent)
        elif phase == PH_LAND:
            tgt[:, :2] = land_start[:, :2]
            tgt[:, 2] = land_start[:, 2] - 0.3 * tp
            cmd = ex.act(obs, tgt)
            low = obs[:, 2] < 0.03
            cmd[low] = 0.0
            if low.all():
                phase, k_phase = PH_STOPPED, 0
        else:  # PH_STOPPED
            cmd = np.zeros((n, 4))
            stopped_for += 1
            if stopped_for > hz:
                break
        rows["t"].append(k / hz)
        rows["cmd"].append(cmd.copy())
        rows["obs"].append(obs.copy())
        rows["obs_t"].append(obs_t.copy())
        rows["target"].append(tgt.copy())
        rows["phase"].append(np.full(n, phase))
        rows["inject"].append(inject)
        rows["acc"].append(acc.copy())
        rows["acc_t"].append(obs_t.copy())
        tru = w.truth()
        for kk, v in tru.items():
            tr_rows.setdefault(kk, []).append(v)
        obs, obs_t, acc = w.step(cmd)
        k += 1
        k_phase += 1
    R = {kk: np.asarray(v) for kk, v in rows.items()}
    T = {kk: np.asarray(v) for kk, v in tr_rows.items()}
    logs = []
    for i in range(n):
        truth = {kk: v[:, i] for kk, v in T.items()}
        meta = pol.drone_meta(i)
        meta.update({"dt": 1.0 / hz, "firmware": firmware, "source": "calib.synth", "seed": seed,
                     "true_params": w.params.row(i), "extras": w.extras, "drone": i,
                     "uplink_delay_s": float(w.P[i, P_UP_DELAY])})
        meas = _synth_measurements(spec, R, truth, i, hz, tape_sigma, far_sigma, w.rng, end_sigma)
        meas["weight_kg"] = None
        meta["calib"] = {"measured": meas}
        extra = {"acc.z": R["acc"][:, i], "acc.z_t": R["acc_t"][:, i]} if log_acc else {}
        logs.append(FlightLog(t=R["t"], cmd=R["cmd"][:, i], obs=R["obs"][:, i], obs_t=R["obs_t"][:, i],
                              target=R["target"][:, i], phase=R["phase"][:, i], inject=R["inject"][:, i],
                              meta=meta, extra=extra, truth=truth))
    return logs


def _synth_measurements(spec, R, truth, i, hz, tape_sigma, far_sigma, rng, end_sigma=0.02) -> dict:
    """What the user would measure: landing spot (tape), for C1 the true position at each MARK of the hover (camera
    frame, ``end_sigma``) and, for C2, the hovering far points (camera)."""
    out = {}
    pt = truth["pos_takeoff"]
    out["landing_x_m"] = float(pt[-1, 0] + rng.normal(0, tape_sigma))
    out["landing_y_m"] = float(pt[-1, 1] + rng.normal(0, tape_sigma))
    mws = mark_windows(spec)
    if mws:
        k0 = np.flatnonzero(R["phase"][:, i] == PH_POLICY)[0]
        for j, (t0, t1) in enumerate(mws):
            a, b = k0 + int(round(t0 * hz)), k0 + int(round(t1 * hz))
            out[f"mark{j}_x_m"] = float(pt[a:b, 0].mean() + rng.normal(0, end_sigma))
            out[f"mark{j}_y_m"] = float(pt[a:b, 1].mean() + rng.normal(0, end_sigma))
    if spec.name == "C2":
        k0 = np.flatnonzero(R["phase"][:, i] == PH_POLICY)[0]
        for ax, hw, fw in c2_windows(spec):
            col = 0 if ax == "x" else 1
            for key, (t0, t1) in (("home", hw), ("far", fw)):
                a, b = k0 + int(t0 * hz), k0 + int(t1 * hz)
                out[f"{key}_{ax}_true_m"] = float(pt[a:b, col].mean() + rng.normal(0, far_sigma))
    return out
