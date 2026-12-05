"""Batched Crazyflie 2.1+ (+ Flow deck v2) parameters.

Every drone has one row in a float64 matrix ``P`` (N, NP); column indices are module constants (``P_MASS`` ...)
so the numba kernels can read them as compile-time constants. ``CrazyflieParams`` wraps the matrix with named,
batched attribute access (``params.mass`` -> (N,) view).

All nominal numbers and randomisation ranges come from docs/research.md §9 (section refs per entry below).
"""
from __future__ import annotations

import math

import numpy as np

# (name, nominal, randomisation, research.md source)
#   randomisation: None (fixed) | ("u", lo, hi) absolute uniform | ("x", lo, hi) multiplicative uniform
#                  | ("n", sigma, clip) zero-mean normal clipped to +-clip (absolute)
_SPEC = [
    # --- rigid body -------------------------------------------------------------------------------------------
    ("mass", 0.0306, ("u", 0.0295, 0.0320), "§1.1: 29 g stock 2.1+ + 1.6 g Flow deck v2"),
    ("Ixx", 1.45e-5, ("x", 0.8, 1.2), "§1.3: Förster 2015 (+deck), kg m^2"),
    ("Iyy", 1.45e-5, ("x", 0.8, 1.2), "§1.3"),
    ("Izz", 2.25e-5, ("x", 0.8, 1.2), "§1.3"),
    ("arm", 0.0325, ("x", 0.92, 1.08), "§1.2: rotor |x|=|y| offset (firmware ARM_LENGTH*0.7071, Crazyflow CAD)"),
    ("rotor_z", 0.012, None, "§1.2: rotor plane above CoM (Crazyflow MJCF)"),
    ("prop_r", 0.0235, None, "§1.2: 47-17 propeller radius"),
    ("g", 9.81, None, "§9"),
    ("z_rest", 0.020, None, "ASSUMPTION (§1.8: rotor ~3-4 cm above floor when landed): CoM height when landed"),
    # --- rotors -----------------------------------------------------------------------------------------------
    ("thrust_scale", 1.0, ("x", 0.9, 1.1), "§1.4/§9: plant cubic f(V_motor) scale per drone"),
    ("mscale1", 1.0, ("x", 0.97, 1.03), "§9: per-motor plant scale M1"),
    ("mscale2", 1.0, ("x", 0.97, 1.03), "§9: M2"),
    ("mscale3", 1.0, ("x", 0.97, 1.03), "§9: M3"),
    ("mscale4", 1.0, ("x", 0.97, 1.03), "§9: M4"),
    ("kappa", 0.0069928948992470565, ("x", 0.8, 1.2), "§1.4: THRUST2TORQUE yaw reaction torque per N [m]"),
    ("tau_up", 0.07, ("u", 0.045, 0.12), "§1.5: first-order lag on sqrt(thrust), rising [s]"),
    ("tau_down", 0.09, ("u", 0.06, 0.25), "§1.5: falling [s]"),
    ("rotor_J", 2.7e-8, ("x", 0.7, 1.3), "§1.7: Crazyflow P250 prop_inertia [kg m^2]"),
    ("kf_rpm", 1.6061e-10, None, "§1.4: Crazyflow P250 f = kf*rpm^2 (quadratic term) -> rotor speed for §1.7"),
    # --- aerodynamics -----------------------------------------------------------------------------------------
    ("drag_x", 0.01351483, ("x", 0.6, 1.4), "§1.6: Crazyflow P250 linear body drag [N/(m/s)]"),
    ("drag_y", 0.01351483, ("x", 0.6, 1.4), "§1.6"),
    ("drag_z", 0.01677452, ("x", 0.6, 1.4), "§1.6"),
    ("ge_rho", 4.0, ("u", 2.0, 9.0), "§1.8: Li-form ground effect coefficient"),
    # --- battery (§6) -----------------------------------------------------------------------------------------
    ("bat_cap_ah", 0.250, ("u", 0.20, 0.26), "§6: 250 mAh"),
    ("bat_r_int", 0.20, ("u", 0.12, 0.30), "§6: internal resistance ASSUMPTION [ohm]. Upper end 0.35 -> 0.30 "
     "(fix-sim-ml 2026-12-04, audit-ml M5): caps the R x bat_kp corner so a healthy FULL pack hovers > 3.4 V "
     "(worst draw 3.43 V); ASSUMPTION until calibration flights C4/C5 measure hover vbat and its sag"),
    ("bat_ocv_offset", 0.0, ("u", -0.03, 0.03), "§9: OCV table offset [V]"),
    ("bat_i_idle", 0.25, ("u", 0.20, 0.35), "§6: electronics + deck current [A]"),
    ("bat_kp", 24.0 / 1.10, ("eta", 1.0, 1.2), "§6: electrical W per N of thrust (24/eta, eta ~ U(1.0, 1.2) "
     "centred on the nominal 1.10; eta ASSUMPTION)"),
    ("bat_v_fixed", 3.8, None, "battery extra OFF: constant terminal voltage [V] (gpd adapter --vbat default)"),
    ("soc0", 1.0, ("u", 0.75, 1.0), "§9: initial state of charge"),
    # --- IMU (§9, ASSUMPTION) ---------------------------------------------------------------------------------
    ("gyro_noise", 0.25, ("x", 0.5, 3.0), "§9: raw white gyro noise deg/s before the 80 Hz LPF (~0.1 after)"),
    ("gyro_bias_x", 0.0, ("n", 0.2, 0.6), "§9: residual gyro bias deg/s"),
    ("gyro_bias_y", 0.0, ("n", 0.2, 0.6), "§9"),
    ("gyro_bias_z", 0.0, ("n", 0.2, 0.6), "§9"),
    # --- Flow-deck estimator error model (§4.4, ASSUMPTION calibrated to §4.3) ---------------------------------
    ("est_vel_sigma", 0.0193, ("u", 0.00965, 0.0386), "§4.4: OU velocity noise sigma [m/s] (x max(1, h/0.5)). "
     "ASSUMPTION: 0.6434 x the pre-2026-12-04 U(0.015, 0.06) so that, with the slow bias est_vel_bias_*, the "
     "population rms 30 s hover drift is unchanged (13.7 / 27.4 / 54.8 cm per axis at 0.5 / 1 / 2 m; "
     "train/flow_drift.py)"),
    ("est_vel_tau", 0.2, None, "§4.4: OU correlation time [s]"),
    ("est_vel_scale", 0.0, ("n", 0.03, 0.08), "§4.4: flow velocity scale error, N(0, 3 %) clipped at +-8 %"),
    ("est_yaw_drift", 0.0, ("n", math.radians(0.1), math.radians(0.25)), "§4.4: yaw drift [rad/s], N(0, 0.1 deg/s) "
     "clipped +-0.25 deg/s. ASSUMPTION (2026-12-04, audit-ml M4: McGuire SGBA ~0.1 deg/s; was N(0, 1 deg/min))"),
    ("est_roll_bias", 0.0, ("n", math.radians(0.5), math.radians(1.5)), "§4.4: roll estimate bias [rad]"),
    ("est_pitch_bias", 0.0, ("n", math.radians(0.5), math.radians(1.5)), "§4.4: pitch estimate bias [rad]"),
    ("est_att_sigma", math.radians(0.2), None, "§4.4: attitude estimate noise [rad] (OU, see est_att_tau)"),
    ("est_att_tau", 0.1, None, "ASSUMPTION: attitude-noise correlation time [s] (Kalman output is smooth)"),
    ("est_vz_sigma", 0.02, None, "§4.4: vz estimate noise [m/s]"),
    ("est_tof_scale", 1.0, ("u", 1.0, 3.0), "§9: ToF sigma multiplier"),
    # --- radio (§5, partly ASSUMPTION) ------------------------------------------------------------------------
    ("up_delay", 0.0015, ("u", 0.001, 0.008), "§5: uplink base latency [s] (~2 ms one way cited; conservative "
     "8 ms kept in the range)"),
    ("up_jitter", 0.0005, ("u", 0.0002, 0.002), "§5: uplink |N(0, jitter)| [s]"),
    ("up_loss", 0.01, ("u", 0.0, 0.05), "§5: uplink iid loss probability"),
    ("down_delay", 0.0015, ("u", 0.001, 0.010), "§5: downlink transit latency [s] (nominal round trip ~3.8 ms + "
     "tick grid vs ~4 ms cited)"),
    ("down_jitter", 0.0005, ("u", 0.0002, 0.002), "§5: downlink |N(0, jitter)| [s]"),
    ("down_loss", 0.01, ("u", 0.0, 0.05), "§5: downlink iid loss probability"),
    ("log_phase", 0.0, ("int", 0, 10), "§5: phase [ticks] of the 100 Hz log timer vs the command timer"),
    ("radio_share", 1.0, None, "number of drones time-sharing ONE Crazyradio PA (CFEnv drones_on_dongle; user "
     "hardware: 1 PA, 2 drones -> 2)"),
    ("radio_slot", 0.001, ("u", 0.0007, 0.002), "ASSUMPTION from §5 (~3-4.8 ms PC->CF->PC round trip, "
     "cflib serialises packets): radio time per packet transaction on the shared dongle [s]"),
    # --- Flow-deck slow velocity bias (fix-sim-ml 2026-12-04, audit-ml M4; ASSUMPTION until C1 at 10 s and 30 s).
    # Appended at the END so the draw order of every older column is unchanged. Per axis (estimate frame):
    #   vb <- a vb + sqrt(1 - a^2) est_vel_bias_sigma N(0,1), a = exp(-dt / est_vel_bias_tau), 100 Hz
    #   v_est += max(1, h/0.5) vb ;  vb(0) = est_vel_bias_{x,y}0 * est_vel_bias_sigma (stationary start)
    ("est_vel_bias_sigma", 0.0035, ("u", 0.0, 0.008), "§4.4 ASSUMPTION: stationary sd of the slow flow velocity "
     "bias at h <= 0.5 m [m/s] (x max(1, h/0.5): up to 1.6 / 3.2 cm/s at 1 / 2 m); range includes ~0"),
    ("est_vel_bias_tau", 15.0, ("u", 5.0, 30.0), "§4.4 ASSUMPTION: correlation time of the slow flow bias [s]"),
    ("est_vel_bias_x0", 0.0, ("n", 1.0, 3.0), "initial bias of the episode in units of est_vel_bias_sigma (x)"),
    ("est_vel_bias_y0", 0.0, ("n", 1.0, 3.0), "initial bias of the episode in units of est_vel_bias_sigma (y)"),
]

PARAM_NAMES = tuple(s[0] for s in _SPEC)
PARAM_NOMINAL = np.array([s[1] for s in _SPEC], dtype=np.float64)
PARAM_RAND = {s[0]: s[2] for s in _SPEC}
PARAM_SOURCE = {s[0]: s[3] for s in _SPEC}
NP = len(PARAM_NAMES)
PIDX = {n: i for i, n in enumerate(PARAM_NAMES)}

# explicit constants for the numba kernels (checked against PIDX below)
P_MASS, P_IXX, P_IYY, P_IZZ, P_ARM, P_ROTOR_Z, P_PROP_R, P_G, P_Z_REST = range(0, 9)
P_THRUST_SCALE, P_MSCALE1, P_MSCALE2, P_MSCALE3, P_MSCALE4 = range(9, 14)
P_KAPPA, P_TAU_UP, P_TAU_DOWN, P_ROTOR_J, P_KF_RPM = range(14, 19)
P_DRAG_X, P_DRAG_Y, P_DRAG_Z, P_GE_RHO = range(19, 23)
P_BAT_CAP, P_BAT_R, P_BAT_OCV_OFF, P_BAT_I_IDLE, P_BAT_KP, P_BAT_V_FIXED, P_SOC0 = range(23, 30)
P_GYRO_NOISE, P_GYRO_BIAS_X, P_GYRO_BIAS_Y, P_GYRO_BIAS_Z = range(30, 34)
(P_EST_VEL_SIGMA, P_EST_VEL_TAU, P_EST_VEL_SCALE, P_EST_YAW_DRIFT, P_EST_ROLL_BIAS, P_EST_PITCH_BIAS,
 P_EST_ATT_SIGMA, P_EST_ATT_TAU, P_EST_VZ_SIGMA, P_EST_TOF_SCALE) = range(34, 44)
P_UP_DELAY, P_UP_JITTER, P_UP_LOSS, P_DOWN_DELAY, P_DOWN_JITTER, P_DOWN_LOSS, P_LOG_PHASE = range(44, 51)
P_RADIO_SHARE, P_RADIO_SLOT = 51, 52
P_EST_VB_SIGMA, P_EST_VB_TAU, P_EST_VB_X0, P_EST_VB_Y0 = 53, 54, 55, 56
assert NP == 57
for _n, _c in [("mass", P_MASS), ("z_rest", P_Z_REST), ("mscale4", P_MSCALE4), ("kf_rpm", P_KF_RPM),
               ("ge_rho", P_GE_RHO), ("soc0", P_SOC0), ("gyro_bias_z", P_GYRO_BIAS_Z),
               ("est_tof_scale", P_EST_TOF_SCALE), ("log_phase", P_LOG_PHASE), ("radio_slot", P_RADIO_SLOT),
               ("est_vel_bias_sigma", P_EST_VB_SIGMA), ("est_vel_bias_y0", P_EST_VB_Y0)]:
    assert PIDX[_n] == _c, (_n, PIDX[_n], _c)

# keys accepted by refs/refcommon.py --override (comparison harness) -> our columns
OVERRIDE_KEYS = ("mass", "J_diag", "arm_xy", "km_over_kf", "motor_tau", "g", "drag_lin", "prop_inertia")


class CrazyflieParams:
    """Batched parameters: ``arr`` (N, NP) float64; ``params.<name>`` is an (N,) view (writable)."""

    def __init__(self, arr: np.ndarray, firmware: str | None = None):
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != NP:
            raise ValueError(f"params array must be (N, {NP})")
        object.__setattr__(self, "arr", arr)
        object.__setattr__(self, "firmware", firmware)   # firmware version for hover_thrust_u16 (None = default)

    def __getattr__(self, name):
        if name in PIDX:
            return self.arr[:, PIDX[name]]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in PIDX:
            self.arr[:, PIDX[name]] = value
        else:
            object.__setattr__(self, name, value)

    @property
    def n(self) -> int:
        return self.arr.shape[0]

    def subset(self, mask) -> "CrazyflieParams":
        return CrazyflieParams(self.arr[mask].copy(), self.firmware)

    def assign(self, mask, other: "CrazyflieParams"):
        self.arr[mask] = other.arr

    def row(self, i: int) -> dict:
        return {n: float(self.arr[i, k]) for k, n in enumerate(PARAM_NAMES)}

    def hover_thrust_u16(self, firmware: str | None = None) -> np.ndarray:
        """Firmware thrust command that hovers (battery-compensated linear map THRUST_MAX of the firmware version,
        nominal plant). ``firmware`` defaults to the version this object was created with (CFEnv: env.firmware)."""
        from .firmware import firmware_info
        tm = firmware_info(firmware if firmware is not None else self.firmware)["thrust_max_n"]
        return self.mass * self.g / 4.0 / tm * 65535.0 / self.thrust_scale


def nominal_params(n: int = 1, overrides: dict | None = None) -> CrazyflieParams:
    p = CrazyflieParams(np.tile(PARAM_NOMINAL, (n, 1)))
    if overrides:
        apply_overrides(p, overrides)
    return p


def sample_params(rng: np.random.Generator, n: int, overrides: dict | None = None,
                  scale: float = 1.0) -> CrazyflieParams:
    """Domain randomisation with the ranges of research.md §9. ``scale`` in [0, 1] shrinks every range around
    the nominal value (0 = nominal). Draw order is fixed (column order) so results are reproducible."""
    arr = np.tile(PARAM_NOMINAL, (n, 1))
    for k, name in enumerate(PARAM_NAMES):
        spec = PARAM_RAND[name]
        nom = PARAM_NOMINAL[k]
        if spec is None:
            continue
        kind = spec[0]
        if kind == "u":
            lo, hi = spec[1], spec[2]
            x = rng.uniform(lo, hi, n)
            arr[:, k] = nom + scale * (x - nom) if lo <= nom <= hi else x
        elif kind == "x":
            arr[:, k] = nom * (1.0 + scale * (rng.uniform(spec[1], spec[2], n) - 1.0))
        elif kind == "n":
            arr[:, k] = nom + scale * np.clip(rng.normal(0.0, spec[1], n), -spec[2], spec[2])
        elif kind == "eta":
            # centred on the nominal eta 1.10 (scale 0 -> nominal bat_kp 24/1.10; audit-ml M5 fixed 2026-12-04)
            eta = 1.10 + scale * (rng.uniform(spec[1], spec[2], n) - 1.10)
            arr[:, k] = 24.0 / np.maximum(eta, 0.5)
        elif kind == "int":
            arr[:, k] = rng.integers(spec[1], spec[2], n).astype(float) if scale > 0 else nom
        else:  # pragma: no cover
            raise ValueError(kind)
    p = CrazyflieParams(arr)
    if overrides:
        apply_overrides(p, overrides)
    return p


def apply_overrides(p: CrazyflieParams, ov: dict):
    """Set parameters by column name, or by the comparison-harness keys of refs/refcommon.OVERRIDE_KEYS."""
    for k, v in ov.items():
        if k in PIDX:
            setattr(p, k, v)
        elif k == "J_diag":
            v = np.asarray(v, float).reshape(3)
            p.Ixx, p.Iyy, p.Izz = v
        elif k == "arm_xy":
            p.arm = float(v)
        elif k == "km_over_kf":
            p.kappa = float(v)
        elif k == "motor_tau":
            p.tau_up = float(v)
            p.tau_down = float(v)
        elif k == "drag_lin":
            v = np.abs(np.asarray(v, float).reshape(3))
            p.drag_x, p.drag_y, p.drag_z = v
        elif k == "prop_inertia":
            p.rotor_J = float(v)
        else:
            raise ValueError(f"unknown parameter override {k!r}; valid: {list(PARAM_NAMES) + list(OVERRIDE_KEYS)}")
