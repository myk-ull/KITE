"""Shared helpers for the reference-simulator adapters in refs/<name>/run.py.

Pure NumPy (works in every reference venv). Each adapter does
    sys.path.insert(0, <refs dir>); import refcommon as rc

Canonical conventions of the harness (= cfsim conventions, see plan.md "Conventions"):
  * World frame: x, y horizontal, z UP, origin = takeoff spot on the floor. gravity = -z.
  * Body frame: x forward, y left, z up (FLU, Crazyflie firmware convention).
  * Quaternion: (w, x, y, z), body -> world (v_world = R(q) v_body).
  * rpy: Z-Y-X Tait-Bryan (yaw, then pitch, then roll; = scipy 'xyz' extrinsic), radians, FLU:
      roll > 0  : right side (-y) goes down,
      pitch > 0 : nose goes DOWN (rotation about +y),
      yaw > 0   : counter-clockwise seen from above.
    NB: the firmware's legacy `state.attitude.pitch` / `stateEstimate.pitch` is -rpy[1] (nose up positive).
  * omega: body-frame angular velocity (p, q, r) in rad/s.
  * Motor index i = 0..3 is Crazyflie M1..M4:
      M1 front-right (+x, -y), M2 back-right (-x, -y), M3 back-left (-x, +y), M4 front-left (+x, +y).
      Rotor drag (yaw reaction) torque on the body: M1, M3 -> -z ; M2, M4 -> +z
      (identical in Crazyflow mixing_matrix, gym-pybullet-drones cf2x, L2F crazyflie, and the firmware mixer signs).
  * Motor-level command unit: per-motor THRUST in newtons (steady-state thrust the motor is commanded to
    produce). Each adapter converts N -> its native input (RPM, normalised rpm, ...) with that sim's own
    thrust curve, so a given thrust means the same force in every sim (motor lag differs per sim).
  * Setpoint-level command: (roll_deg, pitch_deg, yawrate_deg_s, thrust_uint16) exactly as cflib
    Commander.send_setpoint() packs the legacy CRTP RPYT packet.

Command file (npz) keys:
  level       : "motor" | "setpoint"
  dt_cmd      : float, seconds each command row is held (zero-order hold)
  commands    : (T, 4) float
  init_pos    : (3,) m, world      init_vel : (3,) m/s, world
  init_rpy    : (3,) rad (conventions above)   init_omega : (3,) rad/s body
  motor_init  : optional (4,) N per motor initial rotor state (for sims with rotor dynamics);
                default = first motor command (motor level) / hover-equivalent of first thrust (setpoint level).

Output file (npz) keys (T+1 samples at t_k = k*dt_cmd, k = 0..T, unless --log-substeps):
  t (K,), pos (K,3), vel (K,3), quat (K,4) wxyz, rpy (K,3), omega (K,3) body,
  motor (K,4)  : actual per-motor thrust [N] the sim applies at t_k (after its motor model),
  motor_cmd (K,4) : commanded per-motor thrust [N] at t_k (motor level) / firmware output converted to N,
  meta : json string (sim, version, commit, physics/dynamics mode, rates, params, frames, conversions)
  plus adapter-specific extras (e.g. pwm, rpm, cmd).
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np

REFS_DIR = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------------------------
# Crazyflie firmware constants (bitcraze/crazyflie-firmware, src/platform/interface/platform_defaults_cf2.h,
# CONFIG_CRAZYFLIE_21_PLUS + CONFIG_ENABLE_THRUST_BAT_COMPENSATED (defaults) and src/modules/src/crtp_commander_rpyt.c).
# Version-dependent (docs/audit.md MAJOR-1/3); this table MUST equal cfsim.firmware.FIRMWARE_VERSIONS
# (tests/test_audit_fixes.py checks it; the refs venvs cannot import cfsim).
#   min_thrust / max_thrust: RPYT MIN_THRUST and the fminf(raw, MAX_THRUST) cap (65535 = no cap)
#   thrust_max_n / thrust_min_n: THRUST_MAX / THRUST_MIN of the battery-compensated u16 -> N map
# These Python copies (decode, mixer, compensation) are re-implementations by this project, NOT firmware code:
# only controllerPid and lpf2p are real firmware C (pycffirmware). See docs/validation.md.
# ----------------------------------------------------------------------------------------------
FIRMWARE_VERSIONS = {
    "2026.08": dict(min_thrust=1000, max_thrust=60000, thrust_max_n=0.12, thrust_min_n=0.012817578393224994),
    "master": dict(min_thrust=7000, max_thrust=65535, thrust_max_n=0.12, thrust_min_n=0.012817578393224994),
    "2025.12": dict(min_thrust=1000, max_thrust=60000, thrust_max_n=0.1125, thrust_min_n=0.02),
}
FIRMWARE_ALIASES = {"2025.12.1": "2026.08", "2026.04": "2026.08"}
DEFAULT_FIRMWARE = "2026.08"   # latest release (2026-08-20)

FW_THRUST_MAX_N = 0.12  # N per motor at thrust_uint16 = 65535 (battery compensated; 2025.12.1 .. master)
FW_THRUST_MIN_N = 0.012817578393224994  # N per motor; below -> motor off (inversion uniqueness)
FW_VMOTOR2THRUST = (-0.02476537915958403, 0.06523793527519485, -0.026792504967750107, 0.006776789303971145)
# MIN_THRUST on master (>= 0be18f4): (uint16)(THRUST_MIN / THRUST_MAX * UINT16_MAX) = 7000 (also in float32);
# releases <= 2026.08: 1000
FW_RPYT_MIN_THRUST_COMPENSATED = int(FW_THRUST_MIN_N / FW_THRUST_MAX_N * 65535 + 1e-9)  # = 7000
FW_RPYT_MIN_THRUST_LEGACY = 1000
FW_RPYT_MIN_THRUST = FIRMWARE_VERSIONS[DEFAULT_FIRMWARE]["min_thrust"]
FW_RPYT_MAX_THRUST = FIRMWARE_VERSIONS[DEFAULT_FIRMWARE]["max_thrust"]
UINT16_MAX = 65535


def resolve_firmware(version=None) -> str:
    v = DEFAULT_FIRMWARE if version is None else str(version).strip()
    v = FIRMWARE_ALIASES.get(v, v)
    if v not in FIRMWARE_VERSIONS:
        raise SystemExit(f"--firmware: unknown version {version!r}; known: {sorted(FIRMWARE_VERSIONS)}")
    return v


def fw_constants(version=None) -> dict:
    v = resolve_firmware(version)
    return {"version": v, **FIRMWARE_VERSIONS[v]}


def add_firmware_arg(ap):
    ap.add_argument("--firmware", default=DEFAULT_FIRMWARE,
                    help="crazyflie-firmware version for the RPYT decode / battery compensation constants: "
                         + ", ".join(FIRMWARE_VERSIONS) + f" (default {DEFAULT_FIRMWARE}, latest release)")


def uint16_to_motor_newton(thrust_u16, version=None):
    """Bat-compensated map of ``version``: per-motor thrust [N] = u16 / 65535 * THRUST_MAX."""
    return np.asarray(thrust_u16, dtype=float) / UINT16_MAX * fw_constants(version)["thrust_max_n"]


def rpyt_thrust(raw_u16: float, version=None, min_thrust=None) -> float:
    """Legacy RPYT commander thrust handling of ``version`` (thrust lock assumed released): < MIN_THRUST -> 0,
    capped at MAX_THRUST (2026.08: 1000 / 60000; master: 7000 / none). ``min_thrust`` overrides MIN_THRUST.
    (Backwards compatible: an int second argument is taken as min_thrust.)"""
    if isinstance(version, (int, float, np.integer, np.floating)):
        version, min_thrust = None, version
    c = fw_constants(version)
    mt = c["min_thrust"] if min_thrust is None else min_thrust
    if raw_u16 < mt:
        return 0.0
    return float(min(raw_u16, c["max_thrust"]))


def vmotor_to_thrust(v):
    c0, c1, c2, c3 = FW_VMOTOR2THRUST
    v = np.asarray(v, dtype=float)
    return c0 + c1 * v + c2 * v**2 + c3 * v**3


def thrust_to_vmotor(thrust_n):
    """Inverse cubic exactly as motorsCompensateBatteryVoltage() (Cardano, firmware formula)."""
    c0, c1, c2, c3 = FW_VMOTOR2THRUST
    p = -c2 / (3 * c3)
    r = c1 / (3 * c3)
    q = p**3 + (c2 * c1 - 3 * c3 * (c0 - thrust_n)) / (6 * c3 * c3)
    qrp = math.sqrt(q * q + (r - p * p) ** 3)
    return math.copysign(abs(q + qrp) ** (1 / 3), q + qrp) + math.copysign(abs(q - qrp) ** (1 / 3), q - qrp) + p


# ----------------------------------------------------------------------------------------------
# rotations
# ----------------------------------------------------------------------------------------------
def rpy_to_quat(rpy):
    """ZYX (yaw-pitch-roll) Euler -> quaternion wxyz (body->world)."""
    r, p, y = [float(a) for a in rpy]
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def quat_to_rpy(q):
    """quaternion(s) wxyz (..., 4) -> rpy (..., 3), ZYX."""
    q = np.asarray(q, dtype=float)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.stack([roll, pitch, yaw], axis=-1)


def quat_to_rotmat(q):
    w, x, y, z = [float(a) for a in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def xyzw_to_wxyz(q):
    q = np.asarray(q, dtype=float)
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def wxyz_to_xyzw(q):
    q = np.asarray(q, dtype=float)
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


def canonical_quat(q):
    """Sign-fix quaternions so w >= 0 (q and -q are the same rotation)."""
    q = np.array(q, dtype=float)
    s = np.where(q[..., :1] < 0, -1.0, 1.0)
    return q * s


# ----------------------------------------------------------------------------------------------
# command / output files
# ----------------------------------------------------------------------------------------------
def load_commands(path):
    d = np.load(path, allow_pickle=False)
    level = str(d["level"])
    if level not in ("motor", "setpoint"):
        raise SystemExit(f"command file: level must be 'motor' or 'setpoint', got {level!r}")
    cmds = np.asarray(d["commands"], dtype=float)
    if cmds.ndim != 2 or cmds.shape[1] != 4:
        raise SystemExit(f"command file: commands must be (T,4), got {cmds.shape}")
    out = dict(
        level=level,
        dt_cmd=float(d["dt_cmd"]),
        commands=cmds,
        init_pos=np.asarray(d["init_pos"], dtype=float).reshape(3) if "init_pos" in d else np.zeros(3),
        init_vel=np.asarray(d["init_vel"], dtype=float).reshape(3) if "init_vel" in d else np.zeros(3),
        init_rpy=np.asarray(d["init_rpy"], dtype=float).reshape(3) if "init_rpy" in d else np.zeros(3),
        init_omega=np.asarray(d["init_omega"], dtype=float).reshape(3) if "init_omega" in d else np.zeros(3),
        motor_init=np.asarray(d["motor_init"], dtype=float).reshape(4) if "motor_init" in d else None,
    )
    return out


def save_commands(path, level, dt_cmd, commands, init_pos=(0, 0, 0), init_vel=(0, 0, 0), init_rpy=(0, 0, 0),
                  init_omega=(0, 0, 0), motor_init=None):
    kw = dict(level=np.array(level), dt_cmd=np.array(float(dt_cmd)), commands=np.asarray(commands, dtype=float),
              init_pos=np.asarray(init_pos, float), init_vel=np.asarray(init_vel, float),
              init_rpy=np.asarray(init_rpy, float), init_omega=np.asarray(init_omega, float))
    if motor_init is not None:
        kw["motor_init"] = np.asarray(motor_init, float)
    np.savez(path, **kw)


def steps_per_cmd(dt_cmd: float, freq: float) -> int:
    n = dt_cmd * freq
    if abs(n - round(n)) > 1e-6 or round(n) < 1:
        raise SystemExit(f"dt_cmd={dt_cmd} is not an integer multiple of the physics step 1/{freq}")
    return int(round(n))


class Recorder:
    def __init__(self):
        self.rows = {k: [] for k in ("t", "pos", "vel", "quat", "omega", "motor", "motor_cmd")}
        self.extra = {}

    def add(self, t, pos, vel, quat_wxyz, omega_body, motor, motor_cmd, **extra):
        self.rows["t"].append(float(t))
        self.rows["pos"].append(np.asarray(pos, float).reshape(3))
        self.rows["vel"].append(np.asarray(vel, float).reshape(3))
        self.rows["quat"].append(np.asarray(quat_wxyz, float).reshape(4))
        self.rows["omega"].append(np.asarray(omega_body, float).reshape(3))
        self.rows["motor"].append(np.asarray(motor, float).reshape(4))
        self.rows["motor_cmd"].append(np.asarray(motor_cmd, float).reshape(4))
        for k, v in extra.items():
            self.extra.setdefault(k, []).append(np.asarray(v, float))

    def save(self, path, meta: dict):
        arrs = {k: np.asarray(v) for k, v in self.rows.items()}
        arrs["quat"] = canonical_quat(arrs["quat"])
        arrs["rpy"] = quat_to_rpy(arrs["quat"])
        for k, v in self.extra.items():
            arrs[k] = np.asarray(v)
        arrs["meta"] = np.array(json.dumps(meta, indent=1, default=_json_default))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrs)
        return arrs


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def git_commit(path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def common_meta():
    return {
        "frames": {
            "world": "x,y horizontal, z up, origin = takeoff spot (init_pos given in this frame)",
            "body": "FLU: x forward, y left, z up",
            "quat": "wxyz, body->world, sign-fixed w>=0",
            "rpy": "ZYX Euler (scipy 'xyz' extrinsic), rad; pitch>0 = nose down; firmware legacy pitch = -rpy[1]",
            "omega": "body frame rad/s",
            "motor_order": "M1 front-right(+x,-y), M2 back-right, M3 back-left, M4 front-left; M1/M3 yaw reaction -z",
        },
        "units": {"motor": "N per motor (actual)", "motor_cmd": "N per motor (commanded)"},
    }


OVERRIDE_KEYS = {
    "mass": "kg",
    "J_diag": "kg m^2, [Jxx, Jyy, Jzz]",
    "arm_xy": "m, |x| = |y| offset of each rotor from the CoM (X config)",
    "km_over_kf": "m, rotor yaw reaction torque per newton of thrust",
    "motor_tau": "s, first-order rotor time constant (sims with rotor dynamics)",
    "g": "m/s^2, gravity magnitude",
    "drag_lin": "N/(m/s), [dx, dy, dz] body-frame linear drag (Crazyflow drag_matrix = -diag); others have none "
                "(gpd PYB_DRAG is a separate rpm-dependent model) -> only 0 is consistent across sims",
    "prop_inertia": "kg m^2, rotor+prop inertia for gyroscopic/reaction torques (Crazyflow only; others = 0)",
}


def parse_override(s: str | None) -> dict:
    """--override '{"mass": 0.0318, "J_diag": [1.68e-5, 1.68e-5, 2.98e-5], ...}' (JSON string or path to .json)."""
    if not s:
        return {}
    p = Path(s)
    d = json.loads(p.read_text()) if p.suffix == ".json" and p.exists() else json.loads(s)
    bad = set(d) - set(OVERRIDE_KEYS)
    if bad:
        raise SystemExit(f"--override: unknown keys {sorted(bad)}; allowed: {OVERRIDE_KEYS}")
    return d


def die_unsupported(msg: str):
    import sys
    print(f"UNSUPPORTED: {msg}", file=sys.stderr)
    raise SystemExit(2)
