"""Per-drone state row layout (float64 matrix S (N, NS)).

Everything the batched kernel needs (rigid body, motors, battery, firmware internals, radio queues, estimator,
telemetry) lives in one contiguous row per drone, so the numba kernel can process drones independently
(``prange`` over rows) and reset(mask) is a row assignment. Column offsets are module constants.
"""
from __future__ import annotations

_fields: dict[str, tuple[int, int]] = {}
_n = 0


def _add(name: str, k: int = 1) -> int:
    global _n
    i = _n
    _fields[name] = (i, k)
    _n += k
    return i


# ---- rigid body (world frame z-up, origin = room centre on the floor; body FLU) ----
POS = _add("pos", 3)
VEL = _add("vel", 3)
QUAT = _add("quat", 4)          # w, x, y, z body->world
OMEGA = _add("omega", 3)        # body rates rad/s
W = _add("w", 4)                # rotor state sqrt(thrust) [sqrt(N)] (first-order lag acts on this)
FSS = _add("fss", 4)            # steady-state thrust commanded to each motor this tick [N]
FAPP = _add("fapp", 4)          # applied rotor thrust incl. ground effect [N]
ACC_SPEC = _add("acc_spec", 3)  # specific force in body frame [g] (accelerometer)
T = _add("t")                   # episode time [s] (start of next tick)
TICK = _add("tick")             # 1 kHz firmware tick counter
STATUS = _add("status")         # 0 running, see STATUS_* codes
LANDED = _add("landed")
# ---- battery ----
SOC = _add("soc")
VTERM = _add("vterm")
IBAT = _add("ibat")
PWM = _add("pwm", 4)            # motor PWM ratio (uint16 value)
FW_LOCK = _add("fw_lock")       # supervisor lock (motors off): 0 no, else STATUS code
# ---- estimator outputs (takeoff frame) ----
P0 = _add("p0", 3)              # takeoff position (world)
PSI0 = _add("psi0")             # takeoff heading (world) [rad]
EST_POS = _add("est_pos", 3)
EST_VEL = _add("est_vel", 3)
EST_RPY = _add("est_rpy", 3)    # rad, standard FLU (pitch>0 nose down), yaw in the takeoff frame
# ---- telemetry the laptop holds ----
NOBS = 13
OBS = _add("obs", NOBS)         # latest telemetry received by the laptop
OBS_T = _add("obs_t")           # CF timestamp of that sample
OBS_RX = _add("obs_rx")         # laptop receive time
HOT = _n                        # columns [0, HOT) = everything env.step reports (copied once per step)
# ---- firmware ----
VF = _add("vf")                 # battery-compensation LPF of the measured battery voltage
GYRO_D = _add("gyro_d", 6)      # lpf2p delay elements (x d1, x d2, y d1, y d2, z d1, z d2)
GYRO_F = _add("gyro_f", 3)      # filtered gyro deg/s (sensors.gyro)
PID_I = _add("pid_i", 6)        # integrators: att roll, pitch, yaw, rate roll, pitch, yaw
PID_PREV = _add("pid_prev", 6)  # previous measurement
YAW_DES = _add("yaw_des")       # attitudeDesired.yaw [deg]
RATE_DES = _add("rate_des", 3)
CTRL = _add("ctrl", 3)          # control.roll/pitch/yaw (int16 values)
ACT_THRUST = _add("act_thrust")  # actuatorThrust
CTRL_THRUST = _add("ctrl_thrust")
LOCKED = _add("thrust_locked")  # crtp_commander_rpyt thrustLocked
SP = _add("sp", 4)              # decoded setpoint: roll deg, pitch deg (legacy frame), yawrate deg/s (fw sign), thrust
T_RX = _add("t_rx")             # time the last setpoint packet arrived (-1: never)
FLOWN = _add("flown")           # motors have run since reset
SUP = _add("sup_state")         # supervisor state (firmware.SUP_GROUND / SUP_FLYING / SUP_LEVELOUT)
T_MOTOR = _add("t_motor")       # last time a motor ran above idle (isFlyingCheck; -1: never)
LEVELOUT = _add("levelout")
TUMBLE_LOW = _add("tumble_low")
TUMBLE_NEG = _add("tumble_neg")
# ---- radio uplink ring buffer: 4 slots x (arrive_t (-1 empty), roll, pitch, yaw, thrust, seq) ----
UP_SLOTS = 4
UP_W = 6
UP = _add("uplink", UP_SLOTS * UP_W)
UP_SEQ_SENT = _add("up_seq_sent")
UP_SEQ_APPLIED = _add("up_seq_applied")
# ---- estimator internals ----
PSI_ERR = _add("psi_err")
VN = _add("vn", 3)              # OU velocity noise x, y (est frame), z
ATTN = _add("attn", 3)          # OU attitude noise
Z_TOF = _add("z_tof")
# ---- telemetry downlink ring: 4 slots x (arrive_t, sample_t, NOBS obs) ----
DN_SLOTS = 4
DN_W = 2 + NOBS
DN = _add("downlink", DN_SLOTS * DN_W)
# ---- estimator internals added 2026-12-04 (fix-sim-ml, audit-ml M4); appended so older offsets are unchanged ----
VB = _add("vb", 2)              # slow OU flow velocity bias x, y (estimate frame, before the h multiplier) [m/s]
NS = _n

FIELDS = dict(_fields)

STATUS_RUNNING = 0
STATUS_CRASH_FLOOR = 1
STATUS_CRASH_WALL = 2
STATUS_CRASH_CEILING = 3
STATUS_WATCHDOG_LOCK = 4
STATUS_TUMBLE_LOCK = 5
STATUS_NAMES = ("running", "crash_floor", "crash_wall", "crash_ceiling", "watchdog_lock", "tumble_lock")

# what the laptop sees (cflib log variables, units as logged)
OBS_FIELDS = ("stateEstimate.x", "stateEstimate.y", "stateEstimate.z",          # m, takeoff frame
              "stateEstimate.vx", "stateEstimate.vy", "stateEstimate.vz",       # m/s
              "stateEstimate.roll", "stateEstimate.pitch", "stateEstimate.yaw",  # deg; pitch = -theta (legacy)
              "gyro.x", "gyro.y", "gyro.z",                                     # deg/s (filtered)
              "pm.vbat")                                                        # V


def view(S, name):
    i, k = FIELDS[name]
    return S[:, i] if k == 1 else S[:, i:i + k]
