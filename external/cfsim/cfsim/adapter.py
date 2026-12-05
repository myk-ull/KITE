"""cfsim adapter for the comparison harness (same CLI / file format as refs/<sim>/run.py).

    /Users/ezo/cfsim/.venv/bin/python -m cfsim.adapter --commands in.npz --out out.npz \
        [--override JSON] [--extras none|default|JSON] [--log-substeps] [--print-params] [--vbat 3.8] [--no-floor]
        [--firmware 2026.08|master|2025.12]

Motor level   : per-motor thrust [N] = steady-state target of our rotor model (first-order lag on sqrt(thrust),
                tau_up/tau_down); ``motor`` = applied thrust after lag (and ground effect if on).
Setpoint level: rows = cflib send_setpoint(roll_deg, pitch_deg, yawrate_deg_s, thrust_u16) ARGUMENTS; cflib's pitch
                negation is applied once inside (radio.uplink_send); firmware decode of --firmware (default
                2026.08: MIN_THRUST 1000 -> 0, cap 60000; master: 7000, no cap; yaw rate inverted), PID port,
                mixer, battery compensation (THRUST_MAX of that version), plant cubic at Vbat.
                A row containing NaN = no packet that period.
                The drone starts unlocked with the PIDs reset and the yaw setpoint at the initial yaw (= the zero
                "unlock" packet the refs emulate). ``motor_cmd`` = steady-state plant thrust of the firmware PWM.
Extras default to "none" (no sensor noise, estimator = truth, no radio delay/loss, constant Vbat = --vbat, no
drafts, no ground effect, no PWM quantisation, no tumble check; drag and rotor inertia ON — remove them with
--override '{"drag_lin": [0,0,0], "prop_inertia": 0}'). A JSON --extras dict is layered on "none".
No walls/ceiling; floor contact at z = 0 (CoM rests at z_rest = 0.02 m), never a crash (--no-floor removes it).
Initial state: init_pos/vel/rpy/omega exactly; rotor state = motor_init, or the first motor command (motor level),
or the per-motor thrust u16/65535*THRUST_MAX N of the first decoded thrust command (setpoint level).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import __version__
from . import state as st
from .config import Room, flags_array, resolve_extras
from .core import MODE_MOTOR, MODE_SETPOINT, TICK_HZ, init_state, run_ticks
from .firmware import DEFAULT_FIRMWARE, DEFAULT_GAINS, FIRMWARE_VERSIONS, firmware_info, fw_consts, \
    rpyt_thrust, thrust_u16_to_newton
from .params import OVERRIDE_KEYS, PARAM_NAMES, nominal_params
from .traj_io import FRAMES, Recorder, load_commands


def parse_json_arg(s):
    if not s:
        return {}
    p = Path(s)
    if p.suffix == ".json" and p.exists():
        return json.loads(p.read_text())
    return json.loads(s)


def build(args):
    ov = parse_json_arg(args.override)
    bad = set(ov) - set(OVERRIDE_KEYS) - set(PARAM_NAMES)
    if bad:
        raise SystemExit(f"--override: unknown keys {sorted(bad)}; allowed: {OVERRIDE_KEYS} (+ cfsim param names)")
    p = nominal_params(1, ov)
    p.bat_v_fixed = args.vbat
    if args.extras in ("none", "default"):
        extras = resolve_extras(args.extras)
    else:
        d = parse_json_arg(args.extras)
        d.setdefault("base", "none")
        extras = resolve_extras(d)
    room = Room(walls=False, crash=False, floor=not args.no_floor)
    return p, ov, extras, room


def param_json(p, ov, extras, room, fwi):
    return {"sim": "cfsim", "version": __version__, "mass": float(p.mass[0]), "g": float(p.g[0]),
            "params": p.row(0), "override": ov, "extras": extras,
            "gains_rows_att_rpy_rate_rpy_cols_kp_ki_kd_ilim": DEFAULT_GAINS.tolist(),
            "firmware": fwi, "MIN_THRUST": fwi["min_thrust"], "MAX_THRUST": fwi["max_thrust"], "room": room.__dict__}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commands")
    ap.add_argument("--out")
    ap.add_argument("--override", help="JSON or .json path; keys " + ", ".join(OVERRIDE_KEYS) + " or cfsim names")
    ap.add_argument("--extras", default="none", help="none (default) | default | JSON dict layered on none")
    ap.add_argument("--log-substeps", action="store_true")
    ap.add_argument("--print-params", action="store_true")
    ap.add_argument("--vbat", type=float, default=3.8, help="terminal voltage when the battery extra is off [V]")
    ap.add_argument("--no-floor", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--firmware", default=DEFAULT_FIRMWARE,
                    help="crazyflie-firmware version: " + ", ".join(FIRMWARE_VERSIONS) + f" (default {DEFAULT_FIRMWARE})")
    args = ap.parse_args(argv)
    p, ov, extras, room = build(args)
    fwi = firmware_info(args.firmware)
    fwv = fwi["version"]
    if args.print_params:
        print(json.dumps(param_json(p, ov, extras, room, fwi)))
        return 0
    if not args.commands or not args.out:
        ap.error("--commands and --out are required")
    cf = load_commands(args.commands)
    level, dt_cmd, cmds = cf["level"], cf["dt_cmd"], cf["commands"]
    nsub = dt_cmd * TICK_HZ
    if abs(nsub - round(nsub)) > 1e-6 or round(nsub) < 1:
        raise SystemExit(f"dt_cmd={dt_cmd} is not a multiple of the 1 ms tick")
    nsub = int(round(nsub))
    mode = MODE_MOTOR if level == "motor" else MODE_SETPOINT
    if cf["motor_init"] is not None:
        mi = cf["motor_init"]
    elif level == "motor":
        mi = cmds[0]
    else:
        mi = np.full(4, float(thrust_u16_to_newton(rpyt_thrust(np.nan_to_num(cmds[0, 3]), fwv), fwv)))
    flags = flags_array(extras, room)
    P = p.arr
    z_rest = float(p.z_rest[0])
    S = init_state(P, cf["init_pos"][None], vel=cf["init_vel"][None], rpy=cf["init_rpy"][None],
                   omega=cf["init_omega"][None], motor_thrust=np.asarray(mi, float)[None],
                   landed=np.array([room.floor and cf["init_pos"][2] <= z_rest]), unlocked=True, sp_thrust=0.0,
                   p0=np.array([[0.0, 0.0, z_rest]]), psi0=np.zeros(1), flags=flags)
    R = np.array([np.uint64(args.seed * 2654435761 + 12345)], np.uint64)
    room_arr = room.as_array()
    air = np.zeros((1, 3))
    fext = np.zeros((1, 3))
    act = np.ones(1, bool)
    rec = Recorder()
    fwc = fw_consts(fwv)

    def record(cmd_row):
        s = S[0]
        rec.add(s[st.T], s[st.POS:st.POS + 3], s[st.VEL:st.VEL + 3], s[st.QUAT:st.QUAT + 4],
                s[st.OMEGA:st.OMEGA + 3], s[st.FAPP:st.FAPP + 4], s[st.FSS:st.FSS + 4],
                pwm=s[st.PWM:st.PWM + 4], ctrl=[s[st.CTRL], s[st.CTRL + 1], s[st.CTRL + 2], s[st.CTRL_THRUST]],
                cmd=cmd_row, vbat=s[st.VTERM], landed=s[st.LANDED], gyro_f=s[st.GYRO_F:st.GYRO_F + 3])

    t_wall = time.time()
    for k in range(len(cmds)):
        c = np.ascontiguousarray(cmds[k:k + 1], dtype=np.float64)
        if args.log_substeps:
            for j in range(nsub):
                record(cmds[k])
                run_ticks(S, P, R, DEFAULT_GAINS, room_arr, flags, air, fext, mode, c, j == 0, 1, fwc, act,
                          False)
        else:
            record(cmds[k])
            run_ticks(S, P, R, DEFAULT_GAINS, room_arr, flags, air, fext, mode, c, True, nsub, fwc, act,
                      False)
    record(cmds[-1])
    wall = time.time() - t_wall
    meta = {
        "sim": "cfsim", "version": __version__, "level": level, "dt_cmd": dt_cmd,
        "frames": FRAMES,
        "units": {"motor": "N per motor (actual, after rotor lag and ground effect)",
                  "motor_cmd": "N per motor (steady-state target: command at motor level, plant thrust of the "
                               "firmware PWM at setpoint level)",
                  "pwm": "firmware motor ratio (uint16)", "ctrl": "control_t roll, pitch, yaw (int16), thrust"},
        "rates": {"physics_hz": TICK_HZ, "firmware_tick_hz": TICK_HZ, "attitude_rate_pid_hz": 500,
                  "integrator": "semi-implicit Euler (v, p) + explicit-midpoint body rates + quaternion exponential "
                                "map with the step-average rate"},
        "firmware": fwi,
        "setpoint_semantics": f"cflib send_setpoint caller args (cflib negates pitch); firmware {fwv}: MIN_THRUST "
                              f"{fwi['min_thrust']}, cap {fwi['max_thrust']} (65535 = none), THRUST_MAX "
                              f"{fwi['thrust_max_n']} N, yawrate inverted by firmware; NaN row = no packet",
        "params": p.row(0), "g": float(p.g[0]), "override": ov, "extras": extras,
        "floor": "none" if args.no_floor else f"contact at z=0, CoM rests at z_rest={z_rest} m (no crash)",
        "vbat": args.vbat, "motor_init_N": np.asarray(mi, float).tolist(), "wall_time_s": wall,
    }
    rec.save(args.out, meta)
    print(f"cfsim: wrote {args.out} ({len(rec.rows['t'])} samples, {wall:.2f} s wall)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
