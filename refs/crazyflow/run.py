"""Crazyflow adapter: command npz -> trajectory npz (common format, see refs/refcommon.py).

Run with refs/crazyflow/.venv/bin/python.

Motor level  : Control.rotor_vel + Dynamics.first_principles. Per-motor thrust [N] -> RPM by inverting the
               drone's rpm2thrust quadratic; Crazyflow's own first-order-ish rotor model (rotor_dyn_coef) lags
               the actual rotor speed behind the command; Crazyflow clips commands to [thrust_min, thrust_max].
Setpoint level: Control.attitude (Crazyflow's port of the firmware *Mellinger* attitude controller for
               first_principles, or the identified closed-loop so_rpy* models). Mapping of the cflib legacy setpoint:
                 roll_rad  =  radians(roll_deg)
                 pitch_rad = +radians(pitch_deg)           (cflib caller pitch>0 = nose down = FLU theta>0:
                                                            cflib sends -pitch, firmware legacy pitch = -theta)
                 yaw_rad   = init_yaw + integral(-radians(yawrate_deg_s)) dt   (legacy rate input is inverted)
                 thrust_N  = 4 * THRUST_MAX * rpyt(thrust_u16) / 65535   (bat-compensated map of --firmware;
                             rpyt of --firmware: 2026.08 (default) <1000 -> 0, capped at 60000; master <7000 -> 0,
                             no cap; 2025.12 THRUST_MAX 0.1125 N; --rpyt-min-thrust overrides MIN_THRUST)
               NOTE: this is NOT the firmware PID stabiliser; use the gpd adapter for the real firmware code.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import refcommon as rc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commands", required=False)
    ap.add_argument("--out", required=False)
    ap.add_argument("--drone", default="cf2x_P250",
                    help="cf2x_P250 (CF2.x + 2.1+ 'plus' props, 250 mAh; default), cf2x_L250 (legacy props), "
                         "cf2x_T350 (thrust upgrade), cf21B_500 (CF 2.1 Brushless)")
    ap.add_argument("--dynamics", default="first_principles",
                    choices=["first_principles", "so_rpy", "so_rpy_rotor", "so_rpy_rotor_drag"])
    ap.add_argument("--integrator", default="rk4", choices=["euler", "rk4", "symplectic_euler"],
                    help="Crazyflow default is euler; rk4 default here for accuracy")
    ap.add_argument("--freq", type=int, default=1000, help="dynamics rate [Hz] (Crazyflow default 500)")
    ap.add_argument("--attitude-freq", type=int, default=500, help="attitude controller rate [Hz]")
    ap.add_argument("--rpyt-min-thrust", choices=["compensated", "legacy"], default=None,
                    help="override the --firmware MIN_THRUST: 'compensated' = 7000 (master), 'legacy' = 1000")
    rc.add_firmware_arg(ap)
    ap.add_argument("--x64", action=argparse.BooleanOptionalAction, default=True, help="JAX float64")
    ap.add_argument("--log-substeps", action="store_true", help="log every physics step instead of every command")
    ap.add_argument("--override", help="JSON (or .json path) overriding physical params, keys: "
                    + ", ".join(rc.OVERRIDE_KEYS) + " (first_principles: all; so_rpy*: mass, J_diag, g)")
    ap.add_argument("--print-params", action="store_true", help="print physical params as JSON and exit")
    args = ap.parse_args()

    import jax
    if args.x64:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import crazyflow
    from crazyflow.control import Control
    from crazyflow.drones import Drone
    from crazyflow.dynamics import Dynamics, load_params
    from crazyflow.sim import Sim

    drone = Drone(args.drone)
    fp = load_params(Dynamics.first_principles, drone)
    dyn_params = load_params(Dynamics(args.dynamics), drone)
    g = 9.81
    k0, k1, k2 = [float(v) for v in np.asarray(fp["rpm2thrust"]).reshape(-1)[:3]]
    c0, c1, c2 = [float(v) for v in np.asarray(fp["rpm2torque"]).reshape(-1)[:3]]

    def thrust2rpm(t):
        t = np.asarray(t, float)
        return (-k1 + np.sqrt(k1 * k1 + 4 * k2 * (t - k0))) / (2 * k2)

    def rpm2thrust(w):
        w = np.asarray(w, float)
        return k0 + k1 * w + k2 * w * w

    params_json = {k: (np.asarray(v).tolist()) for k, v in dyn_params.items()}
    ov = rc.parse_override(args.override)
    if "g" in ov:
        g = float(ov["g"])
    if args.print_params:
        print(json.dumps({"sim": "crazyflow", "drone": args.drone, "dynamics": args.dynamics,
                          "mass": float(ov.get("mass", dyn_params["mass"])), "g": g, "params": params_json,
                          "first_principles": {k: np.asarray(v).tolist() for k, v in fp.items()}}))
        return
    if not args.commands or not args.out:
        ap.error("--commands and --out are required")

    fwc = rc.fw_constants(args.firmware)
    fwv = fwc["version"]
    min_thr = {"legacy": rc.FW_RPYT_MIN_THRUST_LEGACY, "compensated": rc.FW_RPYT_MIN_THRUST_COMPENSATED,
               None: fwc["min_thrust"]}[args.rpyt_min_thrust]
    cf = rc.load_commands(args.commands)
    level, dt_cmd, cmds = cf["level"], cf["dt_cmd"], cf["commands"]
    nsub = rc.steps_per_cmd(dt_cmd, args.freq)

    if level == "motor":
        if args.dynamics != "first_principles":
            rc.die_unsupported(f"motor-level commands need --dynamics first_principles (got {args.dynamics}); "
                               "the so_rpy* models are identified closed-loop attitude models without motors")
        control = Control.rotor_vel
    else:
        control = Control.attitude

    t0 = time.time()
    sim = Sim(n_worlds=1, n_drones=1, drone=drone, dynamics=Dynamics(args.dynamics), control=control,
              integrator=args.integrator, freq=args.freq, attitude_freq=args.attitude_freq,
              force_torque_freq=args.freq, device="cpu")
    sim.reset()
    dt = jnp.float64 if args.x64 else jnp.float32

    # ---- parameter overrides (Crazyflow params are a flax dataclass shared by all worlds)
    applied_ov = {}
    if ov:
        P = sim.data.params
        fields = set(vars(P))
        upd = {}
        if "mass" in ov:
            upd["mass"] = jnp.asarray([ov["mass"]], dtype=dt)
        if "J_diag" in ov:
            J = np.diag(np.asarray(ov["J_diag"], float))
            upd["J"], upd["J_inv"] = jnp.asarray(J, dtype=dt), jnp.asarray(np.linalg.inv(J), dtype=dt)
        if "arm_xy" in ov:
            upd["L"] = jnp.asarray([ov["arm_xy"]], dtype=dt)  # Crazyflow L = distance of rotors to body axes
        if "km_over_kf" in ov:
            upd["rpm2torque"] = jnp.asarray(np.asarray(fp["rpm2thrust"], float).reshape(1, 3) * ov["km_over_kf"], dtype=dt)
        if "motor_tau" in ov:
            upd["rotor_dyn_coef"] = jnp.asarray([[1.0 / ov["motor_tau"], 0.0, 1.0 / ov["motor_tau"], 0.0]], dtype=dt)
        if "drag_lin" in ov:
            upd["drag_matrix"] = jnp.asarray(-np.diag(np.asarray(ov["drag_lin"], float)), dtype=dt)
        if "prop_inertia" in ov:
            upd["prop_inertia"] = jnp.asarray([ov["prop_inertia"]], dtype=dt)
        if "g" in ov:
            upd["gravity_vec"] = jnp.asarray([0.0, 0.0, -ov["g"]], dtype=dt)
        unsupported = sorted(k for k in upd if k not in fields)
        for k in unsupported:
            upd.pop(k)
        sim.data = sim.data.replace(params=P.replace(**upd))
        applied_ov = {k: v for k, v in ov.items()}
        if unsupported:
            applied_ov["_ignored_fields"] = unsupported
        params_json.update({k: np.asarray(v).tolist() for k, v in upd.items()})

    # ---- initial state (Crazyflow: world z-up, quat xyzw body->world, ang_vel body -> identical frames)
    q0 = rc.rpy_to_quat(cf["init_rpy"])
    if cf["motor_init"] is not None:
        motor_init_n = cf["motor_init"]
    elif level == "motor":
        motor_init_n = cmds[0]
    else:
        motor_init_n = np.full(4, rc.uint16_to_motor_newton(rc.rpyt_thrust(cmds[0, 3], fwv, min_thr), fwv))
    if args.dynamics == "first_principles":
        rotor_init = thrust2rpm(np.clip(motor_init_n, 0, None))  # RPM per motor
    else:  # so_rpy_rotor*: rotor_vel[0] is the lagged collective thrust state [N]; so_rpy ignores it
        rotor_init = np.full(4, float(np.sum(motor_init_n)))
    st = sim.data.states
    st = st.replace(
        pos=jnp.asarray(cf["init_pos"], dtype=dt).reshape(1, 1, 3),
        vel=jnp.asarray(cf["init_vel"], dtype=dt).reshape(1, 1, 3),
        quat=jnp.asarray(rc.wxyz_to_xyzw(q0), dtype=dt).reshape(1, 1, 4),
        ang_vel=jnp.asarray(cf["init_omega"], dtype=dt).reshape(1, 1, 3),
        rotor_vel=jnp.asarray(rotor_init, dtype=dt).reshape(1, 1, 4),
    )
    sim.data = sim.data.replace(states=st)

    rec = rc.Recorder()
    yaw_sp = float(cf["init_rpy"][2])

    def native_cmd(k):
        nonlocal yaw_sp
        c = cmds[k]
        if level == "motor":
            rpm = thrust2rpm(np.clip(c, 0, None))
            return rpm, np.asarray(c, float)
        roll = np.radians(c[0])
        pitch = np.radians(c[1])
        thrust_total = 4 * float(rc.uint16_to_motor_newton(rc.rpyt_thrust(c[3], fwv, min_thr), fwv))
        att = np.array([roll, pitch, yaw_sp, thrust_total])
        yaw_sp += -np.radians(c[2]) * dt_cmd  # integrate after use (yaw setpoint for the next interval)
        return att, np.full(4, thrust_total / 4)

    def record(t, motor_cmd_n, cmd_native):
        s = sim.data.states
        pos = np.asarray(s.pos[0, 0]); vel = np.asarray(s.vel[0, 0])
        quat = rc.xyzw_to_wxyz(np.asarray(s.quat[0, 0]))
        omega = np.asarray(s.ang_vel[0, 0])
        if args.dynamics in ("first_principles",):
            rpm = np.asarray(s.rotor_vel[0, 0])
            motor = rpm2thrust(rpm)
        elif args.dynamics in ("so_rpy_rotor", "so_rpy_rotor_drag"):
            # rotor_vel holds the (lagged) collective thrust in these models; report per-motor share
            rpm = np.full(4, np.nan)
            motor = np.full(4, float(np.asarray(s.rotor_vel[0, 0])[0]) / 4)
        else:
            rpm = np.full(4, np.nan)
            motor = np.asarray(motor_cmd_n, float)
        rec.add(t, pos, vel, quat, omega, motor, motor_cmd_n, rpm=rpm, cmd=cmd_native)

    T = len(cmds)
    last = (None, None)
    for k in range(T):
        native, motor_cmd_n = native_cmd(k)
        cmd_arr = jnp.asarray(native, dtype=dt).reshape(1, 1, 4)
        if level == "motor":
            sim.rotor_vel_control(cmd_arr)
        else:
            sim.attitude_control(cmd_arr)
        if args.log_substeps:
            for j in range(nsub):
                record((k * nsub + j) / args.freq, motor_cmd_n, native)
                sim.step(1)
        else:
            record(k * dt_cmd, motor_cmd_n, native)
            sim.step(nsub)
        last = (motor_cmd_n, native)
    record(T * dt_cmd, *last)
    wall = time.time() - t0

    meta = rc.common_meta()
    meta.update({
        "sim": "crazyflow",
        "version": crazyflow.__version__,
        "commit": rc.git_commit(Path(__file__).parent / "src"),
        "jax": jax.__version__,
        "drone": args.drone,
        "dynamics": args.dynamics,
        "control": str(control),
        "integrator": args.integrator,
        "freq_hz": args.freq,
        "attitude_freq_hz": args.attitude_freq,
        "x64": args.x64,
        "level": level,
        "dt_cmd": dt_cmd,
        "firmware": {**fwc, "rpyt_min_thrust_used": min_thr,
                     "note": "RPYT decode/thrust map re-implemented in Python (refcommon), not firmware code"},
        "g": g,
        "params": params_json,
        "override": applied_ov,
        "native_frames": "identical to canonical (z-up world, FLU body, quat xyzw -> reordered to wxyz, ang_vel body)",
        "conversions": {
            "motor": "N -> RPM by inverting rpm2thrust = k0 + k1*rpm + k2*rpm^2; clipped by Crazyflow to "
                     "[thrust_min, thrust_max] per motor",
            "setpoint": "cflib caller values: roll=rad(roll), pitch=+rad(pitch) (nose down), "
                        f"yaw=init_yaw+sum(-rad(yawrate)*dt_cmd), thrust_N=4*{fwc['thrust_max_n']}*rpyt(u16)/65535 "
                        f"with rpyt MIN_THRUST={min_thr}, cap {fwc['max_thrust']} (firmware {fwv}; Crazyflow "
                        "attitude cmd [r,p,y,F])",
            "motor_init": "rotor_vel initialised to RPM of motor_init (default: first command)",
        },
        "floor": "Crazyflow clips z >= -0.001 m and zeroes velocity there (no contact model, no ground effect)",
        "wall_time_s": wall,
    })
    rec.save(args.out, meta)
    print(f"crazyflow: wrote {args.out} ({len(rec.rows['t'])} samples, {wall:.1f} s wall)")


if __name__ == "__main__":
    main()
