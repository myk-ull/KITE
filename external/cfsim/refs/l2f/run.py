"""L2F (RLtools 'Learning to Fly') adapter: command npz -> trajectory npz (common format, refs/refcommon.py).

Run with refs/l2f/.venv/bin/python. Uses the Python bindings `pip install l2f` (simulator only, no controller).

Motor level only. L2F's action a in [-1, 1] per motor sets the normalised rotor-speed setpoint
    u_sp = action_limit.min + (a + 1)/2 * (action_limit.max - action_limit.min)
the rotor state u follows with first-order lag (rotor_time_constants_rising/falling), and per-motor thrust is
    T(u) = c0 + c1*u + c2*u^2  (rotor_thrust_coefficients),  yaw reaction torque = rotor_torque_constant * T.
Conversion here: commanded thrust [N] -> u_sp by inverting T(u) (clipped to the action limits) -> a.

--model l2f       : the pip package's default Crazyflie parameters (newer RLtools registry entry).
--model paper     : the parameters of the 'Learning to Fly in Seconds' paper repo (learning-to-fly @ d07592d,
                    include/learning_to_fly/simulator/parameters/dynamics/crazy_flie.h): m=0.027, J=diag(3.85,
                    3.85, 5.9675)e-6, thrust = 3.16e-10*rpm^2 (rpm max 21702), torque const 0.005964552 m,
                    motor time constant 0.15 s; expressed in the l2f JSON schema with u = rpm/21702.
Integration dt defaults to 1 ms (L2F's own default for training is 10 ms).
Setpoint level is not supported (L2F has no firmware/attitude controller) -> exit code 2.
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

PAPER_RPM_MAX = 21702.0
PAPER_KF = 3.16e-10


def build(model: str, dt: float, ov: dict | None = None):
    import l2f
    dev, rng, env, params = l2f.Device(), l2f.Rng(), l2f.Environment(), l2f.Parameters()
    l2f.initialize_rng(dev, rng, 0)
    l2f.initialize_environment(dev, env)
    l2f.initial_parameters(dev, env, params)
    j = json.loads(l2f.parameters_to_json(dev, env, params))
    if model == "paper":
        d = j["dynamics"]
        c2 = PAPER_KF * PAPER_RPM_MAX ** 2
        d["rotor_thrust_coefficients"] = [[0.0, 0.0, c2]] * 4
        d["rotor_torque_constants"] = [0.005964552] * 4
        d["rotor_time_constants_rising"] = [0.15] * 4
        d["rotor_time_constants_falling"] = [0.15] * 4
        d["mass"] = 0.027
        J = [3.85e-6, 3.85e-6, 5.9675e-6]
        d["J"] = [[J[0], 0, 0], [0, J[1], 0], [0, 0, J[2]]]
        d["J_inv"] = [[1 / J[0], 0, 0], [0, 1 / J[1], 0], [0, 0, 1 / J[2]]]
        d["rotor_positions"] = [[0.028, -0.028, 0], [-0.028, -0.028, 0], [-0.028, 0.028, 0], [0.028, 0.028, 0]]
        d["hovering_throttle_relative"] = float(np.sqrt(0.027 * 9.81 / 4 / c2))
        d["action_limit"] = {"min": 0.0, "max": 1.0}
    ov = ov or {}
    d = j["dynamics"]
    if "mass" in ov:
        d["mass"] = float(ov["mass"])
    if "J_diag" in ov:
        J = [float(v) for v in ov["J_diag"]]
        d["J"] = [[J[0], 0, 0], [0, J[1], 0], [0, 0, J[2]]]
        d["J_inv"] = [[1 / J[0], 0, 0], [0, 1 / J[1], 0], [0, 0, 1 / J[2]]]
    if "arm_xy" in ov:
        a = float(ov["arm_xy"])
        d["rotor_positions"] = [[a, -a, 0], [-a, -a, 0], [-a, a, 0], [a, a, 0]]
    if "km_over_kf" in ov:
        d["rotor_torque_constants"] = [float(ov["km_over_kf"])] * 4
    if "motor_tau" in ov:
        d["rotor_time_constants_rising"] = [float(ov["motor_tau"])] * 4
        d["rotor_time_constants_falling"] = [float(ov["motor_tau"])] * 4
    if "g" in ov:
        d["gravity"] = [0.0, 0.0, -float(ov["g"])]
    for k in ("drag_lin", "prop_inertia"):
        if k in ov and any(float(v) != 0 for v in np.atleast_1d(ov[k])):
            raise SystemExit(f"--override {k}: L2F does not model it (only 0 allowed)")
    j["integration"]["dt"] = dt
    # make sure no stochastic terms are active
    j["disturbances"]["random_force"] = {"mean": 0.0, "std": 0.0}
    j["disturbances"]["random_torque"] = {"mean": 0.0, "std": 0.0}
    j["mdp"]["action_noise"]["normalized_rpm"] = 0.0
    l2f.parameters_from_json(dev, env, json.dumps(j), params)
    j = json.loads(l2f.parameters_to_json(dev, env, params))
    return l2f, dev, rng, env, params, j


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commands")
    ap.add_argument("--out")
    ap.add_argument("--model", choices=["l2f", "paper"], default="l2f")
    ap.add_argument("--dt", type=float, default=0.001, help="integration step [s]")
    ap.add_argument("--log-substeps", action="store_true")
    ap.add_argument("--override", help="JSON (or .json path) overriding physical params, keys: "
                    + ", ".join(rc.OVERRIDE_KEYS))
    ap.add_argument("--print-params", action="store_true")
    args = ap.parse_args()
    ov = rc.parse_override(args.override)

    l2f, dev, rng, env, params, pj = build(args.model, args.dt, ov)
    dyn = pj["dynamics"]
    g = -float(dyn["gravity"][2])
    if args.print_params:
        print(json.dumps({"sim": "l2f", "model": args.model, "mass": dyn["mass"], "g": g, "params": pj}))
        return
    if not args.commands or not args.out:
        ap.error("--commands and --out are required")

    cf = rc.load_commands(args.commands)
    if cf["level"] != "motor":
        rc.die_unsupported("L2F has no firmware/attitude controller; only motor-level commands are supported")
    dt_cmd, cmds = cf["dt_cmd"], cf["commands"]
    nsub = rc.steps_per_cmd(dt_cmd, 1.0 / args.dt)

    coef = np.asarray(dyn["rotor_thrust_coefficients"], float)  # (4,3) per motor [c0,c1,c2]
    amin, amax = float(dyn["action_limit"]["min"]), float(dyn["action_limit"]["max"])

    def thrust_of_u(u):
        u = np.asarray(u, float)
        return coef[:, 0] + coef[:, 1] * u + coef[:, 2] * u * u

    def u_of_thrust(t):
        t = np.asarray(t, float)
        c0, c1, c2 = coef[:, 0], coef[:, 1], coef[:, 2]
        disc = np.maximum(c1 * c1 + 4 * c2 * (t - c0), 0.0)
        u = np.where(c2 > 0, (-c1 + np.sqrt(disc)) / (2 * c2), (t - c0) / np.where(c1 == 0, 1, c1))
        return np.clip(u, amin, amax)

    def action_of_u(u):
        return 2 * (u - amin) / (amax - amin) - 1

    t_wall = time.time()
    s, ns = l2f.State(), l2f.State()
    l2f.initial_state(dev, env, params, s)
    s.position = cf["init_pos"].tolist()
    s.orientation = rc.rpy_to_quat(cf["init_rpy"]).tolist()  # L2F native: wxyz, body->world
    s.linear_velocity = cf["init_vel"].tolist()  # world frame
    s.angular_velocity = cf["init_omega"].tolist()  # body frame
    motor_init = cf["motor_init"] if cf["motor_init"] is not None else cmds[0]
    s.rpm = u_of_thrust(motor_init).tolist()

    rec = rc.Recorder()
    tick = 0

    def record(t, cmd_n, a):
        u = np.array(s.rpm)
        rec.add(t, np.array(s.position), np.array(s.linear_velocity), np.array(s.orientation),
                np.array(s.angular_velocity), thrust_of_u(u), cmd_n, rpm_norm=u, action=a)

    for k in range(len(cmds)):
        a = action_of_u(u_of_thrust(cmds[k]))
        al = a.tolist()
        for j in range(nsub):
            if args.log_substeps or j == 0:
                record(tick * args.dt, cmds[k], a)
            l2f.step(dev, env, params, s, al, ns, rng)
            s.assign(ns)
            tick += 1
    record(tick * args.dt, cmds[-1], a)
    wall = time.time() - t_wall

    import importlib.metadata as md
    meta = rc.common_meta()
    meta.update({
        "sim": "l2f",
        "version": "l2f " + md.version("l2f"),
        "model": args.model,
        "dt": args.dt,
        "level": "motor",
        "dt_cmd": dt_cmd,
        "g": g,
        "params": pj,
        "override": ov,
        "native_frames": "world z-up, quat wxyz body->world, linear_velocity world, angular_velocity body "
                         "(verified numerically); rotor_positions M1..M4 = FR, BR, BL, FL",
        "conversions": {"motor": "N -> normalised rotor speed u (invert T(u)) -> action a = 2(u-min)/(max-min)-1; "
                                 "rotor state initialised to u(motor_init or first command)"},
        "floor": "none (L2F has no ground contact or ground effect)",
        "wall_time_s": wall,
    })
    rec.save(args.out, meta)
    print(f"l2f: wrote {args.out} ({len(rec.rows['t'])} samples, {wall:.1f} s wall)")


if __name__ == "__main__":
    main()
