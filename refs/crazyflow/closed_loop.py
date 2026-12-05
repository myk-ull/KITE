"""Closed-loop cross-sim harness for Crazyflow: fly a runtime/ policy (expert or MLP) through the xsim case list.

Run with refs/crazyflow/.venv/bin/python (policies are loaded by file path from <repo>/runtime/, numpy only):
    refs/crazyflow/.venv/bin/python refs/crazyflow/closed_loop.py --cases compare/out/xsim/cases.json \
        --policy expert --out /tmp/cf.npz [--mass matched|native] [--delay 1] [--noise 0] [--dynamics ...]

All C cases run in parallel as C Crazyflow worlds (one drone each), physics RK4 at 1 kHz, Crazyflow's attitude
controller at 500 Hz, policy at 100 Hz. Every 10 ms: truth -> 13-value cflib log vector (refs/closed_loop_common.py;
takeoff frame = sim world since every case starts at (0, 0, z0) with yaw 0; gyro = true body rate, unfiltered;
vbat = 3.8 V constant, Crazyflow has no battery) -> optional delay/noise -> policy -> send_setpoint values ->
the same cflib/legacy-RPYT mapping as refs/crazyflow/run.py:
    roll = rad(roll), pitch = +rad(pitch) (cflib +pitch = nose down), yaw_sp += -rad(yawrate)*0.01,
    F = 4 * THRUST_MAX * rpyt(u16) / 65535 (firmware 2026.08 decode: < 1000 -> 0, capped at 60000).
NOTE: Crazyflow's setpoint path is its port of the firmware *Mellinger* attitude controller, NOT the firmware PID;
this harness therefore tests physics transfer PLUS a change of the onboard attitude controller.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import closed_loop_common as cl  # noqa: E402
import refcommon as rc  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cl.add_common_args(ap)
    ap.add_argument("--drone", default="cf2x_P250")
    ap.add_argument("--dynamics", default="first_principles",
                    choices=["first_principles", "so_rpy", "so_rpy_rotor", "so_rpy_rotor_drag"])
    ap.add_argument("--integrator", default="rk4", choices=["euler", "rk4", "symplectic_euler"])
    ap.add_argument("--freq", type=int, default=1000)
    ap.add_argument("--attitude-freq", type=int, default=500)
    args = ap.parse_args(argv)

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import crazyflow
    from crazyflow.control import Control
    from crazyflow.drones import Drone
    from crazyflow.dynamics import Dynamics, load_params
    from crazyflow.sim import Sim

    case_set = cl.load_cases(args.cases)
    if args.only:
        keep = {int(i) for i in args.only.split(",")}
        case_set = dict(case_set, cases=[c for c in case_set["cases"] if int(c["id"]) in keep])
    cases = case_set["cases"]
    cmd_hz = int(case_set.get("cmd_hz", 100))
    dt_cmd = 1.0 / cmd_hz
    nsub = rc.steps_per_cmd(dt_cmd, args.freq)
    targets, n_steps, seg = cl.case_schedule(case_set, cmd_hz)
    C, K = len(cases), int(n_steps.max())

    fwc = rc.fw_constants(args.firmware)
    drone = Drone(args.drone)
    fp = load_params(Dynamics.first_principles, drone)
    k0, k1, k2 = [float(v) for v in np.asarray(fp["rpm2thrust"]).reshape(-1)[:3]]

    def thrust2rpm(t):
        t = np.asarray(t, float)
        return (-k1 + np.sqrt(k1 * k1 + 4 * k2 * (t - k0))) / (2 * k2)

    t_wall = time.time()
    sim = Sim(n_worlds=C, n_drones=1, drone=drone, dynamics=Dynamics(args.dynamics), control=Control.attitude,
              integrator=args.integrator, freq=args.freq, attitude_freq=args.attitude_freq,
              force_torque_freq=args.freq, device="cpu")
    sim.reset()
    dt = jnp.float64
    native_mass = float(np.asarray(sim.data.params.mass).reshape(-1)[0])
    mass = cl.MATCHED_MASS if args.mass == "matched" else native_mass
    if args.mass == "matched":
        sim.data = sim.data.replace(params=sim.data.params.replace(mass=jnp.asarray([mass], dtype=dt)))
    g = 9.81

    start = np.array([c["start"] for c in cases], float)
    yaw0 = np.array([float(c.get("start_yaw", 0.0)) for c in cases])
    if np.any(np.abs(yaw0) > 0):
        raise SystemExit("closed_loop: only start_yaw = 0 is supported (takeoff frame = sim world)")
    q0 = np.array([rc.rpy_to_quat([0, 0, y]) for y in yaw0])
    f_hover = mass * g / 4
    if args.dynamics == "first_principles":
        rotor0 = np.full((C, 4), thrust2rpm(f_hover))
    else:
        rotor0 = np.full((C, 4), 4 * f_hover)
    st = sim.data.states
    sim.data = sim.data.replace(states=st.replace(
        pos=jnp.asarray(start, dtype=dt).reshape(C, 1, 3),
        vel=jnp.zeros((C, 1, 3), dtype=dt),
        quat=jnp.asarray(rc.wxyz_to_xyzw(q0), dtype=dt).reshape(C, 1, 4),
        ang_vel=jnp.zeros((C, 1, 3), dtype=dt),
        rotor_vel=jnp.asarray(rotor0, dtype=dt).reshape(C, 1, 4)))

    policy, pol_meta = cl.load_policy(args.policy, C, args.firmware)
    policy.reset()
    tel = cl.Telemetry(C, args.delay, args.noise, args.seed)
    buf = cl.TrajBuffer(C, K)
    yaw_sp = yaw0.copy()
    alive = np.ones(C, bool)
    rpyt = np.vectorize(lambda u: rc.rpyt_thrust(float(u), fwc["version"]))

    def read():
        s = sim.data.states
        pos = np.asarray(s.pos[:, 0], float)
        vel = np.asarray(s.vel[:, 0], float)
        quat = rc.xyzw_to_wxyz(np.asarray(s.quat[:, 0], float))
        rpy = rc.quat_to_rpy(quat)
        omega = np.asarray(s.ang_vel[:, 0], float)
        return pos, vel, rpy, omega

    hold_cmd = None
    for k in range(K + 1):
        pos, vel, rpy, omega = read()
        truth_log = cl.build_log(pos, vel, rpy, np.degrees(omega))
        if k == 0:
            tel.reset(truth_log)
        seen = tel.push(truth_log)
        act_now = alive & (k <= n_steps)
        buf.pos[act_now, k], buf.vel[act_now, k], buf.rpy[act_now, k] = pos[act_now], vel[act_now], rpy[act_now]
        buf.log[act_now, k] = seen[act_now]
        code = cl.detect_crash(pos, vel, rpy, z_floor=0.0)
        newc = act_now & (code > 0)
        buf.crash_step[newc], buf.crash_code[newc] = k, code[newc]
        alive &= ~newc
        if k == K or not (alive & (k < n_steps)).any():
            break
        tg = cl.target_at(targets, k, start)      # (C, 3), or (C, 6) for moving-marker cases (plan-track.md)
        a = cl.policy_act(policy, seen, tg)
        if hold_cmd is None:
            hold_cmd = a.copy()
        live = alive & (k < n_steps)
        a = np.where(live[:, None], a, hold_cmd)      # finished/crashed worlds: hold the first command
        buf.action[live, k] = a[live]
        thrust_n = 4 * rpyt(a[:, 3]) / 65535.0 * fwc["thrust_max_n"]
        att = np.column_stack([np.radians(a[:, 0]), np.radians(a[:, 1]), yaw_sp, thrust_n])
        yaw_sp = yaw_sp - np.radians(a[:, 2]) * dt_cmd
        sim.attitude_control(jnp.asarray(att, dtype=dt).reshape(C, 1, 4))
        sim.step(nsub)

    wall = time.time() - t_wall
    meta = {
        "sim": "crazyflow", "version": crazyflow.__version__, "drone": args.drone, "dynamics": args.dynamics,
        "integrator": args.integrator, "freq_hz": args.freq, "attitude_freq_hz": args.attitude_freq,
        "attitude_controller": "Crazyflow Mellinger attitude controller (NOT the firmware PID)"
        if args.dynamics == "first_principles" else "identified closed-loop so_rpy* model",
        "mass_mode": args.mass, "mass": mass, "native_mass": native_mass, "g": g,
        "firmware": fwc, "delay_steps": args.delay, "noise": args.noise, "seed": args.seed, "cmd_hz": cmd_hz,
        "log_vector": "truth: pos/vel world(=takeoff frame), rpy deg (pitch=-theta), gyro = true body rate deg/s "
                      "(no filter), vbat 3.8 V const", "policy": pol_meta, "n_cases": C, "wall_s": wall,
        "floor": "Crazyflow clips z >= -1 mm; harness ends the case on floor contact (closed_loop_common)",
    }
    buf.save(args.out, targets, n_steps, cmd_hz, meta)
    print(f"crazyflow closed_loop: {C} cases -> {args.out} ({wall:.1f} s wall)")


if __name__ == "__main__":
    main()
