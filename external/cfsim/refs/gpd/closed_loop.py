"""Closed-loop cross-sim harness for gym-pybullet-drones + pycffirmware (real firmware controllerPid C code).

Run with refs/gpd/.venv/bin/python (policies are loaded by file path from <repo>/runtime/, numpy only):
    refs/gpd/.venv/bin/python refs/gpd/closed_loop.py --cases compare/out/xsim/cases.json --policy expert \
        --out /tmp/gpd.npz [--physics dyn] [--pid-dterm error|measurement] [--mass matched|native] [--delay 1]

Per case (sequential within a worker; pycffirmware keeps the PID state in C globals, so one drone per process;
cases are spread over --workers processes): CtrlAviary CF2X (--physics, default dyn = explicit Euler, no floor, no
motor lag), pybullet damping removed, spawn at (0, 0, z0) yaw 0 at rest. The stabiliser loop is the one of
refs/gpd/run.py (class Firmware, imported, not copied): 1 kHz tick, controllerPid (attitude + rate PID at 500 Hz)
fed ground truth (gyro through the firmware lpf2p 80 Hz), the 2026.08 legacy RPYT decode (cflib caller values:
sp.attitude.pitch = -pitch, attitudeRate.yaw = -yawrate, < 1000 -> 0, cap 60000), legacy mixer + CF2.1+ battery
compensation at 3.8 V (Python re-implementations, see docs/validation.md 1.1), rpm = sqrt(T/KF) into gpd.
A zero-thrust tick before the first command releases the thrust lock, resets all PIDs and aligns the yaw setpoint
(like the real unlock packet); then the policy runs at 100 Hz on the 13-value cflib log vector built every 10 ms:
truth pos/vel (takeoff frame = sim world), rpy deg (pitch = -theta), gyro = the firmware's lpf2p-filtered gyro
(what the real CF logs as gyro.x/y/z), vbat 3.8 V constant (gpd has no battery).
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import closed_loop_common as cl  # noqa: E402
import refcommon as rc  # noqa: E402


def _parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cl.add_common_args(ap)
    ap.add_argument("--physics", default="dyn", choices=["pyb", "dyn", "pyb_gnd", "pyb_drag", "pyb_dw",
                                                          "pyb_gnd_drag_dw"])
    ap.add_argument("--pyb-freq", type=int, default=1000)
    ap.add_argument("--pid-dterm", choices=["error", "measurement"], default="error")
    ap.add_argument("--vbat", type=float, default=3.8)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    return ap.parse_args(argv)


def run_cases(args, case_set, idx):
    """Run cases[idx] sequentially in this process. Returns dict of per-case arrays."""
    import warnings
    warnings.filterwarnings("ignore")
    import pybullet as p
    from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
    from gym_pybullet_drones.utils.enums import DroneModel, Physics
    from run import Firmware  # refs/gpd/run.py (same stabiliser emulation as the open-loop adapter)

    physics = Physics(args.physics)
    cmd_hz = int(case_set.get("cmd_hz", 100))
    targets_all, n_steps_all, seg = cl.case_schedule(case_set, cmd_hz)
    K = int(n_steps_all.max())
    fw_per_cmd = 1000 // cmd_hz
    pyb_per_fw = args.pyb_freq // 1000
    fwc = rc.fw_constants(args.firmware)
    fw_args = SimpleNamespace(firmware=args.firmware, rpyt_min_thrust=None, pid_dterm=args.pid_dterm,
                              fw_chain="current", vbat=args.vbat)
    res = {}
    native_mass = None
    policy, pol_meta = cl.load_policy(args.policy, 1, args.firmware)
    for ci in idx:
        case = case_set["cases"][ci]
        if abs(float(case.get("start_yaw", 0.0))) > 0:
            raise SystemExit("closed_loop: only start_yaw = 0 is supported")
        start = np.asarray(case["start"], float)
        with _quiet():
            env = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=1, initial_xyzs=start.reshape(1, 3),
                             initial_rpys=np.zeros((1, 3)), physics=physics, pyb_freq=args.pyb_freq,
                             ctrl_freq=args.pyb_freq, gui=False, record=False, obstacles=False, user_debug_gui=False)
            env.reset()
        cid, did = env.CLIENT, env.DRONE_IDS[0]
        p.changeDynamics(did, -1, linearDamping=0.0, angularDamping=0.0, physicsClientId=cid)
        native_mass = float(env.M)
        if args.mass == "matched":
            env.M = cl.MATCHED_MASS
            p.changeDynamics(did, -1, mass=env.M, physicsClientId=cid)
            env.GRAVITY = env.G * env.M
        start_sim = start + np.array([0.0, 0.0, 0.0 if physics == Physics.DYN else float(env.COLLISION_H) / 2])
        p.resetBasePositionAndOrientation(did, start_sim.tolist(), [0, 0, 0, 1], physicsClientId=cid)
        p.resetBaseVelocity(did, [0, 0, 0], [0, 0, 0], physicsClientId=cid)
        env._updateAndStoreKinematicInformation()
        if physics == Physics.DYN:
            env.rpy_rates[0] = np.zeros(3)

        def read_state():
            pos = np.array(env.pos[0]); vel = np.array(env.vel[0])
            quat = rc.xyzw_to_wxyz(np.array(env.quat[0]))
            R = rc.quat_to_rotmat(quat)
            omega = np.array(env.rpy_rates[0]) if physics == Physics.DYN else R.T @ np.array(env.ang_v[0])
            return pos, vel, quat, omega, R

        z_floor = 0.0 if physics == Physics.DYN else float(env.COLLISION_H) / 2   # PYB: CoM height at rest
        fw = Firmware(fw_args, env.KF, read_state, env.G)
        fw.tick_controller(np.zeros(4), advance=False)     # unlock packet: PIDs reset, yaw setpoint aligned
        policy.reset()
        tel = cl.Telemetry(1, args.delay, args.noise, args.seed * 1000003 + ci)
        ns = int(n_steps_all[ci])
        tg_c = targets_all[ci]
        out = {k: np.full((K + 1, d), np.nan) for k, d in (("pos", 3), ("vel", 3), ("rpy", 3), ("log", 13),
                                                            ("action", 4))}
        crash_step, crash_code = -1, 0
        for k in range(ns + 1):
            pos, vel, quat, omega, _ = read_state()
            pos = pos - np.array([0.0, 0.0, z_floor])        # takeoff frame: z = CoM height above rest
            rpy = rc.quat_to_rpy(quat)
            gyro_f = np.array([fw.sensors.gyro.x, fw.sensors.gyro.y, fw.sensors.gyro.z])  # lpf2p, deg/s
            truth_log = cl.build_log(pos, vel, rpy, gyro_f)
            if k == 0:
                tel.reset(truth_log)
            seen = tel.push(truth_log)
            out["pos"][k], out["vel"][k], out["rpy"][k], out["log"][k] = pos, vel, rpy, seen[0]
            code = int(cl.detect_crash(pos, vel, rpy, z_floor=0.0)[0])
            if code:
                crash_step, crash_code = k, code
                break
            if k == ns:
                break
            a = cl.policy_act(policy, seen, tg_c[k][None])[0]
            out["action"][k] = a
            for _ in range(fw_per_cmd):
                rpm, _, _ = fw.tick_controller(a)
                for _ in range(pyb_per_fw):
                    env.step(np.asarray(rpm, float).reshape(1, 4))
        env.close()
        res[ci] = dict(out, crash_step=crash_step, crash_code=crash_code)
    return res, {"native_mass": native_mass, "policy": pol_meta, "fw": fwc}


class _quiet:
    """Silence gpd's [INFO] prints on stdout (C-level and Python)."""

    def __enter__(self):
        sys.stdout.flush()
        self.fd = os.dup(1)
        self.null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.null, 1)

    def __exit__(self, *a):
        sys.stdout.flush()
        os.dup2(self.fd, 1)
        os.close(self.fd)
        os.close(self.null)


def _worker(payload):
    args, case_set, idx = payload
    return run_cases(args, case_set, idx)


def main(argv=None):
    args = _parse(argv)
    case_set = cl.load_cases(args.cases)
    if args.only:
        keep = {int(i) for i in args.only.split(",")}
        case_set = dict(case_set, cases=[c for c in case_set["cases"] if int(c["id"]) in keep])
    C = len(case_set["cases"])
    cmd_hz = int(case_set.get("cmd_hz", 100))
    targets, n_steps, seg = cl.case_schedule(case_set, cmd_hz)
    K = int(n_steps.max())
    t0 = time.time()
    nw = max(1, min(args.workers, C))
    chunks = [list(range(i, C, nw)) for i in range(nw)]
    if nw == 1:
        parts = [run_cases(args, case_set, chunks[0])]
    else:
        with mp.get_context("spawn").Pool(nw) as pool:
            parts = pool.map(_worker, [(args, case_set, ch) for ch in chunks])
    buf = cl.TrajBuffer(C, K)
    info = parts[0][1]
    for res, _ in parts:
        for ci, r in res.items():
            buf.pos[ci], buf.vel[ci], buf.rpy[ci] = r["pos"], r["vel"], r["rpy"]
            buf.log[ci], buf.action[ci] = r["log"], r["action"]
            buf.crash_step[ci], buf.crash_code[ci] = r["crash_step"], r["crash_code"]
    wall = time.time() - t0
    mass = cl.MATCHED_MASS if args.mass == "matched" else info["native_mass"]
    meta = {
        "sim": "gym-pybullet-drones+pycffirmware", "physics": args.physics, "pyb_freq_hz": args.pyb_freq,
        "pid_dterm": args.pid_dterm, "damping": "zero", "mass_mode": args.mass, "mass": mass,
        "native_mass": info["native_mass"], "g": 9.8, "vbat": args.vbat, "firmware": info["fw"],
        "controller": "pycffirmware controllerPid (real firmware C, 2021 fork"
                      + (", D-on-measurement patch" if args.pid_dterm == "measurement" else "") + ")",
        "delay_steps": args.delay, "noise": args.noise, "seed": args.seed, "cmd_hz": cmd_hz,
        "log_vector": "truth pos/vel (world = takeoff frame), rpy deg (pitch=-theta), gyro = firmware lpf2p-"
                      "filtered gyro deg/s, vbat 3.8 V const", "policy": info["policy"], "n_cases": C,
        "workers": nw, "wall_s": wall,
        "floor": "DYN has no floor; harness ends the case on floor contact (closed_loop_common)",
    }
    buf.save(args.out, targets, n_steps, cmd_hz, meta)
    print(f"gpd closed_loop: {C} cases -> {args.out} ({wall:.1f} s wall, {nw} workers)")


if __name__ == "__main__":
    main()
