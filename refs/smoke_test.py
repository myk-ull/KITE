"""Smoke test for all reference adapters (driven by refs/smoke_test.sh).

For every sim: read its params (--print-params), build a 2 s hover command at 100 Hz from z = 1 m using that sim's
own mass/g (motor level: per-motor thrust m*g/4; setpoint level: thrust_uint16 = m*g/(4*0.12)*65535, i.e. the
current-firmware battery-compensated thrust map), run the adapter in its own venv and print the final state.
Then a sign test: short differential-thrust / setpoint pulses must produce the same rotation sign in every sim.
Exit code != 0 if any hover drifts > 5 cm / 2 deg or any sign disagrees.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REFS = Path(__file__).resolve().parent
sys.path.insert(0, str(REFS))
import refcommon as rc  # noqa: E402

SIMS = {
    # name: (python, adapter, extra args, levels)
    "crazyflow": (REFS / "crazyflow/.venv/bin/python", REFS / "crazyflow/run.py", [], ("motor", "setpoint")),
    "gpd-pyb": (REFS / "gpd/.venv/bin/python", REFS / "gpd/run.py", ["--physics", "pyb"], ("motor", "setpoint")),
    "gpd-dyn": (REFS / "gpd/.venv/bin/python", REFS / "gpd/run.py", ["--physics", "dyn"], ("motor", "setpoint")),
    "l2f": (REFS / "l2f/.venv/bin/python", REFS / "l2f/run.py", [], ("motor",)),
    "l2f-paper": (REFS / "l2f/.venv/bin/python", REFS / "l2f/run.py", ["--model", "paper"], ("motor",)),
}


def run(sim, cmd_file, out_file, extra=()):
    py, script, args, _ = SIMS[sim]
    t0 = time.time()
    r = subprocess.run([str(py), str(script), *args, *extra, "--commands", str(cmd_file), "--out", str(out_file)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{sim} failed ({r.returncode}):\n{r.stderr[-2000:]}")
    return np.load(out_file), time.time() - t0


def params(sim):
    py, script, args, _ = SIMS[sim]
    out = subprocess.run([str(py), str(script), *args, "--print-params"], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    ok = True
    tmp = Path(tempfile.mkdtemp(prefix="refs_smoke_"))
    dt, T = 0.01, 200
    print(f"{'sim':<11} {'level':<8} {'final pos [m]':<30} {'final rpy [deg]':<28} {'wall':>6}")
    hover = {}
    for sim, (_, _, _, levels) in SIMS.items():
        pr = params(sim)
        m, g = float(pr["mass"]), float(pr["g"])
        hover[sim] = (m, g)
        for level in levels:
            if level == "motor":
                cmds = np.full((T, 4), m * g / 4)
            else:
                cmds = np.tile([0.0, 0.0, 0.0, m * g / (4 * rc.FW_THRUST_MAX_N) * 65535], (T, 1))
            f = tmp / f"{sim}_{level}.npz"
            rc.save_commands(f, level, dt, cmds, init_pos=(0, 0, 1.0))
            d, wall = run(sim, f, tmp / f"{sim}_{level}_out.npz")
            pos, rpy = d["pos"][-1], np.degrees(d["rpy"][-1])
            drift = np.linalg.norm(pos - [0, 0, 1.0])
            good = drift < 0.05 and np.all(np.abs(rpy) < 2.0)
            ok &= bool(good)
            print(f"{sim:<11} {level:<8} {np.array2string(pos, precision=4, suppress_small=True):<30} "
                  f"{np.array2string(rpy, precision=3, suppress_small=True):<28} {wall:5.1f}s {'OK' if good else 'DRIFT'}")

    # ---- sign test (motor level): 0.1 s pulses, then compare rotation sign
    print("\nsign test (motor level, 0.1 s pulse of +10% on the named motors; expected sign in brackets)")
    pulses = {"roll (M3,M4 up) [+]": ([2, 3], 0), "pitch (M1,M4 up) [-]": ([0, 3], 1), "yaw (M2,M4 up) [+]": ([1, 3], 2)}
    for name, (motors, axis) in pulses.items():
        signs = {}
        for sim, (_, _, _, levels) in SIMS.items():
            m, g = hover[sim]
            cmds = np.full((10, 4), m * g / 4)
            cmds[:, motors] *= 1.10
            f = tmp / f"sign_{sim}.npz"
            rc.save_commands(f, "motor", dt, cmds, init_pos=(0, 0, 1.0))
            d, _ = run(sim, f, tmp / f"sign_{sim}_out.npz")
            signs[sim] = d["omega"][-1, axis]
        expected = {"roll": 1, "pitch": -1, "yaw": 1}[name.split()[0]]
        good = all(np.sign(v) == expected for v in signs.values())
        ok &= good
        print(f"  {name:<22} " + "  ".join(f"{k}={v:+.3f}" for k, v in signs.items()) + ("  OK" if good else "  MISMATCH"))

    print("\nsign test (setpoint level, cflib legacy semantics; 0.3 s; expected: roll+10 -> roll>0, "
          "pitch+10 -> FLU pitch>0 (nose down, cflib caller semantics), yawrate+60 -> yaw rate<0 (clockwise))")
    tests = {"roll+10": ([10, 0, 0], 0, 1), "pitch+10": ([0, 10, 0], 1, 1), "yawrate+60": ([0, 0, 60], 2, -1)}
    for name, (rpyr, axis, expected) in tests.items():
        vals = {}
        for sim, (_, _, _, levels) in SIMS.items():
            if "setpoint" not in levels:
                continue
            m, g = hover[sim]
            cmds = np.tile([*rpyr, m * g / (4 * rc.FW_THRUST_MAX_N) * 65535], (30, 1))
            f = tmp / f"sps_{sim}.npz"
            rc.save_commands(f, "setpoint", dt, cmds, init_pos=(0, 0, 1.0))
            d, _ = run(sim, f, tmp / f"sps_{sim}_out.npz")
            vals[sim] = np.degrees(d["rpy"][-1, axis]) if axis < 2 else np.degrees(d["omega"][-1, 2])
        good = all(np.sign(v) == expected for v in vals.values())
        ok &= good
        print(f"  {name:<11} " + "  ".join(f"{k}={v:+.2f}{'deg' if axis < 2 else 'deg/s'}" for k, v in vals.items())
              + ("  OK" if good else "  MISMATCH"))
    print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
