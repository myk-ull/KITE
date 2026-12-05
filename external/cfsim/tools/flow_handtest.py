"""Hand-held Flow deck test (no motor command is ever sent).

Hold the drone level about 30 cm above the floor where it flies and follow the prompts. Records the estimate and
the Flow deck's own readings, then says whether the floor gives the sensor enough texture (motion.squal), whether
the height sensor reads ~0.3 m, and whether moving the drone forward / left moves the estimate the right way and
by the right amount (a deck mounted rotated shows up here as a wrong sign or a swapped axis).

    .venv/bin/python -m tools.flow_handtest [--uri radio://0/80/2M/E7E7E7E701]
"""
import argparse, json, sys, time, threading
import numpy as np
import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

PHASES = [("get", 6, "Pick it up. Hold it level, still, ~30 cm above the floor where it flew, front pointing forward."),
          ("still", 6, "HOLD STILL."),
          ("fwd", 6, "Slowly move it FORWARD (the way the antenna bump points) about 30 cm, then hold still."),
          ("left", 6, "Slowly move it LEFT about 30 cm (keep the front pointing forward), then hold still."),
          ("end", 2, "Done: put it down.")]
VARS = [("stateEstimate.x", "float"), ("stateEstimate.y", "float"), ("stateEstimate.z", "float"),
        ("motion.squal", "uint8_t"), ("motion.shutter", "uint16_t"), ("motion.deltaX", "int16_t"),
        ("motion.deltaY", "int16_t"), ("range.zrange", "uint16_t")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri", default="radio://0/80/2M/E7E7E7E701")
    ap.add_argument("--out", default="flights/flow_handtest.json")
    a = ap.parse_args()
    cflib.crtp.init_drivers()
    rows, lock, phase = [], threading.Lock(), ["get"]
    with SyncCrazyflie(a.uri, cf=Crazyflie(rw_cache=None)) as scf:
        cf = scf.cf
        cf.param.set_value("kalman.resetEstimation", "1"); time.sleep(0.1)
        cf.param.set_value("kalman.resetEstimation", "0"); time.sleep(1.0)
        lc = LogConfig("flowtest", 20)
        for n, t in VARS:
            lc.add_variable(n, t)
        def cb(ts, data, _):
            with lock:
                rows.append([time.time(), PHASES.index(next(p for p in PHASES if p[0] == phase[0]))]
                            + [float(data[n]) for n, _ in VARS])
        lc.data_received_cb.add_callback(cb)
        cf.log.add_config(lc); lc.start()
        for name, dur, msg in PHASES:
            phase[0] = name
            print(f"\n>>> {msg}", flush=True)
            for k in range(dur, 0, -1):
                with lock:
                    r = rows[-1] if rows else None
                if r:
                    print(f"   {k}s  est x={r[2]:+.2f} y={r[3]:+.2f} z={r[4]:.2f}   height sensor={r[9]/1000:.2f} m"
                          f"   surface quality={int(r[5])}", flush=True)
                time.sleep(1)
        lc.stop()
    R = np.array(rows)
    def ph(n): return R[R[:, 1] == [p[0] for p in PHASES].index(n)]
    st, fw, lf = ph("still"), ph("fwd"), ph("left")
    def last(P, i, k=10): return P[-k:, i].mean()
    res = {
        "squal_still_mean": float(st[:, 5].mean()), "squal_min_moving": float(np.concatenate([fw, lf])[:, 5].min()),
        "shutter_mean": float(st[:, 6].mean()), "zrange_still_m": float(st[:, 9].mean() / 1000),
        "est_z_still_m": float(st[:, 4].mean()),
        "drift_while_still_cm": float(100 * np.hypot(st[-1, 2] - st[0, 2], st[-1, 3] - st[0, 3])),
        "fwd_dx_cm": float(100 * (last(fw, 2) - last(st, 2))), "fwd_dy_cm": float(100 * (last(fw, 3) - last(st, 3))),
        "left_dx_cm": float(100 * (last(lf, 2) - last(fw, 2))), "left_dy_cm": float(100 * (last(lf, 3) - last(fw, 3))),
    }
    json.dump({"result": res, "vars": ["t", "phase"] + [n for n, _ in VARS], "rows": R.tolist()}, open(a.out, "w"))
    print("\n=== result ===")
    for k, v in res.items():
        print(f"  {k:22s} {v:8.2f}")
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
