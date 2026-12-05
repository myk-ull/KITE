"""Held-out evaluation of MLP 2.5 (models/track25/student.npz): markers up to 1.0 m/s, heights up to 3.5 m.

    .venv/bin/python -m train.track25_eval        # -> models/track25/eval/results.json (+ stdout summary)

Same paired seeds as MLP #2's evaluation (train/track_eval.py), same 10 cm bar and the same "within 20 % of the
teacher" rule, on three tests:
  * new:  TrackTask with MLP 2.5's envelope (1.0 m/s, 0.3-3.5 m, turns <= 2.5 m/s^2, 5 m sim room), seeds
          910001-910004 x n; teacher, MLP 2.5, and MLP #2 as it is (its own 0.5 m/s marker-velocity clamp) = "before";
  * old:  MLP #2's own test (0.5 m/s, 0.3-2.0 m, default room): MLP 2.5 must not be worse than MLP #2 there;
  * still: MLP #1's fixed-marker test (FlyToTask seeds 900001-900004, 0.3-2.0 m) and the same with targets up to
          3.5 m in the 5 m room: MLP #1, MLP #2, MLP 2.5, teacher.
Full condition (Flow-deck estimate model on) throughout; tracking error measured by the drone's own estimate after
the 2 s catch-up (true-position error reported too).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train import eval as fly_eval  # noqa: E402
from train import track_bank  # noqa: E402
from train.track_train import evaluate  # noqa: E402

TEST_SEEDS = (910001, 910002, 910003, 910004)
NEW = dict(max_speed=1.0, v_range=(0.1, 1.0), track_z_range=(0.3, 3.5), z_range=(0.3, 3.5), a_lat=(0.5, 2.5),
           a_long=(0.3, 2.5), room={"height": 5.0})
POL = {"teacher": None, "mlp2.5": "models/track25/student.npz", "mlp2": "models/track/student.npz",
       "mlp1": "models/fly/student.npz"}


def track_row(ts):
    return {"err_est_cm": 100 * ts["err_est_mean_m"], "err_true_cm": 100 * ts["err_true_mean_m"],
            "crash_pct": 100 * ts["crash_rate_all_types"],
            "per_type_err_est_cm": {k: 100 * v["err_est_mean_m"] for k, v in ts["per_type"].items()},
            "per_type_crash_pct": {k: 100 * v.get("crash_rate", float("nan")) for k, v in ts["per_type"].items()}}


def main(n=1024, out="models/track25/eval"):
    os.makedirs(out, exist_ok=True)
    bank = track_bank.load("test")
    res = {"seeds": list(TEST_SEEDS), "n": n, "new_envelope": {k: (list(v) if isinstance(v, tuple) else v)
                                                               for k, v in NEW.items()}}
    for test, tk in (("new", NEW), ("old", {})):
        res[test] = {}
        for name in ("teacher", "mlp2.5", "mlp2"):
            ts, fs, _ = evaluate(POL[name], TEST_SEEDS, n, bank, dict(tk))
            res[test][name] = track_row(ts)
            r = res[test][name]
            print(f"[{test}] {name:8s} tracking {r['err_est_cm']:.2f} cm (true {r['err_true_cm']:.1f}), crash "
                  f"{r['crash_pct']:.3f} %, per type " + ", ".join(f"{k} {v:.1f}" for k, v in
                                                                   r["per_type_err_est_cm"].items()), flush=True)
    res["still"] = {}
    for test, tk in (("still_2m", {}), ("still_3.5m", {"z_range": (0.3, 3.5), "room": {"height": 5.0}})):
        res["still"][test] = {}
        for name in ("teacher", "mlp1", "mlp2", "mlp2.5"):
            seg, ep, s = fly_eval.evaluate(POL[name], fly_eval.TEST_SEEDS, n, tk)   # None = the teacher
            res["still"][test][name] = {k: s[k] for k in ("success", "diag_success_on_estimate", "crash")
                                        if k in s}
            print(f"[{test}] {name:8s} reached-and-held on estimate {100 * s['diag_success_on_estimate']:.2f} %, "
                  f"true {100 * s['success']:.2f} %, crash {100 * s.get('crash', float('nan')):.3f} %", flush=True)
    t = res["new"]
    res["criteria"] = {
        "T1 teacher <= 10 cm (new)": t["teacher"]["err_est_cm"] <= 10.0,
        "T2 MLP 2.5 <= 10 cm and <= 1.2 x teacher (new)": t["mlp2.5"]["err_est_cm"] <= min(10.0, 1.2 * t["teacher"]["err_est_cm"]),
        "T3 MLP 2.5 crashes <= teacher + 1 pp (new)": t["mlp2.5"]["crash_pct"] <= t["teacher"]["crash_pct"] + 1.0,
        "old test: MLP 2.5 <= 1.05 x MLP #2": res["old"]["mlp2.5"]["err_est_cm"] <= 1.05 * res["old"]["mlp2"]["err_est_cm"],
        "T4 still (2 m): MLP 2.5 within 5 pp of MLP #2": abs(res["still"]["still_2m"]["mlp2.5"]["diag_success_on_estimate"]
                                                           - res["still"]["still_2m"]["mlp2"]["diag_success_on_estimate"]) <= 0.05,
    }
    for k, v in res["criteria"].items():
        print(("PASS " if v else "FAIL ") + k)
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
