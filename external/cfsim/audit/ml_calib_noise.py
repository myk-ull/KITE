"""audit-ml: motor-tau recovery (acceptance #4, +-15 %) vs accelerometer noise level (synthetic default 0.02 g white
after the 30 Hz filter). Fresh seeds 7101.. .   .venv/bin/python audit/ml_calib_noise.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ml_calib_fresh import PERTURB, c4_thrust_steps, fit, fly_synthetic  # noqa: E402

for noise in (0.02, 0.05, 0.10):
    eu, ed = [], []
    for s in range(7101, 7109):
        c4 = fly_synthetic(c4_thrust_steps(), n=2, seed=s, overrides=PERTURB, acc_noise_g=noise)
        for i in range(2):
            tp = c4[i].meta["true_params"]
            m = fit.fit_motor_tau([c4[i]])
            eu.append(m["tau_up"] / tp["tau_up"] - 1)
            ed.append(m["tau_down"] / tp["tau_down"] - 1)
    eu, ed = np.array(eu), np.array(ed)
    print(f"acc noise {noise:.2f} g: tau_up sd {100 * eu.std():.1f} % max {100 * np.abs(eu).max():.1f} % pass "
          f"{np.mean(np.abs(eu) <= 0.15):.2f}; tau_down sd {100 * ed.std():.1f} % max {100 * np.abs(ed).max():.1f} % "
          f"pass {np.mean(np.abs(ed) <= 0.15):.2f}")
