"""audit-deploy: telemetry sample age the policy sees -- training (CFEnv/FlyToTask) vs sim_link vs expected hardware.

    .venv/bin/python audit/deploy_timing.py

Sample age = (time the policy acts) - (firmware time the log sample was taken).
  * CFEnv: H[T] - H[OBS_T] after each env.step (the obs the policy acts on next).
  * sim_link: FlightRunner flight (fast pacing), t - (t_fw - boot offset) per tick, POLICY phase only; also the
    runner's own ``age`` (t - t_rx) and ``sample_age`` estimate.
  * hardware model: log timer phase vs the laptop loop is arbitrary (independent clocks) -> U[0, 10 ms], plus the
    wait for the drone's next radio transaction U[0, P] (P = 2/cap per drone, cap 400..600 tx/s), plus ~1 ms
    USB/air/cflib hop. (Analytical; the 400..600 tx/s figure is docs/deploy.md's unmeasured assumption.)
"""
import sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfsim import state as st
from cfsim.task import FlyToTask
from runtime.expert import PositionExpert


def pct(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return " ".join(f"p{q}={np.percentile(x, q)*1e3:5.1f}" for q in (5, 50, 95, 99)) + f"  mean={x.mean()*1e3:5.1f} ms"


def train_ages(n=512, seed=12345, steps=600):
    task = FlyToTask(n, seed=seed, auto_reset=False)
    ex = PositionExpert(n)
    log, tgt = task.reset(); ex.reset()
    ages, rx = [], []
    for k in range(steps):
        a = ex.act(log, tgt)
        log, tgt, fin, info = task.step(a)
        S = task.env.S
        m = ~task.done
        ages.append((S[m, st.T] - S[m, st.OBS_T]))
        rx.append((S[m, st.T] - S[m, st.OBS_RX]))
    return np.concatenate(ages), np.concatenate(rx)


def simlink_ages(seed=0, policy="expert"):
    from deploy.sim_link import SimWorld
    from deploy.runner import FlightRunner, load_flight
    from deploy.targets import preset
    w = SimWorld(n_drones=2, seed=seed, pacing="fast")
    pol = PositionExpert(2) if policy == "expert" else __import__("runtime.mlp", fromlist=["x"]).MLPPolicy.load(policy, 2)
    d = tempfile.mkdtemp()
    r = FlightRunner(w.links, pol, preset("step", 0.5, 2), clock=w.clock, takeoff_xy=w.takeoff_xy(), out_dir=d,
                     name="timing")
    res = r.run()
    A, M = load_flight(res.dir)
    pol_ph = A["phase"] == 2
    boot = np.array(w.boot_ms) * 1e-3
    true_age = A["t"][:, None] - (A["t_fw"] - boot[None, :])
    return true_age[pol_ph], A["age"][pol_ph], A["sample_age"][pol_ph]


def hw_model(cap, n=200000, rng=np.random.default_rng(0)):
    P = 2.0 / cap
    return rng.uniform(0, 0.010, n) + rng.uniform(0, P, n) + 0.001


if __name__ == "__main__":
    a, rx = train_ages()
    print("TRAINING (FlyToTask, drones_on_dongle=2, randomised):")
    print("  sample age  ", pct(a))
    print("  rx age      ", pct(rx))
    ta, age, sage = simlink_ages()
    print("SIM_LINK (fly --sim equivalent, expert, policy phase):")
    print("  true sample age", pct(ta))
    print("  runner age (t - t_rx)", pct(age))
    print("  runner sample_age estimate", pct(sage))
    for cap in (600, 500, 400):
        print(f"HARDWARE MODEL cap {cap} tx/s: sample age", pct(hw_model(cap)))
