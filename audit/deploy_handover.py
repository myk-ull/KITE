"""audit-deploy: HL-takeoff -> policy handover transient in sim_link, across seeds, with randomisation.

    .venv/bin/python audit/deploy_handover.py [--seeds 30]

For each seed: SimWorld(2 drones, default CFEnv randomisation), FlightRunner fast pacing, flight_time 6 s, targets
'hover' at the given height. Records TRUE state every 10 ms (world.truth). Reports, over the first 2 s after the
handover: z dip/overshoot vs the target, max tilt, settling (|z_true - z_target| < 5 cm), safety events, final ok.
Variants:
  * onboard=default  : sim_link's HL hover = runtime.expert DEFAULT_GAINS (thrust_base 41000, anti-windup)
  * onboard=firmware : HL hover with the firmware's own gains (FIRMWARE_GAINS, thrust_base 36000) = closer to what the
                       real drone's HL commander produces before the handover
  * takeoff=policy   : the policy takes off from the floor (training distribution)
"""
import argparse, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from deploy.runner import FlightRunner, load_flight, POLICY
from deploy.sim_link import SimWorld
from deploy.targets import preset
from runtime.expert import PositionExpert, FIRMWARE_GAINS
from runtime.mlp import MLPPolicy


def fly(seed, policy, height, takeoff="hl", onboard="default", tko_h=None, flight_time=6.0):
    w = SimWorld(n_drones=2, seed=seed, pacing="fast")
    if onboard == "firmware":
        w.onboard = PositionExpert(w.n, hz=w.cmd_hz, firmware="2026.08", **{**FIRMWARE_GAINS, "yaw_target": np.zeros(w.n)})
    rec_t, rec_z, rec_tilt, rec_v = [], [], [], []
    orig = w.step

    def step():
        orig()
        tr = w.truth()
        rec_t.append(w.t); rec_z.append(tr["pos_takeoff"][:, 2].copy())
        r, p = tr["rpy"][:, 0], tr["rpy"][:, 1]
        rec_tilt.append(np.degrees(np.arccos(np.clip(np.cos(r) * np.cos(p), -1, 1))))
        rec_v.append(np.linalg.norm(tr["vel"], axis=1))
    w.step = step
    pol = PositionExpert(2) if policy == "expert" else MLPPolicy.load(policy, 2)
    d = tempfile.mkdtemp()
    r = FlightRunner(w.links, pol, preset("hover", height, 2), clock=w.clock, takeoff_xy=w.takeoff_xy(), out_dir=d,
                     takeoff=takeoff, takeoff_height=tko_h or height, flight_time_s=flight_time, name="ho")
    res = r.run()
    A, M = load_flight(res.dir)
    t = np.array(rec_t); z = np.array(rec_z); tilt = np.array(rec_tilt); v = np.array(rec_v)
    pol_rows = np.flatnonzero((A["phase"] == POLICY).any(1))
    if pol_rows.size == 0:                         # never handed over (e.g. a safety trigger during HL takeoff)
        return [dict(dip=np.nan, over=np.nan, tilt=np.nan, v0=np.nan, z0=np.nan, settle=np.inf, thr0=np.nan, vz_est=np.nan,
                     ev=[e_["kind"] + ":" + e_["reason"] for e_ in res.events if e_["kind"] != "info" and e_["drone"] == i],
                     ok=res.final_phase[i] == "landed", nopol=True) for i in range(2)]
    t_h = A["t"][pol_rows[0]]
    win = (t >= t_h) & (t < t_h + 2.0)
    out = []
    for i in range(2):
        e = z[win, i] - height
        settled = np.flatnonzero(np.abs(e) < 0.05)
        k0 = np.flatnonzero(A["phase"][:, i] == POLICY)[0]
        lg = A["log"][k0, i]
        out.append(dict(dip=-e.min(), over=e.max(), tilt=tilt[win, i].max(), v0=v[np.searchsorted(t, t_h), i],
                        z0=z[np.searchsorted(t, t_h), i] - height, settle=(settled[0] * 0.01 if settled.size else np.inf),
                        ev=[e_["kind"] for e_ in res.events if e_["kind"] != "info" and e_["drone"] == i],
                        ok=res.final_phase[i] == "landed", nopol=False, thr0=A["cmd"][k0, i, 3], vz_est=lg[5]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=30)
    a = ap.parse_args()
    S = "models/fly/student.npz"
    variants = [("student hl 0.4 onboard=default", S, 0.4, "hl", "default"),
                ("student hl 0.4 onboard=firmware", S, 0.4, "hl", "firmware"),
                ("student hl 0.3 onboard=firmware", S, 0.3, "hl", "firmware"),
                ("expert  hl 0.4 onboard=firmware", "expert", 0.4, "hl", "firmware"),
                ("expert  hl 0.3 onboard=firmware", "expert", 0.3, "hl", "firmware"),
                ("student policy-takeoff 0.4", S, 0.4, "policy", "default")]
    for name, pol, h, tk, ob in variants:
        rows = [r for s in range(a.seeds) for r in fly(1000 + s, pol, h, tk, ob)]
        g = lambda k: np.array([r[k] for r in rows], float)
        evs = [e for r in rows for e in r["ev"]]
        st = g("settle")
        nop = [r["ev"] for r in rows if r["nopol"]]
        if nop:
            print("   NO HANDOVER:", nop)
        print(f"{name:34s} n={len(rows)} handover |v| p50 {np.nanmedian(g('v0')):.3f} max {np.nanmax(g('v0')):.3f} "
              f"z-err0 p50 {np.nanmedian(g('z0')):+.3f} | dip p50 {np.nanmedian(g('dip')):.3f} max {np.nanmax(g('dip')):.3f} "
              f"over max {np.nanmax(g('over')):.3f} | tilt max {np.nanmax(g('tilt')):.1f} | settle p50 {np.median(st):.2f} "
              f"p95 {np.percentile(st, 95):.2f} | events {sorted(set(evs))} n={len(evs)} | landed {int(g('ok').sum())}/{len(rows)}"
              f" | first thrust p50 {np.nanmedian(g('thr0')):.0f}", flush=True)
