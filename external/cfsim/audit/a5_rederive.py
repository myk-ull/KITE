"""Re-derive reported validation numbers with independent code; re-run ours fresh (no cache)."""
import json, subprocess, sys, tempfile
import numpy as np
OUT = "/Users/ezo/cfsim/compare/out"

def load(f):
    d = np.load(f, allow_pickle=False)
    return {k: np.asarray(d[k]) for k in d.files if k != "meta"}, json.loads(str(d["meta"]))

def qmul_conj_angle(qa, qb):
    dot = np.abs((qa * qb).sum(1)) / np.linalg.norm(qa, axis=1) / np.linalg.norm(qb, axis=1)
    return np.degrees(2 * np.arccos(np.clip(dot, -1, 1)))

def roll_deg(q):
    w, x, y, z = q.T
    return np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))

# fresh re-run of ours-fast for sp_roll_p10 and sp_yawrate_p60
for man in ("sp_roll_p10", "sp_yawrate_p60"):
    cmd = f"{OUT}/matched/ours-fast/{man}.cmd.npz"
    cached, meta = load(f"{OUT}/matched/ours-fast/{man}.npz")
    with tempfile.TemporaryDirectory() as td:
        o = f"{td}/o.npz"
        ov = json.dumps(meta["override"])
        r = subprocess.run([sys.executable, "-m", "cfsim.adapter", "--extras", "none", "--commands", cmd, "--out", o,
                            "--log-substeps", "--override", ov], capture_output=True, text=True, cwd="/Users/ezo/cfsim")
        assert r.returncode == 0, r.stderr
        fresh, _ = load(o)
    print(f"{man}: fresh vs cached ours-fast max|dpos| {np.abs(fresh['pos'] - cached['pos']).max():.2e}, "
          f"max|dquat| {np.abs(fresh['quat'] - cached['quat']).max():.2e}, n={len(fresh['t'])}")

# independent metrics
for man, ref in (("sp_roll_p10", "gpd-dmeas"), ("sp_roll_p10", "gpd-dyn"), ("sp_yawrate_p60", "gpd-dyn"), ("sp_yawrate_p60", "gpd-dmeas")):
    a, _ = load(f"{OUT}/matched/ours-fast/{man}.npz")
    b, _ = load(f"{OUT}/matched/{ref}/{man}.npz")
    print(f"  grid check {man} {ref}: len {len(a['t'])} vs {len(b['t'])}, t0 {a['t'][0]} {b['t'][0]}, dt {np.diff(a['t'][:3])} {np.diff(b['t'][:3])}, max|dt grid| {np.abs(a['t'][:len(b['t'])] - b['t'][:len(a['t'])]).max():.1e}")
    n = min(len(a["t"]), len(b["t"]))
    e = qmul_conj_angle(a["quat"][:n], b["quat"][:n])
    print(f"{man} ours-fast vs {ref}: att RMSE {np.sqrt((e**2).mean()):.3f} deg, max {e.max():.3f}")
    if man == "sp_roll_p10":
        for nm, d in (("ours-fast", a), (ref, b)):
            t = d["t"]; y = roll_deg(d["quat"]); m = (t >= 0.5) & (t <= 1.5)
            tt, yy = t[m] - 0.5, y[m]
            yf = yy[tt >= 0.8].mean()
            t10 = tt[np.argmax(yy >= 0.1 * yf)]; t90 = tt[np.argmax(yy >= 0.9 * yf)]
            print(f"   {nm}: final {yf:.3f} deg, rise10-90 ~{t90 - t10:.3f} s (1 ms grid), peak {yy.max():.3f}")
    else:
        for nm, d in (("ours-fast", a), (ref, b)):
            t = d["t"]; r = np.degrees(d["omega"][:, 2]); m = (t >= 0.5) & (t <= 2.0)
            print(f"   {nm}: r final {r[m][-100:].mean():.2f} deg/s, peak {r[m].min():.2f}")

# P3: hover thrust from native sp_hover (ours)
a, meta = load(f"{OUT}/native/ours/sp_hover.npz")
t = a["t"]; m = t >= 0.3
az = np.polyfit(t[m], a["vel"][m, 2], 1)[0]
print("P3 sp_hover native ours: az", az, "dz", a["pos"][-1, 2] - a["pos"][0, 2], "cmd thrust", np.unique(a["cmd"][:, 3]) if "cmd" in a else None)
