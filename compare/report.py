"""Compute metrics for every cached run and write docs/validation.md + PNG plots in docs/plots/.

Usage: /Users/ezo/cfsim/.venv/bin/python -m compare.report [--mode matched|native|both]
(normally called by compare.run_all after compare.run).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import manoeuvres as mv
from . import metrics as M
from .sims import FIRMWARE, MATCHED, FAST_TAU, REF_NAMES, SIMS, ROOT

OUT = Path(__file__).resolve().parent / "out"
DOCS = ROOT / "docs"
PLOTS = DOCS / "plots"
MODES = ("matched", "native")

# research expectations (docs/research.md section 1.4 table, 30.6 g, V_bat 3.8 V)
EXPECT_HOVER_U16 = 40985.0
EXPECT_HOVER_PWM_38 = 42601.0

# pass thresholds
P1_REL = 0.01          # open-loop: max error / excursion of the reference over the horizon
P2_RMSE_ATT = 2.0      # deg, closed loop attitude RMSE (geodesic) vs firmware-PID reference
P2_RISE_TOL = 0.20     # relative rise-time tolerance
P3_HOVER_TOL = 0.05    # C3 consistency check: hover thrust command vs research expectation (tautological)
OPEN_LOOP_REFS = ("crazyflow", "l2f")
FW_REF = "gpd-dyn"
FW_REF_DMEAS = "gpd-dmeas"   # same, pycffirmware patched to derivative-on-measurement (current firmware pid.c)

STYLE = {
    "ours": dict(color="k", lw=2.0, ls="-"),
    "ours-fast": dict(color="0.45", lw=1.6, ls="--"),
    "ours-gnd": dict(color="k", lw=1.6, ls=":"),
    "crazyflow": dict(color="tab:blue", lw=1.4, ls="-"),
    "crazyflow-id": dict(color="tab:cyan", lw=1.4, ls="--"),
    "gpd-pyb": dict(color="tab:red", lw=1.4, ls="-"),
    "gpd-dyn": dict(color="tab:orange", lw=1.4, ls="--"),
    "gpd-gnd": dict(color="tab:brown", lw=1.4, ls="-."),
    "gpd-dmeas": dict(color="tab:purple", lw=1.4, ls=":"),
    "l2f": dict(color="tab:green", lw=1.4, ls="-"),
    "l2f-paper": dict(color="tab:olive", lw=1.4, ls="--"),
}
SIM_ORDER = list(SIMS)


def _r(v, n=3):
    if v is None:
        return None
    if isinstance(v, float):
        return float(f"{v:.{n}g}") if v != 0 else 0.0
    return v


# ---------------------------------------------------------------------------------------------------------------
def collect(modes):
    mans = mv.all_manoeuvres()
    res = {}
    for mode in modes:
        res[mode] = {}
        for mname, man in mans.items():
            runs = {}
            for s in SIM_ORDER:
                f = OUT / mode / s / f"{mname}.npz"
                if f.exists() and (OUT / mode / s / f"{mname}.key").exists():
                    runs[s] = f
            if runs:
                res[mode][mname] = runs
    return mans, res


def horizon(man):
    if man.level == "motor" and not ({"hover", "ground"} & set(man.tags)):
        return 0.5
    return None


def _metrics_one(args):
    mode, mname, runs = args
    man = mv.all_manoeuvres()[mname]
    data = {s: M.load(f) for s, f in runs.items()}
    out = {"runs": {}, "pairs": {}}
    zf = 0.02 if "ground" in man.tags else None
    for s, d in data.items():
        rm = M.run_metrics(d, man)
        if "ground" in man.tags:
            rm.update(M.ground_metrics(d))
        if "hover" in man.tags and man.level == "setpoint":
            cmd = np.load(OUT / mode / s / f"{mname}.cmd.npz")["commands"]
            u = float(cmd[0, 3])
            g = float(d["meta"].get("g", 9.81) or 9.81)
            rm["hover_u16_cmd"] = u
            rm["hover_u16_est"] = u * g / (g + rm["hover_az"])
        rm["override"] = d["meta"].get("override")
        rm["wall"] = d["meta"].get("wall_time_s")
        out["runs"][s] = rm
    for a in data:
        for b in data:
            if a == b or b.startswith("ours"):
                continue
            out["pairs"][f"{a}|{b}"] = M.pair_metrics(data[a], data[b], t_end=horizon(man), z_floor=zf)
    return mode, mname, out


def compute_all(modes, workers=16):
    mans, res = collect(modes)
    jobs = [(mode, m, runs) for mode in res for m, runs in res[mode].items()]
    allm = {mode: {} for mode in modes}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for mode, mname, out in ex.map(_metrics_one, jobs):
            allm[mode][mname] = out
    return mans, res, allm


# ---------------------------------------------------------------------------------------------------------------
def _downsample(d, n=1500):
    k = max(1, len(d["t"]) // n)
    return {key: (v[::k] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(d["t"]) else v)
            for key, v in d.items()}


def _plot_overlay(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mode, mname, runs, desc = args
    fig, ax = plt.subplots(4, 3, figsize=(15, 11), sharex=True)
    labels = [("pos", 0, "x [m]"), ("pos", 1, "y [m]"), ("pos", 2, "z [m]"),
              ("rpy", 0, "roll [deg]"), ("rpy", 1, "pitch [deg] (+ = nose down)"), ("rpy", 2, "yaw [deg]"),
              ("omega", 0, "p [deg/s]"), ("omega", 1, "q [deg/s]"), ("omega", 2, "r [deg/s]"),
              ("motor_sum", 0, "total thrust [N]"), ("motor", 0, "M1 (FR) thrust [N]"),
              ("motor", 1, "M2 (BR) thrust [N]")]
    for s, f in runs.items():
        d = _downsample(M.load(f))
        for i, (k, j, lab) in enumerate(labels):
            a = ax.flat[i]
            if k == "motor_sum":
                y = d["motor"].sum(axis=1)
            else:
                y = d[k][:, j]
            if k in ("rpy", "omega"):
                y = np.degrees(y)
                if k == "rpy" and j == 2:
                    y = np.degrees(np.unwrap(np.radians(y)))
            a.plot(d["t"], y, label=s, **STYLE.get(s, {}))
            a.set_ylabel(lab, fontsize=8)
    for a in ax[-1]:
        a.set_xlabel("t [s]")
    for a in ax.flat:
        a.grid(alpha=0.3)
        a.tick_params(labelsize=7)
    ax[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"{mname} ({mode} params): {desc}", fontsize=10)
    fig.tight_layout()
    fig.savefig(PLOTS / f"{mode}_{mname}.png", dpi=72)
    plt.close(fig)
    return f"{mode}_{mname}.png"


def plot_steps(mans, res, mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [m for m in mans if mans[m].steps and mans[m].level == "setpoint" and m in res[mode]
             and mans[m].steps[0][0] != "az"]
    if not names:
        return None
    nc = 4
    nr = math.ceil(len(names) / nc)
    fig, ax = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.2 * nr), squeeze=False)
    for a, mname in zip(ax.flat, names):
        man = mans[mname]
        ch, t0, t1, target, _ = man.steps[0]
        for s, f in res[mode][mname].items():
            d = M.load(f)
            m = (d["t"] >= t0 - 0.1) & (d["t"] <= t1 + 0.3)
            a.plot(d["t"][m] - t0, M.channel(d, ch)[m], label=s, **STYLE.get(s, {}))
        a.axhline(target, color="0.6", lw=0.8, ls=":")
        a.set_title(f"{mname}: {ch}", fontsize=9)
        a.grid(alpha=0.3)
        a.tick_params(labelsize=7)
        a.set_xlabel("t - t_step [s]", fontsize=8)
    for a in ax.flat[len(names):]:
        a.axis("off")
    ax.flat[0].legend(fontsize=7)
    fig.suptitle(f"setpoint-level step responses ({mode} params); dotted = command (cflib units; "
                 "yawrate target is body r = -cmd)", fontsize=10)
    fig.tight_layout()
    fn = f"steps_{mode}.png"
    fig.savefig(PLOTS / fn, dpi=80)
    plt.close(fig)
    return fn


def plot_heatmaps(mans, allm, mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fns = []
    for level, ref, key, title, unit in (("setpoint", FW_REF, "rmse_att", "attitude RMSE vs gpd-dyn (firmware PID)",
                                          "deg"),
                                         ("motor", "crazyflow", "rel_att", "open-loop max attitude error / "
                                          "reference rotation, vs Crazyflow", "ratio")):
        mn = [m for m in mans if mans[m].level == level and m in allm[mode]]
        sims = [s for s in SIM_ORDER if any(f"{s}|{ref}" in allm[mode][m]["pairs"] for m in mn)]
        if not mn or not sims:
            continue
        A = np.full((len(sims), len(mn)), np.nan)
        for i, s in enumerate(sims):
            for j, m in enumerate(mn):
                p = allm[mode][m]["pairs"].get(f"{s}|{ref}")
                if p:
                    A[i, j] = p[key]
        fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(mn), 1.2 + 0.45 * len(sims)))
        Al = np.log10(np.clip(A, 1e-4, None))
        im = ax.imshow(Al, cmap="viridis_r" if False else "magma_r", aspect="auto",
                       vmin=-4, vmax=max(1.0, np.nanmax(Al)))
        for i in range(len(sims)):
            for j in range(len(mn)):
                if not np.isnan(A[i, j]):
                    ax.text(j, i, f"{A[i, j]:.2g}", ha="center", va="center", fontsize=6.5,
                            color="w" if Al[i, j] > -1 else "k")
        ax.set_xticks(range(len(mn)), mn, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(sims)), sims, fontsize=8)
        ax.set_title(f"{title} [{unit}] ({mode} params; colour = log10)", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        fn = f"heatmap_{mode}_{level}.png"
        fig.savefig(PLOTS / fn, dpi=90)
        plt.close(fig)
        fns.append(fn)
    return fns


def make_plots(mans, res, allm, modes, workers=16):
    PLOTS.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        for pat in (f"{mode}_*.png", f"steps_{mode}.png", f"heatmap_{mode}_*.png"):
            for f in PLOTS.glob(pat):
                f.unlink()
    jobs = [(mode, m, runs, mans[m].desc) for mode in modes for m, runs in res[mode].items()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_plot_overlay, jobs))
    extra = {}
    for mode in modes:
        extra[mode] = {"steps": plot_steps(mans, res, mode), "heat": plot_heatmaps(mans, allm, mode)}
    return extra


# ---------------------------------------------------------------------------------------------------------------
def _fmt(v, nd=3, pct=False):
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "PASS" if v else "**FAIL**"
    if isinstance(v, (int, float)):
        if isinstance(v, float) and math.isnan(v):
            return "–"
        if pct:
            return f"{100 * v:.2g} %" if abs(v) < 0.1 else f"{100 * v:.0f} %"
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.2e}"
        return f"{v:.{nd}g}"
    return str(v)


def table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "|".join("---" for _ in header) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(c) for c in r) + " |\n"
    return s


def criteria(mans, allm, cand_p1="ours", cand_p2="ours-fast"):
    """Evaluate pass criteria. Returns rows (criterion, manoeuvre, cand, ref, metric, value, thr, ok)."""
    rows = []
    mm = allm.get("matched", {})
    for mname, man in mans.items():
        if man.level != "motor" or mname not in mm:
            continue
        for ref in OPEN_LOOP_REFS:
            p = mm[mname]["pairs"].get(f"{cand_p1}|{ref}")
            if p is None:
                continue
            for key, lab in (("rel_pos", "max pos err / excursion"), ("rel_att", "max att err / rotation")):
                rows.append(("P1", mname, cand_p1, ref, lab, p[key], P1_REL, p[key] <= P1_REL))
    for mname, man in mans.items():
        if man.level != "setpoint" or mname not in mm or not ({"attitude_step", "yaw_step", "doublet", "random"}
                                                               & set(man.tags)):
            continue
        for crit, ref in (("P2", FW_REF), ("P2b", FW_REF_DMEAS)):
            p = mm[mname]["pairs"].get(f"{cand_p2}|{ref}")
            if p is None:
                continue
            rows.append((crit, mname, cand_p2, ref, "attitude RMSE [deg]", p["rmse_att"], P2_RMSE_ATT,
                         p["rmse_att"] < P2_RMSE_ATT))
            if man.steps and man.steps[0][0] != "az":
                rc_ = mm[mname]["runs"][cand_p2]["steps"][0].get("rise")
                rr = mm[mname]["runs"][ref]["steps"][0].get("rise")
                if rc_ is not None and rr:
                    rel = rc_ / rr - 1
                    rows.append((crit, mname, cand_p2, ref, f"rise time {rc_:.3f} vs {rr:.3f} s (rel. diff)", rel,
                                 P2_RISE_TOL, abs(rel) <= P2_RISE_TOL))
    nm = allm.get("native", {})
    if "sp_hover" in nm and cand_p1 in nm["sp_hover"]["runs"]:
        r = nm["sp_hover"]["runs"][cand_p1]
        rel = r["hover_u16_est"] / EXPECT_HOVER_U16 - 1
        rows.append(("C3", "sp_hover", cand_p1, "research §1.4", f"hover thrust cmd {r['hover_u16_est']:.0f} vs "
                     f"{EXPECT_HOVER_U16:.0f} (rel. diff)", rel, P3_HOVER_TOL, abs(rel) <= P3_HOVER_TOL))
    return rows


def crit_table(rows, show_all=True):
    out = []
    for c, m, a, b, lab, v, thr, ok in rows:
        thr_s = (f"≤ {thr * 100:.0f} %" if c in ("P1",) else f"< {thr}°" if "RMSE" in lab else f"±{thr * 100:.0f} %")
        val = _fmt(v, pct=True) if c in ("P1", "C3") or "rise" in lab else f"{v:.2f}"
        out.append((c, m, f"{a} vs {b}", lab, val, thr_s, _fmt(bool(ok))))
    return table(["crit", "manoeuvre", "pair", "metric", "value", "threshold", "result"], out)


def crit_summary(rows):
    by = {}
    for c, *_, ok in rows:
        n, k = by.get(c, (0, 0))
        by[c] = (n + 1, k + int(bool(ok)))
    order = sorted(by, key=lambda c: (c.startswith("C"), c))          # validation criteria first, C3 last
    return ", ".join(f"{c}: {by[c][1]}/{by[c][0]} pass" + (" (consistency check, not validation)" if c == "C3" else "")
                     for c in order) or "no rows"


def step_table(mans, allm, mode, sims=None):
    rows = []
    for mname, man in mans.items():
        if mname not in allm[mode] or not man.steps:
            continue
        for s, r in allm[mode][mname]["runs"].items():
            if sims and s not in sims:
                continue
            az = [st.get("az") for st in r["steps"] if st["channel"] == "az"]
            sts = [st for st in r["steps"] if st["channel"] != "az"] or [None]
            for st in sts:
                if st is None:
                    rows.append((mname, s, "–", "–", "–", "–", "–", "–", _fmt(az[0] if az else None)))
                    continue
                rows.append((mname, s, st["channel"], _fmt(st.get("target")), _fmt(st.get("final")),
                             _fmt(st.get("rise")), _fmt(st.get("overshoot_pct"), 2), _fmt(st.get("settling")),
                             _fmt(az[0] if az else None)))
    return table(["manoeuvre", "sim", "channel", "target", "end-of-hold value", "rise 10–90 % [s]", "overshoot [%]",
                  "settling 2 % [s]", "mean a_z in step [m/s²]"], rows)


def pair_table(mans, allm, mode, level, ref, keys):
    rows = []
    for mname, man in mans.items():
        if man.level != level or mname not in allm[mode]:
            continue
        for k, p in allm[mode][mname]["pairs"].items():
            a, b = k.split("|")
            if b != ref:
                continue
            row = [mname, a]
            for key, kind in keys:
                v = p.get(key)
                row.append(_fmt(v, pct=(kind == "pct")))
            rows.append(row)
    return rows


def pairwise_matrix(mans, allm, mode, level, key, sims):
    """mean over manoeuvres of pair metric (rows a, cols b)."""
    A = {}
    for a in sims:
        for b in sims:
            vals = [allm[mode][m]["pairs"][f"{a}|{b}"][key] for m in allm[mode]
                    if mans[m].level == level and "ground" not in mans[m].tags and f"{a}|{b}" in allm[mode][m]["pairs"]]
            A[(a, b)] = float(np.median(vals)) if vals else None
    return A


def overrides_table(allm):
    rows = []
    mm = allm.get("matched", {})
    seen = set()
    for mname, d in mm.items():
        for s, r in d["runs"].items():
            if s in seen or r.get("override") is None:
                continue
            seen.add(s)
            ov = r["override"] or {}
            honoured = sorted(k for k in ov if not k.startswith("_"))
            ignored = sorted(k[len("_ignored_"):] if k.startswith("_ignored_") else k for k in ov if k.startswith("_"))
            rows.append((s, ", ".join(honoured) or "–", ", ".join(ignored) or "–"))
    return table(["sim", "override keys honoured", "ignored (reason in output meta)"], rows)


def write_report(mans, res, allm, modes, plots, runtime_s=None, provisional=True):
    have_ours = any("ours" in allm[m].get("sp_hover", {}).get("runs", {}) or
                    "ours" in allm[m].get("m_hover", {}).get("runs", {}) for m in modes)
    L = []
    L.append("# cfsim validation against proven simulators\n")
    L.append(f"Generated by `/Users/ezo/cfsim/.venv/bin/python -m compare.run_all` on {time.strftime('%Y-%m-%d %H:%M')}"
             + (f" (total wall-clock {runtime_s:.0f} s incl. sim runs, metrics and plots)" if runtime_s else "")
             + ". Harness: `compare/` (manoeuvres.py, "
             "run.py, metrics.py, report.py, sims.py). Raw trajectories: `compare/out/<mode>/<sim>/<manoeuvre>.npz` "
             "(+ `.cmd.npz` command files); metrics: `compare/out/metrics.json`.\n")
    if not have_ours:
        L.append("> **PROVISIONAL — cfsim (`cfsim/adapter.py`) was not available when this report was generated.** "
                 "Everything below compares the reference simulators with each other; the pass criteria are applied "
                 "to reference pairs to show how discriminating they are. Re-run `python -m compare.run_all` once the "
                 "adapter exists.\n")

    L.append("## 1. Pass criteria (stated up front)\n")
    L.append(f"""All comparisons run identical command files (cflib-caller setpoints `send_setpoint(roll, pitch, yawrate,
thrust)` at 100 Hz, or per-motor thrust in N at 200 Hz) through every adapter as separate processes and log every
1 ms physics step. Our sim runs with `--extras none` (no sensor noise, estimator error, drafts, radio delay, battery sag
or ground effect; V_bat fixed 3.8 V) unless stated; body drag and rotor inertia are physics and stay on in native mode
(as in Crazyflow) but are set to 0 by the matched override (`drag_lin = 0`, `prop_inertia = 0`). ours-gnd adds only
`--extras '{{"ground_effect": true}}'`.

| id | what | candidate vs reference | mode | criterion |
|---|---|---|---|---|
| **P1** | open-loop rigid-body + motor physics | ours vs Crazyflow and vs L2F (motor level: hover 2 s, thrust steps, roll/pitch/yaw pulses, single motor, random ±12 %, vertical descent; 0.5 s horizon for the attitude-changing ones) | matched | max position error ≤ {P1_REL * 100:.0f} % of the reference's excursion (from constant-velocity extrapolation, floor 1 cm) **and** max attitude error ≤ {P1_REL * 100:.0f} % of the reference's rotation (floor 1°) |
| **P2** | closed-loop stabiliser (firmware PID port) | ours-fast (matched params, motor τ = {FAST_TAU} s) vs gpd-dyn + pycffirmware `controllerPid` (setpoint level: roll ±10/±20°, pitch ±10°, yaw rate ±60°/s, doublets, random) | matched | attitude RMSE (geodesic) < {P2_RMSE_ATT}° over the manoeuvre **and** step rise time (10–90 %) within ±{P2_RISE_TOL * 100:.0f} % |
| **P2b** | same, against the firmware PID with *current* derivative semantics | ours-fast vs gpd-dmeas (= gpd-dyn with pycffirmware's `pid.c` patched to derivative-on-measurement, as current firmware) | matched | as P2 |
| **C3** (consistency check, **not** validation; formerly "P3") | thrust chain (u16 → compensation → plant) is internally consistent | ours native: thrust command that hovers (from measured vertical acceleration at the nominal command) | native | within ±{P3_HOVER_TOL * 100:.0f} % of research §1.4: {EXPECT_HOVER_U16:.0f} (30.6 g; PWM ≈ {EXPECT_HOVER_PWM_38:.0f} at 3.8 V). **Tautological**: the plant cubic and the firmware's inverse cubic are the same constants at the same V_bat, so cfsim hovers at m·g/4/THRUST_MAX·65535 by construction; it can only catch a broken implementation, not a wrong thrust model |
| info | realism of the closed-loop response | ours (τ = 0.07 s) vs Crazyflow `so_rpy_rotor_drag` (identified on real Crazyflies) and vs gpd-dyn | native | reported, not pass/fail |
| info | ground effect | ours-gnd vs gpd-gnd (PYB_GND) | both | reported, not pass/fail (models differ by design: ρ = 4 vs ≈ 11.4) |

**Why these thresholds.**
- *P1 1 %*: with matched parameters, Crazyflow and L2F (independent code bases: JAX/RK4 and C++/RK4) agree to
  ~1e-4 relative (table §3.1), so a correct rigid-body + first-order-motor implementation should be ≤ 1 %. 1 % is
  still far below the effects we want to catch: wrong lever arm (0.028 vs 0.0325 m → 16 %), inertia (±25 %),
  yaw coefficient (×3.6 in gpd), a sign error (≥ 200 %) or instant vs lagged motors (gpd: 20–60 %). Normalising by the
  reference's own excursion keeps the criterion meaningful for both tiny (hover) and large (aggressive) motions.
  gym-pybullet-drones is *not* a P1 reference: it has no motor lag and its PYB mode cannot take our arm length.
- *P2*: gpd + pycffirmware runs the real firmware `controllerPid` C code (2021 fork, gains identical to current
  CF2 defaults; our adapter feeds the 80 Hz gyro LPF correctly — the swapped gyro/acc cutoffs of the removed gpd
  `CFAviary` are *not* reproduced). gpd has instant motors, so the controller-implementation check uses `ours-fast`
  (motor τ → {FAST_TAU} s) to compare like with like; `ours` with its 0.07 s motor lag is reported against the same
  reference for information. 2° RMSE is ~10–20 % of the step amplitudes and well below the 10° divergence
  threshold; 20 % rise time is the tolerance proposed in plan.md and is wider than the 1 ms timing resolution
  (rise times are 0.1–0.4 s). gpd-dyn (explicit Euler, honours `arm_xy`) is used rather than gpd-pyb (arm fixed
  at 0.028 m) — gpd-pyb vs gpd-dyn is shown as a consistency row.
- *C3*: 5 % of hover thrust is the spread of hover PWM logged on real flights for a given battery state (research
  §1.4 gives the expectation; logged PWM 40–51 k over a flight). It is a consistency check only (see above and §1.1).

**Which reference is authoritative for what.**
| reference | authoritative for | not authoritative for |
|---|---|---|
| gpd + pycffirmware (`gpd-dyn`, `gpd-pyb`) | firmware PID controller C code (`controllerPid`: attitude + rate PID, 500 Hz, int16 saturation) and the gyro `lpf2p` filter — nothing else | the legacy setpoint decode, mixer, battery compensation and thrust cap in this adapter are **Python re-implementations by this project** (common-mode with cfsim, see §1.1); physics: instant motors, km/kf 3.6× too large natively, g = 9.8, PYB arm 0.028 m; firmware fork is ~2021 (no yawMaxDelta, no supervisor) and gets ground-truth state |
| `gpd-dmeas` (diagnostic) | same code with one documented patch (`refs/gpd/pycffirmware_dmeas/src/modules/src/pid.c`): PID derivative on measurement (±180° wrap) as in current firmware `pid.c`, instead of the 2021 fork's derivative on error | it is our patch of a reference, so it is reported as P2b next to the unmodified P2 |
| Crazyflow `first_principles` (`crazyflow`) | identified/measured 2.1+ physics (P250 props: thrust/torque curves, rotor dynamics, drag, prop inertia) | setpoint-level response: its attitude controller is Mellinger, **not** the firmware PID |
| Crazyflow `so_rpy_rotor_drag` (`crazyflow-id`) | closed-loop roll/pitch response *measured on real Crazyflies* (2nd-order fit) | yaw: the fitted yaw model has DC gain 1.77 (502.6/284.3) so it cannot track an integrated yaw-rate setpoint; hover thrust (cmd_f_coef 0.99) |
| L2F (`l2f`, `l2f-paper`) | independent rigid-body + asymmetric motor-lag integrator (motor level only) | parameters (pip default internally inconsistent: hover throttle 0.726 vs 0.806); no controller, floor, drag |
""")

    L.append(_SCOPE)
    rows = criteria(mans, allm)
    L.append("## 2. Results: pass/fail\n")
    if rows:
        L.append(f"Summary: {crit_summary(rows)}.\n")
        L.append(crit_table(rows))
    else:
        L.append("No candidate (cfsim) results yet.\n")
    if have_ours:
        L.append(_ANALYSIS)
    # reference consistency: same criteria applied between references
    L.append("\n### 2.1 Same criteria applied between references (how tight is each criterion?)\n")
    ref_rows = []
    for a, b in (("l2f", "crazyflow"), ("l2f-paper", "crazyflow"), ("gpd-dyn", "crazyflow")):
        ref_rows += [r for r in criteria(mans, allm, cand_p1=a) if r[0] == "P1" and r[3] == b]
    for a in ("gpd-pyb", "crazyflow"):
        ref_rows += [r for r in criteria(mans, allm, cand_p2=a) if r[0] == "P2"]
    if ref_rows:
        L.append(f"Summary: " + "; ".join(
            f"{a} vs {b}: {sum(1 for r in ref_rows if r[2] == a and r[3] == b and r[7])}/"
            f"{sum(1 for r in ref_rows if r[2] == a and r[3] == b)}"
            for a, b in dict.fromkeys((r[2], r[3]) for r in ref_rows)) + " pass.\n")
        L.append("<details><summary>rows</summary>\n\n" + crit_table(ref_rows) + "\n</details>\n")

    # ---- matched mode details
    for mode in modes:
        if mode not in allm or not allm[mode]:
            continue
        L.append(f"\n## {3 if mode == 'matched' else 4}. Mode {'A — matched parameters' if mode == 'matched' else 'B — each sim with its native Crazyflie parameters'}\n")
        if mode == "matched":
            L.append("Override passed to every sim (`--override`): `" + json.dumps(MATCHED) + "` (ours nominal, "
                     "research §9; drag and prop inertia 0 because gpd/L2F cannot model them; single motor τ = 0.07 s). "
                     "Commands are identical for all sims.\n\n" + overrides_table(allm) + "\n")
        else:
            L.append("No override. Commands are scaled to each sim's own hover (motor level: m·g/4 per motor; "
                     f"setpoint level: u16 = m·g/4/0.12 N·65535, the battery-compensated map of firmware {FIRMWARE}), so "
                     "every sim starts the same manoeuvre from its own hover. Native masses / g: "
                     + ", ".join(f"{k.split('/')[1]} {v.get('mass')} kg / {v.get('g')}"
                                 for k, v in _params().items() if k.startswith("native/")) + ".\n")
        sec = 3 if mode == "matched" else 4
        L.append(f"\n### {sec}.0 Pairwise disagreement matrix (median over manoeuvres; row = candidate, col = reference)\n")
        for level, key, lab, pct in (("motor", "rel_att", "open-loop max attitude error / reference rotation "
                                      "(0.5 s horizon)", True),
                                     ("motor", "rel_pos", "open-loop max position error / reference excursion", True),
                                     ("setpoint", "rmse_att", "closed-loop attitude RMSE [deg]", False)):
            sims = [s_ for s_ in SIM_ORDER if any(s_ in allm[mode][m]["runs"] for m in allm[mode]
                                                  if mans[m].level == level and "ground" not in mans[m].tags)]
            refs = [s_ for s_ in sims if not s_.startswith("ours")]
            A = pairwise_matrix(mans, allm, mode, level, key, sims)
            rows_ = [[a] + [("—" if a == b else _fmt(A.get((a, b)), pct=pct)) for b in refs] for a in sims]
            L.append(f"*{level} level — {lab}*\n\n" + table(["cand \\ ref"] + refs, rows_) + "\n")
        L.append(f"\n### {sec}.1 Open loop (motor level) vs Crazyflow\n")
        L.append("Normalised errors as in P1; RMSE over the horizon (0.5 s, hover/descent full length); divergence = "
                 "first time |Δpos| > 0.1 m / attitude error > 10°.\n")
        prow = pair_table(mans, allm, mode, "motor", "crazyflow",
                          [("rel_pos", "pct"), ("rel_att", "pct"), ("rmse_pos", ""), ("rmse_att", ""),
                           ("rmse_omega", ""), ("div_att", "")])
        L.append(table(["manoeuvre", "sim", "max Δpos / excursion", "max Δatt / rotation", "RMSE pos [m]",
                        "RMSE att [deg]", "RMSE rates [deg/s]", "t_div att [s]"], prow))
        L.append(f"\n### {sec}.2 Closed loop (setpoint level) vs gpd-dyn + firmware PID\n")
        prow = pair_table(mans, allm, mode, "setpoint", FW_REF,
                          [("rmse_att", ""), ("rmse_roll", ""), ("rmse_pitch", ""), ("rmse_yaw", ""),
                           ("rmse_omega", ""), ("rmse_pos", ""), ("div_pos", ""), ("div_att", "")])
        L.append(table(["manoeuvre", "sim", "RMSE att [deg]", "roll", "pitch", "yaw", "RMSE rates [deg/s]",
                        "RMSE pos [m]", "t_div pos [s]", "t_div att [s]"], prow))
        L.append(f"\n### {sec}.3 Step responses (all sims)\n")
        L.append("`end-of-hold value` = mean over the last 20 % of the step hold (1 s for roll/pitch, 1.5 s for yaw "
                 "rate) — the firmware attitude PI has a slow mode (≈1.8 s) so this is not a true steady state. "
                 "Yaw-rate target is body r = −cmd (cflib +yawrate = clockwise). Motor-level `motor_sum` is total "
                 "thrust relative to hover (motor-lag check).\n")
        L.append(step_table(mans, allm, mode))
        if "sp_hover" in allm[mode]:
            L.append(f"\n### {sec}.4 Hover\n")
            rr = []
            for s, r in allm[mode]["sp_hover"]["runs"].items():
                rr.append((s, _fmt(r.get("hover_u16_cmd"), 5), _fmt(r.get("hover_u16_est"), 5),
                           _fmt(r.get("hover_az")), _fmt(r.get("hover_dz")), _fmt(r.get("hover_pwm_mean"), 5),
                           _fmt(r.get("hover_motor_N"))))
            L.append(table(["sim", "u16 commanded", "u16 that hovers (est.)", "mean a_z [m/s²]", "Δz in 3 s [m]",
                            "mean PWM", "mean motor thrust [N]"], rr))
        g = [m for m in ("sp_ground", "m_ground") if m in allm[mode]]
        if g:
            L.append(f"\n### {sec}.5 Ground-effect descent\n")
            L.append("From rest at 0.3 m with thrust 0.94/1.0/1.06/1.0 × hover: without ground effect the drone "
                     "stops at ≈0.065 m CoM height; ground effect adds lift and makes it climb again.\n")
            rr = []
            for m in g:
                for s, r in allm[mode][m]["runs"].items():
                    rr.append((m, s, _fmt(r.get("z_min")), _fmt(r.get("t_zmin")), _fmt(r.get("z_end")),
                               _fmt(r.get("vz_end"))))
            L.append(table(["manoeuvre", "sim", "z_min [m]", "t(z_min) [s]", "z_end [m]", "vz_end [m/s]"], rr))
        L.append(f"\n### {sec}.6 Plots\n")
        p = plots.get(mode) or {"steps": f"steps_{mode}.png" if (PLOTS / f"steps_{mode}.png").exists() else None,
                                "heat": sorted(f.name for f in PLOTS.glob(f"heatmap_{mode}_*.png"))}
        if p.get("steps"):
            L.append(f"![steps](plots/{p['steps']})\n")
        for fn in p.get("heat") or []:
            L.append(f"![heatmap](plots/{fn})\n")
        L.append("Overlays (pos, rpy, body rates, thrust) per manoeuvre: " + ", ".join(
            f"[{m}](plots/{mode}_{m}.png)" for m in allm[mode]) + "\n")
    L.append(_DISAGREEMENTS)
    L.append("\n## Reproduce\n```\n/Users/ezo/cfsim/.venv/bin/python -m compare.run_all            # everything, "
             "both modes (cached runs skipped)\n/Users/ezo/cfsim/.venv/bin/python -m compare.run_all --force "
             "--sims ours ours-fast --mode matched\n/Users/ezo/cfsim/refs/smoke_test.sh                            "
             "# reference adapters + sign conventions\n```\n")
    DOCS.mkdir(exist_ok=True)
    (DOCS / "validation.md").write_text("\n".join(L))


def _params():
    f = OUT / "params.json"
    return json.loads(f.read_text()) if f.exists() else {}



_SCOPE = f"""
### 1.1 What is validated against what (read this before trusting a PASS)

All setpoint-level adapters (ours, gpd, Crazyflow) run with `--firmware {FIRMWARE}` (`compare/sims.py` FIRMWARE): the
RPYT thrust limits and battery-compensation constants of that crazyflie-firmware version (cfsim default; latest
release, 2026-08-20). Only two stages of the stabiliser are checked against **real firmware C code**; the rest is
cross-checked against **our own team's Python re-implementations** (`refs/refcommon.py`, `refs/gpd/run.py`), which
share every constant and every reading of the firmware source with cfsim, so a misreading would pass on both sides
(this is how the wrong RPYT thrust limits passed every earlier run, docs/audit.md MAJOR-1/2).

| pipeline stage | checked against | independent of cfsim? |
|---|---|---|
| gyro 2-pole LPF (`lpf2p`, 80 Hz) | pycffirmware `lpf2pApply` (firmware C) in the gpd adapter, P2/P2b | **yes** — real firmware code |
| `controllerPid` (attitude + rate PID, 500 Hz, int16 saturation, yaw-rate integration) | pycffirmware `controllerPid` (firmware C, 2021 fork; P2b uses the one-line D-on-measurement patch), P2/P2b | **yes** — real firmware code |
| RPYT setpoint decode (MIN_THRUST, thrust cap, thrust lock, pitch/yaw-rate signs) | Python copy in `refs/refcommon.py` + `refs/gpd/run.py` (`_setpoint`); constants read from firmware source per version | **no** — same team, same reading; sign conventions additionally confirmed by Crazyflow/gpd physics in `refs/smoke_test.sh` |
| legacy mixer (int16 r/2, p/2) + battery compensation (Vbat LPF, Cardano inverse) + thrust cap | Python copy in `refs/gpd/run.py` (`_power_distribution`) | **no** — common-mode |
| supervisor (watchdog 0.5 s / 2 s, tumble, isFlying/Landed) | not in any reference (unit tests against the source only) | **no** |
| plant thrust (u16 → N at hover) — C3 | same Bitcraze cubic on both sides | **no** — tautological (consistency check only) |
| rigid body + first-order motors — P1 | Crazyflow (JAX, RK4) and L2F (C++, RK4) | **yes** |
| estimator, radio, battery, drafts | model choices from research.md; regression tests only | **no** |

pycffirmware (2021 fork) exposes only the controllers, `lpf2p` and the high-level commander — no
`crtpCommanderRpytDecodeSetpoint`, `powerDistribution` or `motorsCompensateBatteryVoltage` (checked with
`dir(pycffirmware)`), and its 2021 mixer predates the 2.1+ thrust cubic anyway. Validating those stages properly needs a
Python build of the *current* firmware's `crtp_commander_rpyt.c`, `power_distribution_quadrotor.c`, `motors.c` and
`supervisor.c` (open; docs/audit.md "Resolution").
"""

_ANALYSIS = """
### Analysis of the failures (impl-compare 2026-12-04, updated by fix-audit)

- **P2 yaw-rate steps and random sequence vs unmodified gpd-dyn (RMSE 2.1–2.8°, the only P2 failures).** Cause:
  pycffirmware is a 2021 firmware fork whose `pidUpdate` differentiates the **error**; current firmware (and
  cfsim) differentiates the **measurement** (research §2.4). With the yaw attitude kd = 0.35, an integrated yaw-rate
  setpoint ramp of 60°/s adds a constant 0.35·60 = 21°/s feed-forward to the yaw-rate demand in the old code only,
  so gpd turns faster at first. Confirmed by `gpd-dmeas` (one-line patch of the same C code to
  derivative-on-measurement): ours-fast vs gpd-dmeas is 0.002° RMSE on the yaw-rate steps, 0.01° on the random
  sequence and ≤ 0.002° on roll/pitch steps (P2b all pass), and gpd-dmeas vs gpd-dyn reproduces the 2.1° / 2.8°.
  Our firmware port therefore matches the firmware C code to numerical precision; the residual is a firmware-version
  difference in the reference, so we do **not** change cfsim to match the 2021 fork.
- **P1 `m_aggressive`** used to fail on position (1.6 % vs Crazyflow, 1.9 % vs L2F, limit 1 %): cfsim's
  first-order semi-implicit Euler led the RK4 references by about one step (0.21 mm / 0.07° in 0.5 s). After the
  audit fix (docs/audit.md MINOR-8: trapezoidal position, explicit-midpoint body rates, step-average rate in the
  quaternion update — second order, ~10 % slower) all P1 rows pass; see the table above for the current values.
  P2b roll/pitch RMSE rose from ~0.001° to ~0.01° because gpd-dyn integrates with explicit Euler (an O(dt)
  difference, still 200× below the threshold).
- **ours (motor τ 0.07 s) vs gpd** is informational: motor lag barely changes roll/pitch steps (rise 0.321 vs
  0.324 s for ours-fast) because the attitude PI loop dominates, but slows yaw-rate rise (0.45 vs 0.40 s).
- **Realism (native):** the identified real-flight model `crazyflow-id` rises 3× faster on roll/pitch (0.10 vs
  0.32 s) but settles at 82 % of the command, whereas the firmware PID fed ground-truth state (ours, gpd) is slower
  and slightly overshoots (10.6° after 1 s). Without our own flight logs we cannot tell which is closer to a real
  2.1+; this is the most important open question for sim-to-real and should be checked against real `stabilizer`
  logs (`send_setpoint` roll steps) once hardware is available.
- **Ground effect:** ours-gnd (ρ = 4) lifts the drone from ≈0.06 m to 0.28 m in 3 s; gpd-gnd (ρ ≈ 11.4) to 0.52 m.
  Different by design (literature ρ 2–11); no reference is authoritative here.
"""

_DISAGREEMENTS = """
## 5. Where the references disagree with each other (and why)

- **Motor dynamics** dominate open-loop differences: gpd has none (instant RPM), Crazyflow a rotor-speed ODE
  (τ ≈ 0.11 s at hover), L2F pip 0.055 s up / 0.25 s down, L2F paper 0.15 s. With a matched first-order τ,
  Crazyflow and L2F become identical (≈1e-4) and gpd-dyn differs by 20–60 % on 0.5 s pulses purely because its
  motors are instant — so gpd is excluded from P1.
- **Lever arm / inertia / yaw coefficient** (native mode): L2F-paper's tiny inertia (3.85e-6) gives ~3× the roll
  acceleration of Crazyflow for the same differential thrust; gpd's km/kf = 0.0251 m (vs 0.0070 in the firmware and
  Crazyflow) gives ~3.6× the yaw torque; gpd-PYB cannot take our 0.0325 m arm (fixed 0.028 m in the URDF).
- **Closed-loop attitude**: the firmware PID (gpd) and Crazyflow's Mellinger controller differ in shape — the
  firmware attitude PI has a slow closed-loop pole (≈ −0.55 rad/s, almost cancelled by the PI zero at −0.5) that
  leaves a few-% overshoot tail for seconds (roll 10° → 10.6° after 1 s), while Mellinger converges without it.
  The identified real-flight model (`crazyflow-id`) is faster (rise ≈ 0.1 s) but reaches only ≈ 82 % of the
  commanded angle (DC gain 263/319) — a fitted-model artefact or real effect we cannot separate without flight
  logs; treat its yaw channel as invalid (DC gain 1.77 on an angle model).
- **Yaw rate**: Crazyflow (Mellinger, yaw angle tracking of the integrated setpoint) overshoots a ±60°/s step by
  ~15–30 %; the firmware PID (gpd) rises slowly (~0.4 s) without overshoot. The 2021 pycffirmware differentiates the
  PID *error* (current firmware: the *measurement*), which with yaw kd = 0.35 adds a ~21°/s feed-forward during a
  60°/s ramp (see gpd-dmeas). Matched km/kf removes gpd's native
  yaw-authority excess but not the controller difference.
- **Hover thrust**: all sims hover at the battery-compensated linear map except `crazyflow-id` (cmd_f_coef 0.99 +
  drag → sinks ≈ 0.25 m in 3 s) — expected from an identified model.
- **Ground effect**: only gpd (PYB_GND, coefficient 11.37 ⇒ ρ ≈ 11.4) models it among the references; ours uses
  ρ = 4 (research §1.8: literature 2–11). They will disagree by design; gpd climbs out of the 0.065 m hover strongly.
- **Floor**: gpd-dyn and L2F have no floor; Crazyflow clips z ≥ −1 mm; gpd-pyb has contact. Ground-descent pair
  metrics are evaluated only while both sims are above 2 cm.
"""


def main(modes=MODES, t_start=None, plots=True, workers=16, log=print):
    t0 = time.time()
    mans, res, allm = compute_all(modes, workers)
    (OUT / "metrics.json").write_text(json.dumps(allm, indent=1, default=lambda o: o if not isinstance(
        o, np.generic) else o.item()))
    log(f"  metrics in {time.time() - t0:.1f} s")
    t1 = time.time()
    pl = make_plots(mans, res, allm, modes, workers) if plots else {}
    log(f"  plots in {time.time() - t1:.1f} s")
    write_report(mans, res, allm, modes, pl, (time.time() - t_start) if t_start else None)
    return mans, allm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["matched", "native", "both"], default="both")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    main(MODES if a.mode == "both" else (a.mode,), plots=not a.no_plots)
