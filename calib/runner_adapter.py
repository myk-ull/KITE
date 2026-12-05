"""FlightRunner output (deploy/runner.py: flight.npz + meta.json) -> calibration FlightLogs, one per drone.

Mapping (deploy/runner.py docstring is authoritative):
  t        <- t - t[0]                               (runner clock, policy steps AND takeoff/landing rows)
  cmd      <- cmd[:, i]                              (what send_setpoint actually sent; NaN = nothing sent)
  obs      <- log[:, i]                              (telemetry the policy saw)
  obs_t    <- t - sample_age[:, i]                   (estimated drone-side sample time, runner clock)
  phase    <- runner phases: idle -> ground, hl_takeoff -> takeoff, policy -> policy, hold_level/hl_land -> land,
              stopped/estopped/landed -> stopped
  inject   <- reconstructed from meta["calib"]["drones"][i]["events"] (k0 = index of the policy step = the k-th
              row on which the policy was consulted, i.e. any drone in the policy phase)
  extra    <- tel{i}_extra columns (meta["extra_log_vars"][i]) at tel{i}_t_fw mapped to the runner clock with
              the median offset (t - sample_age) - t_fw of the per-step rows
  meta     <- runner meta + meta["calib"]["drones"][i] (flight spec, events, measurements)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .flights import INJ_CODES
from .logio import PH_GROUND, PH_LAND, PH_POLICY, PH_STOPPED, PH_TAKEOFF, FlightLog

RUNNER_PHASE_MAP = {"idle": PH_GROUND, "hl_takeoff": PH_TAKEOFF, "policy": PH_POLICY, "hold_level": PH_LAND,
                    "hl_land": PH_LAND, "stopped": PH_STOPPED, "estopped": PH_STOPPED, "landed": PH_STOPPED}


def read_runner_dir(directory) -> list[FlightLog]:
    d = Path(directory)
    if not (d / "flight.npz").exists():
        raise FileNotFoundError(f"{d}: neither calib_log.npz nor flight.npz")
    with np.load(d / "flight.npz") as z:
        A = {k: z[k] for k in z.files}
    meta = json.loads((d / "meta.json").read_text())
    names = meta.get("phases", list(RUNNER_PHASE_MAP))
    pmap = np.array([RUNNER_PHASE_MAP.get(nm, PH_STOPPED) for nm in names])
    t = A["t"] - A["t"][0]
    T, n = A["phase"].shape
    any_policy = (A["phase"] == names.index("policy")).any(1) if "policy" in names else np.zeros(T, bool)
    policy_rows = np.flatnonzero(any_policy)
    cal = meta.get("calib", {})
    drones = cal.get("drones", [{}] * n)
    logs = []
    for i in range(n):
        di = drones[i] if i < len(drones) else {}
        sa = A.get("sample_age", A["age"])[:, i]
        obs_t = t - np.where(np.isfinite(sa), sa, 0.0)
        inject = np.zeros(T, int)
        for ev in di.get("events", []):
            if ev.get("status") not in ("done", "aborted") or ev.get("channel") not in INJ_CODES:
                continue
            k0 = int(ev["k0"])
            k1 = k0 + int(ev["nsteps"])
            if ev.get("status") == "aborted":
                k1 = k0 + int(ev.get("nsteps_done", ev["nsteps"]))
            rows = policy_rows[k0:min(k1, len(policy_rows))]
            inject[rows] = INJ_CODES[ev["channel"]]
        extra = {}
        cols = meta.get("extra_log_vars", [[]] * n)
        cols = cols[i] if i < len(cols) else []
        if cols and f"tel{i}_extra" in A and len(A[f"tel{i}_t_fw"]):
            ok = np.isfinite(A["t_fw"][:, i]) & np.isfinite(sa)
            off = float(np.median(A["t"][ok] - sa[ok] - A["t_fw"][ok, i])) if ok.any() else 0.0
            tt = A[f"tel{i}_t_fw"] + off - A["t"][0]
            for c, name in enumerate(cols):
                extra[name] = A[f"tel{i}_extra"][:, c]
                extra[f"{name}_t"] = tt
        link = (meta.get("links") or [{}] * n)[i] if i < len(meta.get("links") or []) else {}
        is_sim = bool((link.get("describe") or {}).get("sim")) or str(link.get("uri", "")).startswith("sim://")
        m = {k: v for k, v in meta.items() if k != "calib"}
        m.update({k: v for k, v in di.items()})
        m.setdefault("flight", di.get("flight", meta.get("name", "?")))
        m["dt"] = 1.0 / float(meta.get("rate_hz", 100.0))
        m["drone"] = i
        m["path"] = str(d)
        m["firmware"] = meta.get("firmware_expected", "2026.08")
        m.setdefault("calib", {"measured": di.get("measured", {})})
        # sim_link's acc.z is the raw specific force; the firmware's is lpf2p 30 Hz filtered
        m.setdefault("acc_lpf_hz", 0.0 if is_sim else 30.0)
        phase = pmap[A["phase"][:, i].astype(int)]
        logs.append(FlightLog(t=t, cmd=A["cmd"][:, i], obs=A["log"][:, i], obs_t=obs_t,
                              target=A["target"][:, i], phase=phase, inject=inject, meta=m, extra=extra))
    return logs
