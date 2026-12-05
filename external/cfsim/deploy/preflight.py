"""Preflight: connect to each drone, read and verify everything the policy depends on, exit non-zero on failure.

    .venv/bin/python -m deploy.preflight --uris radio://0/80/2M/E7E7E7E701 radio://0/80/2M/E7E7E7E702
    .venv/bin/python -m deploy.preflight --sim                      # same checks against sim_link

Checks (``evaluate``; each reading comes from cflib params/logs on hardware, cfsim settings in sim):
  firmware tag (CRTP platform VERSION_GET_FIRMWARE) maps to the policy's training firmware (default 2026.08);
  firmware.modified == 0 (warn); deck.bcFlow2 == 1 (Flow deck v2 detected AND sensor init ok, flowdeck_v1v2.c
  L222-228, L334); stabilizer.estimator == 2 (Kalman; the param reads back the active estimator, stabilizer.c
  L186/L229-233 -- the Flow deck forces Kalman, flowdeck_v1v2.c L251); stabilizer.controller == 1 (PID, the
  controller cfsim ports and the expert copies); pm.state == 0 (on battery: 1 charging / 2 charged = USB power,
  3 low power, pm.h L36-43); vbat at rest >= min_vbat_rest (3.8 V default); supervisor.info: not locked
  (bit 6), crashed (7), tumbled (5) (supervisor.c L709-723); telemetry rate >= 90 % of the log rate; link
  latency p95 of the pings answered inside the 1 s window <= 15 ms (warn above 8 ms); the volatile commander
  modes ``flightmode.*`` and ``motorPowerSet.enable`` at their defaults (crtp_commander_rpyt.c L71-80, motors.c
  L58); attitude/rate PID gains at the 2026.08 defaults (persistent or volatile overrides change the closed loop the
  policy was trained on); sample age (as the runner sees it, every link streaming) p95 <= 40 ms (backlog), warn if
  p50 > 20 ms (the student is 3-5x more delay-sensitive than the expert: fly the expert, docs/deploy.md §5).

All links are connected BEFORE any is measured, so each drone's rate/latency/age is measured with the other
drone's traffic on the shared Crazyradio (audit-deploy m3).
"""
from __future__ import annotations

import argparse
import json
import sys

from cfsim.deploy import sim_firmware_for_tag

from .link import Check

SUP_BITS = {"can_arm": 0, "armed": 1, "auto_arm": 2, "can_fly": 3, "flying": 4, "tumbled": 5, "locked": 6,
            "crashed": 7, "hl_active": 8, "hl_traj_finished": 9, "hl_disabled": 10, "deck_fault": 11}
PM_STATES = {0: "battery", 1: "charging", 2: "charged", 3: "lowPower", 4: "shutDown"}


def evaluate(r: dict, expect_firmware: str = "2026.08", min_vbat_rest: float = 3.8, log_hz: float = 100.0,
             max_latency_ms: float = 15.0) -> dict:
    """Readings dict -> {"ok", "checks", "readings"}. Missing readings fail (except the optional ones)."""
    C = []
    tag = r.get("firmware_tag")
    try:
        sim_fw = sim_firmware_for_tag(tag) if tag is not None else None
        exp = sim_firmware_for_tag(expect_firmware)
        ok = sim_fw is not None and sim_fw == exp
        msg = (f"firmware {tag!r} -> cfsim {sim_fw!r}" + ("" if ok else f"; policy trained for {exp!r}: flash release "
                                                                       f"{expect_firmware} (cfclient bootloader)"))
    except ValueError as e:
        ok, msg = False, str(e)
    if tag is None:
        ok, msg = False, f"could not read the firmware tag: {r.get('firmware_tag_error', '')}"
    C.append(Check("firmware_tag", ok, tag, expect_firmware, msg))
    mod = r.get("firmware_modified")
    C.append(Check("firmware_modified", mod in (0, None), mod, 0,
                   "locally modified build" if mod else "", severity="warn"))
    deck = r.get("deck_bcFlow2")
    C.append(Check("flow_deck", deck == 1, deck, 1, "" if deck == 1 else "Flow deck v2 not detected (deck.bcFlow2 "
                   "!= 1): check the deck is seated and its pins, reboot"))
    est = r.get("estimator")
    C.append(Check("estimator", est == 2, est, 2, "" if est == 2 else f"stabilizer.estimator = {est}, need 2 "
                   "(Kalman); the Flow deck selects it automatically -- is the deck missing?"))
    ctl = r.get("controller")
    C.append(Check("controller", ctl == 1, ctl, 1, "" if ctl == 1 else f"stabilizer.controller = {ctl}, need 1 "
                   "(PID): set it in cfclient or reflash a default build"))
    pm = r.get("pm_state")
    C.append(Check("pm_state", pm == 0, pm, 0, "" if pm == 0 else
                   f"pm.state = {pm} ({PM_STATES.get(pm, '?')}): unplug USB / replace battery"))
    vb = r.get("vbat")
    C.append(Check("battery", vb is not None and vb >= min_vbat_rest, vb, f">= {min_vbat_rest} V",
                   "" if vb is not None and vb >= min_vbat_rest else "battery too low to start a flight"))
    sup = r.get("supervisor_info")
    if sup is not None:
        flags = {k: bool((int(sup) >> b) & 1) for k, b in SUP_BITS.items()}
        bad = [k for k in ("locked", "crashed", "tumbled") if flags[k]]
        C.append(Check("supervisor", not bad, flags, "not locked/crashed/tumbled",
                       ("supervisor: " + ", ".join(bad) + " -> reboot the drone (locked/crashed) or put it upright")
                       if bad else ""))
        C.append(Check("supervisor_can_fly", flags["can_fly"], flags["can_fly"], True,
                       "" if flags["can_fly"] else "supervisor not ready to fly yet (arming/preflight checks)",
                       severity="warn"))
    else:
        C.append(Check("supervisor", True, None, None, "supervisor.info not read", severity="warn"))
    rate = r.get("log_rate_hz")
    C.append(Check("log_rate", rate is not None and rate >= 0.9 * log_hz, rate, f">= {0.9 * log_hz:.0f} Hz",
                   "" if rate is not None and rate >= 0.9 * log_hz else
                   "telemetry rate too low: radio congestion / interference -> change channel, fewer log vars"))
    lat = r.get("latency_p95_ms")
    if lat is not None:
        C.append(Check("link_latency", lat <= max_latency_ms, lat, f"<= {max_latency_ms} ms",
                       "" if lat <= max_latency_ms else "radio latency high: change channel, move the dongle"))
        C.append(Check("link_latency_good", lat <= 8.0, lat, "<= 8 ms", "", severity="warn"))
    if "flightmode" in r or not r:
        from .cflib_link import FLIGHTMODE_DEFAULTS
        fm = r.get("flightmode") or {}
        bad = {k: fm.get(k) for k, v in FLIGHTMODE_DEFAULTS.items() if fm.get(k) is None or int(fm[k]) != v}
        C.append(Check("flightmode", not bad, bad or None, FLIGHTMODE_DEFAULTS,
                       "" if not bad else f"non-default commander modes {bad} (e.g. althold makes RPYT thrust a vz "
                       "command): reboot the drone (they are not persistent)"))
    if "pid" in r or not r:
        from .cflib_link import pid_defaults
        pid = r.get("pid") or {}
        exp = pid_defaults()
        bad = {k: pid.get(k) for k, v in exp.items()
               if pid.get(k) is None or abs(float(pid[k]) - v) > 1e-3 * max(1.0, abs(v))}
        C.append(Check("pid_gains", not bad, bad or None, "2026.08 defaults",
                       "" if not bad else f"PID gains differ from the 2026.08 defaults {bad}: clear the persistent "
                       "params in cfclient (Parameters -> persistent) or reboot"))
    if r.get("tumble_check") is not None:
        C.append(Check("tumble_check", int(r["tumble_check"]) == 1, r["tumble_check"], 1,
                       "" if int(r["tumble_check"]) == 1 else "supervisor.tmblChckEn = 0: the firmware's tumble "
                       "cut is off", severity="warn"))
    sa = r.get("sample_age_ms")
    if sa:
        C.append(Check("sample_age", sa["p95"] <= 40.0, sa, "p95 <= 40 ms",
                       "" if sa["p95"] <= 40.0 else "telemetry backlog at rest: radio congestion -> change channel, "
                       "fewer log variables, 50 Hz fallback (docs §5)"))
        C.append(Check("sample_age_student", sa["p50"] <= 20.0, sa["p50"], "p50 <= 20 ms",
                       "" if sa["p50"] <= 20.0 else "sample age above the student's training range: fly the expert",
                       severity="warn"))
    ok = all(c.ok for c in C if c.severity == "error")
    return {"ok": ok, "checks": [c.as_dict() for c in C], "readings": r}


def format_report(name: str, uri: str, res: dict) -> str:
    lines = [f"== {name}  {uri}  -> {'PASS' if res['ok'] else 'FAIL'}"]
    for c in res["checks"]:
        mark = "ok  " if c["ok"] else ("FAIL" if c["severity"] == "error" else "warn")
        v = c["value"]
        lines.append(f"  [{mark}] {c['name']:<20} {json.dumps(v) if not isinstance(v, str) else v}"
                     + (f"   {c['msg']}" if c["msg"] else ""))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uris", nargs="*", default=[], help="radio://0/80/2M/E7E7E7E701 ...")
    ap.add_argument("--sim", action="store_true", help="run the checks against sim_link (2 drones)")
    ap.add_argument("--n", type=int, default=2, help="number of sim drones")
    ap.add_argument("--firmware", default="2026.08", help="firmware the policy was trained for")
    ap.add_argument("--min-vbat", type=float, default=3.8)
    ap.add_argument("--json", help="write the results to this file")
    a = ap.parse_args(argv)
    if a.sim:
        from .sim_link import SimWorld
        links = SimWorld(n_drones=a.n, pacing="fast").links
    elif a.uris:
        from .cflib_link import CflibLink, init_drivers
        init_drivers()
        links = [CflibLink(u, name=f"cf{i}") for i, u in enumerate(a.uris)]
    else:
        ap.error("give --uris or --sim")
    allres, ok = [], True
    try:
        conn_err = {}
        for L in links:                                     # connect ALL first: measure under the shared radio load
            try:
                L.connect()
            except Exception as e:                          # connection failures are failures, loudly
                conn_err[L.name] = e
        for L in links:
            try:
                if L.name in conn_err:
                    raise conn_err[L.name]
                res = L.preflight(expect_firmware=a.firmware, min_vbat_rest=a.min_vbat)
            except Exception as e:
                res = {"ok": False, "checks": [Check("connect", False, None, None, repr(e)).as_dict()],
                       "readings": {}}
            print(format_report(L.name, L.uri, res), flush=True)
            allres.append({"name": L.name, "uri": L.uri, **res})
            ok &= res["ok"]
    finally:
        for L in links:
            try:
                L.close()
            except Exception:
                pass
    if a.json:
        from .runner import _jsonify
        with open(a.json, "w") as f:
            json.dump(_jsonify(allres), f, indent=1)
    print("PREFLIGHT " + ("PASSED" if ok else "FAILED -- do not fly"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
