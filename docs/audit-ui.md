# Audit: mission control UI (`ui/`) — 2026-12-04 (audit-ui)

Scope: `ui/live.py`, `ui/server.py`, `ui/static/{index.html,app.js,style.css}`, `tests/test_ui.py`, the
"Mission control UI" section of `docs/deploy.md`, against `plan-ui.md` and the reference stack in `deploy/`
(not modified). Nothing under audit was changed. Every claim below was read in the code and, where possible,
reproduced. Scratch scripts are in the session scratchpad (`e2e.py`, `race.py`, `evil/index.html`); the audit's
own flight records went to `<scratchpad>/auditflights/`, not to `flights/`.

## Summary

| # | Severity | Finding |
|---|----------|---------|
| B1 | **blocker** | No CSRF / Origin / Host / Content-Type check: any web page open in the user's browser can take off, set targets, land, reset, e-stop, and keep the heartbeat alive. **Reproduced**: a page on another origin flew both sim drones. DNS rebinding also works (Host is not checked). |
| M1 | major | The heartbeat is satisfied by *any* client (a second or forgotten tab, curl, or a hostile page's `no-cors` GET). A hidden Chrome tab still polls at about 1 Hz, so the heartbeat does not fire either. The page text says it will. None of this is documented. |
| M2 | major | Space or Esc *anywhere* in the page is a motor cut for every drone, including while typing in the x/y/z inputs, pressing Space to scroll, or pressing Esc to cancel. On hardware this drops the drones from up to 2 m. The "phantom e-stop" mystery is analysed below. |
| M3 | major (n = 2) | No check between the two drones: targets and paths are never checked for separation, and Preview is single-drone. The runner's 0.4 m separation trigger is the only guard. **Reproduced**: two accepted targets made the paths cross; the trigger fired at 0.39 m. |
| m1 | minor | An E-STOP while a takeoff request is being processed does not cancel that takeoff (check-then-act). Firmware lock + preflight saved it in sim. |
| m2 | minor | `/api/estop` reads the body *before* stopping. A malformed Content-Length gives a 500 and no e-stop; a short body delays the stop until the client disconnects. |
| m3 | minor | Targets are accepted right on the fence boundary, with no buffer (`deploy` warns below 0.2 m). Any overshoot lands every drone (geofence). |
| m4 | minor | The hardware "within 0.25 m of the takeoff mark" rule uses the (drifting) estimate. The sim never resets its estimator per flight, so it neither exercises the hardware frame shift nor clears accumulated drift. |
| m5 | minor | The Preview verdict "reaches within 10 cm" means first passage. `final_err` is true-position error including simulated estimator drift (13-20 cm), while the live panel shows estimate error. These disagree on screen. |
| m6 | minor | `PredictorProcess`: after a timeout, the stale reply is read by the next request (wrong path shown). A crashed worker is never restarted. |
| m7 | minor | Wording and robustness of the kill-switch text: banners claim the terminal kill switch is active even with `--no-keyboard` or a non-tty stdin. Details below. |
| m8 | minor | Small items: lost-update race in `request_land`; lenient input parsing; a cosmetic difference in the metadata source label; SIGTERM/SIGHUP e-stops instead of landing. |

Verified OK (no finding): 127.0.0.1-only bind; per-axis fence / z ∈ [0.3, 2.0] / 2.5 m step checks;
NaN/Infinity/1e400/strings/out-of-range drone index rejected; targets refused in `hl_takeoff`, `hl_land` and when not
flying; E-STOP never blocks on a lock held by the control loop and is not delayed by Previews (3.3 ms request ->
`estopped` with three 15 s Previews running); same refusals as `deploy.fly`; KeyboardKillSwitch active on hardware;
estimator reset per takeoff on hardware; air-time limit within the validated cap; gc.freeze/unfreeze paired; no
stray worker processes after shutdown; loop timing well inside the bar; frontend/backend contract consistent.

---

## B1 (blocker) — cross-site request forgery: any website can fly or stop the drones

`ui/server.py:670-681` (`_body`) parses the body as JSON whatever its `Content-Type`. `do_POST` (`:699-725`)
checks neither `Origin` nor `Host`, and there is no token. A `fetch(url, {method: "POST", mode: "no-cors",
headers: {"Content-Type": "text/plain"}, body: JSON})` is a CORS "simple request": the browser sends it without a
preflight and only hides the response, but the side effect happens. The bind to 127.0.0.1 does not help, because
the request comes *from the user's own browser*.

Evidence (sim server `--sim --n 2 --port 8781`):

```
$ curl -i -X POST 127.0.0.1:8781/api/takeoff -H 'Content-Type: text/plain;charset=UTF-8' \
       -H 'Origin: http://evil.example' -H 'Sec-Fetch-Site: cross-site' --data '{}'
HTTP/1.0 200 OK ... {"ok": true, "drones": [0, 1], "note": null}
$ curl -i -X POST 127.0.0.1:8781/api/land -H 'Content-Type: application/x-www-form-urlencoded' -H 'Origin: null' \
       --data '{"drones":null}'
HTTP/1.0 200 OK ... {"ok": true, "drones": [0, 1]}
$ curl -i 127.0.0.1:8781/api/state -H 'Host: attacker.example:8781'          # DNS-rebinding precondition
HTTP/1.0 200 OK ... {"t": 10.64, "flying": true, ...}
```

Real browser: a page served from another origin (`http://127.0.0.1:8790/`, scratchpad `evil/index.html`) did a
`no-cors` text/plain POST to `/api/takeoff`. 9 s later it set targets for both drones and polled `/api/state` with
`no-cors` GETs (this keeps the heartbeat alive). Server event log:

```
50.83 ui takeoff     flight started (all 2 drone(s) ...)
57.83 info policy    handover to the policy for drones [0, 1]
59.82 D0 ui target   go to [1.5, 0.5, 1.6] (1.99 m away)
59.92 D1 ui target   go to [-1.0, -1.0, 1.8] (1.98 m away)
60.77 D0 separation -> land  drones 0,1 0.39 m apart < 0.4 m          <- see M3
```

The attacker could also have spammed `/api/estop`, which on hardware drops the drones and latches the server
until restart. The safety checks still bound *where* a forged target can send a drone (fence, z, step). But the
user did not choose to fly, did not choose the target, and may not be in the room.

Caveat: recent Chrome versions add Private/Local Network Access checks for public sites calling 127.0.0.1, which
may prompt or block. That should not be relied on: other browsers, extensions, a local HTML file
(`Origin: null`), and DNS rebinding are not covered.

Fix: (a) require `Content-Type: application/json` on every POST, which forces a CORS preflight that the server never
answers. (b) Reject any request whose `Origin` (when present) is not `http://127.0.0.1:<port>` or
`http://localhost:<port>`. (c) Reject any `Host` that is not `127.0.0.1:<port>` or `localhost:<port>`, against
DNS rebinding. (d) Optionally, a random per-process token embedded in `index.html` and sent as a header. Keep
`/api/estop` the most permissive of these: same-origin only, but never blocked by a missing token.

## M1 (major) — heartbeat: who keeps it alive, and hidden tabs

`MissionControl.state()` sets `_last_poll` on *every* `GET /api/state` (`server.py:282-283`). There is no client
identity. Consequences:

* A second tab, an old tab left open from yesterday, a curl loop, or a hostile page (B1, `no-cors` GET; this kept the
  attacker's flight alive above) keeps the drones flying after the user's own tab has died or been closed.
* Hidden tabs: Chrome limits timers in background tabs to about one wake-up per second for the first ~5 min, so
  `pollLoop` still polls at about 1 Hz. The 2 s heartbeat then does not fire, or fires at random when a gap
  exceeds 2 s. The page says the opposite: `app.js:472-473` and `:484-485`, and `index.html:77-78` ("the server lands
  all drones when it gets no poll for 2 s").
* E-STOP by keyboard only works in the focused tab. That is fine, but a second tab means two views and two sets of
  buttons, and one can Go while the other is watching.

Is this acceptable? The heartbeat is a "browser closed / hung" backstop, not a dead-man switch. Two tabs is
tolerable on sim. On hardware it should be either prevented or stated. Recommended: (1) a per-tab client id,
`?cid=` on `/api/state`, with the heartbeat tied to the client that took off; the server shows "another client is
connected" and refuses takeoff while two control clients are active. (2) Fix the page text: hidden tabs keep
polling slowly, so keep the tab *focused*. (3) Document both in docs/deploy.md.

## M2 (major) — keyboard E-STOP fires on any Space/Esc in the page; the "phantom e-stop" mystery

`index.html:109-116`: a capture-phase `keydown` listener on `window` e-stops on Space or Esc, with no check of
`e.target`. So typing a space in the x/y/z `<input type=number>`, pressing Space to scroll the side panel (the
browser's default scroll key), or pressing Esc to cancel or blur all cut the motors on **all** drones. On a
Crazyflie at 1-2 m that is a free fall. It is in the spec (plan-ui.md "UI behaviour"), but the spec did not
consider text inputs or scroll. Suggestions: ignore Space when `e.target` is an input, select or textarea (Esc can
stay a stop key), or require focus outside inputs. Show a large "keyboard stop armed" indicator only while flying.
On hardware, consider *land-all* on Esc and a motor cut only on the big button and Space.

### The phantom `estop` / `reset` on port 8779 (frontend agent's open item)

Reconstructed from the flight record `flights/20261204-094049_ui_sim_expert/meta.json`, the 8779 server's stdout,
and the session transcripts of the two implementer agents (timestamps UTC; server clock t ≈ wall − 22:40:20.8,
calibrated on the Go at t 46.36 = page log 09:41:07 local and the Space stop at t 57.40 = page log 09:41:18):

| server t | wall (≈) | event | sender |
|---|---|---|---|
| 29.19 | 22:40:50 | takeoff | frontend agent's click (22:40:49.9) |
| 46.36 | 22:41:07 | target | frontend agent's Go (batch 22:41:05-22:41:11) |
| **51.53** | **22:41:12.3** | **estop** | **unknown**: the agent was between tool calls (22:41:11.07 -> 22:41:17.06) |
| 57.40 | 22:41:18 | estop | frontend agent's Space key (logged by the page) |
| 0.01 (new world) | ~22:41:21-24 | **reset** | **unknown** |
| 4.1, 18.4, 20.0, 20.5, 21.5 | ~22:41:25-47 | **5 × estop** | **unknown** |
| 0.00 | ~22:41:45-57 | **reset** | **unknown**; server killed 22:41:57 |

Findings:
* The page cannot have sent them unnoticed. Every send goes through `window.cfEstop`, which emits `estop-sent`, and
  app.js logs that unconditionally (`app.js:362-366`). The reset button logs both outcomes (`app.js:352-359`). The
  page log read at 22:41:51 shows only the Space stop. The agent's "Land" click at 22:41:17 did nothing (Land was
  already disabled because the drones were e-stopped at 51.53), which confirms the order. No key handler other than
  index.html's exists, there are no auto-behaviours that POST, and retries happen only after a *failed* attempt.
* The backend agent's scripts and tests all use port 0 (`tests/test_ui.py:181`, its `smoke.py`). No tool call by
  any agent in this session touched 8779 in that window (checked all subagent transcripts and the main session
  for 22:40-22:42:30Z). The only Browser-pane tab on 8779 was the frontend agent's `tab-8`.
* The pattern (reset, then four stops in 3 s at 18.4-21.5 s, then reset) looks like a *human or another page* using
  a second copy of the UI. The likely candidates are a second window showing 8779 outside the Browser pane, or
  any other page in a browser on this machine (B1 makes that possible). I could not identify the sender. What the
  page code rules out is a *self-generated* stop.
* Hardware relevance: (1) B1 must be fixed so that no page other than the UI can send `/api/estop` or `/api/reset`.
  (2) Log the client of every state-changing request (peer port, `Origin`, `User-Agent`, a per-tab id) in the UI
  event and in `meta.json` `ui.events`, so a stop can be attributed next time.

## M3 (major, n = 2) — no check between the two drones' targets

`set_target` (`server.py:404-422`) checks drone *i* against its own fence, z range and step only. Nothing checks
(a) the other drone's current target or position in the room frame, or (b) whether the straight-line paths cross.
`predict` simulates one drone alone. The runner's `separation` trigger (0.4 m -> land both) is the only
protection, and it acts at 0.4 m with both drones moving at ~1-2 m/s. Reproduced in B1: drone 0 to (1.5, 0.5, 1.6),
drone 1 to (-1.0, -1.0, 1.8) (each takeoff frame; room frame (0.57, -0.20, 1.6) and (-0.11, -0.43, 1.8)); the paths
cross and the trigger fired at 0.39 m. Suggested: refuse a target whose room-frame point is within, say, 0.8 m of
the other drone's target or position. Also refuse when the segment-to-segment distance between the two
(current -> target) paths is below that, or at least warn and draw both paths in Preview.

## m1 — E-STOP during a takeoff request does not cancel the takeoff

`takeoff()` (`server.py:334-370`) checks `_blocked()` first. It then does `static_checks`, `gc.collect()` (90 ms on
a large heap, per the backend's own measurement) and `_stop_ticker()` (join), and only then sets `_flying = True`.
An `estop()` in that window sees `_flying == False`. It latches `_estop_latched` and e-stops the links directly, but
the takeoff carries on with a fresh, untriggered KillSwitch.

```
$ python race.py   # gc.collect stretched to 0.5 s; estop 0.2 s into the takeoff request
estop during takeoff request -> {'ok': True, 'dispatch_ms': 0.131}
takeoff -> {'ok': True, ...}                       <- flight started after the user's E-STOP
last_result {'ok': False, 'error': 'refused: preflight failed -> ... supervisor: locked -> reboot the drone'}
```

The firmware emergency-stop lock and the runner's preflight supervisor check stopped it. On hardware that relies on
the single `emergency_stop` packet having arrived. Fix: re-check `_estop_latched` under the lock right before
starting the thread, and have `takeoff` trigger the new KillSwitch if a stop arrived meanwhile.

## m2 — `/api/estop` reads the body first

`server.py:703-708`: the comment says "first, before even reading the body", but `self._body()` is called first.
`int(Content-Length)` raises `ValueError`, which is not an `ApiError` and so is not caught by the inner `except`.

```
POST /api/estop  Content-Length: abc   -> 500 {"problems": ["server error: ValueError(...)"]}   (no e-stop)
POST /api/estop  Content-Length: 50, body "{}"  -> no answer for 2 s; the stop fires only when the client hangs up
```

Browsers always send a correct length, so this is minor. Still, the stop should come before any parsing, and the
body should be read with a bound or ignored.

## m3 — targets right on the fence boundary are accepted

`check_target` (`live.py:122-126`) rejects only `p < lo` or `p > hi`. During the E2E run, `[2.3, 2.1, 1.9]` was
accepted for drone 0 with fence hi `[2.43, 2.197]`: 0.10 m from the wall. The fence trigger uses the *estimate*,
so a normal 10 cm overshoot lands both drones (`land_all_on_trigger`). `FlightRunner.static_checks` warns at
< 0.2 m (`runner.py:364-367`). The UI should reject, or at least warn, within ~0.2 m. The client mirror
(`app.js:196-215`) and the drag clamp (`clampToFence`) should apply the same buffer.

## m4 — the takeoff-mark rule and sim estimator behaviour

* Hardware (`server.py:255-267`): a second takeoff needs each estimate within 0.25 m of (0, 0). The estimate after
  a 3-minute flight can drift by tens of cm, so the drone can "pass" while really 0.4-0.5 m off its mark. The next
  estimator reset then shifts the fence by that much: still inside the ≥ 0.5 m margin, but it eats most of it.
  Suggest asking the operator to confirm "drone is on its mark", or refusing a second flight unless `--takeoff-xy`
  is re-entered.
* Sim: `SimLink.reset_estimator` is a no-op wait (`deploy/sim_link.py:609-614`). The sim never shifts the frame,
  so the 2nd-flight rule is never exercised there; `_blocked` skips it in sim. Estimator drift also accumulates
  across flights in a long sim session. Measured: estimate vs truth 0.21 m after 34 s idle after a reset. In a
  flight started after a long idle, the estimate said 0.13 m from the target while the truth was 0.54 m away.
  Reset fixes it, but nothing tells the user. The page does show "Estimate drift (sim)".

## m5 — Preview verdict semantics

`Predictor.predict` (`live.py:268-275`): `reached_10cm` is the first sample within 10 cm (a pass-through counts), and
errors are measured on the *true* position, which includes cfsim's estimator drift. Every Preview I ran said
"reaches within 10 cm in ~1 s" with `final_err` 0.127-0.146 m (6 s) and 0.20 m (10 s). The page shows both, plus the
live estimate error (~4 cm). Suggest reporting "settles within X cm" (error over the last 1 s) and naming the
reference ("true position").

## m6 — predictor worker robustness

`PredictorProcess.predict` (`live.py:308-318`): if `_recv_msg` times out (60 s), the worker's late reply stays in
the pipe and the *next* Preview returns it: the wrong path for the wrong target. A dead worker
(`poll() is not None`) makes every Preview a 500 until restart. Fix: on timeout, kill and respawn the worker; tag
requests with a sequence number.

## m7 — kill-switch messaging

* `server.py:772-773` always prints "REAL DRONES -- terminal kill switch: space / esc / q / enter" on hardware,
  even with `--no-keyboard`. The page's red banner says "terminal Space/Esc also kills" regardless
  (`index.html:16`). Put `keyboard_kill: bool` in `/api/config` and show it.
* `KeyboardKillSwitch` silently stops reading when stdin is not a tty or hits EOF (`deploy/safety.py:330-337`;
  `deploy.fly` has the same behaviour). A *server* is more likely to be started from an IDE run configuration or
  `nohup`. On hardware, refuse to start (or warn loudly) unless stdin is a tty or `--no-keyboard` is given.

## m8 — small items

* `LivePolicy.request_land` (`live.py:97-103`) is read-copy-swap without a lock. A heartbeat land-all at the same
  instant as a per-drone Land can lose one update, and `_hb_fired` then prevents a retry. Negligible window; a
  lock costs nothing here (the control loop only reads).
* Lenient parsing: `{"drone": true}` is drone 1; `"xyz": ["0.5","0","1"]` is accepted. Harmless but sloppy.
* Flight-record cosmetic: with the expert, `policy_metadata` labels the source `"LivePolicy attributes (controller)"`
  where `deploy.fly` records `"PositionExpert attributes (controller)"` (`runner.py:127-129`, `type(ctl).__name__`).
  The values are identical.
* SIGTERM/SIGHUP (e.g. closing the terminal window) while flying -> e-stop (`server.py:759-780`). This is a
  deliberate design, but an HL land of all drones followed by exit would be gentler for a hangup.

---

## Parity with `deploy.fly` on hardware (checked)

| Item | Result |
|---|---|
| Refusals | Same order and messages. Run: no `--room` -> SystemExit; no `--takeoff-xy` -> SystemExit; `--margin 0.4` -> SystemExit; URI `radio://0/80/3M/...` -> `REFUSING TO FLY` exit 2 (before cflib); `--height 2.2` -> exit 2; student at `--rate 50` -> metadata refusal exit 2. |
| Policy metadata / firmware | The probe runner runs `static_checks()` before serving (`server.py:612-623`), and every flight re-runs them (`takeoff`, `runner._prepare`). `LivePolicy.__getattr__` forwards `metadata`, `path`, `hz`, `firmware`, `meta`, `expert`. Same values; only the label differs (m8). |
| Fence / clearance | `SafetyConfig(fence_lo, fence_hi, takeoff_xy, max_flight_s)` comes from the same `room.fence_for(takeoff_xy)`; other thresholds are defaults, as in deploy.fly. Clearance is checked in `static_checks`. |
| Kill switch | Hardware: one `KeyboardKillSwitch` per session, callback -> `mc.estop` -> the per-flight `KillSwitch.trigger` -> runner `_on_kill` (thread per link). After the first keypress its reader thread exits (`_reason` set), but the server is latched (restart needed), so this is consistent. Ctrl-C in the main thread -> `mc.estop("Ctrl-C")`. |
| Estimator reset | Every flight is a fresh `FlightRunner.run()` -> `_prepare` -> `reset_estimator()` (hardware). Links stay connected; `CflibLink.connect` is idempotent (`cflib_link.py:107-109`). |
| Air-time limit | `min(420, max(120, takeoff_dur + 1 + max_flight + 10))` = 193 s for the defaults; inside `SafetyConfig`'s validated range (1, 420). The battery trigger (`min_vbat`) stays the real limit; `--max-flight 600` is clamped by the 420 s cap. Acceptable. |
| gc.freeze | `gc.collect(); gc.freeze()` in `takeoff`, `gc.unfreeze()` in `_fly`'s `finally` (also on PreflightError). The unfreeze-then-collect pause happens after all drones are terminal. The only leak path is an exception between freeze and thread start (practically impossible). OK. |
| 0.25 m home rule | Present (hardware only); see m4 for its limits. |

## E2E in sim (HTTP only, 20 Hz poller; scratchpad `e2e.py`)

`python -m ui.server --sim --n 2 --port 8781`:

| Flight | Drone | Go (takeoff frame) | Estimate < 0.15 m after | Err after 2 s hold (est) | Overruns | Lateness p99 / max |
|---|---|---|---|---|---|---|
| 1 | 0 | (1.0, 0.0, 1.0) | 1.14 s | 5.6 cm | 0 | 0.027 / 0.369 ms |
| 1 | 1 | (-0.8, 0.3, 1.0) | 0.84 s | 5.6 cm | | |
| 2 (after reset) | 0 | (1.0, 0.0, 1.0) | 1.07 s (truth 10 cm) | 3.6 cm | 0 | 0.109 / 1.742 ms |
| 2 | 1 | (-0.8, 0.3, 1.0) | < 2 s | 4.9 cm | | |

Land -> `landed` in 5.2 s both times; `last_result.ok = true`. Also: e-stop with three 15 s Previews running ->
HTTP 1.3 ms, phase `estopped` 3.3 ms; then takeoff refused 409 until Reset (that flight: overruns 0, p99 0.018 ms).
Rejections verified on the live server: z 2.1, z 0.25, x 9 (fence + step), step 3.47 m, NaN, Infinity, 1e400,
string xyz, drone 7 / -1, non-object body, and a target during `hl_takeoff`.

`--n 1` (fence for this spawn: x ≤ 0.93): Go (0.8, 0.5, 1.0) -> estimate < 0.15 m in 0.72 s and 0.76 s (two flights,
reset between); 2 s hold 4.0 / 4.7 cm; overruns 0; p99 0.009 / 0.003 ms; max 0.49 / 0.47 ms.

After SIGINT both servers printed "shutting down". `ps` showed no leftover `ui.server` / `ui.live --worker` from the
audit; the only ones running belong to the main session's own `--port 8770` server. (The "exit 1" of the
background job was my `pkill -f`, which also matched the wrapper shell.)

## Frontend / backend contract (checked)

Every field app.js reads exists with the same shape: config `mode, n, policy, rate_hz, room{x,y,height},
takeoff_xy_room, fence_lo/hi (N,3), z_range, max_step, takeoff_height, max_flight_s, heartbeat_s`; state `t,
flying, phase[], drones[{est, vel, rpy_deg, vbat, age_ms, target, err_est, truth, truth_quat}], events[], last_result,
can_takeoff, blocked, preparing`; predict `ok, problems, path, hz, verdict{...}`.

* Frames: everything in the API is in the takeoff frame; the page draws `room = takeoff + takeoff_xy_room[i]`. That
  is correct because the sim spawns at heading 0 (`sim_link.py:282`, `spawn_yaw=0.0`) and hardware assumes
  "drones face +x". `truth`/`truth_quat` are rotated by −psi0 into the takeoff frame (`server.py:320-332`).
* Pitch sign: `runtime/obs.py` says the log pitch = −θ (nose up positive). The page uses
  `Euler(roll, −pitch, yaw, "ZYX")` (`app.js:733-735`) and the predictor uses `[roll, −pitch, yaw]`
  (`live.py:204`). Consistent.
* Step reference: the page on the ground uses (est x, est y, takeoff_height), the same as the server's `predict`;
  Go only exists in `policy`, where the server uses the raw estimate. Consistent.
* Button logic vs phases: Take off is disabled while flying, airborne, or `can_takeoff == false`; Go only in
  `policy`; Land in `hl_takeoff`/`policy`/`hold_level` (the server applies it at handover); Reset only in sim when
  not flying. Matches the server's 400/409 rules.

## Tests

* `.venv/bin/python -m pytest -q tests/test_ui.py` -> **15 passed in 26.25 s**.
* Full suite `.venv/bin/python -m pytest -q` -> **262 passed in 215.01 s** (the main session's own `ui.server` on
  :8770 was running at the same time).

Gaps in tests/test_ui.py: no test for B1 (Content-Type/Origin/Host), M3 (separation between drones), m1
(stop-during-takeoff race), m2 (malformed estop request) or the fence buffer (m3).

---

# Re-audit (fix round 1) — 2026-12-04 (audit-ui)

Scope: the changes listed in `plan-ui.md` "Fix round 1" (`ui/server.py`, `ui/live.py`, `ui/static/*`,
`tests/test_ui.py`, `docs/deploy.md`) plus `deploy/runner.py` `FlightRunner.run` (gc.collect + gc.freeze before
`_run`, gc.unfreeze in `finally`). No code was changed. Everything below was checked against my own servers
(sim, n = 2, ports 8862 / 8791 for the attacker page); scratch scripts are in the session scratchpad
(`race2.py`, `sepRace.py`, `malformed.py`, `evil2/index.html`), flight records in `<scratchpad>/auditflights/`.

## Verdict

* **Sim: safe to use.** B1, M1, M2, m1 and m2 are fixed and were re-reproduced as fixed. M3 is substantially
  improved. The full browser session (take off both, preview, go, land, reset, second flight, keyboard E-STOP)
  worked.
* **Hardware: nothing blocking found.** Before the first hardware session I would still fix R1 (refused-request
  flood hides runner events and grows the flight record without bound) and R3 (unpinned CDN scripts can read the
  session token), and keep M3's limits (R4) in mind: separation is a static check on *estimates*.

| # | Severity | Status / finding |
|---|----------|------------------|
| B1 | — | **Fixed.** Host + Origin + per-process `X-CF-Token` (custom header, so preflighted) + JSON Content-Type. Every round-0 reproduction now gets 403/415. |
| M1 | — | **Fixed.** Only the controller's polls are the heartbeat; other windows get 409 unless they send `take_control`. Hidden-tab land implemented. |
| M2 | — | **Fixed** (real browser tab). Space/Esc in a text field never stops; outside fields they stop with no scroll and without activating a focused button. |
| M3 | — | **Improved**, residual limits in R4. |
| m1, m2 | — | **Fixed.** |
| R1 | minor (new) | Refused-request flood: unlimited "request refused" ui events, unbounded `_flight_ui_events` in the flight record, real runner events pushed out of the page's event log. |
| R2 | minor (new) | After a sim reset, the previous world's ui events (larger `t`) hide the new flight's events in the event log. |
| R3 | minor | Token exposure surface: any local process can GET `/` and read it; `window.cfAuth` is readable by the three.js CDN modules, which have no SRI / pinning beyond the version. |
| R4 | minor | M3 residual: check-then-set race between two `set_target` calls (1/40 trials both accepted); check is static (no overshoot/momentum) and uses estimates (sim showed 47 cm estimate-vs-true error). |
| R5 | minor | `deploy/runner.py` gc change is process-global: it undoes any caller's `gc.freeze`, and its `gc.collect` delays an e-stop request by ~60-90 ms just before preflight. Harmless in practice. |
| R6 | note | Keyboard stop is (by design) disarmed while focus is in an x/y/z field; the E-STOP button and the terminal kill switch still work. |

## (1) B1: cross-origin, DNS rebinding, missing token — re-run

All with curl against the fixed server (and the round-0 attacker page, now served from `http://127.0.0.1:8791`):

| Request | Result |
|---|---|
| POST /api/takeoff, text/plain, `Origin: http://evil` | 403 |
| POST /api/takeoff, JSON, no token | 403 |
| HTML form POST (`Origin: null`) | 403 |
| POST JSON, `Origin: http://evil`, **valid** token | 403 |
| Same origin, no token / wrong token | 403 / 403 |
| Same origin, valid token, text/plain | 415 |
| POST /api/estop from evil origin; without token | 403; 403 |
| POST /api/reset without token | 403 |
| GET /api/state without token | 403 |
| Spoofed `Host: evil.example:8862` on /api/state and on / (DNS rebinding) | 403 / 403 |
| GET / with `Origin: http://evil`; request without Host | 403; 403 |
| OPTIONS (any path) | 403; no `Access-Control-*` header on any response |

In a real browser tab on the attacker origin: `no-cors` POSTs were refused by the server (server log shows 403,
nothing flew); a preflighted fetch with the header failed; a CORS GET of `/` failed; a `no-cors` GET of `/`
returns an opaque, empty response (the token is not readable); `<iframe src=/>` is blocked from DOM access
(X-Frame-Options/same-origin), and `<script src=/>` errors. The 403-refresh path in `app.js` (`refreshToken()`
re-fetches `/`) is same-origin only, so it does not leak the token. The token does not appear in the server's
stdout log, in `meta.json`, or anywhere in the flight records (grep of the token over all audit flight dirs
and the server output: no match).

**R3 (minor).** Remaining exposure: (a) any local process or user can `curl http://127.0.0.1:<port>/` and read the
token. That is inherent to a localhost UI without login and acceptable for a single-user laptop. (b) `index.html`
puts the token in `window.cfAuth`; `app.js` imports `three` and its addons from cdn.jsdelivr.net by an
import map with no integrity pinning, so a compromised CDN file could read the token and fly the drones. For
hardware use, vendor the two three.js files (or add SRI) before relying on B1.

**R1 (minor, new) — refused-request flood.** `Handler._error` (`ui/server.py` ~L880-886) adds a "request refused" ui
event for every 403/415. A hostile page (any origin) can send `no-cors` POSTs in a loop: 3924 refused requests in
5 s gave 3924 events (the server prints each one), and because `_ui_event` appends to `_flight_ui_events` with no
cap while a flight is running, that flight's `meta.json` had `ui.events` = 3926 entries (909 KB). The page's event
log shows the last 20 events, which were all "request refused", so real runner events (separation, geofence,
land) were pushed out of view. It cannot move or stop a drone. Loop timing during the flood was 1 overrun,
p99 5.18 ms, max 11.08 ms, but the machine was heavily loaded (load ~55) so that part is inconclusive.
Fix idea: rate-limit / coalesce refusal events and cap `_flight_ui_events`.

## (2) M1: controller, heartbeat, take_control, hidden tab

* Window B (valid token, different `X-CF-Client`) sending target or land without `take_control`: **409**
  "another window controls this flight" with the controller id. With `take_control: true`: accepted, the
  controller becomes B, and a ui event records the change. The old controller's next Go then gets 409.
  So a second token-holding window can take control only with an explicit flag, which the page sends only from
  "Take control" or Land. The takeover is not announced to the old window except via its 409 / the controller line
  (`otherControls`). Acceptable: both windows are the same user on the same machine.
* Land from any window sends `take_control` automatically. Acceptable (landing is the safe direction).
* Heartbeat: controller stops polling while another client keeps polling at 20 Hz -> drones land 2.01 s later.
  Fixed (round 0: any client kept it alive).
* Hidden tab: `checkHiddenLand()` lands after 3 s hidden if this window is the controller (code read; I could not
  background the tab in the browser pane). Note: macOS Chrome can report a fully covered window as hidden, which
  would land the drones; that is the safe direction, and the amber banner says so.

## (3) M2: keyboard E-STOP in a real browser tab

* Focus in the x input, Space: types, **no** e-stop (server log: no estop). Esc in the field: field blurs, focus
  goes to BODY, no e-stop, `scrollY` stays 0.
* Focus on BODY, Space: "E-STOP sent (Space key)" then "acknowledged by server" in the same second, red banner,
  both drones `estopped`, `scrollY` 0.
* Focus on the Take off button (sim reset, on the ground), Space: e-stop sent and acknowledged; the button was
  **not** activated (no takeoff). The keyup swallow works.
* **R6 (note):** while the cursor is in a field, the keyboard stop is disarmed. That is the documented tradeoff;
  the button and the terminal kill switch still work.

## (4) M3: separation, n = 2

* The page and server now refuse targets closer than 0.7 m (horizontally) to the other drone's active target and
  current estimate, and straight paths closer than 0.5 m to the other drone and to its path. In the browser,
  a target 0.07 m from drone 0's target showed four problems and Go was disabled; a valid target was accepted.
* **R4 (minor).**
  * **Race:** `set_target` checks, then sets, without holding one lock across both drones. Two concurrent
    `set_target` calls (one per drone, targets 0.30 m apart in the room frame) were **both accepted in 1 of 40
    trials** (`sepRace.py`). The runner's 0.4 m separation trigger is still the backstop. Needs two windows or a
    script; the page sends one at a time.
  * **Case the straight-line check misses:** the check is geometric and static. A drone that overshoots or curves
    (the policy is not a straight-line tracker; Preview shows 13 cm end error and more on the way) can come
    closer than the straight path suggests. With 0.5 m path clearance vs the 0.4 m trigger, an overshoot of
    >10 cm toward the other drone fires the trigger and lands everything (safe, but a disrupted flight).
  * **Estimates, not truth:** separation uses the estimates. In the browser session drone 0's estimate was 1.7 cm
    from its target while its true position was 46.7 cm away (sim Flow-deck drift). With two drifting drones,
    0.7 m of estimate separation is not 0.7 m of real separation. NaN/stale estimates of the other drone are
    skipped rather than refused. On hardware the runner's trigger also uses estimates, so this is a shared limit.

## (5) e-stop vs takeoff races, malformed e-stop

* E-stop while a takeoff request is being processed (gc.collect slowed to 0.5 s to widen the window, `race2.py`):
  takeoff returns **409** "e-stopped while taking off — no motor command sent"; exactly one estop packet; no
  `hl_takeoff`, no unlock.
* E-stop right after takeoff returned: phase `estopped`, `last_result.final_phase` = estopped for both, no
  `hl_takeoff` sent.
* Malformed e-stop requests with a valid token (raw sockets, `malformed.py`), all answered **200 immediately
  (< 1 ms)** with the stop dispatched: `Content-Length: abc`; `Content-Length: 50` with a 2-byte body (round 0:
  hung until disconnect); `Content-Length: -1`; no Content-Length; `Content-Length: 99999999`; invalid JSON.
* After an idle e-stop (on the ground) phases show `estopped`, `can_takeoff` false, until Reset sim. Correct.

## (6) `deploy/runner.py` gc change

`run()` does `gc.collect(); gc.freeze()` before `_run()` and `gc.unfreeze()` in `finally`. `ui/server.py` does its
own collect+freeze in `takeoff()` and unfreeze in `_fly`'s `finally`. `gc.freeze` is not nesting-aware: the
runner's `unfreeze` releases the server's freeze too, and the server's later `unfreeze` is a no-op. Net effect is
correct (frozen during the flight, unfrozen after), so no bug here.

**R5 (minor).** Side effects of making it process-global in the runner: (a) any caller that froze the heap for its
own reasons gets it unfrozen when `run()` returns; (b) two runners in one process would unfreeze each other (not a
supported configuration); (c) the extra `gc.collect` in `run()` holds the GIL for ~60-90 ms right before preflight,
so an e-stop HTTP request arriving in that window is answered that much later (drones still on the ground).
`deploy.fly` in sim was otherwise unaffected (same phases, timing well inside the bar).

## (7) End-to-end in a real browser tab (sim, n = 2, port 8862, 1400x860)

1. Reset sim; Take off: "This window controls the flight (its polls are the heartbeat)"; both drones reach
   `flying (policy)`.
2. Drone 0: Preview (1.00, 0.00, 1.00): "settles on the target by its own estimate in 1.1 s; in this prediction
   the real position ended 13 cm away". Go accepted; estimate 2.8 cm from target.
3. Drone 1: marker 0.07 m from drone 0's target -> four separation problems, Go disabled. Marker
   (-0.60, 0.30, 1.00): Preview 0.8 s, Go accepted; estimate 3.1 cm from target.
4. Land all: both `landed`; `last_result` ok, `final_phase` [landed, landed], 0 overruns, p99 lateness 0.056 ms.
5. Reset sim; second flight: Take off both, Go drone 1 to (0.30, 0.00, 1.20) accepted; Space on BODY -> e-stop,
   both `estopped`, red banner.
6. Reset sim; Space with the Take off button focused -> e-stop, no takeoff. Reset sim -> `idle`, `can_takeoff`.

**R2 (minor, new).** After Reset sim the world clock restarts at 0, but `ui_events` from the previous world keep
their larger `t`. `state()` merges runner and ui events, sorts by `t` and keeps the last 20, so after a reset the
old world's events (e.g. "131.0 s all ui → land") stay at the top of "Runner events" and the new flight's early
events are hidden until its clock passes the old one. Seen both over HTTP and in the browser. Display only.

Cleanup: my servers on 8862 and 8791 were stopped (8862 exited 0 after "shutting down"); `ps` shows no
`ui.server` / `ui.live --worker` processes left from this audit. The browser tab was closed and the viewport reset.
Note: at the end of this audit nothing was listening on 8770 either; I did not touch it (my kill commands matched
only `--port 8862` and `http.server 8791`). The unrelated `http.server` 8766 / 8768 processes were left alone.

## Tests (re-audit)

* `.venv/bin/python -m pytest -q tests/test_ui.py` -> **23 passed in 42.58 s**.
* Full suite, first run under heavy unrelated machine load (load average ~55 on 18 cores):
  269 passed, 1 failed (`test_flight_via_http_targets_and_loop_timing`: lateness p99 3.262 ms, max 9.993 ms,
  0 overruns). Rerun at load ~5: **270 passed in 232.52 s**. The failure was environmental.
* Still untested in `tests/test_ui.py`: the refused-request flood (R1), event ordering after reset (R2), and the
  concurrent `set_target` race (R4).

---

# Audit — moving marker (2026-12-04, audit-ui)

Scope: plan-track.md (spec, "Build contract", "Findings — impl-track-ui", A2), docs/deploy.md "Moving marker",
`deploy/runner.py` ((N, 3)/(N, 6) targets, `split_target`, `target_velocity_aware`, fallback selection), `ui/live.py`
(LiveTarget motions, stream model, `build_path`, `check_path`, `check_moving_separation`), `ui/server.py`
(`/api/stream`, `/api/path`, `/api/hold`, `/api/predict` with a path), `ui/static/*`. No code was changed. My own
servers ran on 8863 (MLP #2, n = 2) and 8864 (MLP #1, n = 1); the user's 8770 was not touched. Scratch scripts are in
the session scratchpad (`runner_circle.py`, `tight.py`, `glidegap.py`, `bigpath.py`, `livestress.py`, `cli.py`);
flight records went to `<scratchpad>/trackflights/`.

## Verdict

* **Sim, n = 1: safe to use.** Both modes work with MLP #2 and MLP #1. Speed cap, clamping, hold-on-silence, the
  lead-in and the security rules hold.
* **n = 2: one major gap (MM1).** The other drone's checks ignore where a released drag is still gliding to. Reproduced
  twice: both commands accepted, then the runner's 0.4 m separation trigger landed both drones (0.31 m apart by
  estimate). It is reachable from the page with a fast gizmo flick.
* **MLP #1 / `deploy.fly` behaviour is unchanged:** bit-identical replay of a flight recorded before any plan-track
  change.
* **The MLP #2 6.2 cm vs teacher 4.2 cm runner gap is a seed mismatch,** not a model or obs problem. On the same seed,
  MLP #2 equals the teacher to 0.03 cm.

| # | Severity | Finding |
|---|----------|---------|
| MM1 | **major (n = 2)** | Separation ignores the remaining glide of a drag (`end: true` or a capped point): the other drone is checked against the marker's *current* point, not where it is going. Reproduced: both drones landed by the runner's separation trigger. |
| mm1 | minor | No acceleration / curvature limit on preset paths or streamed points: the UI accepts paths with 5-23 m/s^2 of marker acceleration. Training covered at most ~1.5 m/s^2. Flown: no crash, but 7-16 cm tracking error and 15-20 deg tilt. |
| mm2 | minor | The safety checks assume each drone stays near its marker. In the sim, estimates drifted up to 1.31 m from the truth over a 2.5 min moving session, and MLP #1 lags a figure-8 by up to 0.55 m. Both eat into the n = 2 margins. |
| mm3 | minor | Runner keys velocity-awareness and the fallback on raw `metadata["task"]`, while `MLPPolicy.task` defaults by obs version. Mislabelled or unlabelled files fly with the wrong inputs or fallback, and `static_checks` passes. |
| mm4 | minor | Strict parsing: 400-digit JSON integers -> 500 (OverflowError) on `/api/stream`, `/api/path`, `/api/predict` (and `/api/target`, same `_xyz`). `seconds: NaN` -> predictor worker error -> 503. |
| mm5 | minor | Oversized `/api/path` requests are built in full (500k samples) before the 150 s check: 0.7 s CPU each, holding `_target_lock`, which blocked a concurrent `/api/stream` for 0.62 s. The control loop was unaffected. |
| mm6 | minor | `split_target` decides by element count. For n = 2, a (1, 6) or (6,) target becomes two positions, so drone 1 gets the velocity as its position. No current producer does this. |
| mm7 | minor | Velocity steps: the marker velocity jumps 0 <-> 0.5 m/s instantly at drag start, release arrival, hold and path start. The contract said "decays to zero within 0.3 s". Visible as tracking-error spikes up to 13 cm. |
| mm8 | minor | The keyboard stop is disarmed in fields, and in Drag live the x/y/z fields now *steer the drone live*. Space has no typing use in a number input; Esc only blurs. |
| — | note | A point refused by the page's separation check is never re-sent until the marker moves, even after the other drone has left. Users must nudge it (UX). |

## Runner: (N, 3) / (N, 6) targets, MLP #1 unchanged

* **MLP #1 / `deploy.fly` is provably unchanged in sim.** `flights/20261204-062425_sim_student_step` was recorded at
  06:24, before the runtime (14:57) and runner (14:58) changes. I re-ran its exact argv (`deploy.fly --sim --n 2
  ... --policy models/fly/student.npz --targets step --fast`) twice. `cmd`, `action`, `target` and `log` are
  **bit-identical** (1807 x 2 rows), and the new `target_vel` is all 0 / NaN. The sim with `--fast` is deterministic,
  so this covers the whole call path, including `split_target`, the policy and fallback inputs, and gc.freeze.
* **No (N, 6) array reaches the position checks.** `static_checks` slices `[..., :3]`. The `target` record,
  `LiveTarget.points/get`, the server's `_room_state`, `check_target` and `_track_tick` all use positions only. The
  geofence acts on telemetry.
* **Velocity goes only to consumers that read it.** v1/v2 `MLPPolicy` and `PositionExpert` slice `[:, :3]` even if
  handed (N, 6). User callables get positions unless they set `accepts_target_vel`. `LivePolicy` forwards `metadata`,
  so MLP #2 behind it is detected.
* **mm3.** `target_velocity_aware` and the fallback choice read `metadata.get("task")`; `MLPPolicy.task` defaults to
  "track" for obs v3. Edited copies of the model files show the consequences:

  | File | Policy gets (N, 6) | Fallback | A2 cap | `static_checks` |
  |---|---|---|---|---|
  | v3 without `task` | no (velocity 0, MLP #2 lags like MLP #1) | PositionExpert | 0.5 | [] |
  | v3 without `task` and `max_target_speed` | no | PositionExpert | **none** | [] |
  | v3 with `task: fly_to` | no | PositionExpert | 0.5 | [] |
  | v2 (MLP #1) relabelled `task: track` | yes (ignored by v2) | **TrackingExpert** | none | [] |

  The shipped files are labelled correctly, so this is robustness only. Fix idea: key on `pol.task` / `obs_version`
  and refuse inconsistent metadata in `metadata_problems`.
* **mm6.** `split_target` uses `a.size == n * 6`. For n = 2, a schedule returning one (6,) row (not tiled) is
  silently reshaped to (2, 3). Fix idea: test the last axis, not the size.

## MLP #2 6.2 cm vs teacher 4.2 cm: reproduced and explained

The two numbers come from **two different tests on two different sim seeds**:
* `test_track_policy_gets_n6_and_tracking_fallback` (FakeTrack = TrackingExpert) uses `SimWorld(seed=11)`.
* `test_real_mlp2_gets_n6_and_tracking_fallback` uses `SimWorld(seed=14)`.

The protocol is the same in both: 6 s flight, error over t > 3.5 s after the policy starts, estimate vs target.

Same protocol, same seed (`runner_circle.py`):

| seed | MLP #2 | TrackingExpert | scratch | MLP #1 |
|---|---|---|---|---|
| 14 | 6.16 | 6.17 | 6.21 | 21.15 |
| 11 | 4.20 | 4.23 | 4.33 | 21.07 (other seeds) |
| 11 seeds mean | 5.07 | 5.09 | 5.16 | 21.08 |

With 12 s flights and the error after a 2 s catch-up, over 10 seeds:

| Circle | MLP #2 | TrackingExpert |
|---|---|---|
| step start | 4.85 | 4.85 |
| 1 s raised-cosine speed ramp | 4.85 | 4.84 |

So the lead-in or velocity step is not the cause. Latency and obs mismatch are ruled out too: an obs mismatch would
separate the student from its teacher, but they agree to 0.03 cm on every seed. The A2 speed cap is a no-op at
0.4 m/s.

Why the runner gives ~5 cm while the offline eval gives 3.2 cm:
* **Different task.** The runner test uses a constant 0.4 m/s on a 0.4 m radius with no speed planning. The eval
  averages speeds U(0.1, 0.5) over four path types.
* **Telemetry age.** The runner compares a 13-19 ms old estimate with the current target. Against the target at
  measurement time, the error drops by 0.4 cm (6.16 -> 5.75 cm on seed 14).
* **Seed.** Seed 14 has a larger radial error than seed 11 (4.8 vs 2.1 cm) for every policy.

Conclusion: no defect. The plan's "MLP #2 6.2 cm vs teacher 4.2 cm" line compares different seeds and should be
corrected.

## Stream model, LiveTarget, paths

* **Lock-free reads.** `livestress.py`: one reader at ~2 kHz, three writers mixing `stream`, `hold`, `start_path`
  and `set` for 10 s. Results:
  * 13 126 reads, no NaN.
  * Velocity fed never above 0.5000 m/s.
  * Largest apparent speed between two reads 0.509 m/s. The excess comes from `start_path`, which samples the start
    point before the swap. The server holds `_target_lock` across both, so the jump is at most v x build time
    (< 1 cm).
  * No torn reads: `full()` snapshots the motion tuple once, and motions are never mutated.
* **Cap, clamp, hold, end.** In the browser, a 1.2 m gizmo flick made the marker move at 0.50 m/s and arrive 2.4 s
  after release, then stop (speed 0). Typed or arrow-key steps (~0.33 m/s) were followed by MLP #2 at 0.9-2 cm and
  by MLP #1 at 15-17 cm. `clamped` and `capped` flags are returned. Hold-on-silence and `end` behave as documented
  (`T = min(dist / speed, 0.5 s)` unless `end`).
* **Lead-in.** A smoothstep from the current marker point, lasting max(2 s, 1.5 d / 0.5) with peak <= 0.5 m/s and
  zero velocity at both ends. The whole path, lead-in included, goes through `check_path` (box, speed, 150 s) and the
  separation checks.
* **mm1 — no acceleration limit.** `build_path` and `check_path` accept anything with speed <= 0.5. Training kept
  along-path acceleration at U(0.3, 1.5) m/s^2 and lateral acceleration <= U(0.5, 1.5) m/s^2 (cfsim/track_task.py).
  Flown in the runner at 0.5 m/s (`tight.py`, seed 3); all landed with no events:

  | Path | Peak marker acc (m/s^2) | TrackingExpert | MLP #2 | MLP #1 | Max tilt |
  |---|---|---|---|---|---|
  | circle 0.1 m | 5.0 | 7.2 cm | 7.2 cm | 5.1 cm | 15 deg |
  | circle 0.3 m | 1.7 | 16.1 cm | 16.4 cm | 20.7 cm | 18 deg |
  | figure-8 0.1 m | 23.1 | 4.4 cm | 4.4 cm | 3.5 cm | 12 deg |
  | figure-8 0.3 m | 7.95 | 15.8 cm | 16.4 cm | 14.8 cm | 20 deg |
  | line 0.1 m, x | 5.0 | 5.3 cm | 5.4 cm | 4.1 cm | 15 deg |

  Safe in sim, with MLP #2 equal to its teacher. But these paths are outside what was trained and validated, and the
  feed-forward makes them *worse* than MLP #1 on several shapes. Suggest an acceleration bound in `check_path`
  (e.g. v^2 / r <= 1.5 m/s^2) and a minimum size per speed.
* **mm7.** Velocity steps: `stream()` starts a Glide at full `min(0.5, d / 0.2)`, and a Glide ends at 0. Hold and the
  lead-in start also step to 0. With MLP #2, the estimate error spiked to 13.4 cm at a flick's start, then settled at
  ~2 cm.

## n = 2 separation with moving markers

How `check_moving_separation` and `check_separation` behave:
* **Path vs path is purely spatial:** the minimum distance between any two points, ignoring time. That is
  conservative. Two paths far apart in space cannot meet whatever the timing, and paths that cross in space are
  refused even when they would never be there at the same time.
* **A drag that sweeps through the other drone's path is refused** point by point, including the straight approach
  est -> point. In the browser, dragging drone 1 toward drone 0's running figure-8 gave six server problems
  (0.03 m from the preset path), and the marker held.
* **Moving vs hover:** a circle for drone 0 within 0.56 m of drone 1 was rejected on Preview, and Go path stayed
  disabled.

**MM1 (major, n = 2) — a gliding marker is checked by where it is, not where it is going.**
* `_room_state` uses `LiveTarget.get()`, the marker's current point, as the other drone's "target". `_paths_room`
  covers only `PathMotion`.
* A `Glide`, i.e. the rest of a drag, is invisible to the other drone's checks. With `end: true` it runs to the
  release point at 0.5 m/s for as long as it takes. Without `end` it runs up to 0.5 s.

Reproduction (`glidegap.py`, MLP #2, n = 2, room frame):
1. Drone 0: one `/api/stream {end: true}` to (1.0, -1.0), 1.93 m away. Accepted; the glide lasts 3.9 s.
2. 0.3 s later, drone 1: Go to (0.9, -0.75), 0.27 m from drone 0's release point. **Accepted**: drone 0's marker and
   estimate were still near its start.
3. At t + 3 s the runner fired `separation: drones 0,1 0.39 m apart < 0.4 m` and landed both. The minimum distance by
   estimate was **0.31 m**.

The same sequence with a preset path for drone 1 (circle around a point near the release point) was also accepted.
The trigger fired at 0.40 m and both landed.

This is reachable from the page. In the browser, a fast 1.2 m gizmo flick left drone 0's marker gliding for 2.4 s
after release. Typing a far coordinate in Drag live does the same. The runner's trigger is the backstop, so both
drones land (safe direction), but the UI's separation promise is broken. On hardware the true distance can be
smaller than the estimated 0.31 m (mm2).

Fix idea: report a Glide's goal as the drone's target and its remaining segment as a path (in `_room_state` and
`_paths_room`), or refuse the other drone while a glide is in flight.

**mm2 — the margins assume each drone is near its marker, and that estimates are true.**
* **Sim drift.** After ~2.5 min of moving-marker flight, drone 0's estimate was 1.6 cm from its marker but 1.31 m
  from the truth. In truth it was 0.28 m outside its own geofence in y. Path summaries showed true mean errors of
  43 cm (circle) and 91 cm (figure-8), against 4.9 / 6.5 cm by the estimate.
* **MLP #1 lag.** On a 1 m figure-8 at 0.4 m/s, MLP #1 tracked at 24.5 cm mean and **54.6 cm max**; the Preview had
  predicted 17 / 23 cm. MLP #2: 6.5 / 14.7 cm.
* Separation (0.7 / 0.5 m) is computed on markers and estimates, the geofence on estimates. For n = 2, either
  restrict moving modes to a velocity-aware policy or widen the margins for MLP #1.
* For hardware, keep moving-marker sessions short (land and take off again to reset the estimator). How large the
  sim's drift model is compared with a real Flow deck is outside this audit.

## Server endpoints: security and parsing

* **Security.** `/api/stream`, `/api/path`, `/api/hold` and `/api/predict {path}` were each sent:

  | Request | Result |
  |---|---|
  | no token | 403 |
  | evil Origin with a valid token | 403 |
  | text/plain | 415 |
  | spoofed Host | 403 |
  | no X-CF-Client (steering endpoints) | 400 |
  | on the ground | 400 "not flying" |
  | non-controller stream / path / hold | 409 with `controller` |

  A token-less page cannot reach `/api/stream` at any rate: it gets 403 before the body is read, and refusals are
  coalesced. Only the first and last message of a drag are logged (checked in the server log).
* **Strict parsing, rejected with 400:**
  * NaN, Infinity or 1e400 in `xyz`; bools or strings; 4 elements.
  * drone 2, -1, 0.0 or true; `end: 1`; an array body.
  * speed 0.51, 0 or -0.3; size 0.05; repeats 0, 21, 2.0 or 10^30.
  * Bad `kind` or `axis`; a NaN centre; size NaN or 1e400.
* Duplicate keys take the last value, which is harmless.
* **mm4.** A 400-digit integer passes `_num` and then overflows in `float()` or `np.asarray`, giving **500** with a
  traceback on `/api/stream`, `/api/path` and `/api/predict`; `/api/target` shares `_xyz`. `{"seconds": NaN}` on
  point `/api/predict` passes `_num`, then `np.clip(NaN)` reaches the worker, giving **503** "cannot convert float
  NaN to integer". This parse gap already existed in fix round 1. No state changes in any case.
* **mm5.** `{figure8, size 4, speed 0.05, repeats 20}` (4883 s, 503 528 samples) is built and fully checked before
  `check_path` rejects its duration:
  * 0.68-0.72 s per request while holding `_target_lock`.
  * A concurrent drag-live point waited 0.62 s.
  * Same flight: 0 overruns, lateness p99 0.10 ms, max 0.74 ms.

  Token holder only. Check `duration_s` from the parameters before sampling.

## Page

* The keyboard E-STOP script in `index.html` is byte-identical to fix round 1 (re-read).
* **mm8.** `inField` now also covers the new `pSize`, `pSpeed` and `pRep` number inputs and the `pKind` / `pAxis`
  selects. More importantly, in Drag live the x/y/z inputs steer the drone live (each arrow key streams), and there
  Space does nothing and Esc only blurs. Suggest treating Space in `type=number` inputs as E-STOP, since Space cannot
  be typed into a number anyway.
* **Refused-point resend fix.** Works: `refusedKey` stops re-sending a refused point; a new point or release clears
  it. Side effect (note): if the other drone moves away, the held marker stays until the user nudges it.
* No JS errors on 8864. On 8863 the only console errors were the expected 400s of refused drag points.

## End-to-end in a real browser tab

* **Port 8863, MLP #2, n = 2:**
  1. Reset, take off both.
  2. Drag live drone 0: 1.2 m flick, capped at 0.5 m/s, error 1-3 cm after arrival.
  3. Preset circle drone 0, 1 m at 0.4 m/s x 2. A Preview too close to drone 1 was rejected (0.56 m). Moved:
     Preview 4 cm (max 7). Go: **4.9 cm mean, 11.0 max by estimate**, 43.3 cm true.
  4. Figure-8 1 m at 0.4 m/s: Preview 5 / 12 cm; flight **6.5 cm mean, 14.7 max**, true 90.8 cm.
  5. Drone 1 drag into drone 0's figure-8: refused, marker held. Drone 1 vertical drag 0.4 -> 0.8 m: accepted,
     0.9 cm error.
  6. Drone 1 line + Stop: holds, track "stopped (Stop path)".
  7. Land all: ok, landed/landed, 0 overruns, lateness p99 0.005 ms, max 5.98 ms.
* **Port 8864, MLP #1, n = 1:**
  1. Drag via arrow keys at ~0.33 m/s: lag 15-17 cm.
  2. Circle 1 m at 0.4 m/s: Preview 18 / 23 cm; flight **20.1 cm mean, 25.9 max**.
  3. Figure-8: Preview 17 / 23 cm; flight **24.5 cm mean, 54.6 max**.
  4. The flight ended with `battery: vbat 3.20 V < 3.2 V -> land` at 134 s, a sim battery drain after 2 min. It
     landed on its own (safe), but `last_result.ok` was false. 0 overruns, p99 0.25 ms.
* Servers 8863 and 8864 were stopped (exited 0). No `ui.server` / `ui.live` process of mine is left. The user's 8770
  server, its predictor worker and the unrelated `http.server` processes were left alone.

## Tests (moving-marker audit)

* `pytest -q tests/test_ui_track.py tests/test_deploy_track.py tests/test_ui.py` -> **45 passed in 130.47 s**.
* Full suite -> **315 passed in 318.66 s** (load ~2-3, the user's 8770 server running).
* Not covered by tests: MM1 (a glide as the other drone's target), mm1 (path acceleration), mm3 (metadata
  task / obs_version consistency), mm4 (huge integers, NaN `seconds`), mm6 (`split_target` by shape).
