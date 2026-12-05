# plan-ui.md — "Drag the marker, press Go" mission control (sim + hardware)

## Goal
A browser UI where the user drags a 3-D target marker (relative to the drone's takeoff point), optionally previews
whether the drone can reach it (fast offline sim from the drone's current state), then presses **Go** and watches the
drone fly there — live. The SAME UI and server drive either the cfsim twin (`--sim`, real-time) or the real
Crazyflies (`--uris ...`) through the existing, audited `deploy/` stack (FlightRunner + SimLink / CflibLink, all
safety triggers, kill switch). No safety logic is re-implemented or bypassed.

## Key findings (orchestrator, from reading deploy/)
- `FlightRunner(links, policy, targets, ...)` (deploy/runner.py L237): `targets` is ANY callable
  `f(t_since_policy_start, logs (N,13)) -> (N,3)` in each drone's takeoff frame (runner.py L803).
  `static_checks()` (L329-370) fence-checks `targets.points(n)` if that attribute exists.
- Runner ends a drone's policy phase and lands it when `policy.finished` (optional attribute, bool or (N,) bool) is
  true (runner.py L766-773), or when `flight_time_s` elapses. => "Land" button = set `finished[i] = True` on a policy
  wrapper. No runner edit needed.
- Phases: `deploy.runner.PHASES = ("idle","hl_takeoff","policy","hold_level","hl_land","stopped","estopped","landed","lost")`;
  `runner.phase` is a per-drone list of ints (index into PHASES).
- Kill switch: `deploy.safety.KillSwitch().trigger(reason)` -> the runner e-stops all drones (motor cut).
  `KeyboardKillSwitch` (space/esc/q/enter in the terminal) must stay active in hardware mode as the primary kill.
- Safety fence per drone: `runner.safety.fence_lo/fence_hi` (N,3) in each takeoff frame (`RoomConfig.fence_for`).
- `deploy/fly.py main()` L95-170 shows exactly how links/world/clock/room/runner are built for `--sim` and `--uris`;
  REUSE that (factor a helper or copy the construction faithfully, same flags & refusals: `--room` and
  `--takeoff-xy` required on hardware, `--margin >= 0.5`, URI regex, policy metadata checks).
- Sim: `deploy.sim_link.SimWorld(n_drones, seed, pacing="realtime", cmd_hz)`; `world.links`, `world.clock`,
  `world.takeoff_xy()`, `world.truth()` (true poses; sim only).
- Telemetry per link: `L.latest_sample()` -> Sample with `.log` (13,) = cflib log in the takeoff frame:
  [x,y,z, vx,vy,vz, roll_deg, pitch_deg, yaw_deg, gyro x,y,z (deg/s), vbat] — check `runtime/obs.py` / `deploy/logblocks.py`
  for exact order/units before using.
- Training envelope of the policy (plan-mlp.md): targets z in [0.3, 2.0] m (takeoff frame), each new target
  <= 2.5 m from the previous one, inside the room minus 0.5 m. Outside that = out of distribution.
- Viewer style to match: `viz/index.html` (three.js 0.170 from jsDelivr, dark theme, z-up world group).

## Architecture (new package `ui/`; NO edits to deploy/, runtime/, cfsim/ except where stated)
- `ui/live.py`
  - `LiveTarget(n, default (N,3))`: thread-safe callable for the runner; `set(i, xyz)`, `get()`; `points(n)` returns
    the fence-checked current targets (so runner.static_checks still works).
  - `LivePolicy(inner, n)`: wraps the policy; forwards `reset/act` and any metadata attributes the runner reads
    (`metadata`, `metadata_json`, ...: check `runner.policy_metadata` / `policy_firmware`); exposes `finished` (N,) bool
    set by `request_land(i)`.
  - `check_target(xyz, i, fence_lo, fence_hi, prev)` -> list of problems: outside fence (hard reject),
    z < 0.3 or z > 2.0 (hard reject: training range), step > 2.5 m from the drone's current estimate (hard reject:
    training range), all with clear messages.
  - `predict(policy_spec, start_log (13,) or None, target (3,), seconds=6.0, seed)` -> fast offline cfsim rollout
    (CFEnv/FlyToTask-like, n=1, the same policy type, starting from the drone's current estimated state if airborne,
    or from the takeoff hover at `takeoff_height`) returning a trajectory (≤ 50 Hz) and a verdict:
    `{reached_10cm, reached_25cm, time_to_10cm, final_err, max_tilt_deg, crashed}`. Must not block the control loop
    for long: run it in the HTTP thread, numba-JIT warmed at server start. If starting cfsim at an arbitrary state is
    not cleanly supported, start at hover over the takeoff point offset to the drone's current estimated position
    (document the approximation).
- `ui/server.py` — `python -m ui.server --sim [--n 1|2] ...` or `python -m ui.server --uris ... --room ... --takeoff-xy ...`
  (same flags as deploy.fly minus `--targets`; plus `--port` default 8770, `--max-flight` default 180 s).
  stdlib `http.server.ThreadingHTTPServer`, bound to 127.0.0.1 ONLY. Serves `ui/static/` and the JSON API below.
  The FlightRunner runs in a background thread per flight (Take off -> runner.run() until all landed); between flights
  the links stay connected. Runner flight_time_s = `--max-flight`.
  Heartbeat: if no `/api/state` poll for 2.0 s while airborne -> request_land on all drones (browser closed / hung).
  Hardware: KeyboardKillSwitch stays on (terminal space/esc). Sim: plain KillSwitch.
- `ui/static/index.html` + `ui/static/app.js` (+ `style.css`) — the UI.
- `tests/test_ui.py` — sim-only tests (see acceptance).
- `docs/deploy.md` — append a short "Mission control UI" section (how to run, sim and hardware, what each button does).

## JSON API (contract between backend and frontend — do not change without updating this file)
All coordinates in metres, each drone's TAKEOFF frame (x forward, y left, z up; origin = takeoff point on the floor),
unless the key says `_room` (room frame, for drawing the room/fence and placing drones relative to each other).
- `GET /api/config` -> `{mode: "sim"|"hardware", n, policy, rate_hz, room: {x:[lo,hi], y:[lo,hi], height},
   takeoff_xy_room: [[x,y],...], fence_lo: [[x,y,z],...], fence_hi: [[..]..], z_range: [0.3, 2.0], max_step: 2.5,
   takeoff_height, max_flight_s}`
- `GET /api/state` -> `{t, flying: bool, phase: ["idle"|...]*n, drones: [{est: [x,y,z], vel: [..], rpy_deg: [r,p,y],
   vbat, age_ms, target: [x,y,z]|null, err_est: m|null, truth: [x,y,z]|null (sim only), truth_quat: [w,x,y,z]|null (sim only)}],
   events: [last 20 runner events {t, drone, kind, action, reason}], last_result: {...}|null}`
   (also counts as the heartbeat).
- `POST /api/takeoff` `{drones: [i...]|null}` -> starts a flight (all drones; HL takeoff to takeoff_height then
   policy hover at (0,0,takeoff_height) until a target is set). 409 if already flying.
- `POST /api/target` `{drone: i, xyz: [x,y,z]}` -> `{ok, problems: [str]}`; 400 + problems if rejected (nothing changes).
   Only accepted while that drone is in phase "policy".
- `POST /api/predict` `{drone: i, xyz: [x,y,z]}` -> `{ok, problems, path: [[x,y,z]...], hz, verdict: {...}}`
   (path in the takeoff frame of drone i; allowed any time, even on the ground).
- `POST /api/land` `{drones: [i...]|null}` -> graceful land (policy.finished).
- `POST /api/estop` `{}` -> KillSwitch.trigger("ui e-stop") — motors cut on all drones. Must not depend on anything
   that can block (no locks held by the control loop).
- `POST /api/reset` (sim only) -> after landing, respawn the sim world.

## UI behaviour
- 3-D room (room frame) with fence box (translucent), each drone's takeoff pad, the live drone(s) (sim: true pose +
  purple estimate dot; hardware: estimate only, labelled "estimate"), the active target (solid green) and the
  draggable marker (TransformControls translate gizmo; also numeric x/y/z inputs in the takeoff frame, step 0.05 m).
  Marker turns red with the problem text when `check_target`-equivalent client checks fail (server is authoritative).
- Buttons: Take off · Preview (draws the predicted path as a ghost line + verdict "reaches 10 cm in 1.9 s" / "gets to
  within 25 cm" / "won't reach") · **Go** (POST /api/target) · Land · big red E-STOP (also keyboard Space/Esc in the
  page). Drone selector when n = 2. Status: phase, battery, telemetry age, distance to target, event log.
- Poll /api/state at 20 Hz. Clear warning banner in hardware mode: "REAL DRONES — terminal Space/Esc also kills".

## Acceptance criteria (pre-registered)
1. `python -m ui.server --sim --n 1` and `--n 2` start; in the browser: take off, drag marker, Preview shows a path +
   verdict, Go flies the sim drone there (estimate within 0.15 m of the target within 6 s for a 1 m move), Land lands.
2. Targets outside the fence / z range / 2.5 m step are rejected by the server with a message, and nothing is sent.
3. E-STOP via API cuts motors in sim (phase -> "estopped") within 100 ms of the request; works while a Preview
   is computing.
4. Heartbeat: stop polling while airborne -> drones land (phase hl_land/landed) within ~3 s.
5. Hardware path constructs exactly like deploy.fly (same refusals: no --room / --takeoff-xy, bad URI, margin < 0.5,
   policy metadata mismatch) — tested with argument parsing / refusal paths only (no hardware).
6. Control loop timing in sim with the UI polling at 20 Hz: overruns = 0 and lateness p99 < 2 ms in the flight record
   (same bar as deploy).
7. All existing tests still pass (`.venv/bin/python -m pytest -q`), plus new tests/test_ui.py.
8. No edits outside: `ui/`, `tests/test_ui.py`, `docs/deploy.md` (append), `plan-ui.md` (findings section).
   If a deploy/ change is truly unavoidable, it must be minimal, additive, and listed in Findings with the reason.

## Findings (agents append below)

### Findings — frontend (impl-ui, `ui/static/index.html`, `app.js`, `style.css`)
- **Structure.** One static page, no build step. three.js 0.170 + `OrbitControls`, `TransformControls` (r170 API:
  `scene.add(tc.getHelper())`, space `local` so the gizmo's red/green/blue arrows are the sim x/y/z),
  `CSS2DRenderer` labels, all from jsDelivr via importmap, loaded with a **dynamic** `import()`: if the CDN is
  unreachable only the 3-D view is lost; polling (= heartbeat), inputs, buttons and status keep working.
- **E-STOP is an inline classic `<script>` in index.html**, independent of app.js/three.js: fires on key-DOWN
  (Space/Esc, capture phase, ignores auto-repeat; Space key-up is swallowed so a focused button is not also clicked)
  and on pointer-DOWN of the button; no confirmation; never queued behind other requests (only one /api/state poll
  and at most one predict/target/land/takeoff in flight, so the 6-connection browser limit is never reached; an
  in-flight Preview is aborted on E-STOP to free a slot); retries every 150 ms for 5 s until a 2xx.
- **Fields the page relies on.** config: `mode, n, policy, rate_hz, room{x,y,height}, takeoff_xy_room, fence_lo,
  fence_hi, z_range, max_step, takeoff_height, max_flight_s`; optional `heartbeat_s` (banner text, default 2).
  state: `t, flying, phase[], drones[{est, vel, rpy_deg, vbat, age_ms, target, err_est, truth, truth_quat}],
  events[{t, drone, kind, action, reason}], last_result{ok, final_phase, dir, ...}`; optional `can_takeoff` +
  `blocked` (Take off disabled with the reason shown) and `preparing`. `drone < 0` in an event is shown as "all".
  predict: `{ok, problems, path, hz, verdict{reached_10cm, reached_25cm, time_to_10cm, final_err, max_tilt_deg,
  crashed, status?}}` — a 200 with `ok:false` or a 4xx both show `problems`; the path is still drawn if non-empty.
  Error bodies: `{ok:false, problems:[...]}` (any other body / network error is shown as text).
- **Assumptions.** `truth_quat` is [w,x,y,z] in the takeoff frame (= room orientation). Hardware mesh orientation
  uses `rpy_deg` as the raw cflib log (legacy pitch sign: FLU theta = -pitch). `truth` is null in hardware mode
  (the page then draws the drone mesh AT THE ESTIMATE, labelled "D<i> estimate", and hides the drift link).
- **Client checks** mirror `ui.live.check_target`: fence per axis, `z_range`, step <= `max_step` from the estimate;
  on the ground (est z <= 0.15) the step is measured from `(est x, est y, takeoff_height)` — same reference the
  server's `predict` uses. Go is disabled while client checks fail; server `problems` are always shown (bold) and
  are authoritative. Marker drags snap to 0.05 m in the takeoff frame and are clamped to the room box.
- **Enabled states.** Take off: connected, not `flying`, no drone airborne, `can_takeoff !== false`. Preview: any
  time with finite x/y/z. Go: selected drone in `policy` and client checks pass. Land (selected) / Land all (n>1):
  some drone in hl_takeoff/policy/hold_level. Reset sim: sim mode, not flying. E-STOP: always.
- **Server down:** no successful poll for 0.8 s -> red banner, all buttons but E-STOP disabled, cards dimmed,
  retry every 0.7 s; on reconnect `/api/config` is re-fetched and the scene rebuilt if it changed (verified by
  switching the mock from sim n=2 to hardware n=1 without reloading the page).
- **Hidden tab:** while airborne an amber banner says to keep the tab visible; after the tab was hidden > 1 s
  while airborne the page says how long and that the heartbeat land may have started.
- **Verified (2026-12-04):** `node --check app.js`; in the desktop browser pane against a throwaway mock
  (scratchpad, not in the project) — sim n=2 and hardware n=1: take off, drag z/y arrows (inputs follow), typed
  inputs move the marker, invalid marker turns red with reasons + server problems, Preview path + verdict
  ("reaches within 10 cm in 1.9 s"), Go, Land all -> landed + last_result, E-STOP by Space (sent 5 ms after a
  pending Preview, acknowledged while the Preview was still pending), by button (one request) and by Esc, server
  kill -> banner -> auto-reconnect, simulated hidden tab, 375 px layout without horizontal scroll, no JS console
  errors. Also against the real `ui.server --sim --n 2` (port 8779): Preview from the ground, Take off -> policy,
  Go to (1.0, 0.3, 1.0) -> estimate 4 cm from the target, Space E-STOP -> estopped + flight record.
- **Open:** during the real-server run an `estop` (server t 51.5 s) and later a `reset` + `estop` arrived that the
  page did not send (its action log, which records every E-STOP call, shows none) — another client was probably
  using port 8779 at the time; worth a glance if the backend tests use that port. Not verified: behaviour with the
  CDN blocked, real hardware, and true background-tab throttling (only simulated via `visibilitychange`).

### Findings — backend (impl-ui, 2026-12-04)
Files: `ui/__init__.py`, `ui/live.py`, `ui/server.py`, `tests/test_ui.py` (15 tests, ~26 s), `docs/deploy.md`
("Mission control UI"). No edits to deploy/, runtime/, cfsim/.

What was built
- `ui.server.build(argv)` mirrors `deploy.fly.main` (same flags minus --targets/--flight-time/--dry-run/--fast, plus
  --port 8770, --max-flight 180, --height; same refusals in the same order: --margin < 0.5, no --takeoff-xy / --room on
  hardware -> SystemExit; bad model / bad URI (regex, before cflib is imported) -> "REFUSING TO FLY", exit 2). Before
  serving it constructs a probe FlightRunner and runs `static_checks()` (policy metadata vs --rate/firmware, takeoff
  clearance, hover target in fence): any problem -> refuse, exit 2. Hardware: connects at startup and stays
  connected; KeyboardKillSwitch for the whole session (one instance, its callback = the UI e-stop).
- One `FlightRunner` per flight (fresh KillSwitch, LiveTarget, LivePolicy wrapping the one loaded policy, fresh
  SafetyConfig) in a background thread. Runner unchanged; Land = `LivePolicy.finished`; targets = `LiveTarget`
  (copy-on-write arrays, the control loop takes no lock of ours).
- Sim between flights: an idle thread keeps stepping the SimWorld in real time (live telemetry, no catch-up burst when
  the next flight starts); it is stopped before `runner.run()` and restarted after.
- E-stop: `KillSwitch.trigger` (the runner's callback e-stops every link from the request thread); if no runner
  callback is registered yet (idle, or during preflight) the links are also e-stopped directly. No server lock.
- Heartbeat: housekeeping thread, no `/api/state` for 2.0 s while a flight thread runs -> `request_land(all)`.
- Flight record: the runner's normal `flights/<stamp>_ui_[sim_]<policy>/`; meta.json gets `ui` {targets set (t,
  drone, xyz), UI events, land requests} via `update_metadata`.

Approximations / decisions
- **predict start state**: cfsim CAN start at an arbitrary state (`cfsim.core.init_state` takes pos/vel/rpy/omega,
  takeoff point and heading), so the rollout starts exactly at the drone's ESTIMATE (truth := estimate, rotors at
  hover, takeoff frame = drone's). On the ground (z < 0.15 m) it starts at the end of the HL takeoff:
  (est x, est y, takeoff_height). The policy starts freshly reset (as at the runner's handover), nominal params,
  default extras, seed 0 (deterministic). ~45-60 ms per 6 s rollout.
- **predict runs in a worker PROCESS** (`python -m ui.live --worker`, nice +10), not in the HTTP thread: measured, an
  in-thread rollout starved every other Python thread for its full ~50 ms (cfsim's draft model uses numpy's
  Generator, which drops/re-takes the GIL every env step and so keeps restarting the waiter's switch interval);
  the control loop then missed 3 ticks (39 ms late) per Preview. With the worker: 0 overruns.
- **gc.freeze() during flights**: in the full pytest run (large heap) a generation-2 GC stalled the loop 93 ms
  (9 overruns). The server now `gc.collect(); gc.freeze()` at takeoff and `gc.unfreeze()` after the flight.
- SafetyConfig.max_flight_s (air time since the takeoff command, default 120 s) is set to
  min(420, max(120, takeoff + 1 + --max-flight + 10)) so it does not cut the 180 s policy phase short; validated
  limits unchanged.
- Hardware 2nd flight: each flight resets the Kalman filter where the drone stands (runner `_prepare`), so the server
  refuses another takeoff unless every estimate is within 0.25 m of (0, 0) (state.blocked says why).
- After an e-stop: sim -> takeoff refused until /api/reset; hardware -> refused until restart. Sim crash
  (env.finished) or final phase stopped/lost also requires /api/reset.
- Land pressed during the HL takeoff takes effect at the handover (the runner reads `finished` only in "policy").
- SIGINT/SIGTERM/SIGHUP while flying -> e-stop ("Ctrl-C"), then clean shutdown (worker process exits too).

For the frontend (contract unchanged; only ADDITIVE keys)
- `/api/state` extra keys: `can_takeoff` (bool), `blocked` (str|null: why Take off is refused), `preparing` (flight
  thread running, runner still in preflight / estimator reset: ~1-2 s, phases show "idle"), `estopped` (reason|null).
  `events` also contains server-side UI events with `kind: "ui"` (takeoff, target, target rejected, land,
  heartbeat, estop, reset, refused). `target` is non-null only while flying. `truth_quat` is in the takeoff frame.
  `last_result`: {ok, dir, final_phase, error, overruns, lateness_ms {p50, p99, p100}, events}.
- `/api/config` extra keys: `margin`, `hover_height`, `heartbeat_s`, `names`.
- `/api/predict` extra keys: `start` {from: "estimate"|"takeoff_hover", xyz}, `seconds`, `compute_ms`;
  verdict also has `time_to_25cm` and `status`. Optional request key `seconds` (0.5-15, default 6). `ok` = no
  problems; the path is returned even when there are problems.
- Error responses: `{ok: false, problems: [...]}` with 400 (bad input, rejected target, not in phase policy, not
  flying for /api/target), 409 (/api/takeoff while flying or blocked, /api/land when not flying, /api/reset while
  flying). `/api/takeoff` always flies all drones (`drones` is accepted and ignored).
- `/api/estop` returns {ok, dispatch_ms}.

Measured (tests/test_ui.py, sim n = 1, real-time pacing, poller at 20 Hz, Previews back to back during the Go)
- Go 1 m -> estimate within 0.15 m in 0.84-0.86 s (and still within after 1.5 s hold); land -> "landed", ok.
- Control loop: overruns 0, lateness p99 0.019-0.035 ms, max 2.3-2.8 ms (test_ui alone); in the full suite after
  the gc fix: overruns 0, p99 0.27 ms, max 1.5 ms. 52 Previews per flight, mean 46 ms round trip.
- E-stop request -> phase "estopped": 2.2-10.2 ms (bar 100 ms), with a 15 s Preview computing.
- Heartbeat: phase hl_land 2.0-3.0 s after the last poll (asserted).
- Full suite: `.venv/bin/python -m pytest -q` -> 262 passed (247 existing + 15 new) in 220 s.

## Fix round 1 (orchestrator, from docs/audit-ui.md) — contract changes are BINDING for both agents
Backend agent (impl-ui-backend-fix) owns ui/server.py, ui/live.py, tests/test_ui.py, docs/deploy.md.
Frontend agent (impl-ui-frontend-fix) owns ui/static/*. Neither touches the other's files.

### Contract changes
1. **Session token (B1).** At startup the server makes `token = secrets.token_urlsafe(24)`. When serving `/` or
   `/index.html` it substitutes the literal placeholder `__CF_TOKEN__` in index.html (the page has
   `<meta name="cf-token" content="__CF_TOKEN__">`). EVERY `/api/*` request (GET and POST) must carry header
   `X-CF-Token: <token>` (custom header => cross-origin pages trigger a CORS preflight, which the server never
   approves: answer OPTIONS with 403, never send Access-Control-Allow-* headers). POSTs must also have
   `Content-Type: application/json` (else 415). Host header must be `127.0.0.1:<port>` or `localhost:<port>`
   (else 403, DNS rebinding). If an `Origin` header is present it must be `http://127.0.0.1:<port>` or
   `http://localhost:<port>` (else 403). Static files need only the Host check. Wrong/missing token -> 403.
   Log every POST with client address, Origin, X-CF-Client and the outcome (stdout + runner event kind "ui").
2. **Client id + controlling client (M1).** The page generates `clientId` (random per page load) and sends
   `X-CF-Client: <clientId>` on every /api request. The client that sends `/api/takeoff` becomes the
   **controller**; only the controller's `/api/state` polls count as the heartbeat. `/api/target`, `/api/land` from a
   non-controller are refused with 409 "another window controls this flight" unless body has `"take_control": true`
   (then it becomes the controller). `/api/estop` is ALWAYS accepted from any token-holding client. State gains
   `controller: <clientId>|null`; the page shows "this window controls the flight" / "another window controls it".
3. **E-STOP endpoint (m2, m1).** `/api/estop` triggers the kill switch BEFORE reading/validating the body (body is
   ignored; a bad Content-Length must still stop). Token + Host/Origin checks still apply first (they need no body).
   An e-stop that arrives while a takeoff request is being processed must win: the takeoff must not start motors
   (re-check the sticky e-stop flag under the lock immediately before runner.run starts, and the runner must be
   given an already-triggered kill switch if the stop happened in between). Add a test that forces the race.
4. **Target margin (m3).** Targets must be at least `target_margin = 0.3 m` inside the safety fence on x/y and below
   the fence top by 0.3 m. Config gains `target_lo`, `target_hi` (N,3, takeoff frames) = the allowed target box
   (fence shrunk by the margin, z also clipped to z_range). The page draws THAT as the allowed volume and checks
   against it. Server is authoritative.
5. **Two-drone separation (M3).** Server rejects a target for drone i if (room frame) it is within `min_separation =
   0.7 m` of drone j's active target or current estimate, or if the straight segment from drone i's current estimate
   to the new target passes within 0.5 m of drone j's current estimate or of the straight segment from drone j's
   estimate to its active target. Config gains `min_separation`. Problems text names the other drone.
6. **Back-on-marks (m4).** Before a 2nd+ takeoff on HARDWARE, the takeoff body must include
   `"confirm_on_marks": true` (the user confirms the drones are physically on their takeoff marks; the estimate is
   not trusted for this). Without it: 409 with `needs_mark_confirm`. Keep the estimate-based 0.25 m check as an
   additional refusal. In SIM, use the true position for the 0.25 m check (or put the drones back on their marks
   via the world), not the drifting estimate. State gains `needs_mark_confirm: bool`; page shows a checkbox
   "Both drones are back on their tape marks" that enables Take off.
7. **Preview verdict honesty (m5, m6).** Verdict gains `holds_10cm_est` (estimate within 10 cm for the whole last
   1.0 s of the run), `final_err_est`, `final_err_true` (sim truth of the prediction), `time_to_10cm_est`. The page
   wording: "settles on the target by its own estimate in 0.9 s; in this prediction the real position ended 12 cm
   away (Flow-deck drift)" — never imply 10 cm true accuracy. Predictor requests carry an id; stale replies are
   discarded; a dead/timed-out worker is restarted automatically.
8. **Truthful kill-switch banners (m7).** Config gains `terminal_kill: bool` (true only if KeyboardKillSwitch is
   actually active on a TTY). Banners/docs reflect it.
9. **Heartbeat honesty (M1).** Hidden Chrome tabs still poll ~1/s, so the 2 s heartbeat may not fire. Keep 2 s for the
   controller, and make the PAGE request land for all drones it controls if `document.visibilityState` stays
   "hidden" for 3 s while flying (and say so in the banner). Docs must describe exactly this.

### Frontend-only
- M2: keyboard E-STOP (Space/Esc) only when focus is NOT in an input/select/textarea/contenteditable; inside a field,
  Esc blurs it, Space types normally. Prevent Space page scrolling when it is used as E-STOP. The on-screen button
  stays instant.
- Stale preview: clear the previous verdict and ghost path whenever the marker moves or a preview is rejected.
- Send token/client headers on every API call incl. the E-STOP inline script.

### Backend-only
- m8: lock around land requests; strict JSON parsing (reject non-numeric / bool / nested junk); keep SIGTERM/SIGINT =
  e-stop (same as deploy.fly Ctrl-C) and document it.

### Acceptance (fix round 1)
- Cross-origin reproduction from docs/audit-ui.md B1 (text/plain POST, form POST, Origin evil, Origin null, spoofed
  Host, no token) all refused with nothing sent — as tests.
- Non-controller state polls do not keep the heartbeat alive — test.
- E-stop vs takeoff race test; malformed-body e-stop test.
- Target margin + separation tests (n=2).
- Full suite passes. Frontend verified in the browser against the REAL fixed server (sim, n=2): take off, preview,
  go both drones, land; Space in an input does not e-stop; Space outside inputs does.

### Findings — frontend fix round 1 (ui/static/*)
- **Auth (B1).** index.html has `<meta name="cf-token" content="__CF_TOKEN__">`. The inline E-STOP script reads it and
  makes a per-load client id (`window.cfAuth = {token, clientId: "page-<uuid>"}`). Every /api call (app.js `api()`
  and the inline E-STOP) sends `X-CF-Token` + `X-CF-Client`; POSTs send `Content-Type: application/json`. On a 403
  the page re-reads the token from `/` (same origin; static needs no token) and reloads `/api/config`. This keeps
  the page and its E-STOP working after a server restart. It also reloads the config when `state.drones.length != n`.
- **Controller (M1).** Uses `state.controller` (null when not flying). It shows "This window controls the flight" or
  "Another window controls this flight". When another window controls it, Go is disabled until "Take control" is
  pressed; that arms `take_control: true` for the next Go. **Land / Land all always send `take_control: true`** when
  another window controls the flight, so landing works from any window.
- **Hidden tab.** If `visibilityState` stays "hidden" ≥ 3 s while a drone is in hl_takeoff/policy/hold_level and this
  window is the controller, the page POSTs `/api/land {drones: null}`. It checks with a 3.05 s timeout plus every
  poll-loop pass. The banner says so, and a message on return says that a landing was requested.
- **Keyboard (M2).** Space/Esc are E-STOP only outside form fields (input other than button/checkbox/radio/range/…,
  textarea, select, contenteditable). In a field, Esc blurs it and Space types. Outside fields both keys
  preventDefault, so there is no scroll and no button activation. Space on a focused checkbox (the marks box) =
  E-STOP. The on-screen button is unchanged (pointer-down).
- **Target box / separation.** Uses `target_lo/target_hi` (fallback: fence ∩ z_range) for the drawn allowed volume,
  the client check, the initial marker and the clamp. The n=2 check mirrors `ui/live.check_separation`: horizontal
  x/y in the room frame, `min_separation` to j's target and estimate, and `path_separation` (from config, default
  0.5) from i's straight path to j's estimate and to j's est→target segment.
- **Marks / kill text / verdict.** A "back on their tape marks" checkbox appears when `state.needs_mark_confirm`. Take off
  stays disabled until it is ticked, then sends `confirm_on_marks: true`, and the box is unticked after takeoff. The
  hardware banner follows `config.terminal_kill` (true / false / missing are all worded truthfully). The verdict
  uses `holds_10cm_est`, `time_to_10cm_est`, `final_err_est`, `final_err_true`: "settles on the target by its own
  estimate in X s; in this prediction the real position ended Y cm away (Flow-deck drift)". Older verdicts fall back
  to "passes within 10 cm … (not a settling guarantee)". The preview (path + verdict) is cleared when the marker
  moves, when a preview is rejected, and when the reply arrives after the marker moved.
- **Verified, mock** (scratchpad mock updated to this contract, which enforces token / JSON content type /
  controller / marks / target box / separation):
  - token sent; a text/plain e-stop to the mock got 415
  - Space and Esc in the x input did not stop (Esc blurred)
  - Space outside stopped, with no scroll
  - controller text and Take control → Go "(took control)"
  - Land all from a non-controller sent take_control
  - hidden 3.7 s (faked `visibilityState`) → "Land: all drones (tab hidden ≥ 3 s)"
  - hardware: marks checkbox gate; terminal_kill banner wording for false and true
  - server restart with a new token → token and config reloaded without a page reload
  - separation messages and blocked Go
- **Verified, real server** `ui.server --sim --n 2 --port 8853 --no-keyboard` (desktop viewport, new tab):
  - /api/state without a token → 403; the page works with the token
  - Preview D0 → "settles … in 0.8 s; real position ended 13 cm away"
  - Take off → both in policy, "This window controls the flight"
  - Go D0 (0.8, -0.3, 1.0), Go D1 (-0.5, 0.4, 1.2) → estimates 3.1 / 3.0 cm from target
  - target-box and separation: the client blocked them and the server rejected the same targets (400, same reasons)
  - Space + Esc inside an input while flying → still flying, no e-stop
  - Land all → landed in 5.5 s, last_result ok
  - Reset, take off, Space outside fields → both estopped, no scroll
  - rejected preview → no verdict, no ghost path (screenshot)
  - faked hidden tab 3.7 s while flying → page-initiated land → landed
  - console: only the two deliberate 400s
- **Not verified:** a real background tab (only `visibilityState` overridden), real hardware, two real browser windows (the
  second window was a curl client in the mock).

### Findings — backend fix round 1 (impl-ui-backend-fix, 2026-12-04)
Files: ui/server.py, ui/live.py, tests/test_ui.py (23 tests, was 15), docs/deploy.md ("Mission control UI" rewritten).
No change to deploy/, runtime/, cfsim/, ui/static/.
- **1 Token / Host / Origin (B1).** Uses `secrets.token_urlsafe(24)`; `__CF_TOKEN__` is substituted in index.html only.
  Checks run in this order: Host (`127.0.0.1:<port>` / `localhost:<port>`, every request incl. static) -> Origin (if
  present, same two origins) -> `X-CF-Token` (`hmac.compare_digest`, all /api) -> POST `Content-Type:
  application/json` (415) -> `X-CF-Client` format `[A-Za-z0-9_-]{1,64}` (400). OPTIONS -> 403. No `Access-Control-*`
  header is ever sent. Security headers: nosniff, `X-Frame-Options: DENY`, `frame-ancestors 'none'`, no-referrer.
  Every POST and every 403/415 is printed with client id, address and Origin. A ui event "request refused" is added
  for 403/415 and refused state-changing requests. Predict refusals are only printed.
- **2 Controller (M1).** Takeoff / target / land require `X-CF-Client` (400 without). The takeoff sender becomes
  `controller`, and only its `/api/state` polls refresh the 2 s heartbeat. Target / land from another client -> 409
  `{"problems": ["another window controls this flight ..."], "controller": <id>}` unless `take_control: true`.
  Predict and estop are open to any token holder. `state.controller` is null when not flying.
- **3 E-stop (m1, m2).** /api/estop fires right after the Host/Origin/token check. It never reads the body and is
  exempt from Content-Type and X-CF-Client. In takeoff(), `self._kill = kill` is published first, then the sticky
  flag is re-checked: e-stopped -> 409 "e-stopped while taking off ...: no motor command sent". After that point
  estop() triggers the published kill switch, and the runner's first `kill.poll` e-stops before unlock/takeoff.
  New: an e-stop between takeoff() returning and the runner arming locks the sim link, so the preflight then refuses.
  That was shown as phase "idle" / "refused: preflight failed". It now shows phase "estopped" and last_result
  `final_phase ["estopped"]`, `error "e-stopped before takeoff (...); preflight then refused: ..."`.
- **4 Target margin (m3).** `check_target(margin=0.3)`: x/y in [fence_lo+0.3, fence_hi-0.3], z in [0.3,
  min(2.0, fence_top-0.3)]. Config has `target_lo/target_hi` (`ui.live.target_box`), `target_margin`,
  `path_separation`. Messages say either "outside the geofence: ..." or "within 0.3 m of the geofence: ...".
- **5 Separation (M3).** `check_separation` works in the room frame (takeoff_xy + takeoff-frame x/y), on **horizontal**
  distances, like the runner's separation trigger. A target is refused if it is < 0.7 m from j's active target (only
  in hl_takeoff/policy/hold_level) or j's estimate. It is also refused if i's estimate->target segment comes < 0.5 m
  from j's estimate or from j's estimate->target segment. Messages name drone j ("... the paths cross").
  Predict reports the same problems with `ok: false` and still returns the path.
- **6 Marks (m4).** Hardware 2nd+ takeoff without `confirm_on_marks: true` -> 409 `needs_mark_confirm: true`, and the
  0.25 m estimate check still applies. Sim applies the 0.25 m rule to the TRUE position (message ends "press Reset
  ..."). `state.needs_mark_confirm` is set.
- **7 Verdict (m5, m6).** Adds `holds_10cm_est` (last 1.0 s), `final_err_est`, `final_err_true` (= `final_err`),
  `time_to_10cm_est`. Rollouts are deterministic per seed (SeedSequence-spawned env and drafts RNGs). Worker requests
  carry an id and stale replies are dropped. On timeout (30 s), EOF or a dead process the worker is killed and
  respawned (`restarts`). That request answers 503 "preview failed ...; try again".
- **8 Kill-switch truth (m7).** `config.terminal_kill` is true only when KeyboardKillSwitch was created on a TTY.
  Hardware without a TTY and without `--no-keyboard` -> "REFUSING TO FLY: the terminal kill switch needs an
  interactive terminal ...", exit 2, before cflib is imported. The banner states which kill switch is active.
- **m8.** `LivePolicy.request_land` runs under a lock (100 concurrent calls tested). Parsing is strict: drone must be an
  int, not a bool; xyz must be exactly 3 non-bool numbers; seconds is a number; flags are bools; drones is null or a
  list of ints; the body is a JSON object. A body shorter than Content-Length -> 400 after 2 s, not a hung thread.
  SIGTERM / SIGHUP now take the Ctrl-C path, and the e-stop reason names the signal.
- **Tests (tests/test_ui.py, 23):**
  - Every B1 reproduction (17 requests: text/plain, form, Origin evil/null/other port, spoofed Host on POST / GET
    state / GET page, no or wrong token, estop cross-origin / no token, reset no token, preflight) is refused 403/415.
    None carries `Access-Control-*`; world.packets is unchanged; no flight, no latch, fw not e-stopped.
  - A poll from another window while winB controls -> heartbeat landing 2.0-3.0 s after winB's last poll.
  - Race (a): estop from `_test_hook` inside takeoff -> 409 and no HL packet. Race (b): estop right after takeoff ->
    only port-9 packets, phase estopped.
  - Raw-socket estop with `Content-Length: abc` and with `Content-Length: 50` + "{}" -> 200 within 0.5 s, estopped.
  - n=2 (seed 0): target too close, path crossing, margin 0.15 m -> 400. The accepted targets are reached within
    0.15 m and the flight ends ok with no runner separation event.
  - Also covered: strict parsing, predictor restart / timeout / stale reply, TTY refusal, the hardware fake-link marks
    rule, and the sim off-mark rule.
- **Measured (`pytest tests/test_ui.py -s`, 23 passed in 43 s):**
  - Go 1 m -> estimate within 0.15 m in 0.84 s, with 216 polls at 20 Hz and 51 back-to-back Previews (mean 46 ms).
  - Control loop: lateness p50 0.000, p99 0.018, max 0.508 ms; overruns 0.
  - E-stop request -> phase estopped: 1.9 ms (4.6 ms in another run).
  - Manual CLI check (`--sim --n 2 --port 8871`): page carries the token; text/plain cross-origin takeoff -> 403;
    takeoff -> both drones in policy; SIGTERM -> "kill -> estop: SIGTERM" for both, rc 0, no leftover ui processes.
- **Full suite: 269 passed, 1 failed, twice** (`tests/test_deploy_sim.py::test_realtime_pacing`, overruns 4 then 2).
  **This is not caused by the UI code. It is a pre-existing GC fragility in deploy/runner.py (not my file):**
  - Without test_ui.py: 247 passed. The tests up to test_deploy_sim (157) pass 2/2 without test_ui.py collected and
    fail 2/2 with it collected but deselected (no UI test runs before test_deploy_sim). Importing it only shifts the
    gen-2 GC phase.
  - A gc.callbacks probe on that test: one **58.8 ms generation-2 collection** inside the realtime flight (262k
    tracked objects after the calib tests).
  - Same order with a `gc.collect()` just before the test: no collection > 5 ms, and it passes.
  - **Proposed fix (deploy owner):** in `FlightRunner.run()`, `gc.collect(); gc.freeze()` before `_run()` and
    `gc.unfreeze()` in its finally. This is what ui/server.py does around a flight (the round-0 93 ms stall).
- Frontend notes: refusals are 403 (token/Host/Origin; re-read the token), 415 (content type), 409 with `controller`
  (another window) or `needs_mark_confirm` (marks box), 503 on predict (worker restarted: retry).

### Findings — backend fix round 2 (impl-ui-backend-fix, 2026-12-04; re-audit R1, R2, R4)
- **R1 refusal flood.** `MissionControl.refused()` handles refusals in 1 s windows. The first refusal in a window becomes
  a ui event and a log line. The rest are counted and emitted as one event, "N more request(s) refused within 1 s
  (origin: X xN, ...)", by housekeeping or the next window.
  - `/api/state` shows at most 2 refusal events (`REFUSALS_SHOWN`), so runner events stay in the 20-event log.
  - Per-flight ui events are capped at 500 (`MAX_FLIGHT_UI_EVENTS`). meta.json `ui.events_dropped` counts the rest.
  - The event lists are under `_ev_lock`.
  - Also: listen backlog raised from 5 to 128 (`_Server.request_queue_size`). A first flood attempt got TCP resets
    at the default, which would also reset the page's own requests.
- **R2.** `reset()` clears `ui_events` and the refusal window. The new world starts with only the "reset" event.
- **R4.** `set_target` runs fence/step/separation checks and `LiveTarget.set` under one `_target_lock` for all
  drones. This covers atomicity only; the static check and use of estimates are unchanged.
- **Tests (+3, test_ui.py now 26):**
  - Flood: 2000 text/plain cross-origin POSTs during a flight (8 threads, 0.50 s), all 403. They became 3 ui
    events whose counts add up to exactly 2000. The page log shows ≤ 2 refusals and still has runner events.
  - The same flight with 600 filler events: meta has exactly 500 ui events, `events_dropped` 105. Loop during
    the flood: 0 overruns, lateness p99 0.675 ms, max 4.1 ms.
  - Reset: events after the reset are `["reset"]`, all with t ≤ now, and the new flight's events follow.
  - Concurrent Go: 200 trials, two threads behind a barrier, targets 0.5 m apart, each valid alone. Result: 0 both
    accepted, 200 exactly one. With the lock replaced by a no-op (scratch pytest plugin): **9/200 both accepted**,
    and the test fails as intended.
- **Runs:**
  - `pytest tests/test_ui.py -s`: 26 passed in 67 s. Go 0.84 s, loop p99 0.013 ms, max 0.45 ms, 0 overruns,
    e-stop 6.5 ms.
  - Full suite: **273 passed in 256 s**, load average 4.8 at the start. No timing test failed, so no rerun was needed.

## Re-audit R3 resolved (orchestrator, 2026-12-04)
three.js r170 is now vendored: `ui/static/vendor/three-0.170.0/` (and a copy in `viz/vendor/` for the replay viewer):
build/three.module.js + OrbitControls, TransformControls, CSS2DRenderer, with SHA256SUMS (byte-identical on jsDelivr
and unpkg). Both import maps point at the local copy; no page loads anything from the internet.
