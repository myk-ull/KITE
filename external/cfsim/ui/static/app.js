// Crazyflie mission control — frontend for ui/server.py. Contract: plan-ui.md ("JSON API", "UI behaviour").
// All API coordinates are in each drone's TAKEOFF frame (x fwd, y left, z up, origin = takeoff point on the floor).
// The 3-D scene is drawn in the ROOM frame: room = takeoff + takeoff_xy_room[i] (drones face +x in the room).
// The core (polling = server heartbeat, buttons, status) does not depend on three.js: the scene is loaded with a
// dynamic import, so a CDN failure only loses the 3-D view. E-STOP is wired in index.html (independent of this file).
// Every /api call carries X-CF-Token (session token from <meta name="cf-token">) and X-CF-Client (random id per page
// load, made in index.html); POSTs are Content-Type application/json (plan-ui.md "Fix round 1").
// Moving marker (plan-track.md D5): three modes. "Point & Go" = as before. "Drag live" = while the marker is being
// dragged (gizmo or x/y/z inputs) the page POSTs /api/stream {drone, xyz} at 20 Hz and {end: true} on release; the
// SERVER caps the marker at 0.5 m/s, clamps it into the allowed volume and holds it if the stream stops. "Preset path"
// = line / circle / figure-8 / slanted figure-8 around the marker: Preview (POST /api/predict {drone, path}), Go path (POST /api/path),
// Stop path (POST /api/hold). E-STOP / keyboard rules are unchanged (index.html).

const $ = id => document.getElementById(id);
const AUTH = window.cfAuth || (window.cfAuth = { token: "", clientId: "page-" + Math.random().toString(36).slice(2) });
const HIDDEN_LAND_MS = 3000;        // tab hidden this long while flying -> this page lands the drones it controls
const POLL_MS = 50;                 // 20 Hz /api/state (also the heartbeat)
const DOWN_POLL_MS = 700;           // retry period while the server is unreachable
const DOWN_AFTER_MS = 800;          // no successful poll for this long -> "server down"
const SNAP = 0.05;                  // marker drag snap / input step [m]
const COLORS = ["#4ea1ff", "#ff9f43", "#3ddcc8", "#f06292"];
const AIR = new Set(["hl_takeoff", "policy", "hold_level", "hl_land"]);
const LANDABLE = new Set(["hl_takeoff", "policy", "hold_level"]);
const PHASE_WORDS = {
  idle: ["on the ground", ""], hl_takeoff: ["taking off", "mid"], policy: ["flying (policy)", "good"],
  hold_level: ["holding level", "mid"], hl_land: ["landing", "mid"], stopped: ["stopped", "bad"],
  estopped: ["E-STOPPED (motors cut)", "bad"], landed: ["landed", ""], lost: ["LINK LOST", "bad"],
};

// ------------------------------------------------------------------------------------------------- state
let cfg = null, cfgKey = "", st = null;
let conn = "connecting", lastOkPoll = 0, needConfig = true, pollHz = 0;
const pollStamps = [];
let sel = 0;
let markers = [];                    // per drone [x,y,z] takeoff frame
let preview = null;                  // {drone, xyz, path, hz, verdict, problems, ok}
let srvProblems = null;              // {drone, xyz, list, from}
const busy = { takeoff: false, target: false, land: false, predict: false, reset: false, hold: false, calibrate: false, replay: false };
let predictCtl = null;
let hiddenAt = null, hiddenMsgUntil = 0, hiddenMsg = "", hiddenLandSent = false;
let takeControl = false;             // armed by "Take control": next Go / Land carries take_control
let lastTokenRefresh = 0;
let lastEventsKey = "";
let S = null;                        // 3-D scene (null until three.js loaded, or if it failed)
const MODES = ["point", "drag", "path"];
const MODE_WORDS = { point: "point (Go)", stream: "drag live", path: "preset path", hold: "stopped (holding)" };
let uiMode = "point";                // "point" | "drag" | "path"
try { const m = localStorage.getItem("cf-ui-mode"); if (MODES.includes(m)) uiMode = m; } catch (e) { /* no storage */ }
const STREAM_MS = 50;                // drag live: 20 Hz while the marker changes
const DRAG_IDLE_MS = 300;            // no marker change for this long (and not dragging) -> send the release
const drag = { active: false, lastChange: -1e9, busy: false, endSent: true, errLogged: false, n: 0, refusedKey: null };
const activePath = [];               // per drone: marker path (takeoff frame) of the preset path this page started

const fmt = (x, d = 2) => (x == null || !Number.isFinite(+x) ? "–" : (+x).toFixed(d));
const fmtv = (v, d = 2) => (v ? v.map(x => fmt(x, d)).join(", ") : "–");
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const color = i => COLORS[i % COLORS.length];
const snap = v => +(Math.round(v / SNAP) * SNAP).toFixed(3);
const sameXYZ = (a, b) => a && b && dist(a, b) < 1e-6;
const toRoom = (i, p) => [p[0] + cfg.takeoff_xy_room[i][0], p[1] + cfg.takeoff_xy_room[i][1], p[2]];
const fromRoom = (i, p) => [p[0] - cfg.takeoff_xy_room[i][0], p[1] - cfg.takeoff_xy_room[i][1], p[2]];
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ------------------------------------------------------------------------------------------------- HTTP
async function api(path, body, timeoutMs = 4000, outerCtl = null) {
  const ctl = outerCtl || new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const headers = { "X-CF-Token": AUTH.token, "X-CF-Client": AUTH.clientId };
    const init = body === undefined ? { cache: "no-store", signal: ctl.signal, headers }
      : { method: "POST", headers: { ...headers, "Content-Type": "application/json" }, body: JSON.stringify(body),
          cache: "no-store", signal: ctl.signal };
    const r = await fetch(path, init);
    const txt = await r.text();
    let data = null;
    try { data = txt ? JSON.parse(txt) : null; } catch { data = { raw: txt.slice(0, 300) }; }
    return { ok: r.ok, status: r.status, data };
  } catch (e) {
    return { ok: false, status: 0, data: null, error: e.name === "AbortError" ? "no answer (timeout/aborted)" : String(e.message || e) };
  } finally { clearTimeout(timer); }
}
const errText = r => (r.data && r.data.problems && r.data.problems.length ? r.data.problems.join("; ")
  : r.data && (r.data.error || r.data.message || r.data.raw) ? (r.data.error || r.data.message || r.data.raw)
  : r.error ? r.error : `HTTP ${r.status}`);

/** After a server restart the page's token is stale (every /api call -> 403, E-STOP included). Re-read it from
 *  index.html (same origin only; static files need no token) so the page, and its E-STOP, work again. */
async function refreshToken() {
  const now = performance.now();
  if (now - lastTokenRefresh < 2000) return false;
  lastTokenRefresh = now;
  try {
    const r = await fetch("/", { cache: "no-store" });
    const m = (await r.text()).match(/<meta\s+name="cf-token"\s+content="([^"]*)"/);
    if (m && m[1] && m[1] !== "__CF_TOKEN__" && m[1] !== AUTH.token) {
      AUTH.token = m[1];
      needConfig = true;            // a restarted server may have a different config (mode, n, fence)
      logAction("Server session token changed (server restarted?) — reloaded it and the config", "mid");
      return true;
    }
  } catch (e) { /* server down: the poll loop reports it */ }
  return false;
}

// ------------------------------------------------------------------------------------------------- polling
async function loadConfig() {
  const r = await api("/api/config", undefined, 2000);
  if (r.status === 403) await refreshToken();
  if (!r.ok || !r.data) return false;
  const key = JSON.stringify(r.data);
  if (key !== cfgKey) { cfgKey = key; applyConfig(r.data); }
  needConfig = false;
  return true;
}

async function pollLoop() {
  const t0 = performance.now();
  try {
    if (needConfig) {
      if (await loadConfig()) setConn("up");
      else onPollFail("could not load /api/config");
    } else {
      const r = await api("/api/state", undefined, 1000);
      if (r.ok && r.data && Array.isArray(r.data.drones) && cfg && r.data.drones.length !== cfg.n) needConfig = true;
      else if (r.ok && r.data && Array.isArray(r.data.drones)) { onState(r.data); setConn("up"); }
      else {
        if (r.status === 403) await refreshToken();
        onPollFail(r.error || (r.status === 403 ? `HTTP 403: ${errText(r)}` : `HTTP ${r.status}`));
      }
    }
  } catch (e) { console.error(e); }
  checkHiddenLand();
  const period = conn === "up" ? POLL_MS : DOWN_POLL_MS;
  setTimeout(pollLoop, Math.max(0, period - (performance.now() - t0)));
}

function onPollFail(why) {
  if (conn !== "down" && performance.now() - lastOkPoll > DOWN_AFTER_MS) {
    setConn("down", why);
  } else if (conn === "down") setConn("down", why);
}

function setConn(c, why = "") {
  const was = conn;
  conn = c;
  if (c === "up") { lastOkPoll = performance.now(); $("downBanner").hidden = true; }
  else {
    needConfig = true;   // the server may come back with a different config
    $("downBanner").hidden = false;
    $("downBanner").textContent = `Server not reachable (${why}) — retrying every ${(DOWN_POLL_MS / 1000).toFixed(1)} s. `
      + "Buttons are disabled; E-STOP still tries. Is `python -m ui.server` running?";
    if (was === "up") logAction("Lost contact with the server", "bad");
  }
  if (was === "down" && c === "up") logAction("Server reachable again", "good");
  $("cards").style.opacity = c === "up" ? "" : "0.45";   // stale telemetry while the server is unreachable
  updateControls();
}

function onState(s) {
  st = s;
  const now = performance.now();
  pollStamps.push(now);
  while (pollStamps.length && now - pollStamps[0] > 1000) pollStamps.shift();
  pollHz = pollStamps.length;
  if (S) S.onState(s);
  if (takeControl && iControl()) { takeControl = false; logAction("This window now controls the flight", "good"); }
  updateController();
  updateBanners();
  updateMarkerInfo();
  updateControls();
  renderCards();
  renderEvents();
}

// ------------------------------------------------------------------------------------------------- config
function applyConfig(c) {
  const nChanged = !cfg || cfg.n !== c.n;
  cfg = c;
  if (nChanged) {
    sel = 0;
    markers = Array.from({ length: c.n }, (_, i) => clampToBox(i, [0.5, 0, Math.max(c.takeoff_height ?? 1, c.z_range[0])]));
    preview = null; srvProblems = null;
  }
  const hw = c.mode === "hardware";
  $("hwBanner").hidden = !hw;
  $("hwBanner").textContent = c.terminal_kill === true ? "REAL DRONES — terminal Space/Esc also kills"
    : c.terminal_kill === false ? "REAL DRONES — the terminal kill switch is NOT active (no TTY or --no-keyboard): "
      + "use the E-STOP on this page, or Ctrl-C in the server terminal"
    : "REAL DRONES — use the E-STOP on this page (server did not report whether its terminal kill switch is active)";
  $("marksText").textContent = c.n > 1 ? "Both drones are back on their tape marks" : "The drone is back on its tape mark";
  $("reset").hidden = hw;
  $("landAll").hidden = c.n < 2;
  $("legTruth").innerHTML = hw
    ? `<span class="dot" style="background:${color(0)}"></span>Drone mesh = ESTIMATE (real drones: true pose unknown)`
    : `<span class="dot" style="background:${color(0)}"></span>Drone mesh = true pose (sim only)`;
  $("meta").innerHTML = `${hw ? '<b class="bad">HARDWARE</b>' : "<b>SIM</b>"} · ${c.n} drone${c.n > 1 ? "s" : ""}`
    + ` · policy ${esc(c.policy ?? "?")} · ${c.rate_hz ?? "?"} Hz · max flight ${c.max_flight_s ?? "?"} s<br>`
    + `<span id="live">–</span>`;
  const sw = $("selWrap");
  sw.hidden = c.n < 2;
  sw.innerHTML = c.n < 2 ? "" : '<span class="hint">Marker for</span>' + Array.from({ length: c.n }, (_, i) =>
    `<button data-i="${i}"><span class="dot" style="background:${color(i)}"></span> Drone ${i}</button>`).join("");
  sw.querySelectorAll("button").forEach(b => b.onclick = () => selectDrone(+b.dataset.i));
  if (S) S.build(c);
  selectDrone(Math.min(sel, c.n - 1));
}

function selectDrone(i) {
  sel = i;
  $("selWrap").querySelectorAll("button").forEach(b => b.classList.toggle("on", +b.dataset.i === i));
  $("markerWho").textContent = `drone ${i}`;
  $("markerDot").style.background = color(i);
  writeInputs();
  if (S) { S.setSelected(i); S.drawShape(); }
  drag.endSent = true; drag.active = false;
  updateMarkerInfo(); updateControls(); renderCards(true); renderVerdict();
}

/** Allowed target box of drone i (takeoff frame): config target_lo/target_hi (fence shrunk by the target margin,
 *  z clipped to the trained range); older servers: fence ∩ z_range. */
function targetBox(i) {
  if (cfg.target_lo && cfg.target_hi) return { lo: cfg.target_lo[i], hi: cfg.target_hi[i], fromServer: true };
  const lo = cfg.fence_lo[i], hi = cfg.fence_hi[i];
  return { lo: [lo[0], lo[1], Math.max(lo[2], cfg.z_range[0])], hi: [hi[0], hi[1], Math.min(hi[2], cfg.z_range[1])],
           fromServer: false };
}

function clampToBox(i, p) {
  const { lo, hi } = targetBox(i);
  // snap inward so the snapped value stays inside the box
  const c = (v, a, b) => { const s_ = snap(Math.min(Math.max(v, a), b)); return s_ < a ? s_ + SNAP : s_ > b ? s_ - SNAP : s_; };
  return [c(p[0], lo[0], hi[0]), c(p[1], lo[1], hi[1]), c(p[2], lo[2], hi[2])];
}

// ------------------------------------------------------------------------------------------------- marker
function writeInputs() {
  const m = markers[sel]; if (!m) return;
  $("mx").value = m[0].toFixed(2); $("my").value = m[1].toFixed(2); $("mz").value = m[2].toFixed(2);
}

function setMarker(xyz, src) {
  markers[sel] = xyz;
  clearStalePreview();
  if (src !== "input") writeInputs();
  if (uiMode === "drag") { drag.lastChange = performance.now(); drag.endSent = false; }
  if (S) { S.placeMarker(); S.drawPreview(); S.drawShape(); }
  updateMarkerInfo(); updateControls(); renderVerdict();
}

/** Clamp into the allowed box without snapping (drag live streams millimetres; the server clamps too). */
function clampFree(i, p) {
  const { lo, hi } = targetBox(i);
  return p.map((v, k) => +Math.min(Math.max(v, lo[k]), hi[k]).toFixed(3));
}

function setMode(m) {
  if (!MODES.includes(m)) return;
  uiMode = m;
  try { localStorage.setItem("cf-ui-mode", m); } catch (e) { /* no storage */ }
  $("modeSw").querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.m === m));
  $("pathEd").hidden = m !== "path";
  $("markerTitle").textContent = m === "path" ? "Path centre" : m === "drag" ? "Live marker" : "Marker";
  preview = null; srvProblems = null;
  if (m === "drag" && cfg) {                // start dragging from the active target (else the marker, clamped)
    const t = st && st.drones && st.drones[sel] && st.drones[sel].target;
    const base = t && t.every(Number.isFinite) ? t : markers[sel];
    if (base && base.every(Number.isFinite)) { markers[sel] = clampFree(sel, base); writeInputs(); }
  }
  if (S) { S.placeMarker(); S.drawPreview(); S.drawShape(); }
  updatePathInfo(); updateMarkerInfo(); updateControls(); renderVerdict();
}
$("modeSw").querySelectorAll("button").forEach(b => b.addEventListener("click", e => {
  e.currentTarget.blur(); setMode(b.dataset.m);
}));

for (const id of ["mx", "my", "mz"]) {
  $(id).addEventListener("input", () => {
    const v = ["mx", "my", "mz"].map(k => parseFloat($(k).value));
    if (v.every(Number.isFinite)) setMarker(v, "input");
    else { markers[sel] = v; clearStalePreview(); updateMarkerInfo(); updateControls(); }
  });
  $(id).addEventListener("change", () => { if (markers[sel].every(Number.isFinite)) writeInputs(); });
}

/** Client mirror of the server's target checks (ui/live.check_target + the n=2 separation rule of fix round 1).
 *  The server is authoritative; this only explains early and blocks Go. */
function checkTarget(i, p) {
  if (!cfg) return [];
  if (!p || !p.every(Number.isFinite)) return ["x, y and z must all be numbers"];
  const out = [], ax = "xyz", e = 1e-9;
  const { lo, hi, fromServer } = targetBox(i);
  const why = fromServer ? `safety fence minus ${fmt(cfg.target_margin ?? 0.3, 1)} m margin` : "safety fence";
  for (let k = 0; k < 2; k++) {
    if (p[k] < lo[k] - e || p[k] > hi[k] + e)
      out.push(`${ax[k]} = ${fmt(p[k])} m is outside the allowed range ${fmt(lo[k])} … ${fmt(hi[k])} m (${why})`);
  }
  if (p[2] < lo[2] - e || p[2] > hi[2] + e)
    out.push(`z = ${fmt(p[2])} m is outside the allowed heights ${fmt(lo[2])} … ${fmt(hi[2])} m `
      + `(trained range ${fmt(cfg.z_range[0], 1)}–${fmt(cfg.z_range[1], 1)} m${fromServer ? ", below the fence top minus margin" : ""})`);
  const ref = stepRef(i);
  if (ref && cfg.max_step != null) {
    const d = dist(p, ref);
    if (d > cfg.max_step + e) out.push(`${fmt(d)} m from where the drone is now — more than the ${fmt(cfg.max_step, 1)} m `
      + "max step the policy was trained on (fly there in shorter hops)");
  }
  out.push(...separationProblems(i, p));
  return out;
}

/** n >= 2, mirror of ui/live.check_separation (room frame, HORIZONTAL x/y distances like the runner's separation
 *  trigger, so a drone stacked over another also fails): new target of drone i must be >= min_separation from drone
 *  j's active target and current estimate, and the straight path (estimate i -> target) must stay >= path_separation
 *  from drone j's estimate and from drone j's own path (estimate j -> its active target). */
function separationProblems(i, p, moving = false) {
  if (!cfg || cfg.n < 2 || !st || !st.drones) return [];
  // moving marker (Drag live): the server adds moving_separation_margin and accepts a drag that only moves away
  const add = moving ? (cfg.moving_separation_margin ?? 0.3) : 0;
  const minSep = (cfg.min_separation ?? 0.7) + add, pathSep = (cfg.path_separation ?? cfg.min_path_separation ?? 0.5) + add;
  const flat = q => [q[0], q[1], 0];                        // horizontal distances only
  const out = [], pi = flat(toRoom(i, p));
  const di = st.drones[i], eiE = effEst(i), ei = eiE ? flat(toRoom(i, eiE)) : null;
  const ti = moving && di && di.target && di.target.every(Number.isFinite) ? flat(toRoom(i, di.target)) : null;
  const closer = q => !ti || dist(pi, q) < dist(ti, q) - 1e-3;    // moving: only "closer than now" counts
  for (let j = 0; j < cfg.n; j++) {
    if (j === i) continue;
    const dj = st.drones[j] || {};
    const ejE = effEst(j), ej = ejE ? flat(toRoom(j, ejE)) : null;
    const tj = dj.target && dj.target.every(Number.isFinite) ? flat(toRoom(j, dj.target)) : null;
    if (tj && dist(pi, tj) < minSep && closer(tj))
      out.push(`${fmt(dist(pi, tj))} m (horizontally) from drone ${j}'s active target — needs ≥ ${fmt(minSep, 1)} m between drones`
        + (moving ? " while a marker moves" : ""));
    if (ej && dist(pi, ej) < minSep && closer(ej))
      out.push(`${fmt(dist(pi, ej))} m (horizontally) from drone ${j}'s current position — needs ≥ ${fmt(minSep, 1)} m between drones`
        + (moving ? " while a marker moves" : ""));
    if (ei && ej) {
      const d = segPointDist(ei, pi, ej);
      if (d < pathSep) out.push(`the straight path there passes ${fmt(d)} m (horizontally) from drone ${j} (needs ≥ ${fmt(pathSep, 1)} m)`);
    }
    if (ei && ej && tj) {
      const d = segSegDist(ei, pi, ej, tj);
      if (d < pathSep) out.push(`the straight path there comes ${fmt(d)} m (horizontally) from drone ${j}'s path to its target `
        + `(needs ≥ ${fmt(pathSep, 1)} m)`);
    }
  }
  return out;
}

const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const clamp01 = x => Math.min(1, Math.max(0, x));
function segPointDist(a, b, q) {
  const ab = sub3(b, a), L = dot3(ab, ab);
  const t = L > 1e-12 ? clamp01(dot3(sub3(q, a), ab) / L) : 0;
  return dist([a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]], q);
}
/** Minimum distance between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection 5.1.9). */
function segSegDist(p1, q1, p2, q2) {
  const d1 = sub3(q1, p1), d2 = sub3(q2, p2), r = sub3(p1, p2);
  const a = dot3(d1, d1), e = dot3(d2, d2), f = dot3(d2, r);
  let s_, t;
  if (a <= 1e-12 && e <= 1e-12) return dist(p1, p2);
  if (a <= 1e-12) { s_ = 0; t = clamp01(f / e); }
  else {
    const c = dot3(d1, r);
    if (e <= 1e-12) { t = 0; s_ = clamp01(-c / a); }
    else {
      const b = dot3(d1, d2), den = a * e - b * b;
      s_ = den > 1e-12 ? clamp01((b * f - c * e) / den) : 0;
      t = (b * s_ + f) / e;
      if (t < 0) { t = 0; s_ = clamp01(-c / a); } else if (t > 1) { t = 1; s_ = clamp01((b - c) / a); }
    }
  }
  const c1 = [p1[0] + d1[0] * s_, p1[1] + d1[1] * s_, p1[2] + d1[2] * s_];
  const c2 = [p2[0] + d2[0] * t, p2[1] + d2[1] * t, p2[2] + d2[2] * t];
  return dist(c1, c2);
}

/** Where a step is measured from: the drone's estimate; on the ground (z <= 0.15 m) the server's predict starts
 *  from the takeoff hover above it, so mirror that (a Go from the ground is checked from there too). */
function stepRef(i) {
  const est = effEst(i);
  if (!est) return null;
  return est[2] > 0.15 ? est : [est[0], est[1], cfg.takeoff_height ?? 1.0];
}

/** The estimate the checks and the 3-D view use. Between flights a drone on the ground counts as on its takeoff
 *  mark: its x/y estimate then is stale (the Flow deck counted every hand move since the last reset) and the next
 *  takeoff resets it to (0, 0) where it stands (the server does the same). */
function effEst(i) {
  const d = st && st.drones && st.drones[i], est = d && d.est;
  if (!est || !est.every(Number.isFinite)) return null;
  return staleOnGround(i) ? [0, 0, est[2]] : est;
}
function staleOnGround(i) {
  const d = st && st.drones && st.drones[i], est = d && d.est;
  return !!(est && est.every(Number.isFinite) && !st.flying && est[2] <= 0.15);
}

// ------------------------------------------------------------------------------------------------- preset path
function readPathForm() {
  const num = id => parseFloat($(id).value);
  return { kind: $("pKind").value, axis: $("pAxis").value, size: num("pSize"), speed: num("pSpeed"),
           repeats: Number($("pRep").value) };
}
function pathSpec(i) { const f = readPathForm(); return { ...f, center: markers[i].slice() }; }

/** Shape of the preset path around the marker (takeoff frame), for drawing and the client check. */
function shapePoints(i) {
  const f = readPathForm(), c = markers[i];
  if (!c || !c.every(Number.isFinite) || !(f.size > 0)) return null;
  const a = f.size / 2;
  if (f.kind === "line") {
    const k = "xyz".indexOf(f.axis), p0 = c.slice(), p1 = c.slice();
    p0[k] -= a; p1[k] += a; return [p0, p1];
  }
  const N = f.kind === "circle" ? 96 : 160, pts = [];
  const slant = f.kind === "figure8_slant" ? ((cfg && cfg.path_slant) ?? 0.5) : 0;   // height = slant * x
  for (let j = 0; j <= N; j++) {
    const th = 2 * Math.PI * j / N;
    pts.push(f.kind === "circle" ? [c[0] + a * Math.cos(th), c[1] + a * Math.sin(th), c[2]]
      : [c[0] + a * Math.sin(th), c[1] + 0.5 * a * Math.sin(2 * th), c[2] + slant * a * Math.sin(th)]);
  }
  return pts;
}

/** Duration of the path body (server: the same formula, path_len_k; plus a >= 2 s lead-in from the marker). */
function pathSeconds(f) {
  if (!(f.size > 0 && f.speed > 0 && f.repeats >= 1)) return null;
  const k = (cfg && cfg.path_len_k && cfg.path_len_k[f.kind]) ?? ({ figure8: 3.0486, figure8_slant: 3.2346 }[f.kind] ?? Math.PI);
  return f.repeats * k * f.size / f.speed + (f.kind === "line" ? 0 : 1.0);    // + the speed ramps (circle / 8)
}

/** Peak marker acceleration of the path (server: path_params_problems, the same k v^2 / size) -> problem or null. */
function pathAccelProblem(f) {
  if (!cfg || !(f.size > 0 && f.speed > 0)) return null;
  const k = cfg.path_accel_k && cfg.path_accel_k[f.kind], amax = cfg.max_target_accel;
  if (k == null || amax == null) return null;
  const acc = k * f.speed * f.speed / f.size;
  if (acc <= amax + 1e-9) return null;
  const vmax = Math.min(cfg.max_target_speed ?? 0.5, Math.sqrt(amax * f.size / k));
  const sMin = Math.ceil(k * f.speed * f.speed / amax * 100) / 100;
  return `too tight: ${fmt(acc, 2)} m/s² of marker acceleration > ${fmt(amax, 1)} m/s² (the trained envelope) — at size `
    + `${fmt(f.size)} m use a speed ≤ ${fmt(Math.floor(vmax * 100) / 100)} m/s`
    + (sMin <= ((cfg.path_limits && cfg.path_limits.size[1]) ?? 4) ? `, or at ${fmt(f.speed)} m/s a size ≥ ${fmt(sMin)} m` : "");
}

/** Client mirror of ui/live.check_path (+ separation from the other drone's estimate / target). Server decides. */
function checkPathClient(i) {
  if (!cfg) return [];
  const f = readPathForm(), c = markers[i];
  if (!c || !c.every(Number.isFinite)) return ["the path centre needs finite x, y, z"];
  const L = cfg.path_limits || { size: [0.1, 4], speed: [0.05, 0.5], repeats: [1, 20] };
  const vmax = Math.min(cfg.max_target_speed ?? 0.5, L.speed[1]);
  const out = [];
  if (!(f.size >= L.size[0] && f.size <= L.size[1])) out.push(`size must be ${L.size[0]}–${L.size[1]} m`);
  if (!(f.speed >= L.speed[0] && f.speed <= vmax + 1e-9))
    out.push(`speed must be ${L.speed[0]}–${vmax} m/s (the marker speed cap = the trained maximum)`);
  if (!(Number.isInteger(f.repeats) && f.repeats >= L.repeats[0] && f.repeats <= L.repeats[1]))
    out.push(`repeats must be a whole number ${L.repeats[0]}–${L.repeats[1]}`);
  const accP = pathAccelProblem(f);
  if (accP) out.push(accP);
  const pts = shapePoints(i);
  if (pts) {
    const { lo, hi } = targetBox(i), ax = "xyz";
    for (let k = 0; k < 3; k++) {
      let worst = null;
      for (const p of pts) if (p[k] < lo[k] - 1e-9 || p[k] > hi[k] + 1e-9)
        if (worst == null || Math.max(lo[k] - p[k], p[k] - hi[k]) > Math.max(lo[k] - worst, worst - hi[k])) worst = p[k];
      if (worst != null) out.push(`the path leaves the allowed volume: ${ax[k]} reaches ${fmt(worst)} m (allowed ${fmt(lo[k])} … ${fmt(hi[k])} m)`);
    }
    const T = pathSeconds(f);
    if (T != null && T > (cfg.max_path_s ?? 150)) out.push(`the path takes about ${fmt(T, 0)} s (max ${cfg.max_path_s ?? 150} s)`);
    if (cfg.n > 1 && st && st.drones) {
      const minSep = (cfg.min_separation ?? 0.7) + (cfg.moving_separation_margin ?? 0);   // a moving marker
      for (let j = 0; j < cfg.n; j++) {
        if (j === i) continue;
        const dj = st.drones[j] || {};
        for (const [what, q] of [["current position", effEst(j)], ["target", dj.target]]) {
          if (!q || !q.every(Number.isFinite)) continue;
          const qr = toRoom(j, q);
          const d = Math.min(...pts.map(p => { const r = toRoom(i, p); return Math.hypot(r[0] - qr[0], r[1] - qr[1]); }));
          if (d < minSep) out.push(`the path comes ${fmt(d)} m (horizontally) from drone ${j}'s ${what} — needs ≥ ${fmt(minSep, 1)} m`);
        }
      }
    }
  }
  return out;
}

function updatePathInfo() {
  const f = readPathForm();
  $("pAxisWrap").hidden = f.kind !== "line";
  const T = pathSeconds(f);
  const rise = ((cfg && cfg.path_slant) ?? 0.5) * f.size / 2;
  const shape = f.kind === "circle" ? `circle Ø ${fmt(f.size)} m` : f.kind === "figure8" ? `figure-8 ${fmt(f.size)} × ${fmt(f.size / 2)} m`
    : f.kind === "figure8_slant" ? `slanted figure-8 ${fmt(f.size)} × ${fmt(f.size / 2)} m, one loop ${fmt(rise)} m above the marker, the other ${fmt(rise)} m below`
    : `line ${fmt(f.size)} m along ${f.axis} (there and back)`;
  const k = cfg && cfg.path_accel_k ? cfg.path_accel_k[f.kind] : null;
  const acc = k != null && f.size > 0 && f.speed > 0 ? k * f.speed * f.speed / f.size : null;
  $("pInfo").textContent = `${shape} at ${fmt(f.speed)} m/s${f.kind === "line" ? " peak" : ""}, ×${f.repeats}`
    + (T != null ? ` ≈ ${fmt(T, 0)} s` : "") + " + a ≥ 2 s lead-in from the marker's current point. Centre = the marker."
    + (acc != null ? ` Peak marker acceleration ${fmt(acc, 2)} m/s² (max ${fmt(cfg.max_target_accel ?? 1.5, 1)}).` : "");
}
for (const id of ["pKind", "pAxis", "pSize", "pSpeed", "pRep"]) {
  $(id).addEventListener("input", () => {
    if (preview && preview.drone === sel) { preview = null; if (S) S.drawPreview(); renderVerdict(); }
    srvProblems = null;
    if (S) S.drawShape();
    updatePathInfo(); updateMarkerInfo(); updateControls();
  });
}

/** Problems shown for the selected mode (server authoritative): point = the target checks; drag = separation only
 *  (the server clamps into the box and caps the speed); path = the whole path. */
function modeProblems(i) {
  const m = markers[i];
  if (uiMode !== "point" && cfg && cfg.moving_modes_blocked) return [cfg.moving_modes_blocked];
  if (uiMode === "path") return checkPathClient(i);
  if (uiMode === "drag") {
    if (!m || !m.every(Number.isFinite)) return ["x, y and z must all be numbers"];
    const c = clampFree(i, m), out = separationProblems(i, c, true);
    if (dist(c, m) > 1e-6) out.push(`outside the allowed volume: the drone follows the nearest allowed point (${fmtv(c)})`);
    return out;
  }
  return checkTarget(i, m);
}

function updateMarkerInfo() {
  if (!cfg) return;
  const m = markers[sel];
  const probs = modeProblems(sel);
  const srv = srvProblems && srvProblems.drone === sel && sameXYZ(srvProblems.xyz, m) ? srvProblems : null;
  const ref = stepRef(sel);
  const onGround = ref && st.drones[sel].est[2] <= 0.15;
  const step = ref && m.every(Number.isFinite) ? dist(m, ref) : null;
  const stepEl = $("mStep");
  stepEl.textContent = step == null ? "– (no estimate yet)" : `${fmt(step)} m${onGround ? " (from takeoff hover)" : ""}`;
  stepEl.className = step != null && step > cfg.max_step ? "bad" : "";
  $("problems").innerHTML = probs.map(p => `<div>✗ ${esc(p)}</div>`).join("")
    + (srv ? srv.list.map(p => `<div class="srv">server (${esc(srv.from)}): ${esc(p)}</div>`).join("") : "");
  if (S) S.setMarkerBad(probs.length > 0 || !!(srv && srv.list.length), probs[0] || (srv && srv.list[0]) || "");
}

// ------------------------------------------------------------------------------------------------- buttons
function updateControls() {
  const up = conn === "up" && !!cfg;
  const ph = (st && st.phase) || [];
  const flying = !!(st && st.flying);
  const anyAir = ph.some(p => AIR.has(p));
  const m = markers[sel];
  const finite = !!m && m.every(Number.isFinite);
  const probs = up ? modeProblems(sel) : [];
  const set = (id, dis) => { $(id).disabled = dis; };
  const path = uiMode === "path", dragM = uiMode === "drag";
  $("preview").hidden = dragM; $("go").hidden = dragM; $("hold").hidden = uiMode === "point";
  const point = uiMode === "point";
  // Point & Go on the ground: one click = take off, fly to the marker, land on arrival (POST /api/mission)
  const allGround = !flying && !anyAir;
  $("go").textContent = path ? "Go path" : allGround ? "Go (take off → marker → land)" : "Go";
  $("hold").textContent = path ? "Stop path" : "Stop";
  const dmode = st && st.drones && st.drones[sel] ? st.drones[sel].mode : null;
  set("hold", !up || ph[sel] !== "policy" || busy.hold || !(dmode === "path" || dmode === "stream")
    || (otherControls() && !takeControl));
  const blocked = st && st.can_takeoff === false ? (st.blocked || "server refuses takeoff now") : null;
  const needMarks = !!(st && st.needs_mark_confirm);
  $("marksWrap").hidden = !needMarks || flying || anyAir;
  const marksMissing = needMarks && !$("marks").checked;
  set("takeoff", !up || !st || flying || anyAir || busy.takeoff || !!blocked || marksMissing);
  const calibrating = !!(st && st.calibrating);
  set("calibrate", !up || !st || flying || anyAir || busy.calibrate || calibrating
    || !!(blocked && !/not on the takeoff mark/.test(blocked)));
  $("calibrate").textContent = calibrating ? "Calibrating…" : "Calibrate";
  renderCalib();
  $("takeoff").title = blocked ? `Take off blocked: ${blocked}`
    : marksMissing ? "Confirm that the drones are back on their tape marks first"
    : "Take off all drones (HL takeoff, then policy hover)";
  const otherCtl = otherControls();
  set("preview", !up || !finite || busy.predict || (path && probs.some(p => /must be/.test(p))));
  const goGround = point && allGround && !!st && !blocked && !marksMissing && !busy.takeoff;
  set("go", !up || !(ph[sel] === "policy" || goGround) || probs.length > 0 || busy.target
    || (ph[sel] === "policy" && otherCtl && !takeControl));
  set("land", !up || !LANDABLE.has(ph[sel]) || busy.land);
  set("landAll", !up || !ph.some(p => LANDABLE.has(p)) || busy.land);
  set("reset", !up || !st || flying || anyAir || busy.reset);
  set("replay", !up || !st || flying || anyAir || busy.replay || !(st.last_result && st.last_result.dir));
  $("replay").textContent = busy.replay ? "Saving replay…" : "Save replay";
  $("preview").textContent = busy.predict ? "Previewing…" : path ? "Preview path" : "Preview";
  let why = "";
  if (!up) why = "Waiting for the server…";
  else if (busy.target) why = "Sending target…";
  else if (st && st.preparing) why = "Preparing the flight (preflight checks)…";
  else if (st && st.calibrating) why = "Calibrating: keep the drone still on its takeoff mark…";
  else if (!flying && !anyAir && st && st.can_takeoff === false) why = `Take off blocked: ${st.blocked || "server refuses"}`;
  else if (!flying && !anyAir && marksMissing) why = "Put the drones back on their tape marks, tick the box, then Go.";
  else if (st && st.mission && st.mission.drone === sel) why = st.mission.stage === "takeoff"
    ? `Taking off; drone ${sel} then flies to the marker and lands once there.`
    : `Flying to the marker; lands once within ${fmt(st.mission.arrive_tol_m * 100, 0)} cm for ${fmt(st.mission.arrive_hold_s, 0)} s.`;
  else if (point && allGround && !probs.length)
    why = (st && st.calibration && st.calibration.current && st.calibration.status === "ok")
      ? `Go: drone ${sel} takes off, flies to the marker and lands there.`
      : `Press Calibrate first (drone on its mark; the motors spin briefly, no flight). Then Go: drone ${sel} takes off, flies to the marker and lands there.`;
  else if (otherCtl && !takeControl && ph[sel] === "policy")
    why = "Another window controls this flight: press “Take control” to fly from here (Land always works).";
  else if (ph[sel] !== "policy") {
    const w = (PHASE_WORDS[ph[sel]] || [ph[sel] || "unknown"])[0];
    why = ph[sel] === "idle" || ph[sel] === "landed" || !ph[sel]
      ? `Go needs drone ${sel} in the air under the policy (now: ${w}). Take off first.`
      : `Go needs drone ${sel} under the policy (now: ${w}).`;
  } else if (!path && dragM && cfg.moving_modes_blocked) why = cfg.moving_modes_blocked;
  else if (dragM) why = probs.some(p => /drone \d/.test(p)) ? "Drag live: the server refuses points this close to the other drone (the marker holds)."
    : drag.active || !drag.endSent ? `Drag live: streaming the marker to drone ${sel} (${drag.n} points sent).`
    : `Drag live: drag the marker (or change x/y/z) — drone ${sel} follows it at up to ${fmt(cfg.max_target_speed ?? 0.5, 1)} m/s.`;
  else if (probs.length) why = path ? "Go path is blocked until the whole path is valid (see red text)."
    : "Go is blocked until the marker is valid (see red text).";
  else why = path ? `Go path starts the ${readPathForm().kind} for drone ${sel} from where its marker is now. Preview first if unsure.`
    : `Go sends the marker to drone ${sel}. Preview first if unsure.`;
  $("why").textContent = why;
  const va = cfg && cfg.policy_velocity_aware;
  const fs = st && st.flight_s, warnS = cfg && cfg.flight_warn_s;
  $("modeHint").innerHTML = uiMode === "point" || !cfg ? "" : (cfg.moving_modes_blocked
    ? `<span class="bad">${esc(cfg.moving_modes_blocked)}</span>`
    : (va ? `<span class="good">Policy ${esc(cfg.policy)} also sees the marker's velocity</span> (moving-marker model / tracking expert).`
      : `<span class="mid">Policy ${esc(cfg.policy)} sees only the marker's position</span>: expect it to trail a moving marker `
        + "by about speed × 0.5 s (≈ 20 cm at 0.4 m/s). Compare with the tracking model (MLP #2) or --policy expert-track.")
      + ` The position estimate drifts more the longer the drones fly: keep moving-marker flights short (land and take off`
      + ` again to reset it)${fs != null && warnS != null && fs > warnS
        ? ` — <span class="mid">this flight is ${fmt(fs, 0)} s old (&gt; ${fmt(warnS, 0)} s)</span>` : ""}.`);
}

function logAction(text, cls = "") {
  const el = document.createElement("div");
  const t = new Date().toLocaleTimeString([], { hour12: false });
  el.innerHTML = `<span class="hint">${t}</span> <span class="${cls}">${esc(text)}</span>`;
  $("actions").prepend(el);
  while ($("actions").children.length > 30) $("actions").lastChild.remove();
}

function blurAfterClick(id, fn) {
  $(id).addEventListener("click", e => { e.currentTarget.blur(); fn(); });
}

/** Calibrate checklist (POST /api/calibrate; /api/state.calibration). */
function renderCalib() {
  const el = $("calib"), c = st && st.calibration;
  if (!c || (!c.current && c.status !== "running")) { el.hidden = true; return; }
  el.hidden = false;
  const head = c.status === "running" ? `<h3 class="mid">Calibrating… ${esc(c.step || "")}</h3>`
    : c.status === "ok" ? `<h3 class="good">✓ Ready to fly — place the marker and press Go</h3>`
    : `<h3 class="bad">✗ Not ready — fix the red items, then Calibrate again</h3>`;
  const rows = c.checks.map(k => {
    const mark = k.ok ? `<span class="good">✓</span>` : k.severity === "error" ? `<span class="bad">✗</span>` : `<span class="mid">!</span>`;
    const name = (cfg && cfg.n > 1 && k.drone >= 0 ? `D${k.drone} ` : "") + k.name;
    const v = k.value == null ? "" : typeof k.value === "string" ? k.value : JSON.stringify(k.value);
    return `${mark}<span>${esc(name)}</span><span class="hint">${esc(v.length > 40 ? v.slice(0, 40) + "…" : v)}</span>`
      + (k.msg && (!k.ok || k.name === "thrust calibration") ? `<span></span><span class="msg">${esc(k.msg)}</span>` : "");
  }).join("");
  const html = head + `<div class="ck">${rows}</div>`;
  if (el.innerHTML !== html) el.innerHTML = html;
}

blurAfterClick("calibrate", async () => {
  busy.calibrate = true; updateControls();
  const r = await api("/api/calibrate", {});
  busy.calibrate = false;
  if (r.ok) logAction("Calibrate: motors spin one by one (hands clear), then sensor checks — keep the drone still on its mark", "good");
  else logAction(`Calibrate refused: ${errText(r)}`, "bad");
  updateControls();
});

blurAfterClick("takeoff", async () => {
  busy.takeoff = true; updateControls();
  const body = { drones: null };
  if (st && st.needs_mark_confirm && $("marks").checked) body.confirm_on_marks = true;
  const r = await api("/api/takeoff", body);
  busy.takeoff = false;
  if (r.ok) {
    logAction(`Take off: all drones${body.confirm_on_marks ? " (on marks confirmed)" : ""}`, "good");
    $("marks").checked = false; takeControl = false;
    if (S) S.clearTrails();
  }
  else logAction(`Take off refused: ${errText(r)}`, "bad");
  updateControls();
});

blurAfterClick("go", async () => {
  if (uiMode === "path") return goPath();
  const i = sel, xyz = markers[i].slice();
  const probs = checkTarget(i, xyz);
  if (probs.length) { logAction(`Go not sent: ${probs[0]}`, "bad"); return; }
  busy.target = true; updateControls();
  const body = { drone: i, xyz };
  if (takeControl && otherControls()) body.take_control = true;
  if (st && st.needs_mark_confirm && $("marks").checked) body.confirm_on_marks = true;
  const r = await api("/api/mission", body);
  busy.target = false;
  if (r.ok && r.data && r.data.ok !== false) {
    logAction(`Go: drone ${i} → (${fmtv(xyz)}) accepted${r.data.took_off ? ", taking off" : ""}; lands on arrival`
      + `${body.take_control ? " (took control)" : ""}`, "good");
    if (r.data.took_off) { $("marks").checked = false; takeControl = false; if (S) S.clearTrails(); }
    srvProblems = null;
  } else {
    const list = r.data && r.data.problems && r.data.problems.length ? r.data.problems : [errText(r)];
    srvProblems = { drone: i, xyz, list, from: "Go" };
    logAction(`Go rejected for drone ${i}: ${list.join("; ")}`, "bad");
  }
  updateMarkerInfo(); updateControls();
});

/** What a preview was computed for: the mode, the marker and (path mode) the path form. A preview whose key no
 *  longer matches is stale (its ghost path and verdict are cleared). */
function previewKey(i) {
  return JSON.stringify([uiMode, markers[i], uiMode === "path" ? readPathForm() : null]);
}

blurAfterClick("preview", async () => {
  const i = sel, xyz = markers[i].slice(), key = previewKey(i), isPath = uiMode === "path";
  if (predictCtl) predictCtl.abort();
  const ctl = predictCtl = new AbortController();
  busy.predict = true; updateControls();
  const t0 = performance.now();
  const body = isPath ? { drone: i, path: pathSpec(i) } : { drone: i, xyz };
  const r = await api("/api/predict", body, 30000, ctl);
  if (predictCtl === ctl) { predictCtl = null; busy.predict = false; }
  if (ctl.signal.aborted && r.status === 0) { updateControls(); return; }
  if (i !== sel || key !== previewKey(i)) {               // marker/drone/path changed while computing: drop it
    logAction(`Preview for drone ${i} → (${fmtv(xyz)}) discarded: the marker or path changed meanwhile`, "");
    updateControls(); return;
  }
  const secs = ((performance.now() - t0) / 1000).toFixed(1);
  const d = r.data || {};
  const what = isPath ? `${body.path.kind} around (${fmtv(xyz)})` : `(${fmtv(xyz)})`;
  if (r.ok && d.ok !== false && Array.isArray(d.path)) {
    preview = { drone: i, xyz, key, path: d.path, hz: d.hz, verdict: d.verdict, problems: d.problems || [],
                targetPath: d.target_path || null, isPath, lead: d.lead_in_s, duration: d.duration_s };
    if (srvProblems && srvProblems.drone === i && srvProblems.from === "Preview") srvProblems = null;
    const v = verdictWords(d.verdict);
    logAction(`Preview drone ${i} → ${what}: ${v ? v.text : "no verdict"} (${secs} s to compute)`, v ? v.cls : "");
  } else {
    const list = d.problems && d.problems.length ? d.problems : [errText(r)];
    if (!preview || preview.drone === i) preview = null;   // a rejected preview shows no path and no verdict
    srvProblems = { drone: i, xyz, list, from: "Preview" };
    logAction(`Preview rejected for drone ${i}: ${list.join("; ")}`, "bad");
  }
  if (S) { S.drawPreview(); S.drawShape(); }
  renderVerdict(); updateMarkerInfo(); updateControls();
});

async function goPath() {
  const i = sel, spec = pathSpec(i), xyz = markers[i].slice();
  const probs = checkPathClient(i);
  if (probs.length) { logAction(`Go path not sent: ${probs[0]}`, "bad"); return; }
  busy.target = true; updateControls();
  const body = { drone: i, ...spec };
  if (takeControl && otherControls()) body.take_control = true;
  const r = await api("/api/path", body, 8000);
  busy.target = false;
  if (r.ok && r.data && r.data.ok !== false) {
    activePath[i] = r.data.target_path || null;
    logAction(`Go path: drone ${i} ${spec.kind} around (${fmtv(xyz)}) — ${fmt(r.data.duration_s, 1)} s incl. `
      + `${fmt(r.data.lead_in_s, 1)} s lead-in${body.take_control ? " (took control)" : ""}`, "good");
    srvProblems = null;
    if (S) S.drawShape();
  } else {
    const list = r.data && r.data.problems && r.data.problems.length ? r.data.problems : [errText(r)];
    srvProblems = { drone: i, xyz, list, from: "Go path" };
    logAction(`Go path rejected for drone ${i}: ${list.join("; ")}`, "bad");
  }
  updateMarkerInfo(); updateControls();
}

blurAfterClick("hold", async () => {
  const i = sel;
  busy.hold = true; updateControls();
  const body = { drone: i };
  if (takeControl && otherControls()) body.take_control = true;
  drag.endSent = true; drag.active = false;                // a Stop also ends this page's drag stream
  const r = await api("/api/hold", body);
  busy.hold = false;
  if (r.ok && (!r.data || r.data.ok !== false)) logAction(`Stop: drone ${i}'s marker holds at (${fmtv(r.data && r.data.target)})`, "mid");
  else logAction(`Stop refused (drone ${i}): ${errText(r)}`, "bad");
  updateControls();
});

// ------------------------------------------------------------------------------------------------- drag live
/** 20 Hz while the marker changes (gizmo drag, typed / arrow-key-held x/y/z); one request in flight at most, so
 *  with the 20 Hz state poll and a Preview the browser's 6-connection limit is never reached (E-STOP always has a
 *  slot). Release (no change for 300 ms, gizmo let go) sends {end: true}: the server takes the marker to that point
 *  and stops it there. If this page stops sending, the server holds the marker after 0.5 s by itself. */
async function streamTick() {
  if (uiMode !== "drag" || drag.busy || !cfg || conn !== "up" || cfg.moving_modes_blocked) return;
  const now = performance.now();
  const moving = drag.active || now - drag.lastChange < DRAG_IDLE_MS;
  if (!moving && drag.endSent) return;
  const i = sel, ph = st && st.phase ? st.phase[i] : null;
  if (ph !== "policy" || (otherControls() && !takeControl)) { drag.endSent = true; return; }
  const m = markers[i];
  if (!m || !m.every(Number.isFinite)) return;
  const end = !moving, xyz = clampFree(i, m);
  // a refused point (separation) is not re-sent every tick while the marker stays on it: the server already holds
  const key = `${i}:${xyz.map(v => v.toFixed(3)).join(",")}`;
  if (drag.refusedKey === key) { if (end) drag.endSent = true; return; }
  const body = { drone: i, xyz, end };
  if (takeControl && otherControls()) body.take_control = true;
  drag.busy = true;
  const r = await api("/api/stream", body, 1000);
  drag.busy = false;
  if (end) drag.endSent = true;
  if (r.ok && r.data && r.data.ok !== false) {
    drag.refusedKey = null;
    drag.n++;
    if (drag.errLogged || (srvProblems && srvProblems.from === "Drag live")) { srvProblems = null; updateMarkerInfo(); }
    drag.errLogged = false;
    if (end) { logAction(`Drag live: drone ${i} released at (${fmtv(r.data.goal)})${r.data.clamped ? " (clamped into the allowed volume)" : ""}`, "good"); drag.n = 0; }
  } else {
    const list = r.data && r.data.problems && r.data.problems.length ? r.data.problems : [errText(r)];
    srvProblems = { drone: i, xyz: m.slice(), list, from: "Drag live" };
    if (r.status === 400) drag.refusedKey = key;
    if (!drag.errLogged) logAction(`Drag live refused for drone ${i}: ${list.join("; ")}`, "bad");
    drag.errLogged = true;
    updateMarkerInfo();
  }
  updateControls();
}
setInterval(streamTick, STREAM_MS);

async function land(drones, why = "") {
  busy.land = true; updateControls();
  const body = { drones };
  // Landing must always work from any window: when another window controls the flight, take control to land.
  if (otherControls()) body.take_control = true;
  const r = await api("/api/land", body);
  busy.land = false;
  const who = drones ? `drone ${drones.join(", ")}` : "all drones";
  if (r.ok && (!r.data || r.data.ok !== false))
    logAction(`Land: ${who}${why ? ` (${why})` : ""}${body.take_control ? " — took control from the other window" : ""}`, "mid");
  else logAction(`Land refused (${who}): ${errText(r)}`, "bad");
  updateControls();
}
blurAfterClick("land", () => land([sel]));
blurAfterClick("landAll", () => land(null));

blurAfterClick("reset", async () => {
  busy.reset = true; updateControls();
  const r = await api("/api/reset", {}, 15000);
  busy.reset = false;
  if (r.ok && (!r.data || r.data.ok !== false)) { logAction("Sim reset", "good"); preview = null; $("marks").checked = false; if (S) { S.clearTrails(); S.drawPreview(); } renderVerdict(); }
  else logAction(`Reset refused: ${errText(r)}`, "bad");
  updateControls();
});

blurAfterClick("replay", async () => {
  busy.replay = true; updateControls();
  $("replayOut").textContent = "Flying the same path in the sim…";
  const r = await api("/api/replay", {}, 200000);
  busy.replay = false;
  if (r.ok && r.data && r.data.ok) {
    $("replayOut").innerHTML = `Replay saved: <a href="${esc(r.data.url)}" target="_blank" rel="noopener">open ${esc(r.data.name)}</a>`;
    logAction(`Replay saved: ${r.data.name}`, "good");
    window.open(r.data.url, "_blank", "noopener");
  } else {
    $("replayOut").textContent = "";
    logAction(`Replay failed: ${errText(r)}`, "bad");
  }
  updateControls();
});

// E-STOP display (sending happens in index.html).
document.addEventListener("estop-sent", e => {
  $("estop").classList.add("sent");
  logAction(`E-STOP sent (${e.detail.src})`, "bad");
  if (predictCtl) { predictCtl.abort(); }   // free a browser connection slot; the stop never waits on it
});
document.addEventListener("estop-result", e => {
  const d = e.detail;
  if (d.ok) logAction(`E-STOP acknowledged by server${d.attempt > 1 ? ` (attempt ${d.attempt})` : ""}`, "bad");
  else logAction(`E-STOP request failed (attempt ${d.attempt}): ${d.error} — retrying for 5 s`, "bad");
});

// ------------------------------------------------------------------------------------------------- verdict
/** Plain-words verdict. The predictor's errors are honest only when named: "by its own estimate" (what the
 *  controller steers) vs "real position" (sim truth of the prediction, includes Flow-deck drift). */
function verdictWords(v) {
  if (!v) return null;
  const cm = x => `${fmt(x * 100, 0)} cm`;
  const truth = v.final_err_true != null
    ? `; in this prediction the real position ended ${cm(v.final_err_true)} away (Flow-deck drift)` : "";
  if (v.crashed) return { cls: "bad", text: "crashes in this prediction" };
  if ("track_err_est_mean" in v && v.track_err_est_mean != null) {
    const e = v.track_err_est_mean, cls = e <= 0.10 ? "good" : e <= 0.20 ? "mid" : "bad";
    return { cls, text: `${e <= 0.10 ? "tracks" : "follows"} the moving marker: by its own estimate ${cm(e)} off on average `
      + `(max ${cm(v.track_err_est_max)}) after the lead-in`
      + (v.track_err_true_mean != null ? `; in this prediction the real position was ${cm(v.track_err_true_mean)} off on average (Flow-deck drift)` : "") };
  }
  if ("holds_10cm_est" in v || "final_err_est" in v) {
    if (v.holds_10cm_est) return { cls: "good", text: "settles on the target by its own estimate"
      + (v.time_to_10cm_est != null ? ` in ${fmt(v.time_to_10cm_est, 1)} s` : "") + truth };
    if (v.final_err_est != null && v.final_err_est <= 0.25)
      return { cls: "mid", text: `gets within ${cm(v.final_err_est)} by its own estimate but does not settle within 10 cm` + truth };
    return { cls: "bad", text: "won't reach the target"
      + (v.final_err_est != null ? ` (by its own estimate it ends ${cm(v.final_err_est)} away)` : "") + truth };
  }
  // older server: only first-passage flags on the predicted true position
  if (v.reached_10cm) return { cls: "mid", text: "passes within 10 cm of the target in this prediction"
    + (v.time_to_10cm != null ? ` after ${fmt(v.time_to_10cm, 1)} s` : "") + " (not a settling guarantee)" };
  if (v.reached_25cm) return { cls: "mid", text: "gets within 25 cm in this prediction (not 10 cm)" };
  return { cls: "bad", text: "won't reach" };
}

/** Drop the preview of the selected drone once the marker no longer matches it (no stale ghost path / verdict). */
function clearStalePreview() {
  if (preview && preview.drone === sel && preview.key !== previewKey(sel)) {
    preview = null;
    if (S) S.drawPreview();
    renderVerdict();
  }
}

function renderVerdict() {
  const el = $("verdict");
  if (!preview || preview.drone !== sel) { el.innerHTML = ""; el.className = ""; return; }
  const v = verdictWords(preview.verdict), vd = preview.verdict || {};
  const dur = preview.hz ? preview.path.length / preview.hz : null;
  const cm = x => (x != null ? fmt(x * 100, 1) + " cm" : "–");
  el.className = "";
  el.innerHTML = (v ? `<div class="big">Preview${preview.isPath ? " path" : ""}: <span class="${v.cls}">${esc(v.text)}</span></div>` : "<div>Preview: no verdict</div>")
    + `<div class="hint">end error by its estimate ${cm(vd.final_err_est)} · real (predicted) ${cm(vd.final_err_true ?? vd.final_err)}`
    + ` · max tilt ${vd.max_tilt_deg != null ? fmt(vd.max_tilt_deg, 0) + "°" : "–"}`
    + (dur ? ` · ${fmt(dur, 1)} s simulated` : "") + (preview.isPath && preview.lead != null ? ` incl. ${fmt(preview.lead, 1)} s lead-in` : "")
    + (vd.status ? ` · ${esc(vd.status)}` : "") + "</div>";
}

// ------------------------------------------------------------------------------------------------- status
let lastCardsAt = 0;
function renderCards(force = false) {
  if (!cfg) return;
  const now = performance.now();
  if (!force && now - lastCardsAt < 100) return;    // 10 Hz is plenty for text
  lastCardsAt = now;
  const ds = (st && st.drones) || [];
  const html = Array.from({ length: cfg.n }, (_, i) => {
    const d = ds[i] || {};
    const ph = st && st.phase ? st.phase[i] : null;
    const [pw, pc] = PHASE_WORDS[ph] || [ph || "–", ""];
    const v = d.vbat, age = d.age_ms, err = d.err_est;
    const vc = v == null ? "" : v < 3.1 ? "bad" : v < 3.4 ? "mid" : "good";
    const ac = age == null ? "" : age > 100 ? "bad" : age > 40 ? "mid" : "good";
    const ec = err == null ? "" : err <= 0.10 ? "good" : err <= 0.25 ? "mid" : "bad";
    const trueErr = d.truth && d.target ? dist(d.truth, d.target) : null;
    const drift = d.truth && d.est ? dist(d.truth, d.est) : null;
    const speed = d.vel ? Math.hypot(...d.vel) : null;
    return `<div class="card ${i === sel && cfg.n > 1 ? "sel" : ""}" data-i="${i}">
      <h2><span class="dot" style="background:${color(i)}"></span>Drone ${i}
        <span class="phase ${pc}">${esc(pw)}</span></h2>
      <div class="kv">
        <span>Battery</span><b class="${vc}">${v == null ? "–" : fmt(v, 2) + " V"}</b>
        <span>Telemetry age</span><b class="${ac}">${age == null ? "–" : fmt(age, 0) + " ms"}</b>
        <span>Estimate (x, y, z)</span><b>${fmtv(d.est)}${staleOnGround(i) && Math.hypot(d.est[0], d.est[1]) > 0.05
          ? ` <span class="hint">(old: resets to 0, 0 at takeoff)</span>` : ""}</b>
        <span>Active target</span><b>${d.target ? fmtv(d.target) : "none"}</b>
        <span>Distance to target (estimate)</span><b class="${ec}">${err == null ? "–" : fmt(err * 100, 1) + " cm"}${
          d.err_est_avg != null ? ` <span class="hint">· 2 s avg ${fmt(d.err_est_avg * 100, 1)}</span>` : ""}</b>
        ${trueErr != null ? `<span>True distance to target (sim)</span><b>${fmt(trueErr * 100, 1)} cm${
          d.err_true_avg != null ? ` <span class="hint">· 2 s avg ${fmt(d.err_true_avg * 100, 1)}</span>` : ""}</b>` : ""}
        ${d.mode ? `<span>Marker</span><b>${esc(MODE_WORDS[d.mode] || d.mode)}</b>
        <span>Marker velocity</span><b>${d.target_vel ? fmtv(d.target_vel) + ` · <span class="${d.marker_speed > 0 ? "good" : ""}">${fmt(d.marker_speed, 2)} m/s</span>` : "–"}</b>` : ""}
        ${trackRow(d.track)}
        ${drift != null ? `<span>Estimate drift (sim)</span><b>${fmt(drift * 100, 1)} cm</b>` : ""}
        ${st && st.flight_s != null && AIR.has(ph) ? `<span>In the air</span><b class="${
          st.flight_s > (cfg.flight_warn_s ?? 60) && (d.mode === "stream" || d.mode === "path" || uiMode !== "point") ? "mid" : ""}">${
          fmtDur(st.flight_s)}${st.flight_s > (cfg.flight_warn_s ?? 60) && (d.mode === "stream" || d.mode === "path" || uiMode !== "point")
          ? " · estimate drift grows: land soon" : ""}</b>` : ""}
        <span>Speed</span><b>${speed == null ? "–" : fmt(speed, 2) + " m/s"}</b>
        <span>Roll / pitch</span><b>${d.rpy_deg ? fmt(d.rpy_deg[0], 0) + "° / " + fmt(d.rpy_deg[1], 0) + "°" : "–"}</b>
      </div></div>`;
  }).join("");
  $("cards").innerHTML = html;
  if (cfg.n > 1) $("cards").querySelectorAll(".card").forEach(c => c.onclick = () => selectDrone(+c.dataset.i));
  const live = document.getElementById("live");
  if (live) {
    live.innerHTML = conn === "up"
      ? `server t ${fmt(st && st.t, 1)} s · ${st && st.flying ? '<b class="good">flight running</b>' : "no flight running"}`
        + ` · polling <span class="${pollHz < 15 ? "mid" : ""}">${pollHz} Hz</span>`
      : '<span class="bad">server not reachable</span>';
  }
}

const fmtDur = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

/** Preset path progress + the server's running mean tracking error (estimate; truth in sim) after the lead-in. */
function trackRow(tr) {
  if (!tr) return "";
  const cm = x => (x == null ? "–" : fmt(x * 100, 1) + " cm");
  const prog = tr.done ? `done (${esc(tr.end || "")})` : (tr.t != null && tr.t < tr.lead_in_s ? "lead-in " : "")
    + `${fmt(tr.t, 1)} / ${fmt(tr.duration_s, 1)} s`;
  const e = tr.mean_err_est, ec = e == null ? "" : e <= 0.10 ? "good" : e <= 0.20 ? "mid" : "bad";
  return `<span>Path (${esc(tr.kind)})</span><b>${prog}</b>
    <span>Path tracking error (estimate)</span><b class="${ec}">mean ${cm(e)} · max ${cm(tr.max_err_est)}</b>`
    + (tr.mean_err_true != null ? `<span>Path tracking error (true, sim)</span><b>mean ${cm(tr.mean_err_true)}</b>` : "");
}

function renderEvents() {
  const evs = (st && st.events) || [];
  const key = JSON.stringify(evs.length ? [evs.length, evs[evs.length - 1]] : []) + JSON.stringify(st && st.last_result);
  if (key === lastEventsKey) return;
  lastEventsKey = key;
  $("events").innerHTML = evs.length ? evs.slice().reverse().map(e => {
    const a = String(e.action || ""), k = String(e.kind || "");
    const cls = /estop|kill/i.test(a + k) ? "bad" : /land|stop|hold/i.test(a) ? "mid" : "";
    const who = e.drone == null || e.drone < 0 ? "all" : `D${e.drone}`;
    return `<div><span class="hint">${fmt(e.t, 1)} s</span> ${who} <span class="${cls}">${esc(k)} → ${esc(a)}</span>`
      + (e.reason ? `<br><span class="hint">${esc(e.reason)}</span>` : "") + "</div>";
  }).join("") : '<span class="hint">none yet</span>';
  const lr = st && st.last_result;
  $("lastResult").innerHTML = lr ? "Last flight: " + esc(
    ["ok", "final_phase", "dir", "aborted", "error"].filter(k => lr[k] !== undefined && lr[k] !== null)
      .map(k => `${k} = ${typeof lr[k] === "object" ? JSON.stringify(lr[k]) : lr[k]}`).join(" · ") || JSON.stringify(lr).slice(0, 300))
    : "";
}

/** True when this window is the flight's controller (servers without the field: treat as this window). */
function iControl() { return !!st && (st.controller === undefined || st.controller === AUTH.clientId); }
function otherControls() { return !!st && st.controller != null && st.controller !== AUTH.clientId; }

function updateController() {
  const w = $("ctrlWrap"), c = st ? st.controller : undefined;
  if (c === undefined || (c === null && !(st && st.flying))) { w.hidden = true; return; }
  w.hidden = false;
  const other = otherControls();
  $("ctrlText").innerHTML = c === null ? '<span class="hint">No window controls the flight yet.</span>'
    : other ? '<b class="mid">Another window controls this flight.</b>'
    : '<b class="good">This window controls the flight</b> <span class="hint">(its polls are the heartbeat)</span>';
  const b = $("takeCtrl");
  b.hidden = !other;
  b.classList.toggle("on", takeControl);
  b.textContent = takeControl ? "Taking control on next Go/Land…" : "Take control";
}
$("takeCtrl").addEventListener("click", e => {
  e.currentTarget.blur();
  takeControl = !takeControl;
  logAction(takeControl ? "Take control armed: the next Go / Land from this window takes over the flight"
    : "Take control cancelled", "mid");
  updateController(); updateControls();
});
$("marks").addEventListener("change", () => updateControls());

function updateBanners() {
  const ph = (st && st.phase) || [];
  const es = ph.map((p, i) => p === "estopped" ? i : -1).filter(i => i >= 0);
  $("estopBanner").hidden = es.length === 0;
  if (es.length) $("estopBanner").textContent = `E-STOPPED — motors cut on drone ${es.join(", ")}.`
    + (cfg && cfg.mode === "sim" ? " Press “Reset sim” to respawn." : " Recover the drones by hand.");
  if (!es.length) $("estop").classList.remove("sent");
  const airborne = ph.some(p => AIR.has(p)) || !!(st && st.flying);
  const hb = $("hiddenBanner");
  if (performance.now() < hiddenMsgUntil) { hb.hidden = false; hb.textContent = hiddenMsg; }
  else if (airborne) {
    hb.hidden = false;
    hb.textContent = otherControls()
      ? "Flying — another window controls this flight; that window must stay open and visible."
      : `Flying — keep this tab visible: if it stays hidden for ${HIDDEN_LAND_MS / 1000} s, this page lands all drones. `
        + `If this window stops polling for ${(cfg && cfg.heartbeat_s) || 2} s (closed, crashed), the server lands them.`;
  } else hb.hidden = true;
}

/** Hidden tabs still poll (~1/s in Chrome), so the server heartbeat may not fire: the page lands by itself. */
function checkHiddenLand() {
  if (document.visibilityState !== "hidden" || hiddenAt == null || hiddenLandSent) return;
  if (performance.now() - hiddenAt < HIDDEN_LAND_MS) return;
  const ph = (st && st.phase) || [];
  if (!ph.some(p => LANDABLE.has(p)) || !iControl()) return;
  hiddenLandSent = true;
  land(null, `tab hidden ≥ ${HIDDEN_LAND_MS / 1000} s`);
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") {
    hiddenAt = performance.now(); hiddenLandSent = false;
    setTimeout(checkHiddenLand, HIDDEN_LAND_MS + 50);
    return;
  }
  if (hiddenAt == null) return;
  const secs = (performance.now() - hiddenAt) / 1000;
  hiddenAt = null;
  const airborne = st && (st.flying || (st.phase || []).some(p => AIR.has(p)));
  if (hiddenLandSent) {
    hiddenMsg = `This tab was hidden for ${secs.toFixed(1)} s while flying — this page requested a landing of all drones.`;
  } else if (airborne && secs > 1) {
    hiddenMsg = `This tab was hidden for ${secs.toFixed(1)} s while flying (it lands the drones after ${HIDDEN_LAND_MS / 1000} s hidden).`;
  } else return;
  hiddenLandSent = false;
  hiddenMsgUntil = performance.now() + 12000;
  logAction(hiddenMsg, "mid");
  updateBanners();
});

// ------------------------------------------------------------------------------------------------- 3-D scene
async function initScene() {
  let THREE, OrbitControls, TransformControls, CSS2DRenderer, CSS2DObject;
  try {
    THREE = await import("three");
    ({ OrbitControls } = await import("three/addons/controls/OrbitControls.js"));
    ({ TransformControls } = await import("three/addons/controls/TransformControls.js"));
    ({ CSS2DRenderer, CSS2DObject } = await import("three/addons/renderers/CSS2DRenderer.js"));
  } catch (e) {
    console.error("three.js failed to load", e);
    $("viewHint").textContent = "3-D view unavailable (could not load the local three.js copy in ui/static/vendor). "
      + "The numeric inputs, buttons and E-STOP still work.";
    $("viewHint").classList.add("bad");
    return;
  }
  const view = $("view");
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(devicePixelRatio);
  view.prepend(renderer.domElement);
  const labels = new CSS2DRenderer();
  Object.assign(labels.domElement.style, { position: "absolute", top: "0", left: "0", pointerEvents: "none" });
  view.append(labels.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0f1115);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 200);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(3, 6, 2); scene.add(sun);
  // Sim/room frame is z-up; everything lives in a group rotated so z-up shows as y-up (same as viz/index.html).
  const world = new THREE.Group(); world.rotation.x = -Math.PI / 2; scene.add(world);
  const s3 = (x, y, z) => new THREE.Vector3(x, z, -y);     // room (z-up) -> three (y-up), for camera only

  const tc = new TransformControls(camera, renderer.domElement);
  tc.setMode("translate"); tc.setSpace("local"); tc.setSize(0.9);
  tc.addEventListener("dragging-changed", e => {
    orbit.enabled = !e.value;
    if (uiMode === "drag") {
      drag.active = !!e.value;
      if (e.value) { drag.endSent = false; drag.lastChange = performance.now(); }
      else drag.lastChange = performance.now() - DRAG_IDLE_MS;     // let go: the next tick sends the release
    }
  });
  scene.add(tc.getHelper());

  function label(text, cls = "") {
    const d = document.createElement("div"); d.className = "lbl " + cls; d.textContent = text;
    return new CSS2DObject(d);
  }
  function makeDrone(col, opacity = 1) {
    const g = new THREE.Group();
    const mat = new THREE.MeshStandardMaterial({ color: col, roughness: .5, metalness: .2, transparent: opacity < 1, opacity });
    const arm = 0.046;
    for (const a of [Math.PI / 4, -Math.PI / 4]) {
      const m = new THREE.Mesh(new THREE.BoxGeometry(2 * arm * 1.15, 0.008, 0.005), mat); m.rotation.z = a; g.add(m);
    }
    g.add(new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.03, 0.012), mat));
    for (const [sx, sy] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
      const r = new THREE.Mesh(new THREE.CylinderGeometry(0.023, 0.023, 0.002, 20),
        new THREE.MeshStandardMaterial({ color: sx > 0 ? 0xff5555 : 0xdddddd, transparent: true, opacity: .55 * opacity }));
      r.rotation.x = Math.PI / 2; r.position.set(sx * arm * .707, sy * arm * .707, 0.01); g.add(r);
    }
    g.scale.setScalar(3.5);   // real size is tiny in a 6 m room
    return g;
  }
  function line(points, mat) {
    const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points.map(p => new THREE.Vector3(...p))), mat);
    l.frustumCulled = false; return l;
  }
  function setLine(l, a, b) {
    const p = l.geometry.attributes.position; p.setXYZ(0, ...a); p.setXYZ(1, ...b); p.needsUpdate = true;
    if (l.material.isLineDashedMaterial) l.computeLineDistances();
  }
  function targetGroup(col, solidOpacity) {
    const g = new THREE.Group();
    const sphMat = new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: solidOpacity, depthWrite: false });
    const sph = new THREE.Mesh(new THREE.SphereGeometry(0.10, 24, 16), sphMat); g.add(sph);
    const ringMat = new THREE.MeshBasicMaterial({ color: col });
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.25, 0.004, 8, 64), ringMat); g.add(ring);
    const poleMat = new THREE.LineDashedMaterial({ color: col, dashSize: .05, gapSize: .05 });
    const pole = line([[0, 0, 0], [0, 0, -1]], poleMat); g.add(pole);
    const shadow = new THREE.Mesh(new THREE.RingGeometry(0.08, 0.10, 24),
      new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: .5, side: THREE.DoubleSide }));
    g.add(shadow);
    return { g, sph, sphMat, ring, ringMat, pole, poleMat, shadow,
      setHeight(z) { pole.scale.z = Math.max(z, 0.001); pole.computeLineDistances(); shadow.position.z = -z + 0.003; } };
  }

  let built = null;   // per-config objects
  const rings = [];   // billboarded rings

  // ---- "Space to clear" (room frame, metres): the room you set, the fence, the planned path, what was flown
  let plannedExt = null;   // extent of the previewed / shaped preset path, room frame
  const extentOf = pts => {
    const lo = pts[0].slice(), hi = pts[0].slice();
    for (const p of pts) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
    return { lo, hi };
  };
  const flownExtent = () => {
    const ex = built ? built.drones.map(d => d.ext).filter(Boolean) : [];
    return ex.length ? extentOf(ex.flatMap(e => [e.lo, e.hi])) : null;
  };
  const span = e => `${fmt(e.hi[0] - e.lo[0], 2)} × ${fmt(e.hi[1] - e.lo[1], 2)} m`;
  const rel = (e, i) => {   // extent relative to drone i's takeoff point, as "x a … b, y c … d"
    const [tx, ty] = cfg.takeoff_xy_room[i];
    const s = v => (v >= 0 ? "+" : "−") + fmt(Math.abs(v), 2);
    return `x ${s(e.lo[0] - tx)} … ${s(e.hi[0] - tx)}, y ${s(e.lo[1] - ty)} … ${s(e.hi[1] - ty)} m from takeoff`;
  };
  function renderSpace() {
    const el = $("space");
    if (!el || !cfg) return;
    const R = cfg.room, sx = R.x[1] - R.x[0], sy = R.y[1] - R.y[0];
    const lo = cfg.fence_lo[sel], hi = cfg.fence_hi[sel];
    const hw = cfg.mode === "hardware";
    const rows = [
      ["Clear the whole room box", `<b>${fmt(sx, 1)} × ${fmt(sy, 1)} m</b> floor, ${fmt(R.height, 1)} m high`],
      ["Fence (the drone lands if it crosses)", `${fmt(hi[0] - lo[0], 1)} × ${fmt(hi[1] - lo[1], 1)} m, up to ${fmt(hi[2], 1)} m`],
    ];
    if (plannedExt) rows.push(["Planned path", `${span(plannedExt)} <span class="hint">(${rel(plannedExt, sel)})</span>`]);
    const fe = flownExtent();
    if (fe) {
      const [tx, ty] = cfg.takeoff_xy_room[sel];
      const far = Math.max(Math.abs(fe.lo[0] - tx), Math.abs(fe.hi[0] - tx), Math.abs(fe.lo[1] - ty), Math.abs(fe.hi[1] - ty));
      rows.push([`Flown this flight (${hw ? "estimate" : "true position"})`,
        `<b>${span(fe)}</b>, up to ${fmt(fe.hi[2], 2)} m high <span class="hint">(${rel(fe, sel)}; furthest ${fmt(far, 2)} m)</span>`]);
      rows.push(["Smallest clear area for this flight (+0.5 m each side)",
        `${fmt(fe.hi[0] - fe.lo[0] + 1, 2)} × ${fmt(fe.hi[1] - fe.lo[1] + 1, 2)} m`]);
    } else rows.push(["Flown this flight", `<span class="hint">nothing yet (take off)</span>`]);
    el.innerHTML = rows.map(([k, v]) => `<span>${k}</span><b class="v">${v}</b>`).join("")
      + `<div class="hint" style="grid-column:1/-1">${hw
        ? "Real drone: the footprint is the drone's ESTIMATE. If the Flow deck under-measures, the real drone flies further: keep the whole room box clear."
        : "Sim: the footprint is the true position. The real drone also drifts (Flow deck), so keep the whole room box clear; the smallest area is a guide, not a guarantee."}</div>`;
  }

  const markerT = targetGroup(0xe6e8ee, 0.30);
  const markerLbl = label("marker"); markerLbl.position.set(0, 0, 0.18); markerT.g.add(markerLbl);
  world.add(markerT.g);
  rings.push(markerT.ring);
  tc.attach(markerT.g);
  const stepLine = line([[0, 0, 0], [0, 0, 0]], new THREE.LineDashedMaterial({ color: 0x8a91a0, dashSize: .03, gapSize: .05, transparent: true, opacity: .6 }));
  world.add(stepLine);
  const previewLine = new THREE.Line(new THREE.BufferGeometry(),
    new THREE.LineDashedMaterial({ color: 0x9fb4d8, dashSize: .06, gapSize: .04, transparent: true, opacity: .85 }));
  previewLine.frustumCulled = false; previewLine.visible = false; world.add(previewLine);
  const previewEnd = new THREE.Mesh(new THREE.SphereGeometry(0.03, 12, 8),
    new THREE.MeshBasicMaterial({ color: 0x9fb4d8, transparent: true, opacity: .85 }));
  previewEnd.visible = false; world.add(previewEnd);
  // dots every 0.25 s along the predicted path (1-px lines are hard to see; dots also show speed)
  const previewDots = new THREE.Points(new THREE.BufferGeometry(),
    new THREE.PointsMaterial({ color: 0x9fb4d8, size: 5, sizeAttenuation: false }));
  previewDots.frustumCulled = false; previewDots.visible = false; world.add(previewDots);
  // preset path of the marker (path mode): the shape around the marker, or the previewed / active marker path
  const shapeLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x5fd3e6, transparent: true, opacity: .9 }));
  shapeLine.frustumCulled = false; shapeLine.visible = false; world.add(shapeLine);

  tc.addEventListener("objectChange", () => {
    if (!cfg) return;
    const p = markerT.g.position, R = cfg.room;
    const room = [Math.min(Math.max(p.x, R.x[0]), R.x[1]), Math.min(Math.max(p.y, R.y[0]), R.y[1]),
                  Math.min(Math.max(p.z, 0), R.height)];
    const p_ = fromRoom(sel, room);
    setMarker(uiMode === "drag" ? clampFree(sel, p_) : p_.map(snap), "drag");    // drag live: mm, inside the box
  });

  const S_ = {
    build(c) {
      if (built) { world.remove(built.root); built.dispose(); }
      const root = new THREE.Group(); world.add(root);
      const R = c.room, sx = R.x[1] - R.x[0], sy = R.y[1] - R.y[0], h = R.height;
      const cx = (R.x[0] + R.x[1]) / 2, cy = (R.y[0] + R.y[1]) / 2;
      const roomBox = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(sx, sy, h)),
        new THREE.LineBasicMaterial({ color: 0x6b7489 }));
      roomBox.position.set(cx, cy, h / 2); root.add(roomBox);
      const gs = Math.ceil(Math.max(sx, sy));
      const grid = new THREE.GridHelper(gs, gs * 2, 0x4a5263, 0x2c3240);
      grid.rotation.x = Math.PI / 2; grid.position.set(cx, cy, 0); root.add(grid);
      const roomLbl = label(`room ${fmt(sx, 1)} × ${fmt(sy, 1)} m, ${fmt(h, 1)} m tall`); roomLbl.position.set(R.x[1], R.y[1], h); root.add(roomLbl);
      // floor dimension labels of the room (what has to be cleared)
      const dimX = label(`${fmt(sx, 2)} m`); dimX.position.set(cx, R.y[0], 0); root.add(dimX);
      const dimY = label(`${fmt(sy, 2)} m`); dimY.position.set(R.x[1], cy, 0); root.add(dimY);
      // footprint of where the drones have flown this flight (orange floor rectangle, live)
      const foot = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([0, 1, 2, 3].map(() => new THREE.Vector3())),
        new THREE.LineBasicMaterial({ color: 0xffa24d }));
      foot.frustumCulled = false; foot.visible = false; root.add(foot);
      const footLbl = label(""); footLbl.visible = false; root.add(footLbl);

      const drones = [], fences = [];
      for (let i = 0; i < c.n; i++) {
        const col = new THREE.Color(color(i));
        const [tx, ty] = c.takeoff_xy_room[i];
        // takeoff pad + forward (+x) arrow
        const pad = new THREE.Mesh(new THREE.CircleGeometry(0.15, 32),
          new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: .35, side: THREE.DoubleSide }));
        pad.position.set(tx, ty, 0.002); root.add(pad);
        root.add(new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(tx, ty, 0.004), 0.35, col, 0.08, 0.05));
        const padLbl = label(`D${i} takeoff`); padLbl.position.set(tx, ty - 0.25, 0); root.add(padLbl);
        // fence (takeoff frame -> room frame)
        const lo = c.fence_lo[i], hi = c.fence_hi[i];
        const fg = new THREE.Group();
        const fz0 = Math.max(lo[2], 0), fz1 = hi[2];
        const fbox = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(hi[0] - lo[0], hi[1] - lo[1], fz1 - fz0)),
          new THREE.LineDashedMaterial({ color: 0x5d7fb8, dashSize: .1, gapSize: .08 }));
        fbox.computeLineDistances();
        fbox.position.set(tx + (lo[0] + hi[0]) / 2, ty + (lo[1] + hi[1]) / 2, (fz0 + fz1) / 2); fg.add(fbox);
        const tb = targetBox(i), al = tb.lo, ah = tb.hi, az0 = al[2], az1 = ah[2];
        const vol = new THREE.Mesh(new THREE.BoxGeometry(ah[0] - al[0], ah[1] - al[1], az1 - az0),
          new THREE.MeshBasicMaterial({ color: 0x4ea1ff, transparent: true, opacity: .06, depthWrite: false, side: THREE.DoubleSide }));
        vol.position.set(tx + (al[0] + ah[0]) / 2, ty + (al[1] + ah[1]) / 2, (az0 + az1) / 2); fg.add(vol);
        const volEdges = new THREE.LineSegments(new THREE.EdgesGeometry(vol.geometry),
          new THREE.LineBasicMaterial({ color: 0x4e6ea0, transparent: true, opacity: .6 }));
        volEdges.position.copy(vol.position); fg.add(volEdges);
        const fl = label(`fence D${i} ${fmt(hi[0] - lo[0], 1)} × ${fmt(hi[1] - lo[1], 1)} m`); fl.position.set(tx + hi[0], ty + lo[1], fz1); fg.add(fl);
        root.add(fg); fences.push(fg);
        // drone: mesh (truth in sim, estimate on hardware), estimate dot, drift link, floor shadow, trail
        const hw = c.mode === "hardware";
        const mesh = makeDrone(col, hw ? 0.65 : 1);
        const dLbl = label(hw ? `D${i} estimate` : `D${i}`); dLbl.position.set(0, 0, 0.05); mesh.add(dLbl);
        const est = new THREE.Mesh(new THREE.SphereGeometry(0.025, 16, 12),
          new THREE.MeshBasicMaterial({ color: 0xc792ea, transparent: true, opacity: .85 }));
        const link = line([[0, 0, 0], [0, 0, 0]], new THREE.LineBasicMaterial({ color: 0xc792ea }));
        const shadow = new THREE.Mesh(new THREE.CircleGeometry(0.06, 24),
          new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: .25 }));
        const N = 600;
        const trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: .55 }));
        trail.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 3), 3));
        trail.geometry.setDrawRange(0, 0); trail.frustumCulled = false;
        const tg = targetGroup(0x3ddc84, 0.22);
        const tLbl = label(`D${i} target`); tLbl.position.set(0, 0, 0.18); tg.g.add(tLbl);
        tg.g.visible = false; rings.push(tg.ring);
        // marker velocity: arrow from the active target, length = 1 s of motion
        const vArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 0), 0.3, 0x3ddc84, 0.06, 0.04);
        vArrow.visible = false; tg.g.add(vArrow);
        // the preset path this page started for drone i (solid, its colour)
        const aPath = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: .7 }));
        aPath.frustumCulled = false; aPath.visible = false;
        for (const o of [mesh, est, link, shadow]) o.visible = false;
        root.add(mesh, est, link, shadow, trail, tg.g, aPath);
        drones.push({ mesh, est, link, shadow, trail, N, count: 0, tg, hw, vArrow, aPath, aPathRef: null, ext: null,
          tgWant: null, want: { pose: null, quat: null, est: null }, have: { pose: null, est: null } });
      }
      built = { root, drones, fences, foot, footLbl,
        dispose() { root.traverse(o => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); if (o.element) o.element.remove(); }); } };
      // camera: behind-left of the takeoff pads, looking 1 m ahead of them (drones face +x)
      const px = c.takeoff_xy_room.reduce((a, p) => a + p[0], 0) / c.n;
      const py = c.takeoff_xy_room.reduce((a, p) => a + p[1], 0) / c.n;
      orbit.target.copy(s3(px + 1.0, py, 0.8));
      camera.position.copy(s3(px - 3.4, py - 3.0, 3.0));
      orbit.update();
      if (st) this.onState(st);
    },
    setSelected(i) {
      if (!built) return;
      built.fences.forEach((f, j) => f.visible = j === i);
      this.placeMarker(); this.drawPreview();
    },
    placeMarker() {
      if (!cfg || !built) return;
      const m = markers[sel];
      if (!m || !m.every(Number.isFinite)) return;
      const r = toRoom(sel, m);
      markerT.g.position.set(...r);
      markerT.setHeight(r[2]);
      this.updateStepLine();
    },
    updateStepLine() {
      const ref = stepRef(sel), m = markers[sel];
      if (!ref || !m || !m.every(Number.isFinite)) { stepLine.visible = false; return; }
      stepLine.visible = true;
      setLine(stepLine, toRoom(sel, ref), toRoom(sel, m));
      stepLine.material.color.set(dist(ref, m) > cfg.max_step ? 0xff6b6b : 0x8a91a0);
    },
    setMarkerBad(bad, text) {
      const col = bad ? 0xff4d4d : 0xe6e8ee;
      markerT.sphMat.color.set(col); markerT.ringMat.color.set(col); markerT.poleMat.color.set(col);
      markerT.shadow.material.color.set(col);
      markerLbl.element.textContent = bad ? `✗ ${text.length > 60 ? text.slice(0, 57) + "…" : text}` : "marker";
      markerLbl.element.className = "lbl" + (bad ? " bad" : "");
    },
    drawPreview() {
      if (!cfg || !preview || preview.drone !== sel || !preview.path || preview.path.length < 2) {
        previewLine.visible = previewEnd.visible = previewDots.visible = false; return;
      }
      const pts = preview.path.map(p => new THREE.Vector3(...toRoom(sel, p)));
      previewLine.geometry.dispose();
      previewLine.geometry = new THREE.BufferGeometry().setFromPoints(pts);
      previewLine.computeLineDistances();
      const v = verdictWords(preview.verdict);
      const col = !v ? 0x9fb4d8 : v.cls === "good" ? 0x7fe0a8 : v.cls === "mid" ? 0xffd166 : 0xff8a8a;
      previewLine.material.color.set(col); previewEnd.material.color.set(col); previewDots.material.color.set(col);
      previewEnd.position.copy(pts[pts.length - 1]);
      const every = Math.max(1, Math.round((preview.hz || 50) * 0.25));
      previewDots.geometry.dispose();
      previewDots.geometry = new THREE.BufferGeometry().setFromPoints(pts.filter((_, k) => k % every === 0));
      previewLine.visible = previewEnd.visible = previewDots.visible = true;
      const stale = !sameXYZ(preview.xyz, markers[sel]);   // marker moved since: fade the ghost
      for (const m of [previewLine.material, previewEnd.material, previewDots.material]) { m.transparent = true; m.opacity = stale ? 0.3 : 0.9; }
    },
    clearTrails() {
      if (!built) return;
      built.drones.forEach(d => { d.count = 0; d.trail.geometry.setDrawRange(0, 0); d.ext = null; });
      built.foot.visible = built.footLbl.visible = false;
      renderSpace();
    },
    /** Floor rectangle + label of everywhere the drones have flown (airborne poses, room frame). */
    updateFootprint() {
      const e = flownExtent();
      if (!e) { built.foot.visible = built.footLbl.visible = false; return; }
      const z = 0.006, pts = [[e.lo[0], e.lo[1]], [e.hi[0], e.lo[1]], [e.hi[0], e.hi[1]], [e.lo[0], e.hi[1]]];
      const a = built.foot.geometry.attributes.position;
      pts.forEach((p, k) => a.setXYZ(k, p[0], p[1], z)); a.needsUpdate = true;
      built.foot.visible = true;
      built.footLbl.element.textContent = `flown ${fmt(e.hi[0] - e.lo[0], 2)} × ${fmt(e.hi[1] - e.lo[1], 2)} m`;
      built.footLbl.position.set(e.hi[0], e.lo[1], z); built.footLbl.visible = true;
    },
    drawShape() {
      if (!cfg) { shapeLine.visible = false; return; }
      let pts = null, bad = false;
      if (uiMode === "path") {
        if (preview && preview.drone === sel && preview.isPath && preview.targetPath && preview.key === previewKey(sel)) pts = preview.targetPath;
        else { pts = shapePoints(sel); bad = checkPathClient(sel).some(p => /allowed volume/.test(p)); }
      }
      plannedExt = pts && pts.length >= 2 ? extentOf(pts.map(p => toRoom(sel, p))) : null;
      renderSpace();
      if (!pts || pts.length < 2) { shapeLine.visible = false; return; }
      shapeLine.geometry.dispose();
      shapeLine.geometry = new THREE.BufferGeometry().setFromPoints(pts.map(p => new THREE.Vector3(...toRoom(sel, p))));
      shapeLine.material.color.set(bad ? 0xff4d4d : 0x5fd3e6);
      shapeLine.visible = true;
    },
    onState(s) {
      if (!built || !cfg) return;
      s.drones.forEach((d, i) => {
        const o = built.drones[i]; if (!o) return;
        const ee = effEst(i), est = ee ? toRoom(i, ee) : null;
        let pose = null, quat = null;
        if (d.truth) {
          pose = toRoom(i, d.truth);
          if (d.truth_quat) { const [w, x, y, z] = d.truth_quat; quat = new THREE.Quaternion(x, y, z, w); }
        } else if (est) {
          pose = est;
          if (d.rpy_deg) {   // cflib legacy sign: pitch log = -theta (nose up positive) -> FLU theta = -pitch
            const D = Math.PI / 180;
            quat = new THREE.Quaternion().setFromEuler(new THREE.Euler(d.rpy_deg[0] * D, -d.rpy_deg[1] * D, d.rpy_deg[2] * D, "ZYX"));
          }
        }
        o.want = { pose, quat, est };
        if (pose) {  // trail of what the mesh shows
          const last = o.count ? o.lastTrail : null;
          if (!last || dist(last, pose) > 0.003) {
            const a = o.trail.geometry.attributes.position;
            if (o.count >= o.N) { a.array.copyWithin(0, 3); o.count = o.N - 1; }
            a.setXYZ(o.count++, ...pose); a.needsUpdate = true; o.trail.geometry.setDrawRange(0, o.count);
            o.lastTrail = pose;
          }
          if (pose[2] > 0.08) {   // airborne: grow this flight's footprint (truth in sim, estimate on hardware)
            if (!o.ext) o.ext = { lo: pose.slice(), hi: pose.slice() };
            for (let k = 0; k < 3; k++) { o.ext.lo[k] = Math.min(o.ext.lo[k], pose[k]); o.ext.hi[k] = Math.max(o.ext.hi[k], pose[k]); }
          }
        }
        const tg = o.tg;
        if (d.target) {
          const r = toRoom(i, d.target);
          o.tgWant = { p: r, v: d.target_vel && d.target_vel.every(Number.isFinite) ? d.target_vel : [0, 0, 0], t: performance.now() };
          tg.g.position.set(...r); tg.setHeight(r[2]); tg.g.visible = true;
          const dim = cfg.n > 1 && i !== sel;
          tg.sphMat.opacity = dim ? 0.12 : 0.22;
          const sp = d.marker_speed || 0;
          o.vArrow.visible = sp > 0.01;
          if (sp > 0.01) { o.vArrow.setDirection(new THREE.Vector3(...o.tgWant.v).normalize()); o.vArrow.setLength(Math.max(sp, 0.08), 0.06, 0.04); }
        } else { tg.g.visible = false; o.tgWant = null; o.vArrow.visible = false; }
        // the preset path this page started: shown while the server says drone i is on a path
        const ap = d.mode === "path" ? activePath[i] : null;
        if (ap && o.aPathRef !== ap) {
          o.aPath.geometry.dispose();
          o.aPath.geometry = new THREE.BufferGeometry().setFromPoints(ap.map(p => new THREE.Vector3(...toRoom(i, p))));
          o.aPathRef = ap;
        }
        o.aPath.visible = !!ap;
      });
      this.updateFootprint();
      renderSpace();
      this.updateStepLine();
    },
    frame(dt) {
      if (built) {
        const k = 1 - Math.exp(-dt / 0.03);    // light smoothing of the 20 Hz telemetry
        for (const o of built.drones) {
          const w = o.want;
          o.mesh.visible = o.shadow.visible = !!w.pose;
          o.est.visible = !!w.est;
          o.link.visible = !!(w.est && w.pose && !o.hw);
          if (w.pose) {
            const p = new THREE.Vector3(...w.pose);
            if (!o.have.pose || o.have.pose.distanceTo(p) > 0.5) o.have.pose = p.clone(); else o.have.pose.lerp(p, k);
            o.mesh.position.copy(o.have.pose);
            if (w.quat) o.mesh.quaternion.slerp(w.quat, k);
            o.shadow.position.set(o.have.pose.x, o.have.pose.y, 0.003);
          }
          if (w.est) {
            const p = new THREE.Vector3(...w.est);
            if (!o.have.est || o.have.est.distanceTo(p) > 0.5) o.have.est = p.clone(); else o.have.est.lerp(p, k);
            o.est.position.copy(o.have.est);
          }
          if (o.link.visible) setLine(o.link, o.have.pose.toArray(), o.have.est.toArray());
          if (o.tgWant && o.tg.g.visible) {      // moving marker: extrapolate between 20 Hz polls (<= 0.1 s)
            const a = Math.min((performance.now() - o.tgWant.t) / 1000, 0.1), w = o.tgWant;
            o.tg.g.position.set(w.p[0] + w.v[0] * a, w.p[1] + w.v[1] * a, w.p[2] + w.v[2] * a);
          }
        }
      }
      for (const r of rings) r.lookAt(camera.position);   // billboard the 25 cm rings (lookAt takes world coords)
      orbit.update();
      renderer.render(scene, camera);
      labels.render(scene, camera);
    },
  };

  function resize() {
    const r = view.getBoundingClientRect();
    renderer.setSize(r.width, r.height); labels.setSize(r.width, r.height);
    camera.aspect = r.width / Math.max(1, r.height); camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(view); resize();

  S = S_;
  if (cfg) { S.build(cfg); S.setSelected(sel); S.drawShape(); updateMarkerInfo(); }
  let last = performance.now();
  (function loop(now) {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    S.frame(dt);
    requestAnimationFrame(loop);
  })(last);
}

// ------------------------------------------------------------------------------------------------- start
setMode(uiMode);
updateControls();
pollLoop();
initScene();
