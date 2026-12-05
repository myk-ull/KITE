// SkySim flight viewer — Three.js scene + controls + HUD. No build step.
// Frames: sim ENU (x east, y north, z up AGL)  ->  Three.js (x, y up, -z):  three = (x, z, -y).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// ------------------------------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------------------------------
const $ = (s) => document.querySelector(s);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const DEG = 180 / Math.PI;
const v3 = (p) => new THREE.Vector3(p[0], p[2], -p[1]);           // ENU -> three
const setV3 = (out, x, y, z) => out.set(x, z, -y);
const COMPASS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
const norm360 = (d) => ((d % 360) + 360) % 360;
const compass = (deg) => COMPASS[Math.round(norm360(deg) / 22.5) % 16];
const bearing = (vx, vy) => norm360(Math.atan2(vx, vy) * DEG);    // clockwise from north
const fx = (v, d = 1) => (v == null || !Number.isFinite(v) ? '—' : v.toFixed(d));

const META = {
  field_elevation_m: { label: 'Field elevation', unit: 'm MSL', group: 'Atmosphere', step: 10, fmt: (v) => v.toFixed(0) },
  surface_temp_c: { label: 'Surface temp', unit: '°C', group: 'Atmosphere', step: 0.5, fmt: (v) => v.toFixed(1) },
  qnh_pa: { label: 'QNH', unit: 'hPa', group: 'Atmosphere', step: 10, fmt: (v) => (v / 100).toFixed(1) },
  lapse_rate_k_per_m: { label: 'Lapse rate', unit: 'K/km', group: 'Atmosphere', step: 0.0001, fmt: (v) => (v * 1000).toFixed(2) },
  surface_rh: { label: 'Humidity', unit: '% RH', group: 'Atmosphere', step: 0.01, fmt: (v) => (v * 100).toFixed(0) },
  wind_speed_mps: { label: 'Wind @ 10 m', unit: 'm/s', group: 'Wind', step: 0.1, fmt: (v) => v.toFixed(1) },
  wind_from_deg: { label: 'Wind from', unit: '°', group: 'Wind', step: 1, fmt: (v) => `${compass(v)} ${v.toFixed(0)}` },
  shear_exponent: { label: 'Shear exponent', unit: 'α', group: 'Wind', step: 0.005, fmt: (v) => v.toFixed(3) },
  veer_deg_per_100m: { label: 'Veer with height', unit: '°/100m', group: 'Wind', step: 0.1, fmt: (v) => v.toFixed(1) },
  turbulence_scale: { label: 'Turbulence', unit: '×', group: 'Turbulence & convection', step: 0.05, fmt: (v) => v.toFixed(2) },
  gust_rate_per_min: { label: 'Gust rate', unit: '/min', group: 'Turbulence & convection', step: 0.1, fmt: (v) => v.toFixed(1) },
  gust_max_mps: { label: 'Gust max', unit: 'm/s', group: 'Turbulence & convection', step: 0.1, fmt: (v) => v.toFixed(1) },
  thermal_strength_mps: { label: 'Thermal strength', unit: 'm/s', group: 'Turbulence & convection', step: 0.1, fmt: (v) => v.toFixed(1) },
  n_thermals: { label: 'Thermals', unit: 'count', group: 'Turbulence & convection', step: 1, fmt: (v) => v.toFixed(0) },
  mass_kg: { label: 'Takeoff mass', unit: 'kg', group: 'Aircraft', step: 0.05, fmt: (v) => v.toFixed(2) },
};
const GROUPS = ['Atmosphere', 'Wind', 'Turbulence & convection', 'Aircraft', 'Other'];
const AIRCRAFT_RANGES = { mass_kg: { min: 2.6, max: 3.6, default: 3.0, unit: 'kg', description: 'Takeoff mass incl. payload' } };
const OUTCOME_LABEL = { reached: 'MARKER REACHED', crashed: 'CRASHED', out_of_bounds: 'OUT OF BOUNDS', timeout: 'TIMEOUT' };
const OUTCOME_COLOR = { reached: '#45e08a', crashed: '#ff5d5d', out_of_bounds: '#ffb547', timeout: '#7d8b9c' };
const MODEL_SCALE = { orbit: 7, follow: 4, chase: 1.6 };
const CLOUD_VIS = { orbit: 0.2, follow: 0.4, chase: 1.0 };

// ------------------------------------------------------------------------------------------
// state
// ------------------------------------------------------------------------------------------
const S = {
  scenarios: [], ranges: {}, ctl: {}, pitot: null,
  traj: null, F: null, n: 0, t0: 0, tEnd: 0, t: 0,
  playing: false, speed: 1, cam: 'orbit', scrubbing: false, busy: false,
  cloudAmt: 0, ended: false, lastAc: new THREE.Vector3(),
};

// ------------------------------------------------------------------------------------------
// three.js scene
// ------------------------------------------------------------------------------------------
const root = $('#three-root');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
root.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x5b7fa6, 0.00025);
const camera = new THREE.PerspectiveCamera(50, 1, 0.3, 9000);
camera.position.set(-650, 480, 720);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 80, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 5;
controls.maxDistance = 3000;

scene.add(new THREE.HemisphereLight(0xcfe3ff, 0x2a2a22, 1.25));
const sun = new THREE.DirectionalLight(0xffffff, 1.7);
sun.position.set(300, 700, 250);
scene.add(sun);

// --- textures made on canvas
function radialTex(stops, size = 128) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  for (const [o, col] of stops) grd.addColorStop(o, col);
  g.fillStyle = grd;
  g.fillRect(0, 0, size, size);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
const glowTex = radialTex([[0, 'rgba(255,255,255,1)'], [0.25, 'rgba(255,255,255,.55)'], [1, 'rgba(255,255,255,0)']]);
const puffTex = radialTex([[0, 'rgba(255,255,255,.9)'], [0.45, 'rgba(255,255,255,.45)'], [1, 'rgba(255,255,255,0)']]);
const ringTex = (() => {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  g.strokeStyle = 'rgba(79,209,255,.95)';
  g.lineWidth = 4;
  g.beginPath(); g.arc(32, 32, 24, 0, Math.PI * 2); g.stroke();
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
})();

function textSprite(text, color = '#8fa3b8', px = 28, worldH = 14) {
  const c = document.createElement('canvas');
  const g = c.getContext('2d');
  g.font = `600 ${px}px ui-monospace, Menlo, monospace`;
  const w = Math.ceil(g.measureText(text).width) + 12;
  c.width = w; c.height = px + 12;
  g.font = `600 ${px}px ui-monospace, Menlo, monospace`;
  g.fillStyle = color;
  g.textBaseline = 'middle';
  g.fillText(text, 6, c.height / 2);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, transparent: true, depthWrite: false }));
  s.scale.set(worldH * (c.width / c.height), worldH, 1);
  return s;
}

// --- sky dome (gradient, tinted by temperature, washed out in cloud)
const skyMat = new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false, fog: false,
  uniforms: {
    top: { value: new THREE.Color(0x0d1a2e) }, horizon: { value: new THREE.Color(0x5b7fa6) },
    below: { value: new THREE.Color(0x10151b) }, fogCol: { value: new THREE.Color(0xb9c3cc) }, fogMix: { value: 0 },
  },
  vertexShader: `varying vec3 vP; void main(){ vP = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
  fragmentShader: `uniform vec3 top; uniform vec3 horizon; uniform vec3 below; uniform vec3 fogCol; uniform float fogMix; varying vec3 vP;
    void main(){ float h = vP.y; vec3 c = h > 0.0 ? mix(horizon, top, pow(clamp(h,0.0,1.0), 0.55)) : mix(horizon, below, clamp(-h*6.0,0.0,1.0));
    gl_FragColor = vec4(mix(c, fogCol, fogMix), 1.0); }`,
});
const sky = new THREE.Mesh(new THREE.SphereGeometry(6000, 32, 16), skyMat);
sky.renderOrder = -10;
scene.add(sky);

// --- ground, grid, arena
const groundMat = new THREE.MeshStandardMaterial({ color: 0x141d18, roughness: 1 });
const ground = new THREE.Mesh(new THREE.PlaneGeometry(12000, 12000), groundMat);
ground.rotation.x = -Math.PI / 2;
ground.position.y = -2;
scene.add(ground);
const arenaFloorMat = new THREE.MeshStandardMaterial({ color: 0x18241d, roughness: 1, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
const arenaFloor = new THREE.Mesh(new THREE.PlaneGeometry(1000, 1000), arenaFloorMat);
arenaFloor.rotation.x = -Math.PI / 2;
scene.add(arenaFloor);
const grid = new THREE.GridHelper(1000, 20, 0x56809a, 0x2e4050);
grid.position.y = 0.2;
scene.add(grid);
const arenaBox = new THREE.LineSegments(
  new THREE.EdgesGeometry(new THREE.BoxGeometry(1000, 400, 1000)),
  new THREE.LineBasicMaterial({ color: 0x4fd1ff, transparent: true, opacity: 0.28 }),
);
arenaBox.position.y = 200;
scene.add(arenaBox);
// compass letters + altitude ticks
for (const [txt, x, z] of [['N', 0, -540], ['S', 0, 540], ['E', 540, 0], ['W', -540, 0]]) {
  const s = textSprite(txt, '#6f8ba3', 40, 26);
  s.position.set(x, 14, z);
  scene.add(s);
}
for (let h = 100; h <= 400; h += 100) {
  const s = textSprite(`${h} m`, '#5d7387', 26, 12);
  s.position.set(-512, h, 512);
  s.center.set(1, 0.5);
  scene.add(s);
}

// --- per-flight objects
const flight = new THREE.Group();     // rebuilt on each trajectory
scene.add(flight);

function makeAircraft() {
  const g = new THREE.Group();
  const body = new THREE.MeshStandardMaterial({ color: 0xe9eef4, roughness: 0.45, metalness: 0.1 });
  const wingM = new THREE.MeshStandardMaterial({ color: 0xf6f8fb, roughness: 0.5 });
  const accent = new THREE.MeshStandardMaterial({ color: 0xff8a3d, roughness: 0.5, emissive: 0x3a1600 });
  // local frame: forward = -Z, up = +Y, right = +X
  const fus = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.065, 1.0, 14), body);
  fus.rotation.x = Math.PI / 2;          // cylinder +Y (top, thin) -> +Z (tail)
  fus.position.z = 0.1;
  g.add(fus);
  const nose = new THREE.Mesh(new THREE.ConeGeometry(0.065, 0.2, 14), body);
  nose.rotation.x = -Math.PI / 2;        // cone tip +Y -> -Z (forward)
  nose.position.z = -0.5;
  g.add(nose);
  for (const side of [1, -1]) {
    const w = new THREE.Mesh(new THREE.BoxGeometry(0.95, 0.025, 0.25), wingM);
    w.position.set(side * 0.475, 0.05, -0.1);
    w.rotation.z = side * 0.05;          // dihedral
    g.add(w);
    const tip = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.03, 0.255), accent);
    tip.position.set(side * 0.88, 0.05 + 0.044, -0.1);
    tip.rotation.z = side * 0.05;
    g.add(tip);
    // nav lights: starboard (right, +X) green, port (left, -X) red
    const col = side > 0 ? 0x30ff7a : 0xff3040;
    const l = new THREE.Mesh(new THREE.SphereGeometry(0.035, 8, 6), new THREE.MeshBasicMaterial({ color: col }));
    l.position.set(side * 0.96, 0.1, -0.1);
    g.add(l);
    const gl = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: col, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
    gl.scale.setScalar(0.45);
    gl.position.copy(l.position);
    g.add(gl);
  }
  const hs = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.02, 0.15), wingM);
  hs.position.set(0, 0.03, 0.54);
  g.add(hs);
  const fin = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.25, 0.17), accent);
  fin.position.set(0, 0.15, 0.55);
  g.add(fin);
  const prop = new THREE.Mesh(new THREE.CircleGeometry(0.18, 24),
    new THREE.MeshBasicMaterial({ color: 0xcfd8e3, transparent: true, opacity: 0.22, side: THREE.DoubleSide, depthWrite: false }));
  prop.position.z = -0.61;
  g.add(prop);
  return g;
}
const aircraft = makeAircraft();
scene.add(aircraft);
const locator = new THREE.Sprite(new THREE.SpriteMaterial({ map: ringTex, sizeAttenuation: false, depthTest: false, transparent: true }));
locator.scale.setScalar(0.045);
locator.renderOrder = 20;
scene.add(locator);

const windArrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 10, 0x9dffb0, 3, 1.6);
windArrow.line.material.transparent = true;
windArrow.line.material.opacity = 0.9;
scene.add(windArrow);

const dropLine = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0x4fd1ff, transparent: true, opacity: 0.3 }),
);
scene.add(dropLine);

let trail = null, shadow = null, thermalObjs = [], cloudGroup = null, markerObj = null;

// ------------------------------------------------------------------------------------------
// controls panel
// ------------------------------------------------------------------------------------------
function buildSliders() {
  const host = $('#sliders');
  host.innerHTML = '';
  S.ctl = {};
  const ranges = {};
  for (const [k, r] of Object.entries(S.ranges)) if (k !== 'pitot_heater' && r.type !== 'bool') ranges[k] = r;
  if (!ranges.mass_kg) ranges.mass_kg = AIRCRAFT_RANGES.mass_kg;
  const known = Object.keys(META).filter((k) => ranges[k]);
  const extra = Object.keys(ranges).filter((k) => !META[k]);
  const groups = {};
  for (const k of [...known, ...extra]) {
    const g = META[k]?.group || 'Other';
    (groups[g] ||= []).push(k);
  }
  for (const gname of GROUPS) {
    const keys = groups[gname];
    if (!keys && gname !== 'Aircraft') continue;
    const sec = document.createElement('div');
    sec.className = 'group';
    sec.innerHTML = `<div class="group-title">${gname}</div>`;
    for (const k of keys || []) sec.appendChild(makeSliderRow(k, ranges[k]));
    if (gname === 'Aircraft') sec.appendChild(makePitotRow());
    host.appendChild(sec);
  }
}

function makeSliderRow(key, r) {
  const m = META[key] || { label: key, unit: r.unit && r.unit !== '-' ? r.unit : '', fmt: (v) => +v.toFixed(3) + '' };
  const step = r.integer ? 1 : (m.step || (r.max - r.min) / 200);
  const row = document.createElement('div');
  row.className = 'srow rnd';
  row.innerHTML = `<div class="top"><span class="name" title="${(r.description || '').replace(/"/g, '&quot;')}">${m.label}</span>
    <span class="val"></span><span class="unit">${m.unit ?? ''}</span><button class="lock pill rnd" title="SET = fixed value, RND = sampled by the sim">RND</button></div>
    <input type="range" min="${r.min}" max="${r.max}" step="${step}">`;
  const input = row.querySelector('input');
  const c = { key, r, m, row, input, val: row.querySelector('.val'), lock: row.querySelector('.lock'), locked: false, value: r.default };
  S.ctl[key] = c;
  input.addEventListener('input', () => { setCtl(key, +input.value, true); });
  c.lock.addEventListener('click', () => setCtl(key, c.value, !c.locked));
  setCtl(key, r.default, false);
  return row;
}

function makePitotRow() {
  const row = document.createElement('div');
  row.className = 'toggle-row';
  row.innerHTML = `<span class="name" title="Electrically heated pitot tube prevents icing blockage">Pitot heater</span>
    <select id="pitot"><option value="rnd">random</option><option value="on">on</option><option value="off">off</option></select>`;
  S.pitot = row.querySelector('select');
  return row;
}

function setCtl(key, value, locked) {
  const c = S.ctl[key];
  if (!c) return;
  value = clamp(+value, c.r.min, c.r.max);
  if (c.r.integer) value = Math.round(value);
  c.value = value;
  c.locked = locked;
  c.input.value = value;
  c.val.textContent = c.m.fmt ? c.m.fmt(value) : String(value);
  c.row.classList.toggle('rnd', !locked);
  c.lock.textContent = locked ? 'SET' : 'RND';
  c.lock.className = `lock pill ${locked ? 'set' : 'rnd'}`;
}

function currentScenario() { return S.scenarios.find((s) => s.name === $('#scenario').value); }

function applyScenario(name) {
  const sc = S.scenarios.find((s) => s.name === name);
  const ov = sc?.overrides || {};
  $('#scenario-desc').textContent = sc?.description || '';
  for (const [k, c] of Object.entries(S.ctl)) {
    if (ov[k] != null) setCtl(k, ov[k], true);
    else setCtl(k, c.r.default, false);
  }
  if (S.pitot) S.pitot.value = ov.pitot_heater == null ? 'rnd' : (ov.pitot_heater ? 'on' : 'off');
}

function collectRequest() {
  const overrides = {};
  for (const [k, c] of Object.entries(S.ctl)) if (c.locked) overrides[k] = c.r.integer ? Math.round(c.value) : c.value;
  if (S.pitot && S.pitot.value !== 'rnd') overrides.pitot_heater = S.pitot.value === 'on';
  // The sim applies scenario presets first, then these overrides. If the user un-fixed a field the
  // preset sets, drop the preset so that field really is sampled (sliders are then authoritative).
  const sc = currentScenario();
  let scenario = sc ? sc.name : null;
  if (sc && Object.keys(sc.overrides || {}).some((k) => !(k in overrides))) scenario = null;
  const req = { scenario, overrides, seed: Math.max(0, Math.floor(+$('#seed').value || 0)) };
  if (!$('#policy-block').hidden && $('#policy').value !== 'autopilot') req.policy = $('#policy').value;
  return req;
}

/** after a flight: show the values the sim actually sampled on the RND sliders */
function showSampled(traj) {
  const all = { ...(traj.conditions || {}), ...(traj.aircraft || {}) };
  for (const [k, c] of Object.entries(S.ctl)) if (!c.locked && all[k] != null) setCtl(k, all[k], false);
}

// ------------------------------------------------------------------------------------------
// API
// ------------------------------------------------------------------------------------------
async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  let data;
  try { data = await res.json(); } catch { throw new Error(`${path}: HTTP ${res.status} (non-JSON response)`); }
  if (!res.ok || data.error) throw new Error(data.error || `${path}: HTTP ${res.status}`);
  return data;
}

let toastTimer = null;
function toast(msg) {
  const el = $('#toast');
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 7000);
}

function setSource(src, simError) {
  const b = $('#source-badge');
  b.hidden = false;
  b.className = `badge ${src === 'skysim' ? 'real' : 'mock'}`;
  b.textContent = src === 'skysim' ? 'SKYSIM PHYSICS' : 'MOCK DATA';
  b.title = src === 'skysim' ? 'Real simulator (skysim.env)' : `Built-in mock generator${simError ? ` — skysim unavailable: ${simError}` : ''}`;
}

async function fly() {
  if (S.busy) return;
  S.busy = true;
  $('#fly').disabled = true;
  $('#loading').hidden = false;
  try {
    const traj = await api('/api/simulate', collectRequest());
    loadTrajectory(traj);
  } catch (e) {
    toast(`Simulation failed: ${e.message}`);
  } finally {
    S.busy = false;
    $('#fly').disabled = false;
    $('#loading').hidden = true;
  }
}

// ------------------------------------------------------------------------------------------
// trajectory -> scene
// ------------------------------------------------------------------------------------------
function disposeTree(o) {
  o.traverse((c) => {
    c.geometry?.dispose?.();
    if (c.material) [].concat(c.material).forEach((m) => m.dispose());
  });
}

function loadTrajectory(traj) {
  const F = traj.frames || {};
  const n = (F.t || []).length;
  if (!n || !F.pos) throw new Error('trajectory has no frames');
  S.traj = traj; S.F = F; S.n = n;
  S.t0 = F.t[0]; S.tEnd = F.t[n - 1];
  S.t = S.t0; S.ended = false; S.playing = true;
  setSource(traj.source || 'skysim');
  showSampled(traj);
  $('#banner').hidden = true;

  // clear previous flight
  for (const c of [...flight.children]) { flight.remove(c); disposeTree(c); }
  thermalObjs = [];

  const cond = traj.conditions || {};
  const der = traj.derived || {};
  tintSky(cond.surface_temp_c ?? 15, cond.surface_rh ?? 0.5);

  // marker
  const mk = traj.marker || [0, 0, 100];
  const mr = traj.marker_radius || 10;
  const mpos = v3(mk);
  markerObj = new THREE.Group();
  const sphere = new THREE.Mesh(new THREE.SphereGeometry(mr, 32, 18),
    new THREE.MeshStandardMaterial({ color: 0xff4fd8, emissive: 0xff2fc8, emissiveIntensity: 0.9, transparent: true, opacity: 0.45, depthWrite: false }));
  const wire = new THREE.Mesh(new THREE.SphereGeometry(mr * 1.01, 16, 10),
    new THREE.MeshBasicMaterial({ color: 0xffa6ee, wireframe: true, transparent: true, opacity: 0.35 }));
  const glow = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: 0xff4fd8, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, opacity: 0.8 }));
  glow.scale.setScalar(mr * 7);
  sphere.position.copy(mpos); wire.position.copy(mpos); glow.position.copy(mpos);
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.7, 0.7, Math.max(mpos.y, 0.1), 8),
    new THREE.MeshBasicMaterial({ color: 0xff4fd8, transparent: true, opacity: 0.55 }));
  pole.position.set(mpos.x, mpos.y / 2, mpos.z);
  const ring = new THREE.Mesh(new THREE.RingGeometry(mr, mr + 2.5, 48),
    new THREE.MeshBasicMaterial({ color: 0xff4fd8, transparent: true, opacity: 0.6, side: THREE.DoubleSide }));
  ring.rotation.x = -Math.PI / 2;
  ring.position.set(mpos.x, 0.25, mpos.z);
  const lbl = textSprite(`MARKER ${mk[2].toFixed(0)} m`, '#ff8ce6', 26, 11);
  lbl.position.set(mpos.x, mpos.y + mr + 10, mpos.z);
  markerObj.add(sphere, wire, glow, pole, ring, lbl);
  markerObj.userData = { glow, mr };
  flight.add(markerObj);

  // start
  const st = traj.start || F.pos[0];
  const sring = new THREE.Mesh(new THREE.RingGeometry(6, 8, 32),
    new THREE.MeshBasicMaterial({ color: 0x4fd1ff, transparent: true, opacity: 0.55, side: THREE.DoubleSide }));
  sring.rotation.x = -Math.PI / 2;
  sring.position.set(st[0], 0.25, -st[1]);
  const slbl = textSprite('START', '#7fdcff', 24, 9);
  slbl.position.set(st[0], 8, -st[1]);
  flight.add(sring, slbl);

  // trail + ground shadow
  const pos = new Float32Array(n * 3), sh = new Float32Array(n * 3), col = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    const p = F.pos[i];
    pos[i * 3] = p[0]; pos[i * 3 + 1] = p[2]; pos[i * 3 + 2] = -p[1];
    sh[i * 3] = p[0]; sh[i * 3 + 1] = 0.3; sh[i * 3 + 2] = -p[1];
  }
  const tg = new THREE.BufferGeometry();
  tg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  tg.setAttribute('color', new THREE.BufferAttribute(col, 4));
  trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false }));
  trail.frustumCulled = false;
  const sg = new THREE.BufferGeometry();
  sg.setAttribute('position', new THREE.BufferAttribute(sh, 3));
  shadow = new THREE.Line(sg, new THREE.LineBasicMaterial({ color: 0x2c7894, transparent: true, opacity: 0.55 }));
  shadow.frustumCulled = false;
  flight.add(trail, shadow);

  // thermals (opacity ∝ strength)
  const maxW = 4;
  for (const th of traj.thermals || []) {
    const s = clamp((th.strength || 0) / maxW, 0, 1);
    const R = th.radius || 60;
    const grp = new THREE.Group();
    const mat = (op) => new THREE.MeshBasicMaterial({ color: 0xff9a3c, transparent: true, opacity: op, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending });
    const outer = new THREE.Mesh(new THREE.CylinderGeometry(R, R * 0.85, 400, 40, 1, true), mat(0.02 + 0.06 * s));
    const core = new THREE.Mesh(new THREE.CylinderGeometry(R * 0.45, R * 0.35, 400, 24, 1, true), mat(0.03 + 0.09 * s));
    outer.position.y = core.position.y = 200;
    const base = new THREE.Mesh(new THREE.RingGeometry(R * 0.96, R, 48), mat(0.25 + 0.4 * s));
    base.rotation.x = -Math.PI / 2;
    base.position.y = 0.3;
    const tl = textSprite(`+${(th.strength || 0).toFixed(1)} m/s`, '#ffb070', 24, 9);
    tl.position.y = 18;
    grp.add(outer, core, base, tl);
    grp.userData = th;
    grp.position.set(th.x, 0, -th.y);
    flight.add(grp);
    thermalObjs.push(grp);
  }

  // cloud layer at cloud base (only if inside the arena height)
  cloudGroup = null;
  const cb = der.cloud_base_agl_m;
  if (cb != null && cb < 400) {
    cloudGroup = new THREE.Group();
    const top = Math.min(cb + 150, 430);
    const count = Math.round(70 + (top - cb) * 0.6);
    let seed = 12345 + Math.round(cb);
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < count; i++) {
      const m = new THREE.SpriteMaterial({ map: puffTex, color: 0xdfe6ee, transparent: true, depthWrite: false });
      const sp = new THREE.Sprite(m);
      sp.userData.op = 0.2 + 0.25 * rnd();              // scaled per camera mode (see CLOUD_VIS)
      const sc = 70 + 140 * rnd();
      sp.scale.set(sc * 1.6, sc, 1);
      sp.position.set(-650 + 1300 * rnd(), cb + 10 + (top - cb) * Math.pow(rnd(), 1.6), -650 + 1300 * rnd());
      cloudGroup.add(sp);
    }
    const basePlane = new THREE.Mesh(new THREE.PlaneGeometry(1000, 1000),
      new THREE.MeshBasicMaterial({ color: 0xdfe7f0, transparent: true, opacity: 0.06, side: THREE.DoubleSide, depthWrite: false }));
    basePlane.rotation.x = -Math.PI / 2;
    basePlane.position.y = cb;
    const cbl = textSprite(`cloud base ${cb.toFixed(0)} m`, '#dfe7f0', 24, 10);
    cbl.position.set(505, cb + 6, 505);
    cbl.center.set(0, 0.5);
    cloudGroup.add(basePlane, cbl);
    flight.add(cloudGroup);
  }

  buildCharts();
  renderEnv();
  updateFrame(true);
  frameCamera(true);
  if (S.cam === 'chase') chaseCam(1);
}

function tintSky(tc, rh) {
  // cold: icy blue-grey; ISA: clear blue; hot: hazy amber. Humid air -> paler horizon.
  const u = clamp((tc + 20) / 62, 0, 1);
  const cold = new THREE.Color(0x5d7a96), mid = new THREE.Color(0x4f7fb3), hot = new THREE.Color(0xb08a62);
  const hz = u < 0.565 ? cold.clone().lerp(mid, u / 0.565) : mid.clone().lerp(hot, (u - 0.565) / 0.435);
  hz.lerp(new THREE.Color(0x9aa6b2), clamp((rh - 0.5) * 0.7, 0, 0.35));
  const topC = u < 0.565 ? new THREE.Color(0x0b1626).lerp(new THREE.Color(0x0b1a33), u / 0.565)
    : new THREE.Color(0x0b1a33).lerp(new THREE.Color(0x1e1a24), (u - 0.565) / 0.435);
  skyMat.uniforms.horizon.value.copy(hz);
  skyMat.uniforms.top.value.copy(topC);
  S.skyHorizon = hz.clone();
  // ground: frosty below 0 °C, dusty when hot
  const g = tc < 0 ? new THREE.Color(0x26303a) : tc > 30 ? new THREE.Color(0x2a2519) : new THREE.Color(0x141d18);
  groundMat.color.copy(g);
  arenaFloorMat.color.copy(g.clone().offsetHSL(0, 0, 0.025));
}

// ------------------------------------------------------------------------------------------
// sampling
// ------------------------------------------------------------------------------------------
function idxAt(t) {
  const T = S.F.t;
  let lo = 0, hi = S.n - 1;
  if (t <= T[0]) return [0, 0];
  if (t >= T[hi]) return [hi, 0];
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (T[mid] <= t) lo = mid; else hi = mid; }
  return [lo, (t - T[lo]) / Math.max(T[lo + 1] - T[lo], 1e-9)];
}
const sc = (name, i, a, dflt = null) => {
  const A = S.F[name];
  if (!A) return dflt;
  const x = A[i], y = A[Math.min(i + 1, S.n - 1)];
  if (x == null) return dflt;
  return typeof x === 'boolean' ? x : (y == null ? x : lerp(x, y, a));
};
const vec = (name, i, a) => {
  const A = S.F[name];
  if (!A) return [0, 0, 0];
  const x = A[i], y = A[Math.min(i + 1, S.n - 1)] || x;
  return [lerp(x[0], y[0], a), lerp(x[1], y[1], a), lerp(x[2], y[2], a)];
};
const flag = (name, i) => !!(S.F[name] && S.F[name][i]);

function sampleState(t) {
  const [i, a] = idxAt(t);
  const pos = vec('pos', i, a), vel = vec('vel', i, a), wind = vec('wind', i, a);
  const ias = sc('ias', i, a), iasM = sc('ias_measured', i, a);
  return {
    i, a, t, pos, vel, wind,
    bank: sc('bank', i, a, 0), tas: sc('tas', i, a), ias, iasM,
    rho: sc('rho', i, a), da: sc('density_altitude', i, a), ice: sc('ice', i, a, 0), soc: sc('soc', i, a),
    thr: sc('throttle', i, a), n: sc('load_factor', i, a), temp: sc('temp_c', i, a),
    inCloud: flag('in_cloud', i), stalled: flag('stalled', i),
    pitotBlocked: S.F.pitot_blocked ? flag('pitot_blocked', i)
      : ias != null && iasM != null && ias > 6 && iasM < ias - Math.max(4, 0.35 * ias),
  };
}

// ------------------------------------------------------------------------------------------
// per-frame update
// ------------------------------------------------------------------------------------------
const _f = new THREE.Vector3(), _u = new THREE.Vector3(), _r = new THREE.Vector3(), _r0 = new THREE.Vector3(), _u0 = new THREE.Vector3();
const _m = new THREE.Matrix4(), _p = new THREE.Vector3(), _w = new THREE.Vector3(), _up = new THREE.Vector3(0, 1, 0);
let cur = null;

function orientAircraft(st) {
  // nose along AIR-relative velocity (shows crab in crosswind); fall back to ground velocity
  let vx = st.vel[0] - st.wind[0], vy = st.vel[1] - st.wind[1], vz = st.vel[2] - st.wind[2];
  if (Math.hypot(vx, vy, vz) < 1) [vx, vy, vz] = st.vel;
  setV3(_f, vx, vy, vz);
  if (_f.lengthSq() < 1e-6) _f.set(0, 0, -1);
  _f.normalize();
  _u0.copy(_up).addScaledVector(_f, -_up.dot(_f));          // world-up projected ⟂ to nose
  if (_u0.lengthSq() < 1e-6) _u0.set(0, 0, 1);
  _u0.normalize();
  _r0.crossVectors(_f, _u0).normalize();                    // right wing (wings level)
  // positive bank = right wing DOWN: rotate the wing pair about the nose axis
  const c = Math.cos(st.bank), s = Math.sin(st.bank);
  _r.copy(_r0).multiplyScalar(c).addScaledVector(_u0, -s);
  _u.copy(_u0).multiplyScalar(c).addScaledVector(_r0, s);
  _m.makeBasis(_r, _u, _f.clone().negate());                // local +X right, +Y up, -Z forward
  aircraft.quaternion.setFromRotationMatrix(_m);
}

function updateFrame(force = false) {
  if (!S.F) return;
  const st = sampleState(S.t);
  cur = st;
  setV3(_p, ...st.pos);
  aircraft.position.copy(_p);
  const scale = MODEL_SCALE[S.cam];
  aircraft.scale.setScalar(scale);
  orientAircraft(st);
  locator.position.copy(_p);
  locator.visible = S.cam === 'orbit';

  // wind arrow (blowing toward), drawn above the aircraft
  const ws = Math.hypot(...st.wind);
  windArrow.visible = ws > 0.2;
  if (windArrow.visible) {
    setV3(_w, ...st.wind).normalize();
    windArrow.position.copy(_p).addScaledVector(_up, 1.2 * scale);
    if (S.cam === 'chase') windArrow.position.addScaledVector(_f, 5);   // keep it in front of the chase camera
    windArrow.setDirection(_w);
    const len = 1.5 * scale + ws * 0.75 * scale;
    windArrow.setLength(len, Math.min(0.3 * len, 1.0 * scale), 0.4 * scale);
  }

  // drop line to ground
  const dp = dropLine.geometry.attributes.position;
  dp.setXYZ(0, _p.x, _p.y, _p.z); dp.setXYZ(1, _p.x, 0, _p.z);
  dp.needsUpdate = true;
  dropLine.geometry.computeBoundingSphere();

  // trail: drawn up to current frame, recent part bright, older part faint; stall segments red
  const k = st.i + 1;
  trail.geometry.setDrawRange(0, k);
  shadow.geometry.setDrawRange(0, k);
  const col = trail.geometry.attributes.color.array;
  const T = S.F.t, stl = S.F.stalled;
  for (let j = 0; j < k; j++) {
    const age = st.t - T[j];
    const a = 0.22 + 0.78 * Math.max(0, 1 - age / 15);
    const bad = stl && stl[j];
    col[j * 4] = bad ? 1.0 : 0.31; col[j * 4 + 1] = bad ? 0.36 : 0.82; col[j * 4 + 2] = bad ? 0.36 : 1.0; col[j * 4 + 3] = a;
  }
  trail.geometry.attributes.color.needsUpdate = true;

  // thermals drift with the wind if the sim provides it
  for (const g of thermalObjs) {
    const d = g.userData.drift;
    if (d) g.position.set(g.userData.x + d[0] * st.t, 0, -(g.userData.y + d[1] * st.t));
  }

  // marker pulse
  if (markerObj) {
    const p = 1 + 0.12 * Math.sin(performance.now() / 260);
    markerObj.userData.glow.scale.setScalar(markerObj.userData.mr * 7 * p);
  }

  // fog / cloud immersion
  const targetCloud = st.inCloud ? 1 : 0;
  S.cloudAmt = force ? targetCloud : lerp(S.cloudAmt, targetCloud, 0.06);
  const immerse = { orbit: 0.25, follow: 0.6, chase: 0.97 }[S.cam];
  const dens = { orbit: 0.0007, follow: 0.008, chase: 0.024 }[S.cam];
  if (cloudGroup && cloudGroup.userData.mode !== S.cam) {      // see-through cloud layer from outside
    cloudGroup.userData.mode = S.cam;
    for (const c of cloudGroup.children) if (c.isSprite && c.userData.op) c.material.opacity = c.userData.op * CLOUD_VIS[S.cam];
  }
  scene.fog.density = lerp(0.00025, dens, S.cloudAmt);
  scene.fog.color.copy(S.skyHorizon || new THREE.Color(0x5b7fa6)).lerp(new THREE.Color(0xb9c3cc), S.cloudAmt);
  skyMat.uniforms.fogMix.value = S.cloudAmt * immerse;

  updateHUD(st);
  drawCharts(st.t);

  // end-of-flight banner
  const atEnd = S.t >= S.tEnd - 1e-6;
  if (atEnd && !S.ended) { S.ended = true; showBanner(); }
  if (!atEnd && S.ended) { S.ended = false; $('#banner').hidden = true; }
}

function showBanner() {
  const tr = S.traj;
  const b = $('#banner');
  b.className = `banner ${tr.outcome}`;
  b.querySelector('.banner-title').textContent = OUTCOME_LABEL[tr.outcome] || String(tr.outcome).toUpperCase();
  b.querySelector('.banner-detail').textContent = `${tr.outcome_detail || ''}${tr.time_s != null ? ` · t = ${(+tr.time_s).toFixed(1)} s` : ''}`;
  b.hidden = false;
}

// ------------------------------------------------------------------------------------------
// camera
// ------------------------------------------------------------------------------------------
function frameCamera(reset = false) {
  if (!S.traj) return;
  const st = S.traj.start || S.F.pos[0];
  const mk = S.traj.marker;
  if (S.cam === 'orbit' && reset) {
    const a = v3([st[0], st[1], 0]), b = v3([mk[0], mk[1], 0]);
    const mid = a.clone().add(b).multiplyScalar(0.5);
    const d = b.clone().sub(a);
    let perp = new THREE.Vector3(-d.z, 0, d.x).normalize();
    if (perp.lengthSq() < 1e-6) perp.set(0, 0, 1);
    if (perp.z < 0) perp.negate();                               // prefer looking roughly north
    const span = Math.max(d.length(), 300);
    controls.target.set(mid.x * 0.6, 90, mid.z * 0.6);
    camera.position.copy(controls.target).addScaledVector(perp, span * 1.1 + 250).add(new THREE.Vector3(0, span * 0.38 + 110, 0));
    controls.update();
  }
  if (S.cam === 'follow') {
    const p = aircraft.position;
    const dir = camera.position.clone().sub(controls.target).normalize();
    if (reset || dir.lengthSq() < 0.5) dir.set(-0.6, 0.45, 0.65).normalize();
    controls.target.copy(p);
    camera.position.copy(p).addScaledVector(dir, 90);
    controls.update();
  }
  S.lastAc.copy(aircraft.position);
}

function setCam(mode) {
  S.cam = mode;
  document.querySelectorAll('#cam-seg button').forEach((b) => b.classList.toggle('on', b.dataset.v === mode));
  controls.enabled = mode !== 'chase';
  updateFrame(true);
  if (mode === 'orbit') frameCamera(true);
  if (mode === 'follow') frameCamera(true);
  if (mode === 'chase') chaseCam(1);
}

const _cd = new THREE.Vector3(), _ct = new THREE.Vector3();
function chaseCam(k) {
  if (!cur) return;
  // behind the GROUND TRACK, so a crosswind crab angle is visible as the nose pointing off-axis
  setV3(_cd, cur.vel[0], cur.vel[1], 0);
  if (_cd.lengthSq() < 0.01) _cd.set(0, 0, -1);
  _cd.normalize();
  const want = _ct.copy(aircraft.position).addScaledVector(_cd, -9).add(new THREE.Vector3(0, 2.6, 0));
  want.y = Math.max(want.y, 1.0);
  camera.position.lerp(want, k);
  camera.lookAt(aircraft.position.clone().addScaledVector(_cd, 8));
}

function updateCamera(dtReal) {
  if (S.cam === 'follow') {
    const delta = aircraft.position.clone().sub(S.lastAc);
    camera.position.add(delta);
    controls.target.add(delta);
  }
  S.lastAc.copy(aircraft.position);
  if (S.cam === 'chase') chaseCam(1 - Math.exp(-dtReal * 5));
  else controls.update();
}

// ------------------------------------------------------------------------------------------
// HUD
// ------------------------------------------------------------------------------------------
const R = {};
for (const id of ['ias', 'iasm', 'tas', 'gs', 'alt', 'vs', 'bank', 'n', 'da', 'rho', 'oat', 'wind', 'ice', 'soc', 'thr', 'dist']) R[id] = $(`#r-${id}`);
const setTxt = (el, txt, cls = '') => {
  if (el.textContent !== txt) el.textContent = txt;
  const c = `v mono ${cls}`.trim();
  if (el.className !== c) el.className = c;
};

function updateHUD(st) {
  $('#h-t').firstChild.nodeValue = st.t.toFixed(1);
  const gs = Math.hypot(st.vel[0], st.vel[1]);
  const ws = Math.hypot(st.wind[0], st.wind[1]);
  setTxt(R.ias, fx(st.ias), st.stalled ? 'bad' : '');
  setTxt(R.iasm, fx(st.iasM), st.pitotBlocked ? 'bad' : '');
  setTxt(R.tas, fx(st.tas));
  setTxt(R.gs, fx(gs));
  setTxt(R.alt, fx(st.pos[2], 0), st.pos[2] < 20 ? 'warn' : '');
  setTxt(R.vs, (st.vel[2] >= 0 ? '+' : '') + fx(st.vel[2]));
  const bd = st.bank * DEG;
  setTxt(R.bank, `${Math.abs(bd).toFixed(0)}${Math.abs(bd) < 0.5 ? '' : bd > 0 ? ' R' : ' L'}`, Math.abs(bd) > 50 ? 'warn' : '');
  setTxt(R.n, fx(st.n, 2), st.n > 3 ? 'warn' : '');
  setTxt(R.da, fx(st.da, 0), st.da > 2500 ? 'warn' : '');
  setTxt(R.rho, fx(st.rho, 3));
  setTxt(R.oat, fx(st.temp));
  setTxt(R.wind, `${ws.toFixed(1)} ${ws > 0.3 ? compass(bearing(-st.wind[0], -st.wind[1])) : ''}`.trim());
  $('#r-wind-u').textContent = `m/s · w ${st.wind[2] >= 0 ? '+' : ''}${st.wind[2].toFixed(1)}`;
  setTxt(R.ice, fx(st.ice * 100, 0), st.ice > 0.4 ? 'bad' : st.ice > 0.05 ? 'warn' : '');
  setTxt(R.soc, st.soc == null ? '—' : fx(st.soc * 100, 0), st.soc != null && st.soc < 0.2 ? 'warn' : '');
  setTxt(R.thr, st.thr == null ? '—' : fx(st.thr * 100, 0));
  const mk = S.traj.marker;
  const dist = Math.hypot(mk[0] - st.pos[0], mk[1] - st.pos[1], mk[2] - st.pos[2]);
  setTxt(R.dist, fx(dist, 0), dist < 30 ? 'warn' : '');

  const flags = { stall: st.stalled, cloud: st.inCloud, pitot: st.pitotBlocked, icing: st.ice > 0.05, batt: st.soc != null && st.soc < 0.2 };
  document.querySelectorAll('#status span').forEach((el) => el.classList.toggle('on', !!flags[el.dataset.k]));

  const chip = $('#outcome-chip');
  const ended = S.t >= S.tEnd - 1e-6;
  const oc = ended ? S.traj.outcome : 'flying';
  const txt = ended ? (OUTCOME_LABEL[oc] || oc) : 'IN FLIGHT';
  if (chip.textContent !== txt) { chip.textContent = txt; chip.className = `chip ${oc}`; }

  // playbar
  $('#tlabel').textContent = `${st.t.toFixed(1)} / ${S.tEnd.toFixed(1)} s`;
  if (!S.scrubbing) $('#scrub').value = Math.round(1000 * (S.t - S.t0) / Math.max(S.tEnd - S.t0, 1e-6));
  $('#play').textContent = S.playing ? '❚❚' : '▶';

  // instruments
  const vx = st.vel[0] - st.wind[0], vy = st.vel[1] - st.wind[1], vz = st.vel[2] - st.wind[2];
  const pitch = Math.atan2(vz, Math.hypot(vx, vy));
  drawADI(st.bank, pitch);
  drawHSI({
    hdg: bearing(vx, vy), trk: bearing(st.vel[0], st.vel[1]), gs,
    windFrom: bearing(-st.wind[0], -st.wind[1]), ws,
    mkBrg: bearing(mk[0] - st.pos[0], mk[1] - st.pos[1]),
  });
}

function renderEnv() {
  const tr = S.traj, c = tr.conditions || {}, d = tr.derived || {}, ac = tr.aircraft || {};
  const mw = d.mean_wind_10m;
  const rows = [
    ['Outcome', `${OUTCOME_LABEL[tr.outcome] || tr.outcome}`],
    ['Cloud base', d.cloud_base_agl_m == null ? '—' : d.cloud_base_agl_m > 3000 ? '> 3000 m' : `${d.cloud_base_agl_m.toFixed(0)} m AGL`],
    ['Surface ρ', d.surface_density == null ? '—' : `${d.surface_density.toFixed(3)} kg/m³`],
    ['Density alt (sfc)', d.density_altitude_m == null ? '—' : `${d.density_altitude_m.toFixed(0)} m`],
    ['Mean wind 10 m', mw ? `${Math.hypot(mw[0], mw[1]).toFixed(1)} m/s from ${bearing(-mw[0], -mw[1]).toFixed(0)}°` : '—'],
    ['Field elev / temp', `${fx(c.field_elevation_m, 0)} m · ${fx(c.surface_temp_c)} °C`],
    ['QNH / RH', `${c.qnh_pa != null ? (c.qnh_pa / 100).toFixed(1) : '—'} hPa · ${c.surface_rh != null ? (c.surface_rh * 100).toFixed(0) : '—'} %`],
    ['Thermals', `${(tr.thermals || []).length}`],
  ];
  if (ac.mass_kg != null) rows.push(['Mass', `${(+ac.mass_kg).toFixed(2)} kg`]);
  if (ac.pitot_heater != null) rows.push(['Pitot heater', ac.pitot_heater ? 'on' : 'OFF']);
  rows.push(['Seed · compute', `${$('#seed').value} · ${tr.compute_s != null ? tr.compute_s + ' s' : '—'}`]);
  $('#env-list').innerHTML = rows.map(([k, v]) => `<span class="k">${k}</span><span class="v">${v}</span>`).join('');
}

// --- attitude indicator
const adi = $('#adi'), hsi = $('#hsi');
function prepCanvas(cv) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const size = cv.clientWidth || 128;
  if (cv.width !== Math.round(size * dpr)) { cv.width = Math.round(size * dpr); cv.height = Math.round(size * dpr); }
  const g = cv.getContext('2d');
  g.setTransform(cv.width / size, 0, 0, cv.height / size, 0, 0);
  return [g, size];
}

function drawADI(bank, pitch) {
  const [g, size] = prepCanvas(adi);
  const r = size / 2, ppd = r / 35;
  g.clearRect(0, 0, size, size);
  g.save();
  g.beginPath(); g.arc(r, r, r - 2, 0, Math.PI * 2); g.clip();
  g.translate(r, r);
  g.rotate(-bank);                                   // right bank -> horizon rolls counter-clockwise
  const off = clamp(pitch * DEG, -40, 40) * ppd;
  g.fillStyle = '#2b6798'; g.fillRect(-2 * r, -2 * r, 4 * r, 2 * r + off);
  g.fillStyle = '#6b4a2b'; g.fillRect(-2 * r, off, 4 * r, 2 * r);
  g.strokeStyle = '#fff'; g.lineWidth = 1.5;
  g.beginPath(); g.moveTo(-2 * r, off); g.lineTo(2 * r, off); g.stroke();
  g.lineWidth = 1; g.strokeStyle = 'rgba(255,255,255,.7)'; g.fillStyle = 'rgba(255,255,255,.75)';
  g.font = '8px ui-monospace, monospace'; g.textAlign = 'left'; g.textBaseline = 'middle';
  for (const p of [-20, -10, 10, 20]) {
    const y = off - p * ppd, w = Math.abs(p) === 10 ? r * 0.28 : r * 0.42;
    g.beginPath(); g.moveTo(-w, y); g.lineTo(w, y); g.stroke();
    g.fillText(Math.abs(p), w + 3, y);
  }
  // bank pointer rotates with the horizon
  g.fillStyle = '#ffb547';
  g.beginPath(); g.moveTo(0, -r + 12); g.lineTo(-5, -r + 20); g.lineTo(5, -r + 20); g.closePath(); g.fill();
  g.restore();
  // fixed bank scale
  g.save(); g.translate(r, r);
  g.strokeStyle = 'rgba(255,255,255,.85)'; g.lineWidth = 1.2;
  for (const d of [-60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60]) {
    const a = (d / DEG) - Math.PI / 2, l = d % 30 === 0 ? 9 : 5;
    g.beginPath(); g.moveTo(Math.cos(a) * (r - 3), Math.sin(a) * (r - 3)); g.lineTo(Math.cos(a) * (r - 3 - l), Math.sin(a) * (r - 3 - l)); g.stroke();
  }
  // aircraft symbol
  g.strokeStyle = '#ffb547'; g.lineWidth = 3; g.lineCap = 'round';
  g.beginPath(); g.moveTo(-r * 0.55, 0); g.lineTo(-r * 0.18, 0); g.lineTo(-r * 0.1, 6); g.moveTo(r * 0.55, 0); g.lineTo(r * 0.18, 0); g.lineTo(r * 0.1, 6); g.stroke();
  g.fillStyle = '#ffb547'; g.beginPath(); g.arc(0, 0, 2.5, 0, Math.PI * 2); g.fill();
  g.restore();
  g.strokeStyle = '#2a3747'; g.lineWidth = 2; g.beginPath(); g.arc(r, r, r - 1.5, 0, Math.PI * 2); g.stroke();
  const bd = bank * DEG;
  g.fillStyle = 'rgba(8,11,16,.72)'; g.fillRect(r - 24, size - 19, 48, 14);
  g.fillStyle = '#d8e0ea'; g.font = '600 10px ui-monospace, monospace'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(`${Math.abs(bd).toFixed(0)}°${Math.abs(bd) < 0.5 ? '' : bd > 0 ? 'R' : 'L'}`, r, size - 12);
}

// --- track / wind compass (north-up)
function drawHSI({ hdg, trk, gs, windFrom, ws, mkBrg }) {
  const [g, size] = prepCanvas(hsi);
  const r = size / 2, R0 = r - 4;
  const pt = (brg, rad) => [r + Math.sin(brg / DEG) * rad, r - Math.cos(brg / DEG) * rad];
  g.clearRect(0, 0, size, size);
  g.fillStyle = '#0b1016'; g.beginPath(); g.arc(r, r, R0, 0, Math.PI * 2); g.fill();
  g.strokeStyle = '#2a3747'; g.lineWidth = 1.5; g.stroke();
  g.strokeStyle = 'rgba(216,224,234,.5)'; g.lineWidth = 1;
  for (let d = 0; d < 360; d += 15) {
    const [x1, y1] = pt(d, R0), [x2, y2] = pt(d, R0 - (d % 90 === 0 ? 9 : d % 45 === 0 ? 6 : 3));
    g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
  }
  g.fillStyle = '#7d8b9c'; g.font = '600 9px ui-monospace, monospace'; g.textAlign = 'center'; g.textBaseline = 'middle';
  for (const [l, d] of [['N', 0], ['E', 90], ['S', 180], ['W', 270]]) { const [x, y] = pt(d, R0 - 16); g.fillStyle = l === 'N' ? '#d8e0ea' : '#7d8b9c'; g.fillText(l, x, y); }
  // marker bearing
  { const [x, y] = pt(mkBrg, R0 - 2); g.fillStyle = '#ff4fd8'; g.beginPath(); g.moveTo(x, y - 5); g.lineTo(x + 4, y); g.lineTo(x, y + 5); g.lineTo(x - 4, y); g.closePath(); g.fill(); }
  // wind: arrow from the "from" side flowing toward the centre
  if (ws > 0.3) {
    const [x1, y1] = pt(windFrom, R0 - 4), [x2, y2] = pt(windFrom, R0 * 0.42);
    g.strokeStyle = '#9dffb0'; g.fillStyle = '#9dffb0'; g.lineWidth = 2;
    g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
    const a = Math.atan2(y2 - y1, x2 - x1);
    g.beginPath(); g.moveTo(x2, y2); g.lineTo(x2 - 7 * Math.cos(a - 0.45), y2 - 7 * Math.sin(a - 0.45)); g.lineTo(x2 - 7 * Math.cos(a + 0.45), y2 - 7 * Math.sin(a + 0.45)); g.closePath(); g.fill();
  }
  // ground track line
  if (gs > 0.5) {
    const [x, y] = pt(trk, R0 - 3);
    g.setLineDash([3, 3]); g.strokeStyle = '#4fd1ff'; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(r, r); g.lineTo(x, y); g.stroke(); g.setLineDash([]);
  }
  // aircraft symbol pointing along heading (nose)
  g.save(); g.translate(r, r); g.rotate(hdg / DEG);
  g.fillStyle = '#ffb547';
  g.beginPath(); g.moveTo(0, -11); g.lineTo(2, -3); g.lineTo(10, 1); g.lineTo(10, 3); g.lineTo(2, 2); g.lineTo(1.5, 7); g.lineTo(4, 9); g.lineTo(4, 10.5);
  g.lineTo(-4, 10.5); g.lineTo(-4, 9); g.lineTo(-1.5, 7); g.lineTo(-2, 2); g.lineTo(-10, 3); g.lineTo(-10, 1); g.lineTo(-2, -3); g.closePath(); g.fill();
  g.restore();
  g.fillStyle = 'rgba(8,11,16,.72)'; g.fillRect(r - 26, size - 19, 52, 14);
  g.fillStyle = '#d8e0ea'; g.font = '600 10px ui-monospace, monospace'; g.textAlign = 'center';
  g.fillText(`TRK ${trk.toFixed(0).padStart(3, '0')}°`, r, size - 12);
}

// --- charts (static part pre-rendered once per flight, cursor drawn per frame)
const charts = { alt: { cv: $('#chart-alt') }, spd: { cv: $('#chart-spd') } };

function buildCharts() {
  const F = S.F, tr = S.traj;
  const z = F.pos.map((p) => p[2]);
  const cb = tr.derived?.cloud_base_agl_m;
  const zMax = Math.max(50, ...z, tr.marker[2] + 15) * 1.1;
  charts.alt.spec = {
    ymin: 0, ymax: zMax,
    bands: [{ mask: F.in_cloud, color: 'rgba(223,231,240,.10)' }, { mask: F.stalled, color: 'rgba(255,93,93,.22)' }],
    hlines: [{ y: tr.marker[2], color: '#ff4fd8', dash: [4, 3] }, ...(cb != null && cb < zMax ? [{ y: cb, color: '#dfe7f0', dash: [2, 3] }] : [])],
    series: [{ data: z, color: '#4fd1ff', width: 1.6 }],
  };
  const spdMax = Math.max(25, ...(F.tas || []).filter(Number.isFinite), ...(F.ias || []).filter(Number.isFinite)) * 1.12;
  charts.spd.spec = {
    ymin: 0, ymax: spdMax,
    bands: [{ mask: F.stalled, color: 'rgba(255,93,93,.22)' }],
    hlines: [],
    series: [
      F.tas && { data: F.tas, color: '#c792ff', width: 1.2 },
      F.ias_measured && { data: F.ias_measured, color: '#ffb547', width: 1, dash: [3, 2] },
      F.ias && { data: F.ias, color: '#4fd1ff', width: 1.6 },
    ].filter(Boolean),
  };
  for (const c of Object.values(charts)) renderChartBase(c);
}

const PAD = { l: 26, r: 4, t: 4, b: 13 };
function renderChartBase(c) {
  if (!c.spec || !S.F) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = c.cv.clientWidth || 260, h = c.cv.clientHeight || 92;
  c.w = w; c.h = h;
  c.cv.width = Math.round(w * dpr); c.cv.height = Math.round(h * dpr);
  c.base = document.createElement('canvas');
  c.base.width = c.cv.width; c.base.height = c.cv.height;
  const g = c.base.getContext('2d');
  g.scale(dpr, dpr);
  const { ymin, ymax } = c.spec;
  const T = S.F.t, n = S.n, t0 = S.t0, t1 = Math.max(S.tEnd, t0 + 1e-6);
  const X = (t) => PAD.l + (w - PAD.l - PAD.r) * (t - t0) / (t1 - t0);
  const Y = (v) => h - PAD.b - (h - PAD.t - PAD.b) * (v - ymin) / (ymax - ymin);
  c.X = X; c.Y = Y;
  // grid
  g.strokeStyle = '#1e2834'; g.lineWidth = 1; g.fillStyle = '#4b5868'; g.font = '9px ui-monospace, monospace';
  g.textAlign = 'right'; g.textBaseline = 'middle';
  const step = niceStep((ymax - ymin) / 3);
  for (let v = ymin; v <= ymax + 1e-9; v += step) {
    g.beginPath(); g.moveTo(PAD.l, Y(v)); g.lineTo(w - PAD.r, Y(v)); g.stroke();
    g.fillText(v.toFixed(0), PAD.l - 3, Y(v));
  }
  g.textAlign = 'center'; g.textBaseline = 'alphabetic';
  const ts = niceStep((t1 - t0) / 4);
  for (let t = Math.ceil(t0 / ts) * ts; t <= t1 + 1e-9; t += ts) g.fillText(`${t.toFixed(0)}s`, clamp(X(t), PAD.l + 8, w - 10), h - 2);
  // bands
  for (const b of c.spec.bands) {
    if (!b.mask) continue;
    g.fillStyle = b.color;
    let s = -1;
    for (let i = 0; i <= n; i++) {
      const on = i < n && b.mask[i];
      if (on && s < 0) s = i;
      if (!on && s >= 0) { g.fillRect(X(T[s]), PAD.t, Math.max(1, X(T[i - 1]) - X(T[s])), h - PAD.t - PAD.b); s = -1; }
    }
  }
  for (const l of c.spec.hlines) {
    g.strokeStyle = l.color; g.setLineDash(l.dash || []); g.lineWidth = 1;
    g.beginPath(); g.moveTo(PAD.l, Y(l.y)); g.lineTo(w - PAD.r, Y(l.y)); g.stroke();
  }
  g.setLineDash([]);
  for (const s of c.spec.series) {
    g.strokeStyle = s.color; g.lineWidth = s.width || 1; g.setLineDash(s.dash || []);
    g.beginPath();
    let pen = false;
    for (let i = 0; i < n; i++) {
      const v = s.data[i];
      if (v == null || !Number.isFinite(v)) { pen = false; continue; }
      const x = X(T[i]), y = Y(clamp(v, ymin, ymax));
      if (pen) g.lineTo(x, y); else { g.moveTo(x, y); pen = true; }
    }
    g.stroke();
  }
  g.setLineDash([]);
}

function niceStep(x) {
  const p = Math.pow(10, Math.floor(Math.log10(Math.max(x, 1e-9))));
  const m = x / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

function drawCharts(t) {
  for (const c of Object.values(charts)) {
    if (!c.base) continue;
    const g = c.cv.getContext('2d');
    const dpr = c.cv.width / c.w;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, c.cv.width, c.cv.height);
    g.drawImage(c.base, 0, 0);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const x = c.X(t);
    g.fillStyle = 'rgba(19,26,35,.62)';
    g.fillRect(x, PAD.t, c.w - PAD.r - x, c.h - PAD.t - PAD.b);
    g.strokeStyle = 'rgba(216,224,234,.65)'; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x, PAD.t); g.lineTo(x, c.h - PAD.b); g.stroke();
    const [i, a] = idxAt(t);
    for (const s of c.spec.series) {
      const v0 = s.data[i], v1 = s.data[Math.min(i + 1, S.n - 1)];
      if (v0 == null) continue;
      const v = v1 == null ? v0 : lerp(v0, v1, a);
      g.fillStyle = s.color;
      g.beginPath(); g.arc(x, c.Y(clamp(v, c.spec.ymin, c.spec.ymax)), 2.6, 0, Math.PI * 2); g.fill();
    }
  }
}

// ------------------------------------------------------------------------------------------
// batch test
// ------------------------------------------------------------------------------------------
async function batchTest() {
  const req = collectRequest();
  req.n = +$('#batch-n').value;
  const body = $('#batch-body');
  $('#modal').hidden = false;
  body.innerHTML = `<div class="bt-meta">Running ${req.n} flights · scenario <b>${req.scenario || 'custom'}</b> · ${Object.keys(req.overrides).length} fixed settings · base seed ${req.seed}</div>
    <div style="display:flex;gap:10px;align-items:center;color:var(--dim)"><div class="spinner"></div>simulating…</div>`;
  $('#batch').disabled = true;
  try {
    const r = await api('/api/batch', req);
    renderBatch(r, req);
  } catch (e) {
    body.innerHTML = `<div class="toast" style="position:static;transform:none;max-width:none">Batch failed: ${e.message}</div>`;
  } finally {
    $('#batch').disabled = false;
  }
}

function renderBatch(r, req) {
  const counts = r.counts || {};
  const n = r.n || Object.values(counts).reduce((a, b) => a + b, 0) || 1;
  const keys = ['reached', 'crashed', 'out_of_bounds', 'timeout', ...Object.keys(counts).filter((k) => !OUTCOME_COLOR[k])];
  const pct = (k) => 100 * (counts[k] || 0) / n;
  const stack = keys.map((k) => `<i style="width:${pct(k)}%;background:${OUTCOME_COLOR[k] || '#4b5868'}" title="${k}: ${pct(k).toFixed(1)}%"></i>`).join('');
  const rows = keys.map((k) => `<tr><td>${(OUTCOME_LABEL[k] || k).toLowerCase()}</td><td class="num">${counts[k] || 0}</td><td class="num">${pct(k).toFixed(1)}%</td>
    <td style="width:45%"><div class="bt-bar"><i style="width:${pct(k)}%;background:${OUTCOME_COLOR[k] || '#4b5868'}"></i></div></td></tr>`).join('');
  const extras = [];
  if (r.stall_pct != null) extras.push(['Episodes with a stall', `${(+r.stall_pct).toFixed(1)} %`]);
  if (r.mean_time_to_marker_s != null) extras.push(['Mean time to marker', `${(+r.mean_time_to_marker_s).toFixed(1)} s`]);
  if (r.top_failure_reason) extras.push(['Top failure reason', String(r.top_failure_reason)]);
  const skip = new Set(['n', 'counts', 'rates', 'stall_pct', 'mean_time_to_marker_s', 'source', 'compute_s',
    'success_pct', 'crashed_pct', 'out_of_bounds_pct', 'timeout_pct']);
  for (const [k, v] of Object.entries(r)) if (!skip.has(k) && typeof v === 'number') extras.push([k.replace(/_/g, ' '), (+v).toFixed(3).replace(/\.?0+$/, '')]);
  extras.push(['Compute time', r.compute_s != null ? `${r.compute_s} s` : '—']);
  extras.push(['Data source', r.source === 'skysim' ? 'skysim physics' : 'mock generator']);
  $('#batch-body').innerHTML = `
    <div class="bt-meta">${n} flights · scenario <b>${req.scenario || 'custom'}</b> · ${Object.keys(req.overrides).length} fixed settings (rest sampled) · base seed ${req.seed}</div>
    <div class="bt-stack">${stack}</div>
    <table class="bt-table"><thead><tr><th>outcome</th><th class="num">count</th><th class="num">share</th><th></th></tr></thead><tbody>${rows}</tbody></table>
    <div class="bt-extra">${extras.map(([k, v]) => `<span class="dim">${k}</span><span class="v">${v}</span>`).join('')}</div>
    ${reasonsTable(r.failure_reasons, n)}`;
}

function reasonsTable(fr, n) {
  if (!fr || typeof fr !== 'object' || !Object.keys(fr).length) return '';
  const esc = (x) => String(x).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const rows = Object.entries(fr).sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${v}</td><td class="num">${(100 * v / n).toFixed(1)}%</td></tr>`).join('');
  return `<table class="bt-table" style="margin-top:14px"><thead><tr><th>failure reason</th><th class="num">count</th><th class="num">share</th></tr></thead><tbody>${rows}</tbody></table>`;
}

// ------------------------------------------------------------------------------------------
// main loop, events
// ------------------------------------------------------------------------------------------
const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.1);
  if (S.F) {
    if (S.playing && !S.scrubbing) {
      S.t += dt * S.speed;
      if (S.t >= S.tEnd) { S.t = S.tEnd; S.playing = false; }
    }
    updateFrame();
    updateCamera(dt);
  } else {
    controls.update();
  }
  renderer.render(scene, camera);
}

function resize() {
  const w = root.clientWidth, h = root.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(root);
new ResizeObserver(() => { for (const c of Object.values(charts)) renderChartBase(c); }).observe($('#hud'));

function togglePlay() {
  if (!S.F) return;
  if (!S.playing && S.t >= S.tEnd - 1e-6) S.t = S.t0;
  S.playing = !S.playing;
}
function seek(dt) { if (S.F) S.t = clamp(S.t + dt, S.t0, S.tEnd); }

$('#play').addEventListener('click', togglePlay);
$('#scrub').addEventListener('input', (e) => {
  if (!S.F) return;
  S.scrubbing = true;
  S.t = S.t0 + (S.tEnd - S.t0) * (+e.target.value / 1000);
});
$('#scrub').addEventListener('change', () => { S.scrubbing = false; });
$('#scrub').addEventListener('pointerup', () => { S.scrubbing = false; });
$('#speed-seg').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  S.speed = +b.dataset.v;
  document.querySelectorAll('#speed-seg button').forEach((x) => x.classList.toggle('on', x === b));
});
$('#cam-seg').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) setCam(b.dataset.v); });
$('#fly').addEventListener('click', fly);
$('#seed-rnd').addEventListener('click', () => { $('#seed').value = Math.floor(Math.random() * 100000); });
$('#scenario').addEventListener('change', (e) => { applyScenario(e.target.value); fly(); });
$('#policy').addEventListener('change', () => fly());
$('#fix-all').addEventListener('click', () => { for (const [k, c] of Object.entries(S.ctl)) setCtl(k, c.value, true); });
$('#rnd-all').addEventListener('click', () => { for (const [k, c] of Object.entries(S.ctl)) setCtl(k, c.value, false); });
$('#batch').addEventListener('click', batchTest);
$('#modal-close').addEventListener('click', () => { $('#modal').hidden = true; });
$('#modal').addEventListener('click', (e) => { if (e.target.id === 'modal') $('#modal').hidden = true; });
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') { $('#modal').hidden = true; return; }
  const tag = (e.target.tagName || '').toLowerCase();
  if (tag === 'input' && e.target.type !== 'range' || tag === 'select' || tag === 'textarea') return;
  if (e.key === ' ') { e.preventDefault(); togglePlay(); }
  else if (e.key === 'f' || e.key === 'F') fly();
  else if (e.key === 'c' || e.key === 'C') { const m = ['orbit', 'follow', 'chase']; setCam(m[(m.indexOf(S.cam) + 1) % 3]); }
  else if (e.key === 'ArrowRight' && tag !== 'input') seek(2);
  else if (e.key === 'ArrowLeft' && tag !== 'input') seek(-2);
});

async function init() {
  resize();
  animate();
  try {
    const d = await api('/api/scenarios');
    S.scenarios = d.scenarios || [];
    S.ranges = d.ranges || {};
    setSource(d.source, d.sim_error);
    // pilot selector only when the server offers more than the classical autopilot (e.g. a trained BC MLP)
    const pols = d.policies || ['autopilot'];
    for (const o of [...$('#policy').options]) o.hidden = !pols.includes(o.value);
    $('#policy-block').hidden = pols.length < 2;
    const sel = $('#scenario');
    sel.innerHTML = S.scenarios.map((s) => `<option value="${s.name}">${s.name.replace(/_/g, ' ')}</option>`).join('');
    buildSliders();
    const first = S.scenarios.find((s) => s.name === 'calm_standard') ? 'calm_standard' : S.scenarios[0]?.name;
    if (first) { sel.value = first; applyScenario(first); }
    await fly();
  } catch (e) {
    toast(`Could not reach the SkySim server: ${e.message}`);
  }
}
init();
