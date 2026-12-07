import * as THREE from '/three.js';

const post = (path, body) => fetch(path, { method: 'POST', body });
const status = message => post('/status', JSON.stringify(message));

const data = await (await fetch('/data.json')).json();
const W = data.width, H = data.height, FPS = data.fps;
const rounds = data.keys.length - 1;
const INTRO = 1.2, PER_ROUND = 0.65, OUTRO = 3.3;
const MORPH_END = INTRO + rounds * PER_ROUND;
const TOTAL = MORPH_END + OUTRO;
const FRAMES = Math.round(TOTAL * FPS);

const ease = x => x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x);
const lerp = (a, b, f) => a + (b - a) * f;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

// ---- renderer --------------------------------------------------------------------------------------------------
const gl = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
gl.setPixelRatio(1);
gl.setSize(W, H);
gl.toneMapping = THREE.ACESFilmicToneMapping;
gl.toneMappingExposure = 1.05;
gl.outputColorSpace = THREE.SRGBColorSpace;
gl.shadowMap.enabled = true;
gl.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
{
  const c = document.createElement('canvas'); c.width = 4; c.height = 512;
  const g = c.getContext('2d'); const grad = g.createLinearGradient(0, 0, 0, 512);
  grad.addColorStop(0, '#16263d'); grad.addColorStop(0.55, '#08101c'); grad.addColorStop(1, '#020409');
  g.fillStyle = grad; g.fillRect(0, 0, 4, 512);
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
  scene.background = tex;
}

scene.add(new THREE.HemisphereLight(0xbcd4ff, 0x0a0e18, 0.55));
const key = new THREE.DirectionalLight(0xffffff, 2.4);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.radius = 8;
key.shadow.intensity = 0.45;
scene.add(key, key.target);
const rim = new THREE.DirectionalLight(0x86b8ff, 2.2);
scene.add(rim, rim.target);
const fill = new THREE.DirectionalLight(0xffd6a8, 0.45);
scene.add(fill, fill.target);

// ---- geometry ----------------------------------------------------------------------------------------------------
const paint = {
  wing: new THREE.MeshPhysicalMaterial({ color: 0x1d63bd, metalness: 0.25, roughness: 0.32, clearcoat: 1, clearcoatRoughness: 0.15, side: THREE.DoubleSide }),
  tail: new THREE.MeshPhysicalMaterial({ color: 0x1d63bd, metalness: 0.25, roughness: 0.32, clearcoat: 1, clearcoatRoughness: 0.15, side: THREE.DoubleSide }),
  fin: new THREE.MeshPhysicalMaterial({ color: 0x174f97, metalness: 0.25, roughness: 0.35, clearcoat: 1, side: THREE.DoubleSide }),
  control: new THREE.MeshPhysicalMaterial({ color: 0x6aa6ee, metalness: 0.2, roughness: 0.4, clearcoat: 0.6, side: THREE.DoubleSide }),
  fuselage: new THREE.MeshPhysicalMaterial({ color: 0xf1f3f6, metalness: 0.1, roughness: 0.28, clearcoat: 1, clearcoatRoughness: 0.1, side: THREE.DoubleSide }),
};
const airframe = new THREE.Group();
const ghost = new THREE.Group();
const parts = data.topology.map((part, p) => {
  const geometry = new THREE.BufferGeometry();
  const position = new THREE.BufferAttribute(new Float32Array(data.keys[0][p]), 3);
  position.setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute('position', position);
  geometry.setIndex(part.indices);
  const materials = [];
  for (const [start, count, name] of part.groups) {
    geometry.addGroup(start, count, materials.length);
    materials.push(paint[name] || paint.wing);
  }
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, materials);
  mesh.castShadow = true;
  airframe.add(mesh);
  // Ghost of the starting design: faint edges + a whisper of surface.
  const start = new THREE.BufferGeometry();
  start.setAttribute('position', new THREE.BufferAttribute(new Float32Array(data.keys[0][p]), 3));
  start.setIndex(part.indices);
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(start, 25),
    new THREE.LineBasicMaterial({ color: 0xffb27a, transparent: true, opacity: 0 }));
  const skin = new THREE.Mesh(start, new THREE.MeshBasicMaterial({ color: 0xff8a4a, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false }));
  ghost.add(edges, skin);
  return { geometry, position };
});
scene.add(airframe, ghost);

const box = new THREE.Box3().setFromObject(airframe);
const centre = box.getCenter(new THREE.Vector3());
const radius = box.getSize(new THREE.Vector3()).length() / 2;

const floorY = box.min.y - radius * 0.65;
const floor = new THREE.Mesh(new THREE.CircleGeometry(radius * 9, 96),
  new THREE.MeshStandardMaterial({ color: 0x0b1424, roughness: 0.55, metalness: 0.35 }));
floor.rotation.x = -Math.PI / 2; floor.position.y = floorY; floor.receiveShadow = true;
scene.add(floor);
const rings = new THREE.Group();
for (let i = 1; i <= 6; i++) {
  const ring = new THREE.Mesh(new THREE.RingGeometry(radius * 0.55 * i, radius * 0.55 * i + radius * 0.006, 160),
    new THREE.MeshBasicMaterial({ color: 0x3d6fae, transparent: true, opacity: 0.16 / i }));
  ring.rotation.x = -Math.PI / 2; ring.position.y = floorY + 0.001;
  rings.add(ring);
}
scene.add(rings);
scene.fog = new THREE.Fog(0x050913, radius * 5, radius * 12);

const camera = new THREE.PerspectiveCamera(30, W / H, radius * 0.05, radius * 40);

function place(t) {
  key.position.set(centre.x - radius * 1.2, centre.y + radius * 7, centre.z + radius * 1.5); key.target.position.copy(centre);
  const s = key.shadow.camera; s.left = s.bottom = -radius * 2; s.right = s.top = radius * 2; s.near = radius * 0.5; s.far = radius * 12; s.updateProjectionMatrix();
  rim.position.set(centre.x + radius * 3, centre.y + radius * 1.2, centre.z - radius * 3); rim.target.position.copy(centre);
  fill.position.set(centre.x - radius * 3, centre.y - radius * 0.5, centre.z - radius * 2); fill.target.position.copy(centre);
  // Slow turntable through the morph, then rise to a top-down planform view to compare with the ghost.
  const outro = ease((t - MORPH_END - 0.1) / 1.6);
  const azimuth = -2.35 + 0.3 * Math.min(t, MORPH_END) + 0.3 * outro;
  const elevation = lerp(0.42 + 0.08 * Math.sin(t * 0.35), 1.38, outro);
  const distance = radius * lerp(lerp(5.6, 4.5, ease(t / INTRO)), 5.6, outro);
  camera.position.set(
    centre.x + distance * Math.cos(elevation) * Math.cos(azimuth),
    centre.y + distance * Math.sin(elevation),
    centre.z + distance * Math.cos(elevation) * Math.sin(azimuth));
  camera.up.set(0, 1, 0);
  camera.lookAt(centre.x, centre.y, centre.z);
  camera.setViewOffset(W, H, 0, H * lerp(0.17, 0.19, outro), W, H);
}

function morph(t) {
  const u = clamp((t - INTRO) / PER_ROUND, 0, rounds);
  const k = Math.min(Math.floor(u), rounds - 1), f = ease(u - k);
  parts.forEach((part, p) => {
    const a = data.keys[k][p], b = data.keys[k + 1][p], out = part.position.array;
    for (let i = 0; i < out.length; i++) out[i] = a[i] + (b[i] - a[i]) * f;
    part.position.needsUpdate = true;
    part.geometry.computeVertexNormals();
  });
  const ghostOn = ease((t - INTRO - 0.3) / 0.8);
  ghost.children.forEach((child, i) => { child.material.opacity = (i % 2 === 0 ? 0.95 : 0.10) * ghostOn; });
  return { u, k, f };
}

// ---- overlay ----------------------------------------------------------------------------------------------------
const out = document.createElement('canvas'); out.width = W; out.height = H; document.body.appendChild(out);
const ctx = out.getContext('2d');
const FONT = 'Helvetica, "Helvetica Neue", Arial, sans-serif';
const S = W / 1080;
const st = data.stats;
const valueAt = (key, u) => {
  const k = Math.min(Math.floor(u), rounds - 1), f = ease(u - k);
  const a = st[k][key], b = st[k + 1][key];
  return a == null ? b : b == null ? a : lerp(a, b, f);
};
function text(str, x, y, size, weight, color, align = 'left', alpha = 1) {
  ctx.globalAlpha = alpha; ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = 'alphabetic';
  ctx.font = `${weight} ${size * S}px ${FONT}`; ctx.fillText(str, x * S, y * S); ctx.globalAlpha = 1;
}
function overlay(t, u) {
  const v = ctx.createRadialGradient(W / 2, H / 2, W * 0.25, W / 2, H / 2, W * 0.75);
  v.addColorStop(0, 'rgba(0,0,0,0)'); v.addColorStop(1, 'rgba(0,0,0,0.55)');
  ctx.fillStyle = v; ctx.fillRect(0, 0, W, H);
  const on = ease((t - 0.3) / 0.6);
  text('KITE', 56, 92, 40, 'bold', '#f3f5f9', 'left', on);
  // legend swatch for the start-design outline
  const g = on * ease((t - INTRO - 0.3) / 0.8);
  ctx.globalAlpha = g; ctx.strokeStyle = '#ffb27a'; ctx.lineWidth = 2.5 * S;
  ctx.beginPath(); ctx.moveTo(990 * S, 80 * S); ctx.lineTo(1024 * S, 80 * S); ctx.stroke(); ctx.globalAlpha = 1;
  text('ROUND 0', 980, 87, 16, 'bold', '#ffb27a', 'right', g);
  ctx.globalAlpha = on; ctx.strokeStyle = '#f3f5f9'; ctx.lineWidth = 2.5 * S;
  ctx.beginPath(); ctx.moveTo(990 * S, 112 * S); ctx.lineTo(1024 * S, 112 * S); ctx.stroke(); ctx.globalAlpha = 1;
  text('NOW', 980, 119, 16, 'bold', '#f3f5f9', 'right', on);

  const round = Math.min(rounds, Math.round(u));
  const span = valueAt('span', u), span0 = st[0].span, d = (span / span0 - 1) * 100;
  const sweep = valueAt('sweep', u), sweep0 = st[0].sweep;
  const chord = valueAt('chord', u), chord0 = st[0].chord;
  tile(56, 'ROUND', `${round}/${rounds}`, null, on);
  tile(290, 'SPAN', `${span.toFixed(2)}m`, d, on);
  if (sweep != null) tile(560, 'SWEEP', `${sweep.toFixed(1)}°`, sweep - sweep0, on, '°');
  if (chord != null) tile(800, 'ROOT CHORD', `${chord.toFixed(2)}m`, (chord / chord0 - 1) * 100, on);
  chart(u, on, 'payoff', 'PAYOFF', 56, 500, 760, 670, '#4f9bff');
  chart(u, on, 'span', 'SPAN', 560, 1024, 760, 670, '#ff9a5c');
}
function tile(x, label, value, delta, alpha, unit = '%') {
  text(label, x, 836, 17, 'bold', '#7fb0ee', 'left', alpha);
  text(value, x, 892, 50, 'bold', '#f3f5f9', 'left', alpha);
  if (delta != null && Math.abs(delta) >= 0.05)
    text(`${delta < 0 ? '−' : '+'}${Math.abs(delta).toFixed(1)}${unit}`, x, 928, 22, 'bold', '#ff9a5c', 'left', alpha);
}
function chart(u, alpha, key, label, x0, x1, y0, y1, color) {
  const pts = st.map((s, i) => [i, s[key]]).filter(p => p[1] != null);
  if (pts.length < 2) return;
  const lo = Math.min(...pts.map(p => p[1])), hi = Math.max(...pts.map(p => p[1])), pad = (hi - lo) * 0.12 || 0.01;
  const X = i => (x0 + (x1 - x0) * (i - pts[0][0]) / (rounds - pts[0][0])) * S;
  const Y = v => (y0 + (y1 - y0) * (v - lo + pad) / (hi - lo + 2 * pad)) * S;
  text(label, x0, y1 - 14, 15, 'bold', '#7fb0ee', 'left', alpha);
  ctx.globalAlpha = alpha * 0.2; ctx.strokeStyle = '#7fb0ee'; ctx.lineWidth = 1 * S;
  ctx.beginPath(); ctx.moveTo(x0 * S, y0 * S); ctx.lineTo(x1 * S, y0 * S); ctx.stroke();
  // filled area under the drawn part
  const path = [];
  for (let i = 0; i < pts.length; i++) {
    const [r, v] = pts[i];
    if (r > u + 1e-6) {
      if (i > 0) { const [pr, pv] = pts[i - 1]; const f = clamp((u - pr) / (r - pr), 0, 1); path.push([lerp(X(pr), X(r), f), lerp(Y(pv), Y(v), f)]); }
      break;
    }
    path.push([X(r), Y(v)]);
  }
  if (path.length < 1) { ctx.globalAlpha = 1; return; }
  const grad = ctx.createLinearGradient(0, y1 * S, 0, y0 * S);
  grad.addColorStop(0, color + '55'); grad.addColorStop(1, color + '00');
  ctx.globalAlpha = alpha; ctx.fillStyle = grad;
  ctx.beginPath(); ctx.moveTo(path[0][0], y0 * S); path.forEach(([x, y]) => ctx.lineTo(x, y)); ctx.lineTo(path.at(-1)[0], y0 * S); ctx.fill();
  ctx.strokeStyle = color; ctx.lineWidth = 3.5 * S; ctx.lineJoin = 'round';
  ctx.beginPath(); path.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)); ctx.stroke();
  const [hx, hy] = path.at(-1);
  ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(hx, hy, 5 * S, 0, 7); ctx.fill();
  ctx.globalAlpha = 1;
}

// ---- deterministic frame loop -----------------------------------------------------------------------------------
await status({ line: `rendering ${FRAMES} frames (${TOTAL.toFixed(1)} s at ${FPS} fps, ${W}x${H})` });
try {
  for (let i = 0; i < FRAMES; i++) {
    const t = i / FPS;
    const { u } = morph(t);
    place(t);
    airframe.visible = true;
    gl.render(scene, camera);
    ctx.globalAlpha = 1; ctx.drawImage(gl.domElement, 0, 0);
    const fade = ease(t / 0.6) * (1 - ease((t - TOTAL + 0.5) / 0.5));
    if (fade < 1) { ctx.globalAlpha = 1 - fade; ctx.fillStyle = '#000'; ctx.fillRect(0, 0, W, H); ctx.globalAlpha = 1; }
    overlay(t, u);
    const blob = await new Promise(r => out.toBlob(r, 'image/jpeg', 0.94));
    await post(`/frame/${i}`, blob);
    if (i % 60 === 0) await status({ line: `frame ${i}/${FRAMES}` });
  }
  await status({ done: FRAMES });
} catch (error) {
  await status({ error: String(error && error.stack || error) });
}
