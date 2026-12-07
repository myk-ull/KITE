import * as THREE from '/three.js';

const post = (path, body) => fetch(path, { method: 'POST', body });
const status = message => post('/status', JSON.stringify(message));

const data = await (await fetch('/data.json')).json();
const W = data.width, H = data.height, FPS = data.fps;
const rounds = data.keys.length - 1;
const INTRO = 1, PER_ROUND = 0.65, OUTRO = 1.5;
const MORPH_END = INTRO + rounds * PER_ROUND;
const TOTAL = MORPH_END + OUTRO;
const FRAMES = Math.round(TOTAL * FPS);

const ease = x => x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x);
const lerp = (a, b, f) => a + (b - a) * f;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

// ---- renderer --------------------------------------------------------------------------------------------------
const gl = new THREE.WebGLRenderer({ alpha: true, antialias: true, preserveDrawingBuffer: true });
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
const ghostColor = '#ffb27a';
const ghostMaterial = new THREE.MeshBasicMaterial({ color: ghostColor, transparent: true, opacity: 0.18,
  depthWrite: false, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1, toneMapped: false });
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
  // The frustum is fitted to every key below. BufferGeometry's default bounds would only see one key.
  mesh.frustumCulled = false;
  airframe.add(mesh);
  const reference = new THREE.BufferGeometry();
  reference.setAttribute('position', position.clone());
  reference.setIndex(geometry.index);
  ghost.add(new THREE.Mesh(reference, ghostMaterial));
  return { geometry, position };
});
scene.add(airframe);

function visitVertices(visit) {
  const vertex = new THREE.Vector3();
  for (const meshes of data.keys) {
    for (const positions of meshes) {
      for (let i = 0; i < positions.length; i += 3) visit(vertex.fromArray(positions, i));
    }
  }
}
const box = new THREE.Box3();
visitVertices(vertex => box.expandByPoint(vertex));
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
    new THREE.MeshBasicMaterial({ color: 0x3d6fae, transparent: true, opacity: 0.10 / i }));
  ring.rotation.x = -Math.PI / 2; ring.position.y = floorY + 0.001;
  rings.add(ring);
}
scene.add(rings);
scene.fog = new THREE.Fog(0x050913, radius * 5, radius * 12);

key.position.set(centre.x - radius * 1.2, centre.y + radius * 7, centre.z + radius * 1.5); key.target.position.copy(centre);
const shadow = key.shadow.camera;
shadow.left = shadow.bottom = -radius * 2; shadow.right = shadow.top = radius * 2;
shadow.near = radius * 0.5; shadow.far = radius * 12; shadow.updateProjectionMatrix();
rim.position.set(centre.x + radius * 3, centre.y + radius * 1.2, centre.z - radius * 3); rim.target.position.copy(centre);
fill.position.set(centre.x - radius * 3, centre.y - radius * 0.5, centre.z - radius * 2); fill.target.position.copy(centre);

const S = W / 1080;
const camera = new THREE.PerspectiveCamera(30, W / H, radius * 0.05, radius * 40);
const elevation = THREE.MathUtils.degToRad(40);
const noseOffset = THREE.MathUtils.degToRad(45);
const viewpoint = new THREE.Vector3(-Math.cos(elevation) * Math.cos(noseOffset),
  Math.sin(elevation), Math.cos(elevation) * Math.sin(noseOffset));
camera.position.copy(centre).addScaledVector(viewpoint, radius * 4.5);
camera.lookAt(centre);
camera.updateMatrixWorld();

// Fit every key above the ruler with one lens setting and one composition for the entire film.
const viewBounds = new THREE.Box3();
visitVertices(vertex => viewBounds.expandByPoint(vertex.project(camera)));
const viewSize = viewBounds.getSize(new THREE.Vector3());
const viewCentre = viewBounds.getCenter(new THREE.Vector3());
camera.zoom = Math.min(912 * S / (viewSize.x * W / 2), 432 * S / (viewSize.y * H / 2));
camera.setViewOffset(W, H, viewCentre.x * camera.zoom * W / 2,
  H / 2 - 368 * S - viewCentre.y * camera.zoom * H / 2, W, H);

// The silhouette keeps the reference legible even where the two 3D surfaces overlap.
const ghostScene = new THREE.Scene();
const maskMaterial = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, toneMapped: false });
ghostScene.overrideMaterial = maskMaterial;
ghostScene.add(ghost);
gl.render(ghostScene, camera);
const ghostOutline = document.createElement('canvas');
ghostOutline.width = W; ghostOutline.height = H;
{
  const g = ghostOutline.getContext('2d');
  for (let i = 0; i < 8; i++) {
    const angle = i * Math.PI / 4;
    g.drawImage(gl.domElement, 2.5 * S * Math.cos(angle), 2.5 * S * Math.sin(angle));
  }
  g.globalCompositeOperation = 'destination-out';
  g.drawImage(gl.domElement, 0, 0);
  g.globalCompositeOperation = 'source-in';
  g.fillStyle = ghostColor;
  g.fillRect(0, 0, W, H);
}
scene.add(ghost);
maskMaterial.dispose();

function morph(t) {
  const u = clamp((t - INTRO) / PER_ROUND, 0, rounds);
  const k = Math.floor(u), next = Math.min(k + 1, rounds), f = ease(u - k);
  parts.forEach((part, p) => {
    const a = data.keys[k][p], b = data.keys[next][p], out = part.position.array;
    for (let i = 0; i < out.length; i++) out[i] = a[i] + (b[i] - a[i]) * f;
    part.position.needsUpdate = true;
    part.geometry.computeVertexNormals();
  });
  return k + f;
}

// ---- overlay ----------------------------------------------------------------------------------------------------
const out = document.createElement('canvas'); out.width = W; out.height = H; document.body.appendChild(out);
const ctx = out.getContext('2d');
const FONT = 'Helvetica, "Helvetica Neue", Arial, sans-serif';
const st = data.stats;
const start = st[0];
const last = st.at(-1);
const maxSpan = Math.max(...st.map(s => s.span));
const sweepOf = (tipOffset, span) => Math.atan2(tipOffset, span / 2) * 180 / Math.PI;
const valueAt = (key, u) => {
  const k = Math.floor(u);
  return lerp(st[k][key], st[Math.min(k + 1, rounds)][key], u - k);
};
const deltaText = (value, unit) =>
  `${value < -0.05 ? '−' : value >= 0.05 ? '+' : ''}${Math.abs(value).toFixed(1)}${unit}`;

function text(str, x, y, size, weight, color, align = 'left') {
  ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = 'alphabetic';
  ctx.font = `${weight} ${size * S}px ${FONT}`; ctx.fillText(str, x * S, y * S);
}

function line(x0, y0, x1, y1, color, width) {
  ctx.strokeStyle = color; ctx.lineWidth = width * S;
  ctx.beginPath();
  ctx.moveTo(x0 * S, y0 * S);
  ctx.lineTo(x1 * S, y1 * S);
  ctx.stroke();
}

function spanRuler(span) {
  // A separate linear metre scale for span. Perspective has no single pixels-per-metre scale.
  const center = 540;
  const xAt = metres => center + metres * (800 / maxSpan);
  const y = 625;
  const tick = 0.5; // metres
  const scaleColor = '#537195';
  line(xAt(-maxSpan / 2), y, xAt(maxSpan / 2), y, scaleColor, 1);
  for (let i = -Math.floor(maxSpan / (2 * tick)); i <= maxSpan / (2 * tick); i++) {
    const x = xAt(i * tick);
    line(x, y - 7, x, y + 7, scaleColor, 1.5);
  }
  const left = xAt(-span / 2), right = xAt(span / 2);
  const currentColor = '#aed5ff';
  line(left, y, right, y, currentColor, 2);
  line(left, y - 8, left, y + 8, currentColor, 2);
  line(right, y - 8, right, y + 8, currentColor, 2);
  for (const end of [-1, 1]) {
    const x = xAt(end * start.span / 2);
    line(x, y - 16, x, y - 10, ghostColor, 2);
    line(x, y + 10, x, y + 16, ghostColor, 2);
  }
  text('0.5 m per tick', xAt(-maxSpan / 2), y + 40, 16, 'normal', '#91a9c5');

  const spanValue = `${span.toFixed(2)} m`;
  text('SPAN', center - 104, 673, 17, 'bold', '#7fb0ee', 'right');
  text(spanValue, center, 677, 38, 'bold', '#f3f5f9', 'center');
  text(deltaText((span / start.span - 1) * 100, '%'), center + 104, 673, 24, 'bold', ghostColor);
}

function overlay(u) {
  const v = ctx.createRadialGradient(W / 2, H / 2, W * 0.25, W / 2, H / 2, W * 0.75);
  v.addColorStop(0, 'rgba(0,0,0,0)'); v.addColorStop(1, 'rgba(0,0,0,0.55)');
  ctx.fillStyle = v; ctx.fillRect(0, 0, W, H);
  ctx.drawImage(ghostOutline, 0, 0);
  text('KITE', 56, 84, 40, 'bold', '#f3f5f9');
  text('AIRFRAME EVOLUTION', 56, 114, 17, 'bold', '#7fb0ee');
  line(990, 77, 1024, 77, ghostColor, 2.5);
  text(`ROUND ${start.update} OUTLINE`, 976, 83, 17, 'bold', ghostColor, 'right');
  line(990, 108, 1024, 108, '#aed5ff', 2.5);
  text('CURRENT DESIGN', 976, 114, 17, 'bold', '#aed5ff', 'right');

  const span = valueAt('span', u);
  const sweep = sweepOf(valueAt('tipOffset', u), span);
  const chord = valueAt('chord', u);
  spanRuler(span);
  line(56, 715, 1024, 715, '#304968', 1);
  tile(56, 'ROUND', `${st[Math.round(u)].update} / ${last.update}`);
  tile(380, 'LEADING-EDGE SWEEP', `${sweep.toFixed(1)}°`, sweep - sweepOf(start.tipOffset, start.span), '°');
  tile(714, 'ROOT CHORD', `${chord.toFixed(2)} m`, (chord / start.chord - 1) * 100, '%');
  chart(u, 'payoff', 'PAYOFF HISTORY', 56, 500, 1015, 909, '#4f9bff');
  chart(u, 'span', 'SPAN HISTORY', 560, 1024, 1015, 909, '#ff9a5c');
}
function tile(x, label, value, delta, unit) {
  text(label, x, 756, 17, 'bold', '#7fb0ee');
  text(value, x, 804, 46, 'bold', '#f3f5f9');
  if (delta != null) text(deltaText(delta, unit), x, 836, 22, 'bold', ghostColor);
}
function chart(u, key, label, x0, x1, y0, y1, color) {
  const pts = st.map((s, i) => [i, s[key]]).filter(p => p[1] != null);
  if (pts.length < 2) return;
  const lo = Math.min(...pts.map(p => p[1])), hi = Math.max(...pts.map(p => p[1])), pad = (hi - lo) * 0.12 || 0.01;
  const X = i => (x0 + (x1 - x0) * (i - pts[0][0]) / (rounds - pts[0][0])) * S;
  const Y = v => (y0 + (y1 - y0) * (v - lo + pad) / (hi - lo + 2 * pad)) * S;
  text(label, x0, y1 - 18, 16, 'bold', '#7fb0ee');
  line(x0, y0, x1, y0, '#304968', 1);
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
  if (path.length < 1) return;
  const grad = ctx.createLinearGradient(0, y1 * S, 0, y0 * S);
  grad.addColorStop(0, color + '55'); grad.addColorStop(1, color + '00');
  ctx.fillStyle = grad;
  ctx.beginPath(); ctx.moveTo(path[0][0], y0 * S); path.forEach(([x, y]) => ctx.lineTo(x, y)); ctx.lineTo(path.at(-1)[0], y0 * S); ctx.fill();
  ctx.strokeStyle = color; ctx.lineWidth = 3.5 * S; ctx.lineJoin = 'round';
  ctx.beginPath(); path.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)); ctx.stroke();
  const [hx, hy] = path.at(-1);
  ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(hx, hy, 5 * S, 0, 7); ctx.fill();
}

// ---- deterministic frame loop -----------------------------------------------------------------------------------
await status({ line: `rendering ${FRAMES} frames (${TOTAL.toFixed(1)} s at ${FPS} fps, ${W}x${H})` });
try {
  for (let i = 0; i < FRAMES; i++) {
    const t = i / FPS;
    const u = morph(t);
    gl.render(scene, camera);
    ctx.drawImage(gl.domElement, 0, 0);
    overlay(u);
    const blob = await new Promise(r => out.toBlob(r, 'image/jpeg', 0.94));
    await post(`/frame/${i}`, blob);
    if (i % 60 === 0) await status({ line: `frame ${i}/${FRAMES}` });
  }
  await status({ done: FRAMES });
} catch (error) {
  await status({ error: String(error && error.stack || error) });
}
