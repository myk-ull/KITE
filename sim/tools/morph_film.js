import * as THREE from '/three.js';

const post = (path, body) => fetch(path, { method: 'POST', body });
const status = message => post('/status', JSON.stringify(message));
window.addEventListener('unhandledrejection', ({ reason }) => status({ error: String(reason?.stack || reason) }));
window.addEventListener('error', ({ message, error }) => status({ error: String(error?.stack || message) }));

const data = await (await fetch('/data.json')).json();
const W = data.width, H = data.height, FPS = data.fps;
const S = W / 1080;
const rounds = data.keys.length - 1;
const INTRO = 1, PER_ROUND = 0.65, OUTRO = 1.5;
const TOTAL = INTRO + rounds * PER_ROUND + OUTRO;
const FRAMES = Math.round(TOTAL * FPS);
const ease = x => x * x * (3 - 2 * x);
const lerp = (a, b, f) => a + (b - a) * f;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

const ink = '#282824';
const muted = '#595852';
const rule = '#a8a498';
const orange = '#b84a19';
const referenceInk = '#93573a';

const gl = new THREE.WebGLRenderer({ alpha: true, antialias: true, preserveDrawingBuffer: true });
gl.setSize(W, H);
gl.outputColorSpace = THREE.SRGBColorSpace;
gl.toneMapping = THREE.ACESFilmicToneMapping;
gl.shadowMap.enabled = true;
gl.shadowMap.type = THREE.PCFSoftShadowMap;

function draftingPaper() {
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const g = canvas.getContext('2d');
  g.scale(S, S);
  const wash = g.createLinearGradient(0, 0, 0, H / S);
  wash.addColorStop(0, '#f7f5ee');
  wash.addColorStop(1, '#e6e2d7');
  g.fillStyle = wash;
  g.fillRect(0, 0, W / S, H / S);
  const step = 22; // sheet grid, in design pixels
  for (let i = 0; i <= W / S / step; i++) {
    const p = i * step + 0.5;
    g.fillStyle = i % 5 ? '#5b584c0d' : '#5b584c17';
    g.fillRect(p, 0, 1, H / S);
    g.fillRect(0, p, W / S, 1);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

const scene = new THREE.Scene();
scene.background = draftingPaper();
scene.add(new THREE.HemisphereLight(0xfff8ed, 0x696760, 1.25));
const key = new THREE.DirectionalLight(0xfff8ef, 2.1);
key.castShadow = true;
key.shadow.mapSize.set(1024, 1024);
key.shadow.bias = -0.0002;
scene.add(key, key.target);
const fill = new THREE.DirectionalLight(0xf5f5f2, 0.85);
scene.add(fill, fill.target);

const skin = new THREE.MeshStandardMaterial({
  color: 0xbab8ae, roughness: 0.64, metalness: 0.08, side: THREE.DoubleSide,
  polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 2,
});
const maskScene = new THREE.Scene();
const maskMaterial = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, toneMapped: false });

function dynamicGeometry(values) {
  const geometry = new THREE.BufferGeometry();
  const position = new THREE.BufferAttribute(new Float32Array(values), 3);
  position.setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute('position', position);
  return geometry;
}

const parts = data.topology.map((indices, i) => {
  const geometry = dynamicGeometry(data.keys[0][i]);
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, skin);
  mesh.castShadow = true;
  const mask = new THREE.Mesh(geometry, maskMaterial);
  // The fixed camera fits every key. Default bounds would only see the first key.
  mesh.frustumCulled = mask.frustumCulled = false;
  scene.add(mesh);
  maskScene.add(mask);
  return geometry;
});

const features = Object.entries({ edge: 0x35342f, panel: 0x55554e }).map(([kind, color]) => {
  const geometry = dynamicGeometry(data.drafting[0][kind]);
  const lines = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color, toneMapped: false }));
  lines.frustumCulled = false;
  scene.add(lines);
  return { kind, geometry };
});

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
const floorSize = radius * 18;
const floorGeometry = new THREE.PlaneGeometry(floorSize, floorSize);
const grid = new THREE.Mesh(floorGeometry, new THREE.ShaderMaterial({
  transparent: true, depthWrite: false,
  uniforms: { size: { value: floorSize }, extent: { value: radius } },
  vertexShader: `
    uniform float size;
    varying vec2 metres;
    void main() {
      metres = (uv - 0.5) * size;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }`,
  fragmentShader: `
    uniform float extent;
    varying vec2 metres;
    float gridLine(vec2 p) {
      vec2 width = fwidth(p);
      vec2 d = abs(fract(p + 0.5) - 0.5) / width;
      return 1.0 - smoothstep(0.0, 1.05, min(d.x, d.y));
    }
    void main() {
      float fade = 1.0 - smoothstep(extent, extent * 3.2, length(metres));
      float opacity = max(0.15 * gridLine(metres * 4.0), 0.23 * gridLine(metres)) * fade;
      gl_FragColor = vec4(0.34, 0.32, 0.28, opacity);
    }`,
}));
const shadowPlane = new THREE.Mesh(floorGeometry, new THREE.ShadowMaterial({ opacity: 0.10, depthWrite: false }));
grid.rotation.x = shadowPlane.rotation.x = -Math.PI / 2;
grid.position.y = shadowPlane.position.y = floorY;
grid.renderOrder = 1;
shadowPlane.renderOrder = 2;
shadowPlane.receiveShadow = true;
scene.add(grid, shadowPlane);

key.position.set(centre.x - radius * 1.2, centre.y + radius * 7, centre.z + radius * 1.5);
key.target.position.copy(centre);
const shadow = key.shadow.camera;
shadow.left = shadow.bottom = -radius * 2;
shadow.right = shadow.top = radius * 2;
shadow.near = radius * 0.5;
shadow.far = radius * 12;
shadow.updateProjectionMatrix();
fill.position.set(centre.x + radius * 3, centre.y + radius * 1.2, centre.z - radius * 3);
fill.target.position.copy(centre);

// Preserve the original oblique camera, including its fit and framing.
const camera = new THREE.PerspectiveCamera(30, W / H, radius * 0.05, radius * 40);
const elevation = THREE.MathUtils.degToRad(40);
const noseOffset = THREE.MathUtils.degToRad(45);
const viewpoint = new THREE.Vector3(-Math.cos(elevation) * Math.cos(noseOffset),
  Math.sin(elevation), Math.cos(elevation) * Math.sin(noseOffset));
camera.position.copy(centre).addScaledVector(viewpoint, radius * 4.5);
camera.lookAt(centre);
camera.updateMatrixWorld();

const viewBounds = new THREE.Box3();
visitVertices(vertex => viewBounds.expandByPoint(vertex.project(camera)));
const viewSize = viewBounds.getSize(new THREE.Vector3());
const viewCentre = viewBounds.getCenter(new THREE.Vector3());
camera.zoom = Math.min(912 * S / (viewSize.x * W / 2), 432 * S / (viewSize.y * H / 2));
camera.setViewOffset(W, H, viewCentre.x * camera.zoom * W / 2,
  H / 2 - 368 * S - viewCentre.y * camera.zoom * H / 2, W, H);

const out = document.createElement('canvas');
out.width = W;
out.height = H;
document.body.appendChild(out);
const ctx = out.getContext('2d');

// Trace the round-0 mask once so the dashes follow the contour at a uniform screen-space spacing.
function traceReference() {
  gl.render(maskScene, camera);
  ctx.drawImage(gl.domElement, 0, 0);
  const { data: pixels } = ctx.getImageData(0, 0, W, H);
  ctx.clearRect(0, 0, W, H);
  const on = (x, y) => x >= 0 && y >= 0 && x < W && y < H && pixels[4 * (y * W + x) + 3] >= 128;
  const stride = W + 1;
  const links = new Map();
  const add = (a, b) => {
    if (!links.has(a)) links.set(a, []);
    links.get(a).push(b);
  };
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (!on(x, y)) continue;
      const p = y * stride + x;
      if (!on(x, y - 1)) add(p, p + 1);
      if (!on(x + 1, y)) add(p + 1, p + stride + 1);
      if (!on(x, y + 1)) add(p + stride + 1, p + stride);
      if (!on(x - 1, y)) add(p + stride, p);
    }
  }
  const path = new Path2D();
  for (const start of links.keys()) {
    path.moveTo(start % stride, Math.floor(start / stride));
    let p = start;
    do {
      const ends = links.get(p);
      const next = ends.pop();
      if (!ends.length) links.delete(p);
      p = next;
      path.lineTo(p % stride, Math.floor(p / stride));
    } while (p !== start);
    path.closePath();
  }
  return path;
}
const ghostOutline = traceReference();

// An image-space edge pass follows the true current silhouette, including curved fuselage edges.
const maskTarget = new THREE.WebGLRenderTarget(W, H, { samples: 4 });
const contourScene = new THREE.Scene();
const contourCamera = new THREE.Camera();
const contourMaterial = new THREE.ShaderMaterial({
  transparent: true, depthTest: false, depthWrite: false,
  uniforms: { mask: { value: maskTarget.texture }, pixel: { value: new THREE.Vector2(S / W, S / H) } },
  vertexShader: `
    varying vec2 tex;
    void main() {
      tex = uv;
      gl_Position = vec4(position.xy, 0.0, 1.0);
    }`,
  fragmentShader: `
    uniform sampler2D mask;
    uniform vec2 pixel;
    varying vec2 tex;
    void main() {
      float edge = max(
        max(texture2D(mask, tex + vec2(pixel.x, 0.0)).a, texture2D(mask, tex - vec2(pixel.x, 0.0)).a),
        max(texture2D(mask, tex + vec2(0.0, pixel.y)).a, texture2D(mask, tex - vec2(0.0, pixel.y)).a)
      ) - texture2D(mask, tex).a;
      gl_FragColor = vec4(0.18, 0.17, 0.15, edge * 0.96);
    }`,
});
const contour = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), contourMaterial);
contour.frustumCulled = false;
contourScene.add(contour);

function drawModel() {
  gl.setRenderTarget(maskTarget);
  gl.render(maskScene, camera);
  gl.setRenderTarget(null);
  gl.render(scene, camera);
  gl.autoClear = false;
  gl.render(contourScene, contourCamera);
  gl.autoClear = true;
  ctx.resetTransform();
  ctx.drawImage(gl.domElement, 0, 0);
  ctx.strokeStyle = '#c14e1cd9';
  ctx.lineWidth = 1.65 * S;
  ctx.lineJoin = 'round';
  ctx.setLineDash([5 * S, 4 * S]);
  ctx.stroke(ghostOutline);
  ctx.setLineDash([]);
  ctx.scale(S, S);
}

function blend(geometry, a, b, f) {
  const position = geometry.getAttribute('position');
  const out = position.array;
  for (let i = 0; i < out.length; i++) out[i] = lerp(a[i], b[i], f);
  position.needsUpdate = true;
}

function morph(t) {
  const u = clamp((t - INTRO) / PER_ROUND, 0, rounds);
  const k = Math.floor(u), next = Math.min(k + 1, rounds), f = ease(u - k);
  parts.forEach((geometry, i) => {
    blend(geometry, data.keys[k][i], data.keys[next][i], f);
    geometry.computeVertexNormals();
  });
  const a = data.drafting[k], b = data.drafting[next];
  for (const { geometry, kind } of features) blend(geometry, a[kind], b[kind], f);
  const anchors = Object.fromEntries(Object.entries(a.anchors).map(([name, xyz]) => [
    name, new THREE.Vector3(...xyz).lerp(new THREE.Vector3(...b.anchors[name]), f),
  ]));
  return { u: k + f, anchors };
}

const FONT = '"SF Mono", Menlo, Consolas, monospace';
const st = data.stats;
const start = st[0];
const last = st.at(-1);
const startTip = data.drafting[0].anchors.tipLE;
const sweepOf = tip => Math.atan2(tip.x, -tip.z);
const startSweep = sweepOf(new THREE.Vector3(...startTip));
const metres = value => `${value.toFixed(2)} m`;
const angle = radians => `${THREE.MathUtils.radToDeg(radians).toFixed(1)}°`;
const updateLabel = value => String(value).padStart(2, '0');

function valueAt(key, u) {
  const k = Math.floor(u);
  return lerp(st[k][key], st[Math.min(k + 1, rounds)][key], u - k);
}

function type(str, size, weight, color, align) {
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = 'alphabetic';
  ctx.font = `${weight} ${size}px ${FONT}`;
  return ctx.measureText(str).width;
}

function text(str, x, y, size, weight = 500, color = ink, align = 'left') {
  type(str, size, weight, color, align);
  ctx.fillText(str, x, y);
}

function stroke(points, color, width = 1, dash = []) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.stroke();
  ctx.setLineDash([]);
}

function project(point) {
  const p = point.clone().project(camera);
  return [(1 + p.x) * W / (2 * S), (1 - p.y) * H / (2 * S)];
}
const plus = ([x, y], dx, dy) => [x + dx, y + dy];
const between = ([ax, ay], [bx, by], t) => [lerp(ax, bx, t), lerp(ay, by, t)];
const shift = (p, x, y, z) => p.clone().add(new THREE.Vector3(x, y, z));
const mirror = p => new THREE.Vector3(p.x, p.y, -p.z);

function draftStroke(points, { dashed = false, color = muted, width = 1.2 } = {}) {
  const dash = dashed ? [8, 4, 2, 4] : [];
  stroke(points, '#f7f4edc7', width + 1.9, dash);
  stroke(points, color, width, dash);
}

function arrow(point, towards) {
  const [x, y] = point;
  const dx = towards[0] - x, dy = towards[1] - y;
  const length = Math.hypot(dx, dy);
  const ux = dx / length, uy = dy / length;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x + ux * 9 - uy * 3, y + uy * 9 + ux * 3);
  ctx.lineTo(x + ux * 9 + uy * 3, y + uy * 9 - ux * 3);
  ctx.closePath();
  ctx.fillStyle = ink;
  ctx.fill();
}

function label([x, y], title, value, reference) {
  const live = `${title}  ${value}`;
  const before = `R0  ${reference}`;
  const width = Math.max(type(live, 16, 650, ink, 'center'), type(before, 13, 500, referenceInk, 'center')) + 15;
  ctx.fillStyle = '#f7f4edf0';
  ctx.fillRect(x - width / 2, y - 20, width, 41);
  text(live, x, y - 2, 16, 650, ink, 'center');
  text(before, x, y + 15, 13, 500, referenceInk, 'center');
}

function dimension(a, b, offset, caption, title, value, reference) {
  const ends = [a, b].map(p => project(shift(p, ...offset)));
  for (const [i, p] of [a, b].entries()) {
    const anchor = project(p);
    const end = ends[i];
    const length = Math.hypot(end[0] - anchor[0], end[1] - anchor[1]);
    draftStroke([between(anchor, end, 4 / length), between(anchor, end, 1 + 8 / length)], { width: 1 });
  }
  draftStroke(ends, { color: ink });
  arrow(ends[0], ends[1]);
  arrow(ends[1], ends[0]);
  label(plus(between(...ends, caption[0]), caption[1], caption[2]), title, value, reference);
}

function sweepDimension(root, sweep) {
  const r = 0.48; // radius of the drawing arc, in metres
  const at = (a, radius) => project(shift(root, Math.sin(a) * radius, 0, -Math.cos(a) * radius));
  const origin = project(root);
  draftStroke([origin, at(0, r * 1.1)], { dashed: true });
  draftStroke([origin, at(sweep, r * 1.1)]);
  const arc = Array.from({ length: 25 }, (_, i) => at(sweep * i / 24, r));
  draftStroke(arc, { color: ink });
  if (Math.hypot(arc[0][0] - arc[24][0], arc[0][1] - arc[24][1]) > 20) {
    arrow(arc[0], arc[1]);
    arrow(arc[24], arc[23]);
  }
  label(plus(at(sweep / 2, r), -105, 56), 'SWEEP', angle(sweep), angle(startSweep));
}

function leader(anchor, dx, dy, caption) {
  const p = project(anchor);
  const knee = plus(p, dx, dy);
  const end = plus(knee, Math.sign(dx) * 13, 0);
  draftStroke([p, knee, end]);
  ctx.beginPath();
  ctx.arc(p[0], p[1], 2.7, 0, Math.PI * 2);
  ctx.fillStyle = ink;
  ctx.fill();
  text(caption, end[0] + Math.sign(dx) * 5, end[1] + 4, 14, 600, ink, dx > 0 ? 'left' : 'right');
}

function annotations(anchors, span, rootChord, tipChord, sweep) {
  const { rootLE, rootTE, tipLE, tipTE, nose, tail, spar, hinge } = anchors;
  const datum = [shift(nose, -0.22, 0, 0), shift(tail, 0.26, 0, 0)].map(project);
  draftStroke(datum, { dashed: true, color: '#605b50aa', width: 1 });
  for (const [x, y] of datum) {
    draftStroke([[x - 5, y], [x + 5, y]], { width: 1 });
    draftStroke([[x, y - 5], [x, y + 5]], { width: 1 });
  }
  text('CL DATUM', datum[1][0] + 12, datum[1][1] + 5, 14, 600, muted);
  const [x, y] = project(rootLE);
  draftStroke([[x - 6, y], [x + 6, y]], { width: 1 });
  draftStroke([[x, y - 6], [x, y + 6]], { width: 1 });

  // World-space offsets leave the extension lines attached as each section moves.
  dimension(tipLE, mirror(tipLE), [-0.38, -0.53, 0], [.66, 18, 19],
    'SPAN', metres(span), metres(start.span));
  dimension(rootLE, rootTE, [0, -0.20, 0.46], [.55, 48, 23],
    'ROOT CHORD', metres(rootChord), metres(start.chord));
  dimension(tipLE, tipTE, [0, 0, -0.27], [.5, -35, -30],
    'TIP CHORD', metres(tipChord), metres(start.tipChord));
  sweepDimension(rootLE, sweep);
  leader(spar, 73, -45, '25% CHORD');
  if (hinge) leader(hinge, 28, -112, 'CONTROL HINGE');
}

function rectangle(x, y, w, h, fill) {
  ctx.fillStyle = fill;
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = rule;
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w, h);
}

function sheet() {
  ctx.strokeStyle = '#8d897d';
  ctx.lineWidth = 1;
  ctx.strokeRect(25.5, 25.5, 1029, 1029);
  for (const x of [25, 1055]) {
    for (const y of [25, 1055]) {
      stroke([[x - 7, y], [x + 7, y]], muted);
      stroke([[x, y - 7], [x, y + 7]], muted);
    }
  }
  text('KITE / AIRFRAME EVOLUTION', 51, 76, 25, 700);
  stroke([[845, 67], [877, 67]], orange, 1.7, [5, 4]);
  text('ROUND 0 OUTLINE', 889, 72, 15, 650, referenceInk);
}

function percent(value, baseline) {
  if (!baseline) return '—';
  const delta = (value / baseline - 1) * 100;
  return `${delta < -0.05 ? '−' : delta >= 0.05 ? '+' : ''}${Math.abs(delta).toFixed(1)}%`;
}

function titleBlock(u, span, chord, sweep) {
  const x = 50, y = 873, w = 384;
  rectangle(x, y, w, 150, '#f7f4edda');
  text('MAIN WING', x + 13, y + 23, 15, 700);
  text(`ROUND ${updateLabel(st[Math.round(u)].update)} / ${updateLabel(last.update)}`,
    x + w - 13, y + 23, 16, 700, ink, 'right');
  stroke([[x, y + 33], [x + w, y + 33]], rule);
  text('CURRENT', x + 224, y + 53, 13, 600, muted, 'right');
  text('Δ VS R0', x + w - 13, y + 53, 13, 600, muted, 'right');
  const rows = [
    ['Span', metres(span), percent(span, start.span)],
    ['Root chord', metres(chord), percent(chord, start.chord)],
    ['LE sweep', angle(sweep), percent(sweep, startSweep)],
  ];
  rows.forEach(([name, value, delta], i) => {
    const base = y + 76 + 27 * i;
    text(name, x + 13, base, 15, 500);
    text(value, x + 224, base, 16, 650, ink, 'right');
    text(delta, x + w - 13, base, 15, 550, ink, 'right');
    stroke([[x, base + 8], [x + w, base + 8]], '#a8a49872');
  });
}

function chart(u, key, title, x, y, format) {
  const points = st.map((s, i) => [i, s[key]]).filter(([, value]) => value != null);
  if (!points.length) return;
  const values = points.map(([, value]) => value);
  const min = Math.min(...values), max = Math.max(...values);
  const w = 215, h = 150;
  const left = x + 11, right = x + w - 11, top = y + 52, bottom = y + 112;
  const X = i => lerp(left, right, i / Math.max(rounds, 1));
  const Y = v => lerp(bottom - 5, top + 5, max === min ? .5 : (v - min) / (max - min));
  rectangle(x, y, w, h, '#f7f4edb5');
  text(title, left, y + 23, 14, 700);
  text(format(max), right, y + 47, 12, 500, muted, 'right');
  text(format(min), right, y + 128, 12, 500, muted, 'right');
  for (const gy of [top, (top + bottom) / 2, bottom]) stroke([[left, gy], [right, gy]], '#8d897d60');

  const history = points.filter(([i]) => i <= u).map(([i, v]) => [X(i), Y(v)]);
  const next = points.find(([i]) => i > u);
  if (history.length && next) {
    const [i0, v0] = points[history.length - 1];
    const [i1, v1] = next;
    history.push([X(u), Y(lerp(v0, v1, (u - i0) / (i1 - i0)))]);
  }
  if (history.length) {
    stroke(history, ink, 1.8);
    const [cx, cy] = history.at(-1);
    ctx.fillStyle = ink;
    ctx.beginPath();
    ctx.arc(cx, cy, 3, 0, Math.PI * 2);
    ctx.fill();
  }
  text(`R${updateLabel(start.update)}`, left, y + 141, 12, 550, muted);
  text(`R${updateLabel(last.update)}`, right, y + 141, 12, 550, muted, 'right');
}

function overlay(u, anchors) {
  const span = valueAt('span', u);
  const rootChord = anchors.rootLE.distanceTo(anchors.rootTE);
  const tipChord = anchors.tipLE.distanceTo(anchors.tipTE);
  const sweep = sweepOf(anchors.tipLE);
  sheet();
  annotations(anchors, span, rootChord, tipChord, sweep);
  text('GROUND GRID  /  0.25 m', 1028, 848, 13, 550, muted, 'right');
  titleBlock(u, span, rootChord, sweep);
  chart(u, 'payoff', 'PAYOFF HISTORY', 588, 873, v => v.toFixed(3));
  chart(u, 'span', 'SPAN HISTORY', 814, 873, metres);
}

await status({ line: `rendering ${FRAMES} frames (${TOTAL.toFixed(1)} s at ${FPS} fps, ${W}x${H})` });
try {
  for (let i = 0; i < FRAMES; i++) {
    const { u, anchors } = morph(i / FPS);
    drawModel();
    overlay(u, anchors);
    const blob = await new Promise(resolve => out.toBlob(resolve, 'image/jpeg', 0.96));
    await post(`/frame/${i}`, blob);
    if (i % 60 === 0) await status({ line: `frame ${i}/${FRAMES}` });
  }
  await status({ done: FRAMES });
} catch (error) {
  await status({ error: String(error && error.stack || error) });
}
