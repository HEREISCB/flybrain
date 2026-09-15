// The brain panel: every located soma of the MaleCNS connectome as a point, lit by its activity.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export function createBrain() {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(28, 1, 0.01, 10);
  camera.position.set(0.05, 1.2, 2.2);                     // dorsal-ish view: brain left, nerve cord right, whole CNS in frame
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.autoRotate = true; controls.autoRotateSpeed = 0.35; controls.enablePan = false;
  controls.addEventListener('start', () => { controls.autoRotate = false; });   // stop spinning once the user grabs it
  let host = null, points = null, colors = null, level = null, lit = 0, count = 0;
  let regions = null, hi = null, hiAt = 0;                        // hi: 1 = stimulated, 2 = downstream
  let glowPts = null, glowGeo = null;                             // the highlighted cells drawn again, bigger and brighter
  let lines = null, linesAt = 0;                                  // real synapses out of the stimulated cells
  let sparksMode = true;                                          // sparks: flash the cells that actually fired
  // spark buffer: a fixed pool of points; each spike lights one for ~0.4 s
  const SPARKS = 24000; let sparkGeo = null, sparkPts = null, sparkAge = null, sparkHead = 0;
  // base tint per region: optic lobe, central brain, nerve cord, descending, motor, sensory, other
  const BASE = [[0.10, 0.16, 0.24], [0.16, 0.12, 0.22], [0.12, 0.18, 0.16], [0.24, 0.16, 0.10], [0.24, 0.12, 0.12], [0.20, 0.20, 0.10], [0.14, 0.14, 0.14]];
  const STIM = [0.42, 0.95, 0.98], DOWN = [1.0, 0.72, 0.25];
  const listeners = new Set();

  function mount(el) {
    host = el;
    if (el && renderer.domElement.parentNode !== el) el.appendChild(renderer.domElement);
  }
  function setSomata(xyz) {
    count = xyz.length / 3;
    const pos = new Float32Array(count * 3);
    // soma axes: x left-right, y dorsal-ventral (down = ventral), z anterior-posterior. Show brain left, VNC right, dorsal up.
    for (let i = 0; i < count; i++) { pos[3 * i] = xyz[3 * i + 2]; pos[3 * i + 1] = -xyz[3 * i + 1]; pos[3 * i + 2] = xyz[3 * i]; }
    colors = new Float32Array(count * 3).fill(0.12);
    level = new Float32Array(count); hi = new Uint8Array(count);
    if (regions) paintBase();
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    points = new THREE.Points(geo, new THREE.PointsMaterial({ size: 1, sizeAttenuation: false, vertexColors: true, transparent: true, opacity: 0.9, depthWrite: false }));
    scene.add(points);
  }
  function setRegions(u8) { regions = u8; if (points) paintBase(); }
  function ensureSparks() {
    if (sparkPts) return;
    sparkGeo = new THREE.BufferGeometry();
    sparkGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(SPARKS * 3), 3));
    sparkGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(SPARKS * 3), 3));
    sparkAge = new Float32Array(SPARKS).fill(9);
    sparkPts = new THREE.Points(sparkGeo, new THREE.PointsMaterial({ size: 2, sizeAttenuation: false, vertexColors: true, transparent: true, opacity: 1, blending: THREE.AdditiveBlending, depthWrite: false }));
    scene.add(sparkPts);
  }
  function sparks(idx) {                                         // the neurons that spiked since the last snapshot
    if (!points || !sparksMode) return;
    ensureSparks();
    const src = points.geometry.attributes.position.array, pos = sparkGeo.attributes.position.array;
    // the pool would wash the small panel white: show a random sample sized to the panel (all of them in the split view)
    // the CNS covers only a sliver of the panel, so scale the sample with the brain's on-screen area (~k^2), not the panel's
    const kk = host ? Math.max(0.6, Math.min(2.5, Math.min(host.clientWidth / 272, host.clientHeight / 250))) : 1;   // the CNS is fitted to the panel's shorter side
    const cap = Math.min(SPARKS, Math.round(40 * kk * kk));
    const n = Math.min(idx.length, cap);
    const step = idx.length > cap ? idx.length / cap : 1;
    for (let k = 0; k < n; k++) {
      const i = idx[Math.floor(k * step)], h = sparkHead; sparkHead = (sparkHead + 1) % SPARKS;
      pos[3 * h] = src[3 * i]; pos[3 * h + 1] = src[3 * i + 1]; pos[3 * h + 2] = src[3 * i + 2];
      sparkAge[h] = 0;
    }
    sparkGeo.attributes.position.needsUpdate = true;
  }
  function edges(pairs) {                                        // (pre, post) soma index pairs: draw the synapses
    if (!points) return;
    if (lines) { scene.remove(lines); lines.geometry.dispose(); }
    const src = points.geometry.attributes.position.array;
    const n = pairs.length / 2, pos = new Float32Array(n * 6), col = new Float32Array(n * 6);
    for (let k = 0; k < n; k++) {
      const a = pairs[2 * k], b = pairs[2 * k + 1];
      pos.set([src[3 * a], src[3 * a + 1], src[3 * a + 2], src[3 * b], src[3 * b + 1], src[3 * b + 2]], k * 6);
      col.set([STIM[0], STIM[1], STIM[2], DOWN[0], DOWN[1], DOWN[2]], k * 6);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    lines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.35, blending: THREE.AdditiveBlending, depthWrite: false }));
    linesAt = performance.now(); scene.add(lines);
  }
  function setSparksMode(on) { sparksMode = on; if (points) paint(); }
  function paintBase() {
    for (let i = 0; i < count; i++) { const b = BASE[regions[i] ?? 6]; colors[3 * i] = b[0]; colors[3 * i + 1] = b[1]; colors[3 * i + 2] = b[2]; }
    points.geometry.attributes.color.needsUpdate = true;
  }
  function highlight(stim, down) {
    if (!hi) return;
    hi.fill(0);
    for (const i of down) hi[i] = 2;
    for (const i of stim) hi[i] = 1;
    hiAt = performance.now();
    // a second point cloud of just the highlighted cells: larger points, additive, so they read at any zoom
    const src = points.geometry.attributes.position.array;
    const n = stim.length + down.length;
    const pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
    let k = 0;
    const put = (i, c) => { pos[3 * k] = src[3 * i]; pos[3 * k + 1] = src[3 * i + 1]; pos[3 * k + 2] = src[3 * i + 2]; col[3 * k] = c[0]; col[3 * k + 1] = c[1]; col[3 * k + 2] = c[2]; k++; };
    for (const i of down) put(i, DOWN);
    for (const i of stim) put(i, STIM);
    if (glowPts) { scene.remove(glowPts); glowGeo.dispose(); }
    glowGeo = new THREE.BufferGeometry();
    glowGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    glowGeo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    glowPts = new THREE.Points(glowGeo, new THREE.PointsMaterial({ size: 3, sizeAttenuation: false, vertexColors: true, transparent: true, opacity: 1, blending: THREE.AdditiveBlending, depthWrite: false }));
    scene.add(glowPts);
    paint();
  }
  function paint() {
    if (!points) return;
    const age = (performance.now() - hiAt) / 1000, glow = hi ? Math.max(0, 1 - age / 6) : 0;
    for (let i = 0; i < count; i++) {
      const reg = regions ? regions[i] : 6, v = reg === 0 ? level[i] * 0.35 : level[i], b = BASE[reg];
      const gain = sparksMode ? 0.35 : 1;                     // in sparks mode the steady glow is dimmed; spikes carry the show
      let r = b[0] + (0.95 - b[0]) * Math.min(1, v * 1.5) * gain, g = b[1] + 0.62 * v * gain, bl = b[2] + 0.22 * v * gain;
      if (glow > 0 && hi[i]) { const c = hi[i] === 1 ? STIM : DOWN, w = hi[i] === 1 ? glow : glow * 0.8; r = r * (1 - w) + c[0] * w; g = g * (1 - w) + c[1] * w; bl = bl * (1 - w) + c[2] * w; }
      colors[3 * i] = r; colors[3 * i + 1] = g; colors[3 * i + 2] = bl;
    }
    points.geometry.attributes.color.needsUpdate = true;
  }
  function setActivity(u8) {
    if (!points || u8.length !== count) return;
    lit = 0;
    for (let i = 0; i < count; i++) {
      const a = u8[i] / 255;
      level[i] = Math.max(a, level[i] * 0.6);                  // brief afterglow between 10 Hz samples
      if (a > 0.1) lit++;
    }
    paint();
    listeners.forEach((f) => f({ count, lit }));
  }
  function render() {
    if (!host) return;
    const w = host.clientWidth, h = host.clientHeight;
    if (!w || !h) return;
    const px = Math.round(w * renderer.getPixelRatio());
    if (renderer.domElement.width !== px) {
      renderer.setSize(w, h, false); camera.aspect = w / h;
      // keep the whole CNS in frame whatever the panel shape: hold the horizontal field of view fixed (the CNS is wide)
      camera.fov = (360 / Math.PI) * Math.atan(Math.tan(14 * Math.PI / 180) * Math.max(1, 1.5 / camera.aspect));
      camera.updateProjectionMatrix();
    }
    // point sizes follow the panel: ~1 px per soma in the 250 px panel, bigger in the split view; sparks scale with them
    const k = Math.max(0.6, Math.min(2.5, h / 250)) * renderer.getPixelRatio();
    points && (points.material.size = 0.9 * k); sparkPts && (sparkPts.material.size = 1.3 * renderer.getPixelRatio());
    if (sparkPts) {                                              // fade each spark: white-hot -> amber -> gone
      const col = sparkGeo.attributes.color.array; let any = false;
      for (let i = 0; i < SPARKS; i++) {
        const a = sparkAge[i]; if (a > 0.4) { if (col[3 * i] !== 0) { col[3 * i] = col[3 * i + 1] = col[3 * i + 2] = 0; } continue; }
        any = true; const t = 1 - a / 0.4;
        col[3 * i] = 0.5 * t; col[3 * i + 1] = 0.3 * t + 0.15 * t * t; col[3 * i + 2] = 0.45 * t * t;
        sparkAge[i] = a + 1 / 60;
      }
      if (any || sparkHead) sparkGeo.attributes.color.needsUpdate = true;
    }
    if (lines) {
      const age = (performance.now() - linesAt) / 1000;
      lines.material.opacity = 0.35 * Math.max(0, 1 - age / 7);
      if (age > 7) { scene.remove(lines); lines.geometry.dispose(); lines = null; }
    }
    if (glowPts) {
      const age = (performance.now() - hiAt) / 1000, px = k;
      glowPts.material.opacity = Math.max(0, 1 - age / 6);
      glowPts.material.size = px * (3 + Math.sin(performance.now() / 180));
      if (age > 6) { scene.remove(glowPts); glowGeo.dispose(); glowPts = null; }
    }
    controls.update(); renderer.render(scene, camera);
  }
  let last = 0;
  (function loop(now = 0) { requestAnimationFrame(loop); if (now - last < 48) return; last = now; render(); })();   // ~20 fps is plenty here
  function view(name) {
    controls.autoRotate = false;
    const v = { top: [0, 2.4, 0.001], side: [0, 0.2, 2.4], front: [2.4, 0.1, 0.001] }[name] || [0.05, 1.2, 2.2];
    camera.position.set(...v); controls.target.set(0, 0, 0);
  }
  return { mount, setSomata, setActivity, setRegions, highlight, view, edges, sparks, setSparksMode, onStats: (f) => { listeners.add(f); return () => listeners.delete(f); } };
}
