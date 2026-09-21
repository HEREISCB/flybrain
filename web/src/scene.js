// The 3D view: room, fly, placed objects, loom, fan and wind, placement tools and camera modes.
import * as THREE from 'three';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { S2T, loadRoom, loadEnvironment, buildRoom, makeObject, placeObject, makeFan } from './room.js';
import { loadFly, fallbackFly } from './fly.js';

const T2S = (v) => [v.x, -v.z, v.y];
const SURFACE_TOOLS = new Set(['sugar', 'bitter', 'apple', 'banana', 'orange', 'lime', 'grape', 'blueberry', 'vinegar', 'rotten', 'fan']);

export function createScene(container, store, send) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0c0e11);
  const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.0008, 40);
  camera.position.set(-1.1, 1.45, 1.15);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.dampingFactor = 0.08;
  controls.minDistance = 0.008; controls.maxDistance = 6;
  controls.target.set(0, 0.75, 0);

  // The lamp: one shadow-casting spotlight (a point light would render shadows six times per frame, and the
  // simulation shares the GPU) plus a shadowless fill so the walls and ceiling still catch its light.
  const hemi = new THREE.HemisphereLight(0xe8eef7, 0x3a2c20, 0.35);
  const lamp = new THREE.SpotLight(0xfff0dc, 26, 0, 1.15, 0.65, 2);
  lamp.castShadow = true; lamp.shadow.mapSize.set(2048, 2048); lamp.shadow.bias = -0.00025; lamp.shadow.radius = 3;
  lamp.shadow.camera.near = 0.05; lamp.shadow.camera.far = 5;
  lamp.target.position.set(0, 0.75, 0);
  const fill = new THREE.PointLight(0xfff0dc, 5, 0, 2);
  scene.add(hemi, lamp, lamp.target, fill);

  const protos = loadRoom();
  loadEnvironment(renderer).then((env) => { scene.environment = env; }).catch(() => {});

  // ------------------------------------------------------------ the fly
  let fly = null;
  loadFly().then((f) => { fly = f; scene.add(f.root); }).catch((err) => {
    console.warn('flybody model unavailable, using the simple fly', err);
    fly = fallbackFly(); scene.add(fly.root);
  });

  // ------------------------------------------------------------ loom, fan, wind, trail, ghost
  const loom = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 20), new THREE.MeshStandardMaterial({ color: 0x0b0b0c, roughness: 0.7 }));
  loom.castShadow = true; loom.visible = false; scene.add(loom);
  // the dino game's cactus: the fly sees the black ball, we draw a cactus of the same size in its place
  const cactus = new THREE.Group();
  { const mat = new THREE.MeshStandardMaterial({ color: 0x2f7a3a, roughness: 0.8 });
    const body = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.5, 2, 12), mat); body.castShadow = true; cactus.add(body);
    for (const sx of [-1, 1]) {
      const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.2, 0.9, 10), mat); arm.position.set(sx * 0.75, 0.35, 0); arm.castShadow = true; cactus.add(arm);
      const bar = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.2, 0.7, 10), mat); bar.rotation.z = Math.PI / 2; bar.position.set(sx * 0.45, -0.05, 0); cactus.add(bar);
    } }
  cactus.visible = false; scene.add(cactus);
  let dinoWas = false; let dinoLabelUntil = 0; let dinoLabel = '';
  function goSide() {
    const s = store.get().state; if (!s) return;
    const p = S2T(s.fly.pos); const f = S2T(s.fly.f).setY(0).normalize();
    const side = new THREE.Vector3(-f.z, 0, f.x);
    const d = 0.05 + 0.015 * store.get().flyScale;   // side-on like the Chrome game: cacti come in from the right
    controls.target.copy(p).addScaledVector(f, d * 0.7);
    camera.position.copy(p).addScaledVector(f, d * 0.7).addScaledVector(side, d * 2.4).setY(p.y + d * 0.9);
  }
  const fan = makeFan(); fan.visible = false; scene.add(fan);
  const N_WIND = 180;
  const windPos = new Float32Array(N_WIND * 6);
  const windGeo = new THREE.BufferGeometry(); windGeo.setAttribute('position', new THREE.BufferAttribute(windPos, 3));
  const wind = new THREE.LineSegments(windGeo, new THREE.LineBasicMaterial({ color: 0xbfd8ee, transparent: true, opacity: 0.35 }));
  wind.frustumCulled = false; wind.visible = false; scene.add(wind);
  const windAge = Float32Array.from({ length: N_WIND }, () => Math.random());
  const TRAIL = 800; const trailPos = new Float32Array(TRAIL * 3); let trailLen = 0; let lastTrail = null;
  const trailGeo = new THREE.BufferGeometry(); trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPos, 3));
  const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0x9fd3a4, transparent: true, opacity: 0.55 }));
  trail.frustumCulled = false; scene.add(trail);
  // a label that follows the fly and says what it is doing
  const label = document.createElement('div'); label.id = 'flylabel'; document.body.appendChild(label);
  let labelText = ''; let alarmUntil = 0;
  // the smell the fly is actually picking up: a plume from that source only (bright) and from the runner-up it could
  // switch to (faint), plus a dashed line from its head to the one it is on. state.smell comes from the server.
    // the smell: one or two thin wavy strings (three.js Line2 fat lines) rising off the source and drifting downwind,
  // like cartoon scent lines. Two for the smell the fly is on, one fainter for the runner-up. state.smell from the server.
  const ODOUR_COLOR = { apple: 0xff6a5a, banana: 0xffd75a, orange: 0xffa35a, lime: 0xb6ff6a, grape: 0xc68aff, blueberry: 0x7a8cff, vinegar: 0xffb07a, geosmin: 0x9a8a5a, rotten: 0x9a8a5a };
  const STR_N = 36, strBuf = new Float32Array(STR_N * 3);
  function makeString(alpha, phase) {
    const g = new LineGeometry(); g.setPositions(strBuf);
    const m = new LineMaterial({ color: 0xffffff, linewidth: 2, transparent: true, opacity: alpha, depthTest: false });
    const l = new Line2(g, m); l.visible = false; l.renderOrder = 9; l.userData.phase = phase; scene.add(l); return l;
  }
  const strings = [{ src: 0, line: makeString(0.75, 0) }, { src: 0, line: makeString(0.75, 2.1) }, { src: 1, line: makeString(0.3, 1.0) }];
  const ghost = new THREE.Mesh(new THREE.RingGeometry(0.9, 1, 48), new THREE.MeshBasicMaterial({ color: 0x9fd3a4, transparent: true, opacity: 0.8, side: THREE.DoubleSide, depthTest: false }));
  ghost.rotation.x = -Math.PI / 2; ghost.visible = false; ghost.renderOrder = 10; scene.add(ghost);

  // ------------------------------------------------------------ scene message: the room and its fruit
  let sceneMsg = null; let bulb = null;
  const placed = new Map();                                      // object id -> group
  async function onScene(msg) {
    if (sceneMsg) return;                                        // the room is static; reconnects resend it
    sceneMsg = msg;
    const p = await protos;
    ({ bulb } = buildRoom(scene, msg, p));
    lamp.position.copy(S2T(msg.light)); lamp.position.y -= 0.06; fill.position.copy(lamp.position);
    msg.spheres.forEach((s, i) => {
      if (i === msg.loom_idx || s.material === 'lamp' || s.material === 'black') return;
      const g = makeObject(s.material, s.radii, p); placeObject(g, s.center, s.radii); scene.add(g);
    });
    protosReady = p;
  }
  let protosReady = null;

  function syncObjects(list) {
    if (!protosReady) return;
    const seen = new Set();
    for (const o of list) {
      seen.add(o.id);
      if (placed.has(o.id)) continue;
      const g = makeObject(o.kind, o.r, protosReady); placeObject(g, o.center, o.r);
      g.userData.objectId = o.id; g.traverse((m) => { m.userData.objectId = o.id; });
      g.scale.setScalar(0.01); g.userData.grow = 0;             // pops in
      scene.add(g); placed.set(o.id, g);
    }
    for (const [id, g] of placed) if (!seen.has(id)) { scene.remove(g); placed.delete(id); }
  }

  // ------------------------------------------------------------ tools
  const ray = new THREE.Raycaster(); const ndc = new THREE.Vector2();
  const tablePlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.75); const floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  function surfacePoint(ev) {
    const r = renderer.domElement.getBoundingClientRect();
    ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    if (!sceneMsg) return null;
    const top = sceneMsg.info.table_top_z; tablePlane.constant = -top;
    const [x0, x1, y0, y1] = sceneMsg.info.table_extent;
    const hit = new THREE.Vector3();
    if (ray.ray.intersectPlane(tablePlane, hit)) {
      const [sx, sy] = T2S(hit);
      if (sx > x0 && sx < x1 && sy > y0 && sy < y1) return hit;
    }
    if (ray.ray.intersectPlane(floorPlane, hit) && Math.abs(hit.x) < 1.95 && Math.abs(hit.z) < 1.95) return hit;
    return null;
  }
  let down = null;
  renderer.domElement.addEventListener('pointerdown', (ev) => { down = [ev.clientX, ev.clientY]; });
  renderer.domElement.addEventListener('pointermove', (ev) => {
    const tool = store.get().tool;
    if (!SURFACE_TOOLS.has(tool)) { ghost.visible = false; return; }
    const hit = surfacePoint(ev);
    ghost.visible = !!hit;
    if (hit) {
      const k = sceneMsg?.kinds?.[tool]?.r?.[0] ?? 0.06;
      ghost.scale.setScalar(Math.max(k, 0.01) * 1.3); ghost.position.copy(hit).setY(hit.y + 0.0006);
    }
  });
  renderer.domElement.addEventListener('pointerup', (ev) => {
    if (!down || Math.hypot(ev.clientX - down[0], ev.clientY - down[1]) > 6) return;
    const s = store.get(); const tool = s.tool;
    if (!tool) return;
    if (tool === 'loom') { send({ cmd: 'loom', from: T2S(camera.position) }); return; }
    if (tool === 'remove') {
      const r = renderer.domElement.getBoundingClientRect();
      ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ndc, camera);
      const hits = ray.intersectObjects([...placed.values()], true);
      const id = hits.find((h) => h.object.userData.objectId)?.object.userData.objectId;
      if (id) send({ cmd: 'remove', id });
      return;
    }
    const hit = surfacePoint(ev);
    if (!hit) return;
    const [x, y] = T2S(hit);
    if (tool === 'fan') send({ cmd: 'fan', x, y, speed: s.fanSpeed });
    else send({ cmd: 'place', kind: tool, x, y });
  });

  // ------------------------------------------------------------ camera modes
  let seenFly = false;
  const smooth = { pos: new THREE.Vector3(), f: new THREE.Vector3(), l: new THREE.Vector3(), u: new THREE.Vector3() };
  function goClose() {
    const s = store.get().state; if (!s) return;
    const p = S2T(s.fly.pos); const f = S2T(s.fly.f).setY(0).normalize();
    const side = new THREE.Vector3(-f.z, 0, f.x);
    const d = 0.03 + 0.012 * store.get().flyScale;
    controls.target.copy(p);
    camera.position.copy(p).addScaledVector(f, -d).addScaledVector(side, d * 0.8).setY(p.y + d * 0.8);
  }
  function home() { controls.target.set(0, 0.75, 0); camera.position.set(-1.1, 1.45, 1.15); }

  function layout() {
    const split = store.get().brainBig;
    const w = split ? Math.round(window.innerWidth * 0.5) : window.innerWidth, h = window.innerHeight;
    camera.aspect = w / h; camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  }
  window.addEventListener('resize', layout);
  let lastSplit = store.get().brainBig;
  store.subscribe((st) => { if (st.brainBig !== lastSplit) { lastSplit = st.brainBig; layout(); } });

  // ------------------------------------------------------------ frame loop
  const clock = new THREE.Clock();
  let lastView = store.get().view;
  let lastRender = 0;
  function frame(now) {
    requestAnimationFrame(frame);
    const st = store.get(); const s = st.state;
    // When the simulation falls behind its target speed, draw at 30 fps: it shares the GPU with this view.
    const behind = s && s.speed > 0 && !s.paused && s.ratio < 0.85 * s.speed;
    if (behind && now - lastRender < 1000 / 30 - 2) return;
    lastRender = now;
    const dt = Math.min(clock.getDelta(), 0.1);
    if (s && fly) {
      const target = { pos: S2T(s.fly.pos), f: S2T(s.fly.f), l: S2T(s.fly.l), u: S2T(s.fly.u) };
      // the dino game is about timing: no smoothing lag on the fly while it is on
      const k = s.dino ? 1 : 1 - Math.exp(-dt * 18);
      const jump = smooth.pos.distanceTo(target.pos) > 0.05 || !seenFly;
      for (const key of ['pos', 'f', 'l', 'u']) (jump ? smooth[key].copy(target[key]) : smooth[key].lerp(target[key], k));
      const sm = { ...s, fly: { ...s.fly, pos: T2S(smooth.pos), f: T2S(smooth.f.normalize()), l: T2S(smooth.l.normalize()), u: T2S(smooth.u.normalize()) } };
      fly.update(sm, s.paused ? 0 : dt, st.flyScale);   // paused: no gait, no wingbeat (standing still handled in fly.js)
      if (!seenFly) { seenFly = true; goClose(); }
      // what is it doing? (escape shows for a moment after the giant fibre fires)
      const gf = s.flight?.gf ?? 0, mm = Math.abs(s.fly.speed) * 1000;
      if (gf > 30) alarmUntil = performance.now() + 1200;
      let text, cls = '';
      const dev = st.dinoEvent;
      if (dev && (dev.dino === 'hit' || dev.dino === 'clear' || dev.dino === 'false') && dev.at !== dinoLabelUntil) { dinoLabelUntil = dev.at; dinoLabel = dev.dino; }
      if (dev && performance.now() - dev.at < 900 && dinoLabel === 'hit') { text = 'ouch!'; cls = 'alarm'; }
      else if (dev && performance.now() - dev.at < 700 && dinoLabel === 'clear') { text = '+1'; cls = 'hot'; }
      else if (dev && performance.now() - dev.at < 900 && dinoLabel === 'false') { text = 'jumped at nothing'; cls = 'alarm'; }
      else if (performance.now() < alarmUntil) { text = 'escape!'; cls = 'alarm'; }
      else if (s.dino && s.fly.airborne) text = 'jump!';
      else if (s.dino) text = s.dino.state === 'cactus' ? 'cactus coming' : 'waiting';
      else if (s.fly.airborne) text = 'flying';
      else if (s.fly.feeding) { text = 'feeding on sugar'; cls = 'hot'; }
      else if (s.fly.tasting > 0) { text = 'tasting sugar'; cls = 'hot'; }
      else if (s.fly.bitter > 0) { text = 'bitter, no thanks'; cls = 'alarm'; }
      else if (s.behaviour?.mode === 'surging') {
        const sm0 = Array.isArray(s.smell) && s.smell[0] && s.odours?.[s.smell[0].source];
        if (sm0) {
          const to = S2T(sm0.center).sub(smooth.pos).setY(0).normalize(), fwd = smooth.f.clone().setY(0).normalize();
          text = to.dot(fwd) > 0.2 ? `following the ${sm0.kind} smell` : `smells ${sm0.kind}, going upwind`;
        } else text = 'going upwind';
      }
      else if (s.behaviour?.mode === 'casting') text = 'lost the smell, casting';
      else if (mm > 0.8) text = 'walking';
      else text = 'standing';
      if (text !== labelText) { labelText = text; label.textContent = text; label.className = cls; }
      const p = smooth.pos.clone(); p.y += 0.004 * st.flyScale; p.project(camera);
      const onScreen = p.z < 1 && Math.abs(p.x) < 1 && Math.abs(p.y) < 1 && st.view !== 'eye';
      label.style.opacity = onScreen ? 1 : 0;
      if (onScreen) { label.style.left = `${(p.x + 1) / 2 * renderer.domElement.clientWidth}px`; label.style.top = `${(1 - p.y) / 2 * window.innerHeight - 8}px`; }
      if (st.view === 'follow') {
        const delta = smooth.pos.clone().sub(controls.target).multiplyScalar(0.2);
        controls.target.add(delta); camera.position.add(delta);
      }
      // trail
      if (!lastTrail || lastTrail.distanceTo(smooth.pos) > 0.002) {
        lastTrail = smooth.pos.clone();
        if (trailLen < TRAIL) trailLen += 1; else trailPos.copyWithin(0, 3, TRAIL * 3);
        trailPos.set([smooth.pos.x, smooth.pos.y + 0.0004, smooth.pos.z], (trailLen - 1) * 3);
        trailGeo.setDrawRange(0, trailLen); trailGeo.attributes.position.needsUpdate = true;
      }
      // loom
      const dinoOn = !!s.dino;
      loom.visible = s.loom.center[0] < 5 && !dinoOn;
      if (loom.visible) { loom.position.copy(S2T(s.loom.center)); loom.scale.setScalar(s.loom.r); }
      cactus.visible = dinoOn && s.loom.center[0] < 5;
      if (cactus.visible) {
        // between server snapshots (30 Hz) the cactus keeps moving at its known speed, on the simulation's clock,
        // so what you see is where it is: it never looks like it reached the fly before the fly jumped
        const cp = S2T(s.loom.center);
        if (s.dino.state === 'cactus') {
          const ahead = (performance.now() - (st.stateAt || performance.now())) / 1000 * Math.min(1.5, s.ratio || 0) * s.dino.speed;
          const dir = S2T(s.fly.f).setY(0).normalize(), along = cp.clone().sub(smooth.pos).dot(dir);
          cp.addScaledVector(dir, -Math.min(ahead, Math.max(0, along)));
        }
        cactus.position.copy(cp); cactus.scale.setScalar(s.loom.r);
      }
      if (dinoOn !== dinoWas) { dinoWas = dinoOn; if (dinoOn) { store.set({ view: 'follow' }); lastView = 'follow'; goSide(); } }
      // placed objects
      syncObjects(s.objects);
      for (const g of placed.values()) if (g.userData.grow < 1) { g.userData.grow = Math.min(1, g.userData.grow + dt * 5); g.scale.setScalar(0.3 + 0.7 * (1 - (1 - g.userData.grow) ** 3)); }
      // fan and wind
      fan.visible = !!s.fan;
      wind.visible = !!s.fan;
      if (s.fan && sceneMsg) {
        const [x0, x1, y0, y1] = sceneMsg.info.table_extent;
        const onTable = s.fan.x > x0 && s.fan.x < x1 && s.fan.y > y0 && s.fan.y < y1;
        const fp = S2T([s.fan.x, s.fan.y, onTable ? sceneMsg.info.table_top_z : 0]);
        fan.position.copy(fp);
        const a = (s.wind.dir * Math.PI) / 180; const dir = new THREE.Vector3(Math.cos(a), 0, -Math.sin(a));
        fan.rotation.y = Math.atan2(dir.x, dir.z);
        fan.userData.blades.rotation.z += dt * 40 * Math.min(1, s.wind.speed);
        const origin = fp.clone().add(new THREE.Vector3(0, 0.19, 0)).addScaledVector(dir, 0.05);
        const reach = Math.max(0.3, fp.distanceTo(smooth.pos) * 1.4);
        const side = new THREE.Vector3(-dir.z, 0, dir.x);
        for (let i = 0; i < N_WIND; i++) {
          windAge[i] += dt * (0.25 + 0.5 * s.wind.speed) * (0.6 + (i % 7) / 10);
          if (windAge[i] > 1) windAge[i] -= 1;
          const along = windAge[i] * reach, spread = 0.02 + along * 0.18;
          const off = ((i * 0.6180339) % 1) - 0.5, up = (((i * 0.7548776) % 1) - 0.5) * 0.6;
          const p0 = origin.clone().addScaledVector(dir, along).addScaledVector(side, off * spread * 2);
          p0.y += up * spread - windAge[i] * (origin.y - smooth.pos.y) * 0.9;
          const p1 = p0.clone().addScaledVector(dir, 0.012 + 0.02 * s.wind.speed);
          windPos.set([p0.x, p0.y, p0.z, p1.x, p1.y, p1.z], i * 6);
        }
        windGeo.attributes.position.needsUpdate = true;
      }
      // scent: plumes for the source the fly is on and the one it could switch to; line to the one it is on
      const smells = Array.isArray(s.smell) ? s.smell : [];
      const wa = (s.wind.dir * Math.PI) / 180, wdir = new THREE.Vector3(Math.cos(wa), 0, -Math.sin(wa)), wside = new THREE.Vector3(-wdir.z, 0, wdir.x);
      const wspd = Math.max(0.05, s.wind.speed);
      const now = performance.now() / 1000, st_ = st;
      for (const st of strings) {
        const src = smells[st.src] && s.odours?.[smells[st.src].source];
        st.line.visible = !!src;
        if (!src) continue;
        // the string runs from the fruit to the fly's head, arching up and wiggling sideways, its wiggle drifting with the wind
        const org = S2T(src.center), head = smooth.pos.clone(); head.y += 0.003 * st_.flyScale;
        const dir = head.clone().sub(org), L = dir.length(); dir.normalize();
        const side = new THREE.Vector3(-dir.z, 0, dir.x), ph = st.line.userData.phase, arch = Math.min(0.06, 0.25 * L);
        for (let k = 0; k < STR_N; k++) {
          const t = k / (STR_N - 1), env = Math.sin(t * Math.PI);                    // pinned at both ends
          const sway = Math.sin(t * 9 - now * 2.5 + ph) * 0.02 * env + wside.dot(side) * 0.01 * env;
          const lift = 0.002 + arch * env + 0.006 * Math.sin(t * 5 + now * 1.6 + ph) * env;
          strBuf[3 * k] = org.x + dir.x * L * t + side.x * sway; strBuf[3 * k + 1] = org.y + lift; strBuf[3 * k + 2] = org.z + dir.z * L * t + side.z * sway;
        }
        st.line.geometry.setPositions(strBuf);
        st.line.material.color.set(ODOUR_COLOR[src.kind] ?? 0xffffff);
        st.line.material.resolution.set(renderer.domElement.clientWidth, renderer.domElement.clientHeight);
      }
      // lights
      const lv = s.light ?? 1;
      lamp.intensity = 26 * lv; fill.intensity = 5 * lv; hemi.intensity = 0.35 * Math.max(lv, 0.12);
      scene.environmentIntensity = 0.5 * Math.max(lv, 0.06);
      if (bulb) bulb.material.emissiveIntensity = 3 * lv;
    }
    // view mode
    if (st.view !== lastView) { if (st.view === 'follow') goClose(); if (st.view === 'free') home(); lastView = st.view; }
    const eye = st.view === 'eye' && s;
    if (fly) fly.root.visible = !eye;
    if (eye) {
      const e = S2T(s.fly.eye); const f = S2T(s.fly.f); const u = S2T(s.fly.u);
      camera.position.copy(e).addScaledVector(f, 0.0008); camera.up.copy(u); camera.lookAt(e.clone().add(f));
      camera.fov = 100; camera.updateProjectionMatrix();
    } else {
      if (camera.fov !== 45) { camera.fov = 45; camera.up.set(0, 1, 0); camera.updateProjectionMatrix(); }
      controls.update();
    }
    renderer.render(scene, camera);
  }
  requestAnimationFrame(frame);
  return { onScene, goClose, home };
}
