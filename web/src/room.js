// The room around the simulation: Poly Haven (CC0) floor, walls, table, fruit and an indoor HDRI, placed on the
// simulation's own geometry (flybrain/world.py make_room). The fly SEES the simulation's simple spectral scene;
// this is only how we draw it. Everything falls back to plain shapes if an asset fails to load.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';

export const S2T = (p) => new THREE.Vector3(p[0], p[2], -p[1]);          // sim (x fwd, y left, z up) -> three (y up)
const ENV = 'assets/env/';
const tex = new THREE.TextureLoader();

function pbr(id, repeat, extra = {}) {
  const load = (suffix, srgb) => {
    const t = tex.load(`${ENV}${id}/${id}_${suffix}_1k.jpg`);
    t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(repeat[0], repeat[1]); t.anisotropy = 8;
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    return t;
  };
  const arm = load('arm', false);
  return new THREE.MeshStandardMaterial({ map: load('diff', true), normalMap: load('nor_gl', false), aoMap: arm,
    roughnessMap: arm, metalnessMap: arm, metalness: 1, roughness: 1, ...extra });
}

const shadowed = (o) => { o.traverse((m) => { if (m.isMesh) { m.castShadow = true; m.receiveShadow = true; } }); return o; };

/** Centre an object on its bounding box; returns a wrapper with userData.size (model units). */
function centred(obj) {
  const box = new THREE.Box3().setFromObject(obj);
  const c = box.getCenter(new THREE.Vector3());
  const wrap = new THREE.Group();
  obj.position.sub(c);
  wrap.add(obj);
  wrap.userData.size = box.getSize(new THREE.Vector3());
  return wrap;
}

function tinted(obj, color, roughness) {
  obj.traverse((m) => {
    if (!m.isMesh) return;
    m.material = m.material.clone();
    m.material.color = new THREE.Color(color);
    if (roughness !== undefined) m.material.roughness = roughness;
  });
  return obj;
}

// ---------------------------------------------------------------- procedural small things
function sugarPile(r, h) {
  const g = new THREE.Group();
  const n = 90;
  const grain = new THREE.BoxGeometry(1, 1, 1);
  const mat = new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.18, clearcoat: 1, clearcoatRoughness: 0.1, sheen: 0.4 });
  const inst = new THREE.InstancedMesh(grain, mat, n);
  const m = new THREE.Matrix4(); const q = new THREE.Quaternion(); const e = new THREE.Euler();
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < n; i++) {
    const a = rnd() * Math.PI * 2, d = Math.sqrt(rnd()) * r;
    const y = h * (1 - d / r) * rnd();
    const s = 0.00045 + rnd() * 0.0003;
    q.setFromEuler(e.set(rnd() * 3, rnd() * 3, rnd() * 3));
    m.compose(new THREE.Vector3(Math.cos(a) * d, y + s / 2, Math.sin(a) * d), q, new THREE.Vector3(s, s, s));
    inst.setMatrixAt(i, m);
  }
  inst.castShadow = inst.receiveShadow = true;
  g.add(inst);
  return g;
}

function drop(r, h, color) {
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 40, 20, 0, Math.PI * 2, 0, Math.PI / 2),
    new THREE.MeshPhysicalMaterial({ color, transparent: true, opacity: 0.55, roughness: 0.03, clearcoat: 1, clearcoatRoughness: 0.02, ior: 1.33 }));   // no transmission: it costs a full extra render pass
  mesh.scale.set(r, h, r);
  mesh.receiveShadow = true;
  return mesh;
}

function dish(r, liquid) {
  const g = new THREE.Group();
  const pts = [[0, 0], [r * 0.8, 0], [r, r * 0.35], [r * 0.95, r * 0.4], [r * 0.78, r * 0.08], [0, r * 0.08]].map(([x, y]) => new THREE.Vector2(x, y));
  const cer = new THREE.Mesh(new THREE.LatheGeometry(pts, 48), new THREE.MeshPhysicalMaterial({ color: 0xf3efe7, roughness: 0.25, clearcoat: 0.8, side: THREE.DoubleSide }));
  const liq = new THREE.Mesh(new THREE.CircleGeometry(r * 0.83, 48), new THREE.MeshPhysicalMaterial({ color: liquid, roughness: 0.05, clearcoat: 1, transparent: true, opacity: 0.85 }));
  liq.rotation.x = -Math.PI / 2; liq.position.y = r * 0.22;
  g.add(shadowed(cer), liq);
  return g;
}

function berry(r, color, sheen) {
  const m = new THREE.Mesh(new THREE.SphereGeometry(r, 24, 16), new THREE.MeshPhysicalMaterial({ color, roughness: sheen ? 0.55 : 0.3, clearcoat: sheen ? 0.2 : 0.7, sheen: sheen ? 1 : 0, sheenColor: 0x9aa6d6, sheenRoughness: 0.6 }));
  m.castShadow = m.receiveShadow = true;
  return m;
}

export function makeFan() {
  const g = new THREE.Group();
  const metal = new THREE.MeshStandardMaterial({ color: 0xd8dde3, metalness: 0.6, roughness: 0.35 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x2b3038, metalness: 0.2, roughness: 0.6 });
  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.07, 0.015, 32), dark); base.position.y = 0.0075;
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.16, 12), metal); pole.position.y = 0.09;
  const head = new THREE.Group(); head.position.y = 0.19;
  const guard = new THREE.Mesh(new THREE.TorusGeometry(0.075, 0.003, 8, 48), metal);
  const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.03, 20), dark); hub.rotation.x = Math.PI / 2;
  const blades = new THREE.Group();
  for (let i = 0; i < 3; i++) {
    const b = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.06, 0.003), new THREE.MeshStandardMaterial({ color: 0x8fb7d9, roughness: 0.4, transparent: true, opacity: 0.85 }));
    b.position.y = 0.035; const w = new THREE.Group(); w.add(b); w.rotation.z = (i * Math.PI * 2) / 3; blades.add(w);
  }
  blades.position.z = 0.01;
  head.add(guard, hub, blades);
  g.add(shadowed(base), shadowed(pole), shadowed(head));
  g.userData.blades = blades;
  return g;
}

// ---------------------------------------------------------------- loading
export async function loadRoom() {
  const gltf = new GLTFLoader();
  const load = (p) => gltf.loadAsync(ENV + p).then((g) => shadowed(g.scene));
  const [apple, lime, lemon, bananas, table] = await Promise.allSettled([
    load('food_apple_01/food_apple_01_2k.gltf'), load('food_lime_01/food_lime_01_1k.gltf'), load('lemon/lemon_1k.gltf'),
    load('bananas/bananas_1k.gltf'), load('wooden_table_02/wooden_table_02_1k.gltf')]).then((r) => r.map((x) => (x.status === 'fulfilled' ? x.value : null)));
  let banana = null;
  if (bananas) {
    const one = bananas.getObjectByName('bananas_a') || bananas.children[0];
    banana = one.clone(); banana.position.set(0, 0, 0);
  }
  return { apple, lime, lemon, banana, table };
}

export async function loadEnvironment(renderer) {
  const hdr = await new RGBELoader().loadAsync(`${ENV}kiara_interior/kiara_interior_1k.hdr`);
  const pmrem = new THREE.PMREMGenerator(renderer);
  const env = pmrem.fromEquirectangular(hdr).texture;
  hdr.dispose(); pmrem.dispose();
  return env;
}

/** A drawable for one simulated sphere or placed object; radii are the simulation's (x, y, z) in metres. */
export function makeObject(kind, radii, protos) {
  const [rx, ry, rz] = radii;
  const fit = (proto, color, rough, squash = false) => {
    if (!proto) return null;
    const obj = centred(tinted(proto.clone(true), color ?? 0xffffff, rough));
    if (color === undefined) obj.traverse((m) => { if (m.isMesh) m.material = m.material; });
    const s = obj.userData.size;
    const k = (2 * Math.max(rx, ry)) / Math.max(s.x, s.z);
    obj.scale.set(k, squash ? k * (s.x / s.y) : k, k);
    obj.userData.halfHeight = (squash ? k * s.x : k * s.y) / 2;
    return obj;
  };
  let o = null;
  switch (kind) {
    case 'apple': o = protos.apple ? fit(protos.apple) : null; break;
    case 'lime': o = protos.lime ? fit(protos.lime) : null; break;
    case 'orange': o = protos.lemon ? fit(protos.lemon, 0xffa45a, 0.7, true) : null; break;
    case 'rotten': o = protos.apple ? fit(protos.apple, 0x5b4a2a, 1.0) : null; break;
    case 'banana': {
      if (protos.banana) {
        const obj = centred(protos.banana.clone(true)); const s = obj.userData.size;
        const longAlongZ = s.z > s.x;
        const k = (2 * rx) / Math.max(s.x, s.z);
        obj.scale.setScalar(k);
        if (longAlongZ) obj.rotation.y = Math.PI / 2;
        obj.userData.halfHeight = (k * s.y) / 2;
        o = obj;
      }
      break;
    }
    case 'grape': o = berry(rx, 0x4b1f5c, false); o.userData.halfHeight = rz; break;
    case 'blueberry': o = berry(rx, 0x2d3a78, true); o.userData.halfHeight = rz; break;
    case 'sugar': o = sugarPile(rx, rz * 1.6); o.userData.halfHeight = 0; o.userData.base = true; break;
    case 'bitter': o = drop(rx, rz, 0xfff0a0); o.userData.halfHeight = 0; o.userData.base = true; break;
    case 'vinegar': o = dish(rx, 0x8a4b12); o.userData.halfHeight = 0; o.userData.base = true; break;
    default: break;
  }
  if (!o) {                                            // fallback: the simulation's own ellipsoid
    const colors = { apple: 0xc41e2a, orange: 0xf07f1c, banana: 0xf2d24b, lime: 0x8fc93a, rotten: 0x5b4a2a };
    o = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 20), new THREE.MeshStandardMaterial({ color: colors[kind] ?? 0x888888, roughness: 0.6 }));
    o.scale.set(rx, rz, ry); o.castShadow = o.receiveShadow = true; o.userData.halfHeight = rz;
  }
  const g = new THREE.Group(); g.add(o); g.userData.inner = o;
  return g;
}

/** Place a drawable so it rests on the surface under the simulation's sphere centre. */
export function placeObject(g, center, radii) {
  const p = S2T(center);
  const inner = g.userData.inner;
  const surface = p.y - radii[2];
  g.position.set(p.x, inner.userData.base ? surface : surface + inner.userData.halfHeight, p.z);
}

// ---------------------------------------------------------------- the static room
export function buildRoom(scene, msg, protos) {
  const top = msg.info.table_top_z;
  const floorMat = pbr('laminate_floor_02', [3, 3]);
  const wallMat = pbr('white_plaster_02', [3, 2], { color: 0xf1ebe0 });
  const ceilMat = pbr('white_plaster_02', [3, 3], { color: 0xfbf8f2 });
  for (const pl of msg.planes) {
    const isFloor = pl.material === 'floor', isCeil = pl.normal[2] < -0.5;
    const geo = new THREE.PlaneGeometry(4, isFloor || isCeil ? 4 : 2.6);
    const m = new THREE.Mesh(geo, isFloor ? floorMat : isCeil ? ceilMat : wallMat);
    m.receiveShadow = true;
    m.position.copy(S2T(pl.point));
    if (!isFloor && !isCeil) m.position.y = 1.3;
    m.lookAt(m.position.clone().add(S2T(pl.normal)));
    scene.add(m);
  }
  // boxes: the table and its cloth come from the table model; the rest are the door, a picture and a skirting board
  const woodDark = new THREE.MeshStandardMaterial({ color: 0x3b2a1e, roughness: 0.55 });
  for (const b of msg.boxes) {
    const lo = S2T(b.lo), hi = S2T(b.hi);
    const size = new THREE.Vector3(Math.abs(hi.x - lo.x), Math.abs(hi.y - lo.y), Math.abs(hi.z - lo.z));
    const centre = lo.clone().add(hi).multiplyScalar(0.5);
    if ((b.material === 'cloth' || b.material === 'table') && protos.table) continue;
    let mat;
    if (b.material === 'plate') mat = new THREE.MeshStandardMaterial({ color: 0xf4f1ea, roughness: 0.45 });
    else if (b.material === 'cloth') mat = pbr('gingham_check', [4, 3]);
    else if (b.material === 'table') mat = woodDark;
    else if (size.y < 0.1) mat = woodDark;                                     // skirting board
    else mat = new THREE.MeshStandardMaterial({ color: 0x1c2027, roughness: 0.4 });                    // picture frame
    const m = new THREE.Mesh(new THREE.BoxGeometry(size.x, size.y, size.z), mat);
    m.position.copy(centre); m.castShadow = m.receiveShadow = true;
    scene.add(m);
    if (b.material === 'black' && size.y > 0.3) {                           // the picture: a canvas inside the frame
      const c = document.createElement('canvas'); c.width = 256; c.height = 192;
      const g = c.getContext('2d');
      const grd = g.createLinearGradient(0, 0, 256, 192); grd.addColorStop(0, '#2d4a5a'); grd.addColorStop(1, '#c8a46a');
      g.fillStyle = grd; g.fillRect(0, 0, 256, 192);
      g.fillStyle = 'rgba(255,255,255,.18)'; g.beginPath(); g.arc(170, 70, 38, 0, Math.PI * 2); g.fill();
      const art = new THREE.MeshStandardMaterial({ map: new THREE.CanvasTexture(c), roughness: 0.8 });
      art.map.colorSpace = THREE.SRGBColorSpace;
      const p = new THREE.Mesh(new THREE.PlaneGeometry(size.x * 0.86, size.y * 0.84), art);
      p.position.copy(centre); p.position.z = hi.z > 0 ? Math.min(lo.z, hi.z) - 0.001 : Math.max(lo.z, hi.z) + 0.001;
      p.lookAt(p.position.clone().add(new THREE.Vector3(0, 0, p.position.z < 0 ? 1 : -1)));
      scene.add(p);
    }
  }
  if (protos.table) {
    const t = centred(protos.table.clone(true)); const s = t.userData.size;
    const [x0, x1, y0, y1] = msg.info.table_extent;
    t.scale.set((x1 - x0) / s.x, top / s.y, (y1 - y0) / s.z);
    t.position.set((x0 + x1) / 2, top / 2, -(y0 + y1) / 2);
    scene.add(t);
    const cloth = pbr('gingham_check', [(x1 - x0) / 0.28, (y1 - y0) / 0.3], { side: THREE.DoubleSide });
    const topPlane = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0 + 0.02, y1 - y0 + 0.02), cloth);
    topPlane.rotation.x = -Math.PI / 2; topPlane.position.set((x0 + x1) / 2, top + 0.0003, -(y0 + y1) / 2);
    topPlane.receiveShadow = true; scene.add(topPlane);
    const drop = 0.14;
    for (const [w, x, z, ry] of [[x1 - x0 + 0.02, 0, -y1 - 0.01, 0], [x1 - x0 + 0.02, 0, -y0 + 0.01, Math.PI],
      [y1 - y0 + 0.02, x1 + 0.01, 0, -Math.PI / 2], [y1 - y0 + 0.02, x0 - 0.01, 0, Math.PI / 2]]) {
      const side = new THREE.Mesh(new THREE.PlaneGeometry(w, drop), cloth);
      side.position.set(x, top - drop / 2 + 0.0003, z); side.rotation.y = ry; side.receiveShadow = true;
      scene.add(side);
    }
  }
  // the pendant lamp over the table
  const lamp = new THREE.Group();
  const lp = S2T(msg.light);
  const cord = new THREE.Mesh(new THREE.CylinderGeometry(0.003, 0.003, 2.6 - lp.y, 8), new THREE.MeshStandardMaterial({ color: 0x222222 }));
  cord.position.set(lp.x, (2.6 + lp.y) / 2 + 0.06, lp.z);
  const shade = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.2, 0.16, 48, 1, true),
    new THREE.MeshStandardMaterial({ color: 0x2e3a36, metalness: 0.5, roughness: 0.4, side: THREE.DoubleSide }));
  shade.position.set(lp.x, lp.y + 0.05, lp.z);
  const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.035, 24, 16), new THREE.MeshStandardMaterial({ color: 0xfff4de, emissive: 0xfff1d6, emissiveIntensity: 3 }));
  bulb.position.copy(lp);
  lamp.add(cord, shade, bulb);
  scene.add(lamp);
  return { bulb };
}
