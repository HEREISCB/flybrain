// The fly: TuragaLab flybody (Apache-2.0) meshes converted by scripts/build_assets.py, posed every frame from
// the simulation's body frame and animated procedurally from its state (tripod gait while walking, wing beat in
// flight, tucked legs in the air, proboscis out while tasting). The model is in centimetres, z up, +x forward,
// +y left: the same axes as the simulation's body frame.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const C = new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1);   // sim -> three
const LEGS = ['T1_left', 'T2_right', 'T3_left', 'T1_right', 'T2_left', 'T3_right'];   // first three: tripod A

export async function loadFly() {
  const [gltf, joints] = await Promise.all([
    new GLTFLoader().loadAsync('assets/fly/fly.glb'),
    fetch('assets/fly/joints.json').then((r) => r.json()),
  ]);
  const model = gltf.scene;
  model.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  const bodies = {};
  for (const [name, b] of Object.entries(joints.bodies)) {
    const node = model.getObjectByName(name);
    if (!node || !b.joints?.length) continue;
    bodies[name] = { node, rest: node.quaternion.clone(),
      joints: b.joints.filter((j) => j.type === 'hinge').map((j) => ({ name: j.name, axis: new THREE.Vector3(...j.axis), springref: j.springref ?? 0 })) };
  }
  const rest = { ...joints.rest_pose };
  const flight = {};                                         // flybody's retracted in-flight legs: springref
  for (const b of Object.values(bodies)) for (const j of b.joints) if (/coxa|femur|tibia|tarsus/.test(j.name)) flight[j.name] = j.springref;
  return new Fly(model, bodies, rest, flight);
}

class Fly {
  constructor(model, bodies, rest, flight) {
    this.model = model; this.bodies = bodies; this.rest = rest; this.flight = flight;
    this.angles = { ...rest };
    this.q = new THREE.Quaternion(); this.qj = new THREE.Quaternion();
    this.root = new THREE.Group();
    this.root.matrixAutoUpdate = false;
    this.inner = new THREE.Group();
    this.inner.add(model);
    this.root.add(this.inner);
    this.apply();
    model.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(model);
    this.inner.position.z = -box.min.z;                      // feet on the ground at the simulation's position
    this.gait = 0; this.beat = 0; this.air = 0; this.proboscis = 0;
  }

  apply() {
    for (const b of Object.values(this.bodies)) {
      this.q.copy(b.rest);
      for (const j of b.joints) this.q.multiply(this.qj.setFromAxisAngle(j.axis, this.angles[j.name] ?? 0));
      b.node.quaternion.copy(this.q);
    }
  }

  /** s: the websocket state; dt: seconds since the last frame; scale: display magnification. */
  update(s, dt, scale) {
    const f = s.fly;
    const M = new THREE.Matrix4().makeBasis(new THREE.Vector3(...f.f), new THREE.Vector3(...f.l), new THREE.Vector3(...f.u));
    M.setPosition(...f.pos);
    this.root.matrix.copy(C).multiply(M).multiply(new THREE.Matrix4().makeScale(0.01 * scale, 0.01 * scale, 0.01 * scale));
    this.root.matrixWorldNeedsUpdate = true;

    const k = 1 - Math.exp(-dt * 12);                        // smoothing towards targets
    this.air += ((f.airborne ? 1 : 0) - this.air) * k;
    const taste = f.tasting > 0 || f.feeding || f.proboscis > 2 ? 1 : 0;
    this.proboscis += (taste - this.proboscis) * k;
    const mm = Math.abs(f.speed) * 1000;                     // walking speed, mm/s
    const amp = (mm < 0.8 ? 0 : Math.min(1, mm / 8)) * (1 - this.air);      // standing still: legs still
    this.gait += dt * 2 * Math.PI * Math.min(12, 2 + mm * 0.5) * (amp > 0.02 ? 1 : 0) * Math.sign(f.speed || 1);
    this.beat += dt * 2 * Math.PI * 22;
    const A = this.angles, R = this.rest, F = this.flight;
    for (let i = 0; i < 6; i++) {
      const leg = LEGS[i];
      const ph = this.gait + (i < 3 ? 0 : Math.PI);
      const lift = Math.max(0, Math.sin(ph));
      const walk = {
        [`coxa_${leg}`]: 0.3 * amp * Math.cos(ph),
        [`femur_${leg}`]: -0.35 * amp * lift,
        [`tibia_${leg}`]: 0.45 * amp * lift,
      };
      for (const name of [`coxa_${leg}`, `femur_${leg}`, `tibia_${leg}`, `tarsus_${leg}`]) {
        const ground = (R[name] ?? 0) + (walk[name] ?? 0);
        A[name] = ground * (1 - this.air) + (F[name] ?? 0) * this.air;
      }
    }
    for (const side of ['left', 'right']) {                  // wings: folded, or beating in flight
      const w = this.air;
      A[`wing_yaw_${side}`] = R[`wing_yaw_${side}`] * (1 - w) + (0.15 + 1.15 * Math.sin(this.beat)) * w;
      A[`wing_pitch_${side}`] = R[`wing_pitch_${side}`] * (1 - w) + (-0.1 + 0.9 * Math.cos(this.beat)) * w;
      A[`wing_roll_${side}`] = R[`wing_roll_${side}`] * (1 - w) + 0.2 * w;
    }
    A.rostrum = -0.9 * this.proboscis;
    A.haustellum = 1.1 * this.proboscis;
    this.apply();
  }
}

/** A simple stand-in if the flybody model is missing: body, head, eyes and wings in the same frame. */
export function fallbackFly() {
  const g = new THREE.Group();
  const mat = (c, o = {}) => new THREE.MeshPhysicalMaterial({ color: c, roughness: 0.5, clearcoat: 0.4, ...o });
  const part = (geo, m, p, s) => { const x = new THREE.Mesh(geo, m); x.position.set(...p); x.scale.set(...s); x.castShadow = true; g.add(x); };
  const sph = new THREE.SphereGeometry(1, 24, 16);
  part(sph, mat(0x6b4a2e), [-0.09, 0, 0.03], [0.1, 0.06, 0.05]);
  part(sph, mat(0x8a6440), [0.0, 0, 0.05], [0.07, 0.055, 0.05]);
  part(sph, mat(0x8a6440), [0.07, 0, 0.05], [0.035, 0.04, 0.035]);
  part(sph, mat(0xb8202a, { roughness: 0.2 }), [0.08, 0.025, 0.055], [0.02, 0.018, 0.025]);
  part(sph, mat(0xb8202a, { roughness: 0.2 }), [0.08, -0.025, 0.055], [0.02, 0.018, 0.025]);
  const root = new THREE.Group(); root.matrixAutoUpdate = false; root.add(g);
  return {
    root, model: g,
    update(s, dt, scale) {
      const f = s.fly;
      const M = new THREE.Matrix4().makeBasis(new THREE.Vector3(...f.f), new THREE.Vector3(...f.l), new THREE.Vector3(...f.u));
      M.setPosition(...f.pos);
      root.matrix.copy(C).multiply(M).multiply(new THREE.Matrix4().makeScale(0.01 * scale, 0.01 * scale, 0.01 * scale));
      root.matrixWorldNeedsUpdate = true;
    },
  };
}
