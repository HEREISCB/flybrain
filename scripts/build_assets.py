"""Build the web-ready 3D assets for the viewer (viewer/assets/**).

Reproduces everything from scratch and is idempotent (downloads are skipped
when present and verified; the GLB is rebuilt deterministically):

  1. Fetch TuragaLab/flybody (Apache-2.0) at a pinned commit: fruitfly.xml,
     its OBJ meshes and LICENSE.
  2. Load the model in MuJoCo (so mesh re-centring is exactly as MuJoCo sees
     it), decimate the visual meshes, write viewer/assets/fly/fly.glb (node
     tree = MuJoCo body tree, cm, z-up) and viewer/assets/fly/joints.json.
  3. Fetch the Poly Haven (CC0) room assets into viewer/assets/env/ and print
     their bounding boxes.
  4. Check: re-load the GLB, apply rest_pose from joints.json with the
     documented convention and compare against MuJoCo forward kinematics.

Run:
  uv run --no-project --with mujoco --with trimesh --with fast-simplification \
      --with numpy --with matplotlib python scripts/build_assets.py [--preview /tmp/fly_preview.png]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fast_simplification
import mujoco
import numpy as np
import trimesh

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "viewer" / "assets"
FLY_OUT = ASSETS / "fly"
ENV_OUT = ASSETS / "env"

FLYBODY_SHA = "d015e9bfe441bd90ae431bac24c55cb74bdbce26"
FLYBODY_RAW = f"https://raw.githubusercontent.com/TuragaLab/flybody/{FLYBODY_SHA}"

# id -> (kind, resolution)
POLYHAVEN = {
    "food_apple_01": ("model", "2k"),
    "food_lime_01": ("model", "1k"),
    "lemon": ("model", "1k"),
    "bananas": ("model", "1k"),
    "wooden_table_02": ("model", "1k"),
    "gingham_check": ("texture", "1k"),
    "laminate_floor_02": ("texture", "1k"),
    "white_plaster_02": ("texture", "1k"),
    "kiara_interior": ("hdri", "1k"),
}

JOINT_TYPES = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}
GLOSSY = {"red": 0.2, "ocelli": 0.2}  # compound eyes + ocelli; everything else 0.5


# ---------------------------------------------------------------- downloads

def urlopen(url: str):
    # Poly Haven's API returns 403 for urllib's default User-Agent.
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "flybrain-build-assets"}), timeout=120)


def fetch(url: str, dest: Path, md5: str | None = None) -> bool:
    """Download url to dest unless it is already there (and md5 matches). Returns True if downloaded."""
    if dest.exists() and (md5 is None or hashlib.md5(dest.read_bytes()).hexdigest() == md5):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    if md5 and hashlib.md5(tmp.read_bytes()).hexdigest() != md5:
        tmp.unlink()
        raise RuntimeError(f"md5 mismatch for {url}")
    tmp.rename(dest)  # atomic: an interrupted run never leaves a "done" partial file
    return True


def fetch_flybody(d: Path) -> Path:
    xml = d / "fruitfly.xml"
    fetch(f"{FLYBODY_RAW}/flybody/fruitfly/assets/fruitfly.xml", xml)
    fetch(f"{FLYBODY_RAW}/LICENSE", d / "LICENSE")
    files = sorted(set(re.findall(r'file="([^"]+\.obj)"', xml.read_text())))
    jobs = [(f"{FLYBODY_RAW}/flybody/fruitfly/assets/{f}", d / f) for f in files]
    with ThreadPoolExecutor(8) as ex:
        n = sum(ex.map(lambda j: fetch(*j), jobs))
    print(f"flybody @ {FLYBODY_SHA[:7]}: {len(files)} meshes in {d} ({n} downloaded)")
    return xml


def fetch_polyhaven() -> None:
    total = 0
    for asset_id, (kind, res) in POLYHAVEN.items():
        files = json.load(urlopen(f"https://api.polyhaven.com/files/{asset_id}"))
        out = ENV_OUT / asset_id
        if kind == "model":  # .gltf + bin + textures, at the relative paths the .gltf expects
            e = files["gltf"][res]["gltf"]
            items = [(e["url"], out / Path(e["url"]).name, e["md5"])]
            items += [(v["url"], out / rel, v["md5"]) for rel, v in e["include"].items()]
        elif kind == "texture":  # diff / nor_gl / arm jpgs only
            items = [(files[m][res]["jpg"]["url"], out / Path(files[m][res]["jpg"]["url"]).name,
                      files[m][res]["jpg"]["md5"]) for m in ("Diffuse", "nor_gl", "arm")]
        else:  # hdri
            e = files["hdri"][res]["hdr"]
            items = [(e["url"], out / Path(e["url"]).name, e["md5"])]
        n = sum(fetch(*it) for it in items)
        size = sum(p.stat().st_size for _, p, _ in items)
        total += size
        print(f"polyhaven {asset_id:18s} {kind:7s} {res}: {len(items)} files, {size / 1e6:5.2f} MB ({n} downloaded)")
    print(f"polyhaven total {total / 1e6:.1f} MB")


# ---------------------------------------------------------------- the fly

def name(m, obj, i):
    return mujoco.mj_id2name(m, obj, i)


def xyzw(q_wxyz) -> list[float]:
    q = np.asarray(q_wxyz, float)
    q = q / np.linalg.norm(q)
    return [float(q[1]), float(q[2]), float(q[3]), float(q[0])]


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def visual_geoms(m) -> list[int]:
    return [g for g in range(m.ngeom)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 1
            and (m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g])[3] > 0]


def decimated_meshes(m, geoms, budget: int, keep_below: int = 2500):
    """Per-geom (verts, faces, normals). Meshes with < keep_below faces stay as-is; the rest share one reduction ratio."""
    nf = {g: int(m.mesh_facenum[m.geom_dataid[g]]) for g in geoms}
    small = sum(f for f in nf.values() if f < keep_below)
    big = sum(f for f in nf.values() if f >= keep_below)
    ratio = min(1.0, max(0.05, (budget - small) / big))
    out = {}
    for g in geoms:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(np.float64)
        f = m.mesh_face[m.mesh_faceadr[mid]: m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        tm = trimesh.Trimesh(v, f)  # process=True merges duplicate verts so decimation can collapse across them
        if nf[g] >= keep_below and ratio < 1:
            v2, f2 = fast_simplification.simplify(tm.vertices, tm.faces, target_reduction=1 - ratio)
            tm = trimesh.Trimesh(v2, f2)
        out[g] = (tm.vertices.astype(np.float32), tm.faces.astype(np.uint32),
                  tm.vertex_normals.astype(np.float32))
    return out, ratio


def write_glb(path: Path, gltf: dict, blob: bytes) -> None:
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(blob), 0x004E4942) + blob)


def build_fly(xml: Path, budget: int) -> tuple[int, int]:
    m = mujoco.MjModel.from_xml_path(str(xml))
    geoms = visual_geoms(m)
    meshes, ratio = decimated_meshes(m, geoms, budget)

    blob = bytearray()
    views, accessors = [], []

    def add(arr: np.ndarray, target: int, ctype: int, typ: str, minmax=False) -> int:
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": arr.nbytes, "target": target})
        blob.extend(arr.tobytes())
        acc = {"bufferView": len(views) - 1, "componentType": ctype, "count": len(arr), "type": typ}
        if minmax:
            acc["min"], acc["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    mat_index, materials = {}, []
    for g in geoms:
        mid = int(m.geom_matid[g])
        if mid in mat_index:
            continue
        rgba = m.mat_rgba[mid] if mid >= 0 else m.geom_rgba[g]
        mname = name(m, mujoco.mjtObj.mjOBJ_MATERIAL, mid) if mid >= 0 else f"geom{g}"
        mat = {"name": mname, "pbrMetallicRoughness": {
            # MuJoCo rgba is display (sRGB) colour; glTF baseColorFactor is linear.
            "baseColorFactor": [*srgb_to_linear(rgba[:3]).tolist(), float(rgba[3])],
            "metallicFactor": 0.0, "roughnessFactor": GLOSSY.get(mname, 0.5)}}
        if mname == "membrane" or rgba[3] < 1:
            mat.update(alphaMode="BLEND", doubleSided=True)
            mat["pbrMetallicRoughness"]["roughnessFactor"] = 0.3
        mat_index[mid] = len(materials)
        materials.append(mat)

    gl_meshes, nodes = [], []
    body_node = {}
    for b in range(1, m.nbody):  # skip world
        body_node[b] = len(nodes)
        nodes.append({"name": name(m, mujoco.mjtObj.mjOBJ_BODY, b),
                      "translation": m.body_pos[b].tolist(), "rotation": xyzw(m.body_quat[b]), "children": []})
    for b in range(2, m.nbody):
        nodes[body_node[m.body_parentid[b]]]["children"].append(body_node[b])
    ntri = 0
    for g in geoms:
        v, f, n = meshes[g]
        ntri += len(f)
        prim = {"attributes": {"POSITION": add(v, 34962, 5126, "VEC3", True), "NORMAL": add(n, 34962, 5126, "VEC3")},
                "indices": add(f.reshape(-1), 34963, 5125, "SCALAR"), "material": mat_index[int(m.geom_matid[g])]}
        gl_meshes.append({"name": name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g]), "primitives": [prim]})
        nodes[body_node[m.geom_bodyid[g]]]["children"].append(len(nodes))
        nodes.append({"name": f"geom:{g}", "mesh": len(gl_meshes) - 1,
                      "translation": m.geom_pos[g].tolist(), "rotation": xyzw(m.geom_quat[g])})
    for nd in nodes:
        if not nd.get("children", True):
            del nd["children"]

    gltf = {"asset": {"version": "2.0", "generator": "flybrain scripts/build_assets.py",
                      "copyright": "flybody (c) TuragaLab, Apache-2.0; decimated + converted to glTF by FlyBrain",
                      "extras": {"source": f"https://github.com/TuragaLab/flybody/tree/{FLYBODY_SHA}",
                                 "units": "cm", "up": "z", "decimation_ratio": ratio}},
            "scene": 0, "scenes": [{"nodes": [body_node[1]]}], "nodes": nodes, "meshes": gl_meshes,
            "materials": materials, "accessors": accessors, "bufferViews": views,
            "buffers": [{"byteLength": len(blob) + (-len(blob) % 4)}]}
    FLY_OUT.mkdir(parents=True, exist_ok=True)
    write_glb(FLY_OUT / "fly.glb", gltf, bytes(blob))
    write_joints(m)
    shutil.copyfile(xml.parent / "LICENSE", FLY_OUT / "LICENSE-flybody")
    print(f"fly.glb: {len(geoms)} visual geoms, {ntri} triangles (big meshes x{ratio:.3f}), "
          f"{len(nodes)} nodes ({m.nbody - 1} bodies), {(FLY_OUT / 'fly.glb').stat().st_size / 1e6:.2f} MB")
    return m, geoms


def rest_pose(m) -> dict[str, float]:
    """Wings: springref (flybody sets wing qpos = qpos_spring to fold them when wings are unused).
    Everything else: keyframe 0 / qpos0 = 0 (flybody's walking pose; leg springrefs are the tucked
    *flight* pose that flybody applies only when legs are disabled; mouth joints are removed at 0
    when the mouth is disabled)."""
    pose = {}
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        jn = name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        adr = m.jnt_qposadr[j]
        pose[jn] = float(m.qpos_spring[adr]) if jn.startswith("wing_") else float(m.key_qpos[0][adr])
    return pose


def write_joints(m) -> None:
    bodies = {}
    for b in range(1, m.nbody):
        joints = [{"name": name(m, mujoco.mjtObj.mjOBJ_JOINT, j), "type": JOINT_TYPES[int(m.jnt_type[j])],
                   "axis": m.jnt_axis[j].tolist(), "pos": m.jnt_pos[j].tolist(),
                   "range": m.jnt_range[j].tolist(), "springref": float(m.qpos_spring[m.jnt_qposadr[j]])}
                  for j in range(m.njnt) if m.jnt_bodyid[j] == b]
        for jt in joints:
            if jt["type"] == "free":
                del jt["springref"]
        pid = m.body_parentid[b]
        bodies[name(m, mujoco.mjtObj.mjOBJ_BODY, b)] = {
            "parent": name(m, mujoco.mjtObj.mjOBJ_BODY, pid) if pid else None,
            "pos": m.body_pos[b].tolist(), "quat_xyzw": xyzw(m.body_quat[b]), "joints": joints}
    doc = {"units": "cm", "up": "z",
           "source": f"TuragaLab/flybody@{FLYBODY_SHA} flybody/fruitfly/assets/fruitfly.xml (Apache-2.0)",
           "convention": ("Body local transform = T(pos) * R(quat_xyzw) * prod over the body's joints in listed order of "
                          "[T(j.pos) * R(j.axis, angle) * T(-j.pos)], axes in the body frame (MuJoCo mj_kinematics). "
                          "In three.js: node.quaternion = restQuat * q(j0) * q(j1) * ...; all joint pos are 0 here. "
                          "Angles in radians; 0 = the pose baked into fly.glb."),
           "rest_pose_source": ("wing_* = MJCF springref (flybody Fruitfly.initialize_episode folds unused wings to "
                                "qpos_spring); all other joints = MJCF keyframe 0 / qpos0 = 0 (flybody walking pose). "
                                "Per-joint springref is also listed; for legs it is flybody's retracted flight pose."),
           "rest_pose": rest_pose(m), "bodies": bodies}
    (FLY_OUT / "joints.json").write_text(json.dumps(doc, indent=1))


# ---------------------------------------------------------------- checks

def glb_world_geoms(pose: dict[str, float]):
    """World 4x4 per 'geom:<i>' node from fly.glb + joints.json, as the viewer will compute it."""
    doc = json.loads((FLY_OUT / "joints.json").read_text())
    scene = trimesh.load(FLY_OUT / "fly.glb", force="scene", process=False)
    g = scene.graph
    bodies = doc["bodies"]
    assert set(bodies) <= set(g.nodes), "body node missing from GLB"

    def rot(axis, a):
        return trimesh.transformations.rotation_matrix(a, axis)

    world = {}

    def body_world(bn):
        if bn not in world:
            B = bodies[bn]
            local = g.get(bn, B["parent"])[0] if B["parent"] else g.get(bn)[0]  # thorax hangs off the scene root
            for j in B["joints"]:
                if j["type"] == "hinge":
                    local = local @ rot(j["axis"], pose.get(j["name"], 0.0))
            world[bn] = (body_world(B["parent"]) if B["parent"] else np.eye(4)) @ local
        return world[bn]

    out = {}
    for node in g.nodes:
        if node.startswith("geom:"):
            parent = g.transforms.parents[node]
            out[int(node[5:])] = body_world(parent) @ g.get(node, parent)[0]
    return scene, out


def check_fly(m, geoms, preview: Path | None) -> None:
    doc = json.loads((FLY_OUT / "joints.json").read_text())
    pose = doc["rest_pose"]
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]  # free joint: thorax at world origin; GLB thorax node keeps body_pos/quat
    for jn, a in pose.items():
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]] = a
    mujoco.mj_kinematics(m, d)
    scene, W = glb_world_geoms(pose)
    # Compare relative to thorax so the free-joint vs body_pos difference drops out.
    T = scene.graph.get("thorax")[0]
    err = max(np.abs((np.linalg.inv(T) @ W[g])[:3, 3] - d.geom_xpos[g]).max() for g in geoms)
    rerr = max(np.abs((np.linalg.inv(T) @ W[g])[:3, :3] - d.geom_xmat[g].reshape(3, 3)).max() for g in geoms)
    print(f"check: GLB+joints.json rest pose vs MuJoCo FK: max pos err {err:.2e} cm, max rot err {rerr:.2e}")
    assert err < 1e-5 and rerr < 1e-5, "GLB hierarchy / joint convention disagrees with MuJoCo"
    names = [n for n in scene.graph.nodes if n in doc["bodies"]]
    print(f"check: GLB reloaded with trimesh: {len(scene.graph.nodes) - 1} nodes, {len(names)} body nodes, "
          f"{sum(len(gm.faces) for gm in scene.geometry.values())} triangles")
    if preview:
        render_preview(scene, W, preview)


def render_preview(scene, W, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    g = scene.graph
    tris, cols = [], []
    for node, M in W.items():
        geom_name = g[f"geom:{node}"][1]
        mesh = scene.geometry[geom_name]
        v = trimesh.transform_points(mesh.vertices, M)
        tris.append(v[mesh.faces])
        c = np.asarray(mesh.visual.material.baseColorFactor if hasattr(mesh.visual, "material") else [128] * 4, float)
        c = c / 255 if c.max() > 1 else c
        n = np.cross(v[mesh.faces][:, 1] - v[mesh.faces][:, 0], v[mesh.faces][:, 2] - v[mesh.faces][:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        shade = 0.45 + 0.55 * np.abs(n @ np.array([0.3, -0.4, 0.87]))
        rgb = np.clip(c[:3] ** (1 / 2.2), 0.08, 1)[None] * shade[:, None]
        cols.append(np.c_[rgb, np.full(len(rgb), max(c[3], 0.35))])
    tris, cols = np.concatenate(tris), np.concatenate(cols)
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    ctr, r = (lo + hi) / 2, (hi - lo).max() / 2
    fig = plt.figure(figsize=(18, 6))
    for i, (title, elev, azim) in enumerate([("top (z-up, +x right)", 90, -90), ("side (from -y)", 0, -90),
                                             ("3/4 front-left", 25, -130)]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(tris, facecolors=cols, linewidths=0))
        for set_lim, k in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
            set_lim(ctr[k] - r, ctr[k] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev, azim)
        ax.set_title(title)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    print(f"preview: {path} (extent {np.round(hi - lo, 3).tolist()} cm)")


def report_env_bounds() -> None:
    for asset_id, (kind, res) in POLYHAVEN.items():
        if kind != "model":
            continue
        gltf = next((ENV_OUT / asset_id).glob("*.gltf"))
        s = trimesh.load(gltf, force="scene")
        ext = s.extents
        print(f"bounds {asset_id:16s} size (x,y,z; glTF y-up) m = {np.round(ext, 4).tolist()} "
              f"min {np.round(s.bounds[0], 4).tolist()} max {np.round(s.bounds[1], 4).tolist()}")
        if len(s.geometry) > 1:
            for node in s.graph.nodes_geometry:
                M, gname = s.graph[node]
                b = trimesh.transform_points(s.geometry[gname].vertices, M)
                print(f"    node {node!r} mesh {gname!r}: size m = {np.round(b.max(0) - b.min(0), 4).tolist()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flybody-dir", type=Path, default=Path.home() / ".cache" / "flybrain" / f"flybody-{FLYBODY_SHA[:7]}")
    ap.add_argument("--budget", type=int, default=150_000, help="total fly triangle budget")
    ap.add_argument("--preview", type=Path, help="also render a matplotlib preview PNG of the rest pose")
    a = ap.parse_args()
    xml = fetch_flybody(a.flybody_dir)
    m, geoms = build_fly(xml, a.budget)
    check_fly(m, geoms, a.preview)
    fetch_polyhaven()
    report_env_bounds()


if __name__ == "__main__":
    main()
