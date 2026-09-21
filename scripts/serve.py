"""Run the FlyBrain simulation and stream it to the browser viewer in viewer/.

    python scripts/serve.py --open          # then the viewer opens at http://localhost:8765

The simulation is the room `Sim` from room_demo.py (same brain, room and body) extended into a sandbox: the
page can place sugar, bitter drops, fruit, a vinegar dish or mouldy fruit, point a fan at the fly, dim the
lights, swing a loom at it from any direction and stimulate named neurons. The sim thread steps the model,
paces it to real time, and every ~33 ms builds one snapshot (a single GPU->CPU download of the rate vector);
the websocket side only forwards the latest snapshot, so viewers never stall the simulation.
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import http.server
import json
import math
import os
import shutil
import struct
import sys
import threading
import time
import webbrowser

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from room_demo import Sim, FRAME_MS   # noqa: E402
from flybrain import world, air as airmod, programs   # noqa: E402
from flybrain import dino as dinomod   # noqa: E402
from flybrain.dino import DinoGame   # noqa: E402
import scipy.sparse as sp   # noqa: E402

VIEWER = os.path.join(ROOT, "viewer")
STATE_EVERY = 1 / 30      # s of wall time between state snapshots
ACT_EVERY = 1 / 10        # s between brain-activity snapshots

# Things a user can put in the room. r: ellipsoid radii (m); odour: a key of flybrain.olfaction.ODOURS;
# taste: which gustatory neurons touching it drives; strength: odour emission (a 2 cm fruit = 1).
KINDS = {
    "sugar":     dict(label="sugar",        r=(0.004, 0.004, 0.0015), mat="sugar",     odour=None,        taste="sweet",  strength=0),
    "bitter":    dict(label="bitter drop",  r=(0.004, 0.004, 0.0015), mat="bitter",    odour=None,        taste="bitter", strength=0),
    "apple":     dict(label="apple",        r=(0.04, 0.04, 0.04),     mat="apple",     odour="apple",     taste="sweet",  strength=2.0),
    "banana":    dict(label="banana",       r=(0.09, 0.02, 0.02),     mat="banana",    odour="banana",    taste="sweet",  strength=4.5),
    "orange":    dict(label="orange",       r=(0.035, 0.035, 0.035),  mat="orange",    odour="orange",    taste="sweet",  strength=1.75),
    "lime":      dict(label="lime",         r=(0.025, 0.025, 0.025),  mat="lime",      odour="lime",      taste="sweet",  strength=1.25),
    "grape":     dict(label="grape",        r=(0.008, 0.008, 0.008),  mat="grape",     odour="grape",     taste="sweet",  strength=0.4),
    "blueberry": dict(label="blueberry",    r=(0.006, 0.006, 0.006),  mat="blueberry", odour="blueberry", taste="sweet",  strength=0.3),
    "vinegar":   dict(label="vinegar dish", r=(0.03, 0.03, 0.006),    mat="vinegar",   odour="vinegar",   taste=None,     strength=3.0),
    "rotten":    dict(label="mouldy fruit", r=(0.035, 0.035, 0.03),   mat="rotten",    odour="geosmin",   taste=None,     strength=2.0),
}

# Named neuron pulses: (selection, Hz, ms, description). "sweet"/"bitter" select the taste GRN tables.
PRESETS = {
    "escape":      ({"type": "DNp01"}, 200.0, 30.0, "Giant fibre: escape jump"),
    "flight":      ({"type": ["DNg02_a", "DNa08"]}, 120.0, 1000.0, "Flight descending neurons: take off and fly"),
    "backward":    ({"type": "MDN"}, 120.0, 1500.0, "Moonwalker descending neurons: walk backwards"),
    "steer_left":  ({"type": "DNa02", "somaSide": "L"}, 120.0, 800.0, "Left DNa02: steering"),
    "steer_right": ({"type": "DNa02", "somaSide": "R"}, 120.0, 800.0, "Right DNa02: steering"),
    "sugar_grns":  ("sweet", 120.0, 1000.0, "Sugar taste neurons: proboscis extension"),
    "bitter_grns": ("bitter", 120.0, 1000.0, "Bitter taste neurons"),
    # the dino training ground plays its reward and punishment into the fly's own teaching neurons, so you can see it
    "reward":      ({"type": "~^PAM"}, 120.0, 400.0, "Reward: PAM dopamine neurons, the fly's 'that was good' signal to the mushroom body"),
    "punish":      ({"type": "~^PPL1"}, 150.0, 400.0, "Punishment: PPL1 dopamine neurons, the fly's 'that was bad' signal to the mushroom body"),
    "antenna":     ({"type": "~^JO-(C|E)"}, 150.0, 500.0, "Johnston's organ: antennal touch"),
}


def _finite(*values) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


class SandboxSim(Sim):
    """Sim plus user-placed objects, a fan, the lights, a loom from any direction and neuron presets."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.base_spheres = len(self.world.spheres)
        self.base_fruit = list(self.info["fruit"])
        self.objects: list[dict] = []
        self._next_id = 1
        self.loom_dir = None
        self.base_light = (tuple(self.world.light_color), tuple(self.world.ambient))
        self.light_level = 1.0
        self.base_wind = (self.air.wind.speed, self.air.wind.direction_deg)
        self.fan = None
        self.bitter_contact = 0.0
        self.program_name = "none"
        self._W_csc = None
        self.dino = None                      # DinoGame while the game is on
        self.freeze = False

    def set_behaviour(self, program: str | None = None, gating: bool | None = None) -> None:
        """Swap the behaviour stand-ins at runtime: 'none' | 'anemotaxis' | 'cx' | 'cx+klinotaxis'; escape habituation on/off."""
        if program is not None:
            self.program = programs.make_program(program)
            self.program_name = program or "none"
        if gating is not None:
            self.gating = programs.EscapeGating() if gating else None

    def dino_toggle(self, on: bool, m: dict | None = None) -> str:
        """The dino game: cacti (the loom ball at ground level) come at the fly; its own escape reflex must jump them.
        Placed items go away, walking is frozen and escape habituation is off so every cactus can trigger the giant fibre."""
        m = m or {}
        if on and self.dino is None:
            self.clear(); self.fan_off()
            self._gating_before = self.gating; self.gating = None
            num = lambda k, d: float(m[k]) if k in m and _finite(float(m[k])) else d   # noqa: E731
            game = DinoGame(**{k: float(m[k]) for k in ("radius", "speed0", "speed_step", "speed_max", "start_d", "height") if k in m and _finite(float(m[k]))})
            game.mode = "train" if m.get("mode") == "train" else "play"
            game.train_speed = (max(0.1, num("speed_min", 0.45)), max(0.15, num("speed_max", 1.2)))
            if m.get("load"):                     # a saved fly plays (or keeps training)
                game.pilot = dinomod.Readout.load(str(m["load"]))
            elif game.mode == "train" or m.get("inputs"):
                game.pilot = dinomod.Readout(dinomod.feature_groups(self.c, str(m.get("inputs") or "loom"))[1], str(m.get("inputs") or "loom"))
            if game.pilot is not None:
                game.groups, names = dinomod.feature_groups(self.c, game.pilot.inputs)
                if names != game.pilot.names:
                    raise ValueError("this fly was trained on a different connectome")
                game.pilot.reward, game.pilot.punish = num("reward", game.pilot.reward), num("punish", game.pilot.punish)
            self.dino = game
            self.dino.start(self); self.freeze = True
            if game.mode == "train":
                return f"Training ground: a readout of {len(game.pilot.names)} cell groups learns when to jump"
            return "Dino game: a trained fly plays" if game.pilot is not None else "Dino game: the fly must jump the cacti by itself"
        if not on and self.dino is not None:
            self.dino.stop(self); self.dino = None; self.freeze = False
            self.gating = self._gating_before
            return "Dino game over"
        return ""

    def downstream(self, idx: np.ndarray) -> np.ndarray:
        """Indices of the neurons that receive synapses from `idx` (one hop in the connectome)."""
        if self._W_csc is None:
            self._W_csc = sp.csc_matrix(self.c.W)
        sub = self._W_csc[:, idx]
        post = np.unique(sub.indices)
        return post[~np.isin(post, idx)]

    # ------------------------------------------------------------ objects
    def place(self, kind: str, x: float, y: float) -> dict:
        spec = KINDS[kind]
        x0, x1, y0, y1 = self.info["table_extent"]
        x, y = float(np.clip(x, -1.95, 1.95)), float(np.clip(y, -1.95, 1.95))
        on_table = x0 < x < x1 and y0 < y < y1
        center = (x, y, (self.info["table_top_z"] if on_table else 0.0) + spec["r"][2])
        obj = {"id": self._next_id, "kind": kind, "center": center, "r": spec["r"], **{k: spec[k] for k in ("odour", "taste", "strength")},
               "sphere": world.Sphere(center, spec["r"], spec["mat"])}
        self._next_id += 1
        self.objects.append(obj)
        self._sync()
        return obj

    def remove(self, oid: int) -> None:
        self.objects = [o for o in self.objects if o["id"] != oid]
        self._sync()

    def clear(self) -> None:
        self.objects = []
        self._sync()

    def _sync(self):
        """Rebuild the world spheres, the taste list and the odour sources from the object list."""
        del self.world.spheres[self.base_spheres:]
        self.world.spheres.extend(o["sphere"] for o in self.objects)
        self.info["fruit"] = self.base_fruit + [(o["kind"], o["center"], max(o["r"][0], o["r"][1]))
                                                for o in self.objects if o["taste"] == "sweet"]
        old = self.air
        sources = [(name, cen, rad / 0.02, rad) for name, cen, rad in self.base_fruit] + \
                  [(o["odour"], o["center"], o["strength"], max(o["r"])) for o in self.objects if o["odour"]]
        self.air = airmod.Air(sources, old.wind, old.plume, seed=self._next_id)
        self.air.t = old.t

    # ------------------------------------------------------------ fan, lights, loom
    def set_wind(self, speed: float, direction_deg: float) -> None:
        self.air.wind.speed = float(np.clip(speed, 0.0, 3.0))
        self.air.wind.direction_deg = float(direction_deg) % 360.0

    def point_fan(self, x: float, y: float, speed: float) -> None:
        """A fan at (x, y) blowing at the fly's current position."""
        d = math.degrees(math.atan2(self.fly.y - y, self.fly.x - x))
        self.set_wind(speed, d)
        self.fan = {"x": float(x), "y": float(y), "dir": d % 360.0, "speed": float(self.air.wind.speed)}

    def fan_off(self) -> None:
        self.set_wind(*self.base_wind)
        self.fan = None

    def set_light(self, level: float) -> None:
        level = float(np.clip(level, 0.0, 2.0))
        lc, amb = self.base_light
        self.world.light_color = tuple(v * level for v in lc)
        self.world.ambient = tuple(v * max(level, 0.08) for v in amb)
        self.world.invalidate()
        self.light_level = level

    def loom_from(self, cam) -> None:
        """Swing the black ball at the fly from the direction of `cam` (a point in the room)."""
        d = np.asarray(cam, float) - self.fly.eye_pos
        n = float(np.linalg.norm(d))
        self.loom_dir = d / n if n > 1e-6 else None
        self.start_loom()

    def update_loom(self):
        if self.loom_dir is None:
            return super().update_loom()
        if self.loom_t < 0:
            return
        self.loom_t += FRAME_MS / 1000
        d = max(self.loom_start - self.loom_speed * self.loom_t, self.loom_final)
        if self.loom_t > (self.loom_start - self.loom_final) / self.loom_speed + 0.3:
            self.loom_t = -1.0; self.loom_dir = None
            self.world.move_sphere(self.loom_idx, (9, 9, 9))
        else:
            self.world.move_sphere(self.loom_idx, self.fly.eye_pos + d * self.loom_dir)

    # ------------------------------------------------------------ neurons
    def stimulate(self, preset: str) -> tuple[str, np.ndarray]:
        sel, hz, ms, text = PRESETS[preset]
        if sel in ("sweet", "bitter"):
            sel = np.asarray(getattr(self.fb.taste_sense, sel))
        idx = self.c.indices(sel)
        self.fb.stimulate(idx, hz, ms)
        return text, idx

    def step(self):
        bitter = 0.0
        if not self.fly.airborne:
            for o in self.objects:
                if o["taste"] == "bitter" and np.linalg.norm(self.fly.pos - np.asarray(o["center"])) - o["r"][0] < 0.015:
                    bitter = 1.0
        if bitter != self.bitter_contact and self.fb.taste_sense is not None:
            self.fb.taste_bitter(bitter)
            self.bitter_contact = bitter
        super().step()


def soma_xyz(sim) -> tuple[np.ndarray, np.ndarray]:
    """(idx, xyz float32 normalised to ~[-0.5, 0.5]) for every neuron with a soma location."""
    import pandas as pd
    from flybrain import connectome
    if "somaLocation" in sim.c.neurons:
        loc = sim.c.neurons.set_index("bodyId").somaLocation
    else:
        ann = pd.read_feather(connectome.DATA_DIR / connectome.ANNOT_FILE, columns=["bodyId", "somaLocation"])
        loc = ann.set_index("bodyId").somaLocation
    loc = pd.Series(loc).reindex(sim.c.neurons.bodyId)
    coords = np.full((sim.c.n, 3), np.nan, dtype=np.float32)
    for i, v in enumerate(loc):
        if isinstance(v, (list, tuple, np.ndarray)) and np.shape(v) == (3,):
            coords[i] = v
    has = np.isfinite(coords).all(axis=1)
    xyz = coords[has]
    lo, hi = np.percentile(xyz, [0.5, 99.5], axis=0)
    xyz = (xyz - (lo + hi) / 2) / max(float((hi - lo).max()), 1.0)
    return np.flatnonzero(has), xyz.astype(np.float32)


REGIONS = ["optic lobe", "central brain", "nerve cord", "descending", "motor", "sensory", "other"]
_REGION_OF = {"ol_intrinsic": 0, "visual_projection": 0, "visual_centrifugal": 0, "ol_sensory": 5, "cb_intrinsic": 1, "cb_sensory": 5,
              "cb_motor": 4, "cb_endocrine": 1, "vnc_intrinsic": 2, "vnc_sensory": 5, "vnc_motor": 4, "vnc_efferent": 2, "vnc_endocrine": 2,
              "ascending_neuron": 2, "descending_neuron": 3, "sensory_ascending": 5, "sensory_descending": 5}


def region_codes(sim) -> np.ndarray:
    sc = sim.c.neurons.superclass.fillna("").to_numpy()
    return np.array([_REGION_OF.get(str(v).replace("_tbc", ""), 6) for v in sc], dtype=np.uint8)


def scene_message(sim, backend: str) -> dict:
    w = sim.world
    base = w.spheres[:sim.base_spheres]
    return {"type": "scene",
            "spheres": [{"center": list(map(float, s.center)), "radii": list(map(float, s.radii)), "material": s.material} for s in base],
            "boxes": [{"lo": list(map(float, b.lo)), "hi": list(map(float, b.hi)), "material": b.material} for b in w.boxes],
            "planes": [{"point": list(map(float, p.point)), "normal": list(map(float, p.normal)), "material": p.material} for p in w.planes],
            "light": list(map(float, w.light_pos)), "loom_idx": sim.loom_idx,
            "info": {"table_top_z": sim.info["table_top_z"], "table_extent": list(sim.info["table_extent"])},
            "n": int(sim.c.n), "columns": int(sim.r.n_columns), "populations": sim.superclasses, "backend": backend,
            "kinds": {k: {"label": v["label"], "r": v["r"]} for k, v in KINDS.items()},
            "presets": {k: v[3] for k, v in PRESETS.items()}, "regions": REGIONS,
            "behaviour": {"program": sim.program_name, "gating": sim.gating is not None}}


def floats(d: dict) -> dict:
    return {k: float(v) for k, v in d.items() if isinstance(v, (int, float, np.floating, np.integer))}


class Server:
    def __init__(self, sim: SandboxSim, backend: str, speed: float = 1.0):
        self.sim, self.backend = sim, backend
        self.speed = speed                   # target sim/real ratio; 0 = as fast as possible
        self.paused = False
        self.clients: set = set()
        self.pending: list[dict] = []
        self.events: list[str] = []
        self.soma_idx, self.soma = soma_xyz(sim)
        self.soma_pos = np.full(sim.c.n, -1, dtype=np.int64); self.soma_pos[self.soma_idx] = np.arange(len(self.soma_idx))
        self.regions = region_codes(sim)[self.soma_idx]
        types = sim.c.neurons.type.fillna("").to_numpy()
        self.type_names, self.type_code = np.unique(types, return_inverse=True)
        self.type_count = np.bincount(self.type_code, minlength=len(self.type_names))
        self.pathway_msg: bytes | None = None
        self.edges_msg: bytes | None = None
        self.spikes_msg: bytes | None = None
        sim.brain.record_activity = True                      # spike counts: which neurons fired since the last snapshot
        self._prev_counts = None
        self.pop_idx = {name: np.asarray(sim.sc_idx[name]) for name in sim.superclasses}
        self.rate_idx = np.asarray(sim.optic.rate_idx) if sim.optic is not None else np.empty(0, np.int64)
        self.ratio = 0.0                     # measured sim/real ratio
        self.state_msg: str | None = None
        self.act_msg: bytes | None = None
        self.version = 0

    # ---------------------------------------------------------------- simulation thread
    def run_sim(self):
        t_state = t_act = 0.0
        wall0, sim0 = time.perf_counter(), self.sim.brain.t
        ratio_t, ratio_sim = wall0, sim0
        while True:
            cmds, self.pending = self.pending, []
            for c in cmds:
                try:
                    self.apply(c)
                except (KeyError, ValueError, TypeError, OSError) as exc:
                    self.events.append(f"Could not {c.get('cmd')}: {exc}")
            now = time.perf_counter()
            if self.paused:
                if now - t_state > STATE_EVERY:
                    self.snapshot(with_activity=False); t_state = now
                time.sleep(0.02); wall0, sim0 = time.perf_counter(), self.sim.brain.t
                continue
            if self.speed > 0:                       # hold the target real-time ratio
                ahead = (self.sim.brain.t - sim0) / 1000 / self.speed - (now - wall0)
                if ahead > 0.002:
                    time.sleep(min(ahead, 0.05)); continue
                if ahead < -0.25:                    # fell behind: do not try to catch up later
                    wall0, sim0 = now, self.sim.brain.t
            self.sim.step()
            if self.sim.dino is not None:
                for e in self.sim.dino.step(self.sim, FRAME_MS / 1000):
                    self.events.append(e)
                    if self.sim.dino.pilot is not None and e.startswith('{"dino"'):     # show the reward / punishment in the brain
                        kind = json.loads(e)["dino"]
                        if kind in ("clear", "hit", "false"):
                            preset = "reward" if kind == "clear" else "punish"
                            self.pathway(preset, *self.sim.stimulate(preset))
            now = time.perf_counter()
            if now - ratio_t > 1.0:
                self.ratio = (self.sim.brain.t - ratio_sim) / 1000 / (now - ratio_t); ratio_t, ratio_sim = now, self.sim.brain.t
            if now - t_state > STATE_EVERY:
                act = now - t_act > ACT_EVERY
                self.snapshot(with_activity=act); t_state = now
                if act:
                    t_act = now

    def apply(self, m: dict):
        s, cmd = self.sim, m.get("cmd")
        say = self.events.append
        num = lambda k, d=None: float(m[k]) if k in m else d          # noqa: E731
        if cmd == "pause":
            self.paused = not self.paused
        elif cmd == "reset":
            s.reset_fly(); say("Fly back at the start")
        elif cmd == "apple":
            s.teleport_to_fruit(); say("Fly moved next to the apple")
        elif cmd == "loom":
            if "from" in m and len(m["from"]) == 3 and _finite(*map(float, m["from"])):
                s.loom_from([float(v) for v in m["from"]])
            else:
                s.start_loom()
            say("Looming ball")
        elif cmd in ("escape", "flight", "stim"):
            preset = cmd if cmd != "stim" else str(m["preset"])
            text, idx = s.stimulate(preset)
            self.pathway(preset, text, idx)
        elif cmd == "dino":
            text = s.dino_toggle(bool(m.get("on", True)), m)
        elif cmd == "dino_mode" and s.dino is not None and s.dino.pilot is not None:     # practice <-> the real game, same fly
            s.dino.mode = "train" if m.get("mode") == "train" else "play"
            s.dino.start(s); text = "Practice: the fly keeps learning" if s.dino.mode == "train" else "The real game: no more learning"
        elif cmd == "dino_save" and s.dino is not None and s.dino.pilot is not None:
            text = f"Saved fly '{s.dino.pilot.save(str(m.get('name', 'fly')))}' to out/flies"
            if text:
                say(text)
        elif cmd == "behaviour":
            s.set_behaviour(m.get("program"), m.get("gating"))
            say(f"Steering: {s.program_name}; escape habituation {'on' if s.gating else 'off'}")
        elif cmd == "place":
            x, y = num("x"), num("y")
            if not _finite(x, y):
                raise ValueError("place needs finite x, y")
            o = s.place(str(m["kind"]), x, y); say(f"Placed {KINDS[o['kind']]['label']}")
        elif cmd == "remove":
            s.remove(int(m["id"])); say("Removed")
        elif cmd == "clear":
            s.clear(); s.fan_off(); s.set_light(1.0); say("Room reset")
        elif cmd == "fan":
            x, y, sp = num("x"), num("y"), num("speed", 0.6)
            if not _finite(x, y, sp):
                raise ValueError("fan needs finite x, y, speed")
            s.point_fan(x, y, sp); say(f"Fan on, {s.air.wind.speed:.1f} m/s")
        elif cmd == "fan_off":
            s.fan_off(); say("Fan off")
        elif cmd == "light":
            lv = num("level", 1.0)
            if not _finite(lv):
                raise ValueError("light needs a finite level")
            s.set_light(lv); say("Lights off" if lv < 0.05 else f"Lights {lv * 100:.0f}%")
        elif cmd == "speed":
            v = num("value", 1.0)
            if _finite(v):
                self.speed = max(0.0, v)
        else:
            raise ValueError(f"unknown command {cmd!r}")

    def smell_at(self, pos):
        """Odour sources actually reaching ``pos``, strongest first (at most two): [{"source": k, "level": x}] or None.
        k indexes state["odours"]; level is the plume concentration (fruit-at-the-antenna = about 1)."""
        air = self.sim.air
        if not air.sources:
            return None
        per = air.per_source(np.asarray(pos, float))[0]
        order = np.argsort(-per)[:2]                                  # the one it is on, and the runner-up it could switch to
        out = [{"source": int(k), "level": float(per[k])} for k in order if per[k] > 0.02]
        return out or None

    def top_types(self, act: np.ndarray, idx: np.ndarray | None = None, k: int = 6) -> list:
        """Cell types with the highest mean activity (over all neurons, or the subset idx)."""
        code, a = (self.type_code, act) if idx is None else (self.type_code[idx], act[idx])
        cnt = np.bincount(code, minlength=len(self.type_names))
        mean = np.bincount(code, weights=a, minlength=len(self.type_names)) / np.maximum(cnt, 1)
        mean[(cnt < 1) | (self.type_names == "")] = -1
        if idx is None:
            mean[self.type_count < 2] = -1
        order = np.argsort(-mean)[:k]
        return [[str(self.type_names[i]), round(float(mean[i]), 2), int(cnt[i])] for i in order if mean[i] > 0]

    def pathway(self, preset: str, text: str, idx: np.ndarray) -> None:
        """Announce a stimulation: the stimulated neurons, their direct targets, and the target cell types."""
        down = self.sim.downstream(idx)
        st, dn = self.soma_pos[idx], self.soma_pos[down]
        st, dn = st[st >= 0].astype(np.uint32), dn[dn >= 0].astype(np.uint32)
        self.pathway_msg = b"\x03" + struct.pack("<II", len(st), len(dn)) + st.tobytes() + dn.tobytes()
        sub = self.sim._W_csc[:, idx].tocoo()                     # every synapse out of the stimulated cells
        pre, post = self.soma_pos[idx[sub.col]], self.soma_pos[sub.row]
        ok = (pre >= 0) & (post >= 0) & (post != pre)
        pre, post = pre[ok], post[ok]
        if len(pre) > 6000:
            pick = np.random.default_rng(0).choice(len(pre), 6000, replace=False); pre, post = pre[pick], post[pick]
        pairs = np.empty(2 * len(pre), dtype=np.uint32); pairs[0::2] = pre; pairs[1::2] = post
        self.edges_msg = b"\x06" + pairs.tobytes()
        types = self.top_types(np.ones(self.sim.c.n), down, k=8)                # downstream types by count
        by_count = sorted(((c, n) for n, _, c in types), reverse=True)
        self.events.append(json.dumps({"pathway": preset, "text": text, "stimulated": int(len(idx)), "downstream": int(len(down)),
                                       "shown": int(len(st)), "targets": [n for _, n in by_count[:6]]}))

    # ---------------------------------------------------------------- snapshots (sim thread only)
    def snapshot(self, with_activity: bool):
        s, f = self.sim, self.sim.fly
        r = s.brain.rate_np()                                    # the one GPU -> CPU download
        dr = None
        if s.optic is not None and hasattr(s.optic, "delta_rate"):
            dr = s.optic.delta_rate[0].detach().cpu().numpy()
        rates = {}
        for name, idx in self.pop_idx.items():
            if name == "ol_intrinsic" and dr is not None:
                rates[name] = float(np.abs(dr).mean()) * 100
            else:
                rates[name] = float(r[idx].mean()) if len(idx) else 0.0
        loom = s.world.spheres[s.loom_idx]
        name, dist = s.nearest_fruit()
        cmd = getattr(s, "cmd", {}) or {}
        events, self.events = self.events, []
        state = {"type": "state", "t": s.brain.t / 1000, "step": int(s.brain.step_count), "paused": self.paused,
                 "ratio": self.ratio, "speed": self.speed, "events": events,
                 "fly": {"pos": f.pos.tolist(), "eye": f.eye_pos.tolist(), "f": f.forward.tolist(), "l": f.left.tolist(),
                         "u": f.up.tolist(), "airborne": bool(f.airborne), "heading": float(np.rad2deg(f.heading)),
                         "speed": float(getattr(f, "speed", 0.0)), "tasting": float(s.tasting), "bitter": s.bitter_contact,
                         "feeding": bool(getattr(s, "feeding", False)), "nearest": [name, float(dist)],
                         "energy": float(s.metabolism.energy), "meals": int(s.metabolism.meals),
                         "proboscis": float(cmd.get("proboscis", 0.0)) if isinstance(cmd, dict) else 0.0},
                 "loom": {"center": list(map(float, loom.center)), "r": float(loom.radii[0])},
                 "objects": [{"id": o["id"], "kind": o["kind"], "center": list(o["center"]), "r": list(o["r"])} for o in s.objects],
                 "odours": [{"kind": n, "center": list(map(float, c)), "strength": float(st)} for n, c, st in
                            [(a, b, c) for a, b, c, *_ in s.air.sources] if True] if s.air.sources else [],
                 "wind": {"speed": float(s.air.wind.speed), "dir": float(s.air.wind.direction_deg)}, "fan": s.fan,
                 "light": s.light_level,
                 "rates": rates, "spikes": float(s.spike_hist[-1]) if s.spike_hist else 0.0,
                 "behaviour": {"program": s.program_name, "gating": s.gating is not None,
                               "mode": (cmd.get("mode") if isinstance(cmd, dict) else None)},
                 "smell": self.smell_at(f.eye_pos),
                 "dino": s.dino.status() if s.dino is not None else None, "flies": dinomod.saved_flies(),
                 "top": self.top_types(np.clip(r / 40.0, 0, 1)) if with_activity else None,
                 "walk": floats(cmd.get("rates", {})) if isinstance(cmd, dict) else {}, "flight": floats(getattr(s, "wcmd", {}))}
        if s.program is not None and isinstance(cmd, dict):
            state["walk"] = floats(cmd.get("rates", {}))
        self.state_msg = json.dumps(state)
        if with_activity:
            counts = s.brain.spike_counts[0].detach().cpu().numpy()
            if self._prev_counts is not None and counts.shape == self._prev_counts.shape:
                fired = np.flatnonzero(counts > self._prev_counts)
                pos = self.soma_pos[fired]; pos = pos[pos >= 0]
                self.spikes_msg = b"\x05" + pos.astype(np.uint32).tobytes()
            self._prev_counts = counts
            act = np.clip(r / 40.0, 0, 1)
            if dr is not None and len(self.rate_idx):
                act[self.rate_idx] = np.clip(np.abs(dr) * 2.0, 0, 1)
            self.act_msg = b"\x02" + (act[self.soma_idx] * 255).astype(np.uint8).tobytes()
        self.version += 1

    # ---------------------------------------------------------------- websocket
    async def handler(self, ws):
        self.clients.add(ws)
        try:
            await ws.send(json.dumps(scene_message(self.sim, self.backend)))
            await ws.send(b"\x01" + struct.pack("<I", len(self.soma)) + self.soma.tobytes())
            await ws.send(b"\x04" + self.regions.tobytes())
            async for msg in ws:
                try:
                    m = json.loads(msg)
                except ValueError:
                    continue
                if isinstance(m, dict) and isinstance(m.get("cmd"), str):
                    self.pending.append(m)
        finally:
            self.clients.discard(ws)

    async def broadcast(self):
        import websockets
        sent, sent_act = -1, None
        while True:
            if self.clients and self.version != sent:
                sent = self.version
                if self.state_msg:
                    websockets.broadcast(self.clients, self.state_msg)
                if self.act_msg is not None and self.act_msg is not sent_act:
                    sent_act = self.act_msg
                    websockets.broadcast(self.clients, sent_act)
                if self.pathway_msg is not None:
                    websockets.broadcast(self.clients, self.pathway_msg); self.pathway_msg = None
                if self.edges_msg is not None:
                    websockets.broadcast(self.clients, self.edges_msg); self.edges_msg = None
                if self.spikes_msg is not None:
                    websockets.broadcast(self.clients, self.spikes_msg); self.spikes_msg = None
            await asyncio.sleep(STATE_EVERY / 2)


def serve_static(port: int):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=VIEWER)
    handler.log_message = lambda *a, **k: None
    http.server.ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()


def build_sim(args) -> tuple[SandboxSim, str]:
    """The fastest backend this machine supports: CUDA (graphs, plus native kernels when nvcc is present),
    Apple Metal kernels, or the multi-threaded numba CPU kernels."""
    import torch
    kw = dict(brain_dt=1.0, optic_dt=2.0) if args.fast else dict(brain_dt=0.5, optic_dt=1.0)
    common = dict(cam_scale=1, fruit_set=args.fruit, program=args.program, escape_gating=args.escape_gating, fence=args.fence, **kw)
    if torch.cuda.is_available():
        rocm = bool(getattr(torch.version, "hip", None))
        graphs = not rocm and not args.no_graphs
        name = torch.cuda.get_device_name(0)
        if not rocm and shutil.which("nvcc") and not args.no_native:
            try:
                sim = SandboxSim(args.seed, cuda_graphs=graphs, cuda_kernels=True, event_driven=True, cuda_sparse="warp", **common)
                sim.program_name = args.program
                return sim, f"CUDA {name} (native kernels)"
            except Exception as exc:  # noqa: BLE001 - any toolchain problem falls back to the torch CUDA path
                print(f"native CUDA kernels unavailable ({exc}); using torch CUDA", flush=True)
        sim = SandboxSim(args.seed, cuda_graphs=graphs, **common); sim.program_name = args.program
        return sim, f"{'ROCm' if rocm else 'CUDA'} {name}"
    sim = SandboxSim(args.seed, **common)
    sim.program_name = args.program
    dev = sim.brain.device.type
    if dev == "mps":
        return sim, "Apple GPU (Metal kernels)" if sim.brain.metal else "Apple GPU (MPS)"
    return sim, f"CPU, {'numba' if sim.brain.numba else 'torch'} x{os.cpu_count()} threads"


async def main_async(args):
    import websockets
    sim, backend = build_sim(args)
    srv = Server(sim, backend, speed=args.speed)
    threading.Thread(target=srv.run_sim, daemon=True).start()
    threading.Thread(target=serve_static, args=(args.port,), daemon=True).start()
    url = f"http://localhost:{args.port}"
    print(f"FlyBrain viewer: {url}   ({backend}; websocket on {args.port + 1})", flush=True)
    if args.open:
        webbrowser.open(url)
    async with websockets.serve(srv.handler, "127.0.0.1", args.port + 1, max_size=None):
        await srv.broadcast()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="FlyBrain: run the fly and open the 3D viewer")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast", action="store_true", default=True, help="brain at 1 ms / optic at 2 ms (default on)")
    ap.add_argument("--no-fast", dest="fast", action="store_false", help="full fidelity: brain 0.5 ms / optic 1 ms")
    ap.add_argument("--speed", type=float, default=1.0, help="target sim/real-time ratio; 0 = as fast as the hardware allows")
    ap.add_argument("--no-graphs", action="store_true", help="CUDA: disable graph capture")
    ap.add_argument("--no-native", action="store_true", help="CUDA: do not compile the native kernels even if nvcc is present")
    ap.add_argument("--open", action="store_true", help="open the viewer in the default browser")
    ap.add_argument("--fruit", default="all")
    ap.add_argument("--program", default="cx+klinotaxis", help="behaviour stand-in: none | anemotaxis | cx | cx+klinotaxis (default: upwind surge through the brain's PFL3 cells plus left/right antenna steering)")
    ap.add_argument("--escape-gating", action="store_true", default=True, help="escape habituation (default on)")
    ap.add_argument("--no-escape-gating", dest="escape_gating", action="store_false")
    ap.add_argument("--fence", action="store_true")
    asyncio.run(main_async(ap.parse_args()))
