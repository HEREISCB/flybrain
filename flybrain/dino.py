"""The dino game: cacti come at the fly along its heading and its own loom -> giant-fibre escape has to jump them.

Reflex only, nothing is trained: the cactus is the looming ball (a black sphere the fly's eyes see) driven along
the table at ground level. The game just keeps score of what the wiring does on its own. One hit ends the round.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json

import numpy as np


@dataclass
class DinoGame:
    radius: float = 0.03         # cactus radius (m): the loom detectors need a 3 cm ball; the giant fibre fires ~1.2 radii out
    speed0: float = 0.45         # m/s for the first cactus (l/v ~ 65 ms; the reflex hits 65-80 Hz on the giant fibre)
    speed_step: float = 0.03     # faster by this much per point
    speed_max: float = 1.5
    start_d: float = 0.35        # spawn this far ahead of the fly (m); keeps the cactus on the table
    gap: tuple = (1.6, 2.8)      # s between cacti (the escape has a 1 s landing refractory)
    lap_x: float = 0.2           # every hop carries the fly ~12 cm forward: past this x it goes back to the start
    lane_y: float = 0.05
    height: float = 0.006        # cactus centre above the table (m): near eye level, so the fly sees it expand head-on
    fly_r: float = 0.003         # the fly's body radius for the hit test
    seed: int = 0
    score: int = 0
    best: int = 0
    round: int = 1
    state: str = "wait"          # wait | cactus | over | lap
    timer: float = 3.0
    d: float = 0.0               # cactus distance ahead of its spawn origin along the track (m)
    origin: np.ndarray = field(default_factory=lambda: np.zeros(2))
    track: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0]))
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    @property
    def speed(self) -> float:
        return min(self.speed_max, self.speed0 + self.speed_step * self.score)

    # ------------------------------------------------------------------ lifecycle
    def start(self, sim) -> None:
        sim.reset_fly()
        sim.fly.y = self.lane_y; sim.fly.heading = 0.0
        self.score, self.round, self.state, self.timer = 0, 1, "wait", 3.0
        sim.loom_t = -1.0
        self._park(sim)

    def stop(self, sim) -> None:
        self._park(sim)

    def _park(self, sim) -> None:
        sim.world.move_sphere(sim.loom_idx, (9, 9, 9), (self.radius,) * 3)

    def _spawn(self, sim) -> None:
        f = sim.fly.forward[:2]
        self.track = f / max(float(np.linalg.norm(f)), 1e-6)
        self.origin = sim.fly.pos[:2].copy()
        self.d = self.start_d
        self.state = "cactus"

    def cactus_xy(self) -> np.ndarray:
        return self.origin + self.track * self.d

    # ------------------------------------------------------------------ one frame
    def step(self, sim, dt: float) -> list[str]:
        """Advance the game by `dt` seconds after the sim stepped. Returns viewer events (plain or JSON strings)."""
        fly, top, out = sim.fly, sim.info["table_top_z"], []
        if self.state == "cactus":
            self.d -= self.speed * dt
            c = self.cactus_xy()
            sim.world.move_sphere(sim.loom_idx, (c[0], c[1], top + self.height))
            along = float((c - fly.pos[:2]) @ self.track)
            if along <= 0:                       # the cactus centre reaches the fly: off the ground = cleared, like the real game
                self._park(sim)
                if fly.airborne:
                    self.score += 1
                    self.state, self.timer = "wait", float(self.rng.uniform(*self.gap))
                    out.append(json.dumps({"dino": "clear", "score": self.score}))
                else:
                    self.state, self.timer = "over", 2.5
                    self.best = max(self.best, self.score)
                    out += [json.dumps({"dino": "hit", "score": self.score}), f"Ouch. Game over at {self.score}"]
        elif self.state in ("wait", "lap"):
            self.timer -= dt
            if fly.x > self.lap_x and self.state == "wait" and not fly.airborne:
                sim.reset_fly(); fly = sim.fly
                fly.y = self.lane_y; fly.heading = 0.0
                self.state, self.timer = "lap", 3.0
                out.append("Back to the start of the table")
            elif self.timer <= 0 and not fly.airborne and fly.ground_time >= 1.0:
                self._spawn(sim)
        elif self.state == "over":
            self.timer -= dt
            if self.timer <= 0:
                self.round += 1
                self.score = 0
                sim.reset_fly(); sim.fly.y = self.lane_y; sim.fly.heading = 0.0
                self.state, self.timer = "wait", 3.0
                out.append(json.dumps({"dino": "round", "round": self.round}))
        return out

    def status(self) -> dict:
        return {"on": True, "score": self.score, "best": self.best, "round": self.round, "state": self.state,
                "speed": self.speed, "r": self.radius, "h": self.height}
