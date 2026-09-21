"""The dino game keeps score of the escape reflex: a grounded fly is hit, an airborne one clears the cactus."""
from types import SimpleNamespace
import unittest

import numpy as np

from flybrain.dino import DinoGame, Readout


class FakeSim:
    def __init__(self):
        self.info = {"table_top_z": 0.75}
        self.loom_idx, self.loom_t, self.moves = 0, -1.0, []
        self.world = SimpleNamespace(move_sphere=lambda idx, c, r=None: self.moves.append(tuple(c)))
        self.reset_fly()

    def reset_fly(self):
        self.fly = SimpleNamespace(x=-0.5, y=0.05, z=0.75, heading=0.0, airborne=False, ground_time=9.0,
                                   forward=np.array([1.0, 0.0, 0.0]))
        self.fly.pos = np.array([self.fly.x, self.fly.y, self.fly.z])


def run(game, sim, seconds, hop=None):
    """Step the game; `hop(t)` may lift the fly (returns z above the table) once the cactus is close."""
    events, t = [], 0.0
    while t < seconds:
        if hop is not None and game.state == "cactus":
            c = game.cactus_xy(); dist = float(np.linalg.norm(c - sim.fly.pos[:2]))
            z = hop(dist)
            sim.fly.z = 0.75 + z; sim.fly.airborne = z > 0
            sim.fly.pos = np.array([sim.fly.x, sim.fly.y, sim.fly.z])
        events += game.step(sim, 0.01); t += 0.01
    return events


class DinoTests(unittest.TestCase):
    def test_grounded_fly_is_hit_and_the_round_restarts(self):
        sim, game = FakeSim(), DinoGame()
        game.start(sim)
        ev = run(game, sim, 3.0 + 0.35 / 0.45 + 0.1)
        self.assertTrue(any('"hit"' in e for e in ev)); self.assertEqual(game.state, "over"); self.assertEqual(game.best, 0)
        ev = run(game, sim, 2.6)
        self.assertEqual(game.state, "wait"); self.assertEqual(game.round, 2)
        self.assertTrue(any('"round"' in e for e in ev))

    def test_airborne_fly_clears_and_scores(self):
        sim, game = FakeSim(), DinoGame(gap=(0.5, 0.5))
        game.start(sim)
        ev = run(game, sim, 3.0 + 0.35 / 0.45 + 0.1, hop=lambda dist: 0.03 if dist < 0.06 else 0.0)
        self.assertTrue(any('"clear"' in e for e in ev)); self.assertEqual(game.score, 1); self.assertEqual(game.state, "wait")
        self.assertGreater(game.speed, game.speed0)

    def test_landing_before_the_cactus_arrives_is_a_hit(self):
        sim, game = FakeSim(), DinoGame()
        game.start(sim)
        ev = run(game, sim, 3.0 + 0.35 / 0.45 + 0.1, hop=lambda dist: 0.02 if 0.1 < dist < 0.2 else 0.0)
        self.assertTrue(any('"hit"' in e for e in ev))

    def test_lap_resets_the_fly_before_the_table_end(self):
        sim, game = FakeSim(), DinoGame()
        game.start(sim)
        sim.fly.x = 0.3; sim.fly.pos = np.array([0.3, 0.05, 0.75])
        ev = run(game, sim, 0.05)
        self.assertEqual(game.state, "lap"); self.assertEqual(sim.fly.x, -0.5)


class ReadoutTests(unittest.TestCase):
    def test_reward_and_punishment_teach_the_readout_when_to_jump(self):
        """Input 0 ramps up as the cactus closes in, input 1 is noise. An untrained readout never jumps; after
        a few remembered cacti it jumps inside the window that clears them, and not when nothing is coming."""
        rng, r = np.random.default_rng(1), Readout(["ramp", "noise"], seed=1)
        def trace(n):
            return np.c_[np.linspace(0, 2, n), rng.uniform(0, 2, n)].astype(np.float32)
        self.assertFalse(any(r.fires(x) for x in trace(80)))
        for n in (60, 80, 100, 70, 90):
            r.remember(trace(n), n, False)
            r.remember(np.c_[np.zeros(30), rng.uniform(0, 2, 30)], -1, True)
            r.learn()
        for n in (65, 95):
            jump = next(i for i, x in enumerate(trace(n)) if r.fires(x))
            self.assertGreaterEqual(jump, n - int(0.85 * r.airtime / 0.01)); self.assertLess(jump, n)
        self.assertEqual(r.top(1)[0][0], "ramp")


if __name__ == "__main__":
    unittest.main()
