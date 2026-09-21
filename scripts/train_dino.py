"""Train a fly to play the dino game without the viewer, or test one you trained.

    python scripts/train_dino.py --name rex                       # 150 practice cacti, saved to out/flies/rex.npz
    python scripts/train_dino.py --name rex --inputs gf           # listen to the giant fibre only
    python scripts/train_dino.py --name rex --inputs LC4,LPLC2    # or to any cell types you like
    python scripts/train_dino.py --name rex --resume              # keep training a saved fly
    python scripts/train_dino.py --play rex --rounds 3            # the real game with the trained fly
    python scripts/train_dino.py --play reflex --rounds 3         # ... against the untrained escape reflex

The brain is never changed: what learns is a readout of its activity that decides when to jump (flybrain/dino.py).
Load a trained fly in the viewer from the Training ground panel.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve  # noqa: E402
from flybrain.dino import INPUTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="fly", help="name to save the trained fly under")
    ap.add_argument("--inputs", default="loom", help=f"what the readout listens to: {' | '.join(INPUTS)} | a comma-separated list of cell types")
    ap.add_argument("--cacti", type=int, default=150, help="practice cacti to train on")
    ap.add_argument("--reward", type=float, default=1.0, help="reward for clearing a cactus")
    ap.add_argument("--punish", type=float, default=1.0, help="punishment for a hit or a jump at nothing")
    ap.add_argument("--speed-min", type=float, default=0.45, help="slowest practice cactus (m/s)")
    ap.add_argument("--speed-max", type=float, default=1.2, help="fastest practice cactus (m/s)")
    ap.add_argument("--resume", action="store_true", help="continue training the saved fly --name")
    ap.add_argument("--play", default="", help="play the real game with this saved fly ('reflex' = the untrained escape reflex)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    sim, backend = serve.build_sim(argparse.Namespace(fast=True, fruit="all", program="none", escape_gating=False, fence=False,
                                                      seed=a.seed, no_graphs=False, no_native=False))
    print(f"brain ready on {backend}", flush=True)
    opts = dict(reward=a.reward, punish=a.punish, speed_min=a.speed_min, speed_max=a.speed_max)
    if a.play:
        sim.dino_toggle(True, dict(opts, mode="play", **({} if a.play == "reflex" else {"load": a.play})))
    else:
        sim.dino_toggle(True, dict(opts, mode="train", inputs=a.inputs, **({"load": a.name} if a.resume else {})))
    g, t0, seen, rounds = sim.dino, time.time(), 0, []
    while (len(rounds) < a.rounds) if a.play else (g.cacti < a.cacti):
        sim.step()
        for e in g.step(sim, serve.FRAME_MS / 1000):
            if '"hit"' in e and a.play:
                rounds.append(g.score); print(f"round {len(rounds)}: {g.score} cacti, lost at {g.speed:.2f} m/s", flush=True)
        if not a.play and g.cacti != seen and g.cacti % 10 == 0:
            seen, h = g.cacti, g.pilot.history
            print(f"{seen:4d} cacti  last 20: {np.mean(h[-20:]):.0%} cleared  listening to {g.pilot.top(3)}  ({time.time() - t0:.0f} s)", flush=True)
    if a.play:
        print(f"mean score {np.mean(rounds):.1f}")
    else:
        print(f"saved out/flies/{g.pilot.save(a.name)}.npz")


if __name__ == "__main__":
    main()
