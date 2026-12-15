# FlyBrain

**A whole fruit-fly brain you can run, watch and poke.**

FlyBrain simulates all 167,106 neurons of the male *Drosophila* central nervous system, wired exactly as in
the MaleCNS v1.0 connectome released by Janelia FlyEM and Google Research, inside a fly body standing on a
kitchen table. The fly sees the room through its compound eyes, smells fruit, tastes sugar, feels the wind,
and walks, jumps and flies on whatever its brain does. You watch it in a 3D view in your browser, change its
world while it runs, and see which neurons light up.

- **Real wiring.** Every synapse comes from the connectome. The neuron model follows Shiu et al., Nature 2024.
- **A room you can change.** Put sugar, fruit, a vinegar dish or a fan on the table. Swing a ball at the fly.
  Dim the lights. Stimulate the giant fibre, the flight neurons, the steering neurons or the taste neurons.
- **See the brain think.** Every located neuron drawn as a point and flashed the moment it fires, the synapses
  fanning out from whatever you stimulate, and a label that says what the fly is doing in plain words.
- **Runs on your machine.** Apple Silicon (Metal kernels), NVIDIA (CUDA), or every CPU core you have.

## Install

Download this repository (green **Code** button, then **Download ZIP**), unzip it, and double-click the file
for your system:

| System | Double-click |
|---|---|
| Windows 10/11 | `Install FlyBrain (Windows).bat` |
| macOS (Apple Silicon) | `Install FlyBrain (macOS).command` (first time: right-click, then **Open**) |
| Linux | `install-flybrain-linux.sh` (or run it from a terminal: `bash install-flybrain-linux.sh`) |

The installer checks your computer first and tells you how well FlyBrain will run on it:

- **Great**: an NVIDIA graphics card, or an Apple Silicon Mac. The right GPU build is installed for you.
- **Will run slowly**: no supported GPU. It runs on all your CPU cores instead, at a fraction of real time.
- **Might not run**: too little memory, or a computer current PyTorch no longer supports, such as an Intel Mac.
  You can still choose to install.

It then installs everything it needs, including Python itself, into the FlyBrain folder, downloads the
connectome data (about 1.1 GB), prepares it once, and creates a **Start FlyBrain** launcher next to the
installer. You need about 8 GB of memory and 8 GB of free disk. Details and troubleshooting for each system:
[install/README-install.md](install/README-install.md).

## Start

Double-click **Start FlyBrain** (`.bat` on Windows, `.command` on macOS, `start-flybrain.sh` on Linux). Your
browser opens at <http://localhost:8765>. Close the terminal window to stop.

## Things to try

- **Put something in the room.** Pick an item in the left panel, then click the table or the floor. Sugar
  and fruit drive the fly's sweet-taste neurons when it touches them; a bitter drop drives the bitter ones;
  fruit, a vinegar dish and mouldy fruit each smell different to its antennae.
- **Watch it find food.** When a smell reaches the antennae, thin strings connect the fruit to the fly's head
  and the label says what it is doing: *following the apple smell*, *smells apple, going upwind*, *feeding
  on sugar*. Two checkboxes in the Room panel switch the two steering rules on and off (walk upwind on a
  smell; turn toward the stronger antenna).
- **Point a fan at it.** The wind bends the antennae and fires the Johnston's organ neurons on one side more
  than the other.
- **Swing a ball at it.** The loom tool throws a black ball from where you are looking. The looming
  detectors drive the giant fibre, which triggers the escape jump.
- **Stimulate neurons directly.** Fire the giant fibre, the flight neurons, the "moonwalker" neurons (it
  walks backwards), the left or right steering neuron, or the taste neurons, and watch the **What lit up**
  panel and the synapse fan in the brain view.
- **Play the dino game.** Press `G` or click *Play reflex* in the Training ground panel. Cacti come at the fly,
  faster as the score climbs, and its own escape reflex, loom detectors to giant fibre to legs, has to jump
  them. Nothing is trained: it clears about fifteen before the cacti outrun the reflex.
  A Chrome dino game screen at the top mirrors the fly's game: the pixel cactus is where the fly's cactus is,
  and the dino is in the air exactly when the fly is.
- **Train your own fly.** Click *Train a fly* in the same panel. See [Train a fly](#train-a-fly) below.
- **Look at the brain.** Press `N` for a half-and-half split with the brain on the right. *Sparks* flashes
  every neuron the moment it fires; top, side and front give you the standard views.
- **Dim the lights,** or watch from the fly's own eye position with **Fly's view**.

Keys: `space` pause, `R` reset the fly, `G` dino game, `N` split view, `L` loom, `F` escape jump, `W` fly, `B` walk
backwards, `Q`/`E` steer, `S` taste sugar, `X` taste bitter, `T` tickle antennae, `C` follow, `V` fly's
view, `H` room view, `Esc` cancel a tool.

## Train a fly

The brain is never changed. What learns is a small readout of its activity that decides when to jump: it
listens to the firing rates of cell types you choose, and jumps when their weighted sum crosses zero. An
untrained fly never jumps. Every cactus it clears is a reward, every hit or jump at nothing is a punishment,
and after each one the readout keeps the weights that would have earned the most over everything it remembers.
So that you can see it, each reward is also played into the fly's own reward dopamine neurons (PAM, 316 cells) and each
punishment into its punishment dopamine neurons (PPL1): they light up in the brain view and in **What lit up**.
The learning itself still happens in the readout, not in those synapses. Expect about ten hits in a row, then mostly clears within a minute or two. After 60 practice cacti a trained
fly scores about 24 in the real game, against about 15 for the raw reflex.

In the viewer: open **Training options**, pick what the readout listens to, then **Train a fly**. One tick per
cactus shows the learning (red hit, green clear), and the bars show which cell types it came to rely on.
**Test in the real game** switches learning off and plays for a score; **Save fly** keeps it in `out/flies/`
so you can play or keep training it later.

From the terminal, without the viewer (faster):

```
python scripts/train_dino.py --name rex                      # 150 practice cacti, saved as out/flies/rex.npz
python scripts/train_dino.py --name rex --resume             # keep training it
python scripts/train_dino.py --play rex --rounds 3           # the real game with the trained fly
python scripts/train_dino.py --play reflex --rounds 3        # the untrained escape reflex, to compare
```

| Option | Default | What it does |
|---|---|---|
| `--inputs` | `loom` | What the readout listens to: `loom` (loom detectors and escape neurons), `gf` (giant fibre only: it just learns a threshold), `visual` (every lobula columnar type), or your own list such as `LC4,LPLC2,DNp01` |
| `--cacti` | `150` | Practice cacti to train on |
| `--reward` | `1` | Reward for clearing a cactus |
| `--punish` | `1` | Punishment for a hit or a jump at nothing |
| `--speed-min`, `--speed-max` | `0.45`, `1.2` | Speed range of the practice cacti, m/s |
| `--seed` | `0` | Random seed |

The viewer takes the same options over its websocket, for example
`{"cmd": "dino", "on": true, "mode": "train", "inputs": "LC4,LPLC2", "punish": 2}`, plus
`{"cmd": "dino_mode", "mode": "play"}` and `{"cmd": "dino_save", "name": "rex"}`.

## How fast it runs

One simulated second of the whole brain, measured on an Apple M5 (10 cores) with the default settings
(brain step 1 ms, optic lobe step 2 ms):

| Hardware | Backend | Speed |
|---|---|---|
| Apple Silicon GPU | Metal kernels | about 1x real time (0.4 to 0.6x with the 3D view open) |
| CPU only, 10 cores | multi-threaded numba kernels | 0.33x real time |
| NVIDIA GPU | CUDA graphs, plus native kernels if the CUDA toolkit is installed | not measured here; flyverse reported about 1.3x on an RTX 4090 |

The simulation runs at real time when your machine can keep up, and says so in the top bar when it can't.
On a Mac the 3D view shares the GPU with the brain, so the view drops to 30 frames per second whenever the
simulation falls behind.

## What is real and what is not

The wiring is the real MaleCNS connectome. The neuron model (leaky integrate-and-fire, following Shiu et
al. 2024), the synapse strengths, the sensory transducers and the body are models built on top of it. The
central complex, the part of the brain that would turn a smell into a direction, is silent in a
connectome-only model, so two small hand-written stand-ins do that job: one walks upwind when odour neurons
fire, one turns toward the antenna that smells more. Both can be switched off in the Room panel. The 3D fly
and room are drawn for you; the fly itself sees a simpler scene rendered from the simulation's own geometry.
[docs/MODEL.md](docs/MODEL.md) describes the model, what the wiring does on its own, and every assumption.

## For developers

```
uv sync                                               # environment (Python 3.12)
export FLYBRAIN_DATA=/path/to/malecns-feather-files   # Windows: set FLYBRAIN_DATA=...
uv run python scripts/fetch_data.py --malecns         # or reuse existing files
uv run python -m flybrain.connectome                  # build the cache once
uv run python scripts/serve.py --open                 # simulation + viewer
uv run --with pytest --with pyyaml python -m pytest -m "not gpu and not data and not cluster"
```

- `scripts/serve.py` runs the simulation and streams it to the viewer; `--no-fast` uses the full-fidelity
  time steps, `--speed 0` runs as fast as the hardware allows, `--program cx` drops the turning rule.
  `FLYBRAIN_DEVICE=cpu` forces the CPU backend.
- The viewer source is in `web/` (three.js and React). `cd web && npm install && npm run build` writes the
  bundle to `viewer/`, which is what `serve.py` serves.
- `scripts/build_assets.py` rebuilds the fly model and room assets in `viewer/assets/` from their sources.
- `flybrain/cpu.py` holds the CPU kernels; `tests/test_cpu_numba.py` checks them against the torch reference.

## Credits

FlyBrain is built by [Chaitanya Benade](https://chaitanya.velino.ai/) ([how it runs in real time](https://chaitanya.velino.ai/writing/flybrain-real-time)) on the shoulders of a lot of other people's work:

- **[flyverse](https://github.com/tel-0s/flyverse)** by tel0s (MIT): the simulator, senses, body, room and
  analysis tools FlyBrain started from.
- **MaleCNS v1.0** connectome, Janelia FlyEM project and Google Research (CC BY 4.0): the wiring.
- **Shiu et al., Nature 2024**: the leaky integrate-and-fire neuron model.
- **[flybody](https://github.com/TuragaLab/flybody)** by the Turaga lab (Apache-2.0): the 3D fly model,
  simplified for the web.
- **[Poly Haven](https://polyhaven.com)** (CC0): room, table and fruit assets and the environment lighting.
- **[three.js](https://threejs.org)** (MIT) and **[React](https://react.dev)** (MIT): the viewer.
- **[border-beam](https://github.com/Jakubantalik/border-beam), [thinking-orbs](https://github.com/Jakubantalik/thinking-orbs) and [metal-fx](https://github.com/Jakubantalik/metal-fx)**
  by Jakub Antalik (MIT; metal-fx includes Paper Shaders, Apache-2.0): interface effects.
- **The Chromium offline dinosaur game**, The Chromium Authors (BSD 3-Clause), via
  [t-rex-runner](https://github.com/wayou/t-rex-runner): the dino game sprites.
- **[IBM Plex](https://github.com/IBM/plex)** (OFL): the typeface.
- **PyTorch**, **numba**, **NumPy**, **SciPy**, **pandas**, **pyarrow**, **websockets** and **uv**: the
  engine room.

Full asset notices are in [viewer/assets/CREDITS.md](viewer/assets/CREDITS.md); citation details in
[CITATION.cff](CITATION.cff).

MIT License. See [LICENSE](LICENSE).
