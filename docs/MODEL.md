# flybrain

Simulations, games and other strange places to put the **MaleCNS v1.0** fly connectome (HHMI Janelia
FlyEM + Google Research, Sept 2026: 167k neurons, 25.6 M connections, 124 M synapses, brain **and**
ventral nerve cord). The fly gets colour vision, smell, taste, wind sense, a body that walks, jumps and
flies, and a room with a table with fruit on it. The connectome is never trained or edited; everything
the fly does comes from the wiring plus a small, documented set of physiological assumptions.

![The flybrain room console](docs/demo_ui.png)
*The room console: body camera, small orbit view, both retinal mosaics, antennal inputs,
and simultaneous population, motor and body readouts. `--brain-map` opens the soma map.
[UI controls and display details](docs/ROOM_UI.md).*

## Run it

```
python -m flybrain.connectome              # one-off: compile the graph cache (15 s, needs the 3 feather files)
python scripts/room_demo.py                # live window: fly on the table
python scripts/room_demo.py --brain-map --trail-seconds 30 --window 1920x1080
python scripts/room_demo.py --start floor  # begin on the floor (it has to fly to get back up)
python scripts/room_demo.py --fruit apple --fence                  # one apple, an invisible fence around the table top
python scripts/room_demo.py --program cx --escape-gating           # simulated central-complex steering plugged into the brain
python scripts/room_demo.py --program anemotaxis --escape-gating   # the same logic as a body-level program
python scripts/room_demo.py --headless --seconds 20 --loom-at 4 --gif out/room.gif
```

Keys: `SPACE` pause · `R` reset · `T` teleport to the apple (taste) · `L` loom a black ball at the fly
(escape jump) · `F` fire the giant fibre · `W` stimulate the flight DNs (DNg02_a/DNa08: a 2-3 s powered
flight) · arrows / mouse drag orbit the scene camera, `+`/`-` or wheel zoom, `C` follow the fly, `HOME`
reset · `F5`/`F9` quick-save / quick-load, `S` timestamped save · `ESC` quit.

Speed: eager, one fly on an RTX 4090, runs at 0.5x real time (19.8 ms per 10 ms frame; the LIF matrix
no longer carries the optic lobe's synapses -- exact, 24.7M -> 13.0M nnz). `--cuda-graphs` (capture
and replay each neural frame and the sensory ray tracing) gives 0.8x; `--dt-by-module vnc=1.0`
(integrate the VNC at 1 ms, the brain at 0.5) and `--weight-dtype float16` bring it to real time
(10.4 ms); `--fast --cuda-graphs` is 1.3x. Graphs match the eager spike train for ~130 frames and
then diverge by a spike (chaos); fp16 and the coarser clock change spikes from the start, so the
probes run eager. Numbers and behavioural checks in `docs/NOTES.md`. On an M-series Mac the brain
and the ray tracer run on custom Metal kernels (`flybrain/metal.py`): 0.8x real time at full fidelity,
1.2x with `--fast` (`docs/PERFORMANCE.md`).

Options: `--brain-map` (all 140k located somata in dorsal and lateral view, activity as highlights;
`--map-every N`, `--map-no-blur`), `--trail-seconds` (decaying trail in the scene view), `--start x,y[,z]`
| `floor`, `--wind-speed`, `--wind-dir`, `--load state.pt`, `--window WxH` (the window is resizable, the
UI reflows above 1100x720 and scales below it), `--fast` (preset for Macs / slower GPUs;
`--brain-dt`, `--optic-dt`, `--cam-scale`). `?` opens the controls guide; `1`–`4` select inspector
views and `V` cycles retinal both/colour/contrast. `--screenshot out/console.png` saves the final UI.
`N` toggles the map to live NT levels; `--brain-map-mode nt` opens it at launch. This
requires an optional readout source, not NT labels; see [the NT interface](docs/NT_READOUT.md).
Save states are ~10 MB and resume bit-exactly.

For headless sweeps of the full room model, `BatchSim` runs independent environments
through one batched brain, including sensing, surface walking, flight and metabolism:

```powershell
python scripts/batch_sustain.py --batch 8 --minutes 5 --program cx --fruit apple --fence --cuda-graphs --cuda-kernels --event-driven --cuda-sparse torch --json out/batch.json
```

See [batched room simulations](docs/BATCH_SIM.md) for per-row configuration, checkpoints,
random-stream semantics and profiling. The interactive demo and RL environment keep
their existing APIs.

Named hooks, optional neural modules, synthetic graph extensions, and trainable
boundary encoders/decoders are documented in [Extensibility](docs/EXTENSIBILITY.md).
All are opt-in and recorded in experiment provenance; shipped defaults stay unchanged.

Data location defaults to `D:\Datasets\male-cns-connectome-v1.0\flat-connectome` (override with
`FLYBRAIN_DATA`); only `body-annotations`, `body-neurotransmitters` and `connectome-weights` are used
(1.1 GB; `tbar-neurotransmitters`, 2.7 GB, only by the NT audit). None of it ships with the repo:
`python scripts/fetch_data.py --malecns` downloads the files from Janelia's public bucket into that
directory and verifies them (`flybrain/data/manifest.json` records URLs, hashes and licences; `--external
all` fetches the third-party expression tables of the receptor integration into `data/external/`), then
`python -c "from flybrain import connectome; connectome.load(rebuild=True)"` compiles `cache/`. Torch backend: CUDA, else Apple MPS, else CPU (`FLYBRAIN_DEVICE`); on MPS/CPU the synaptic
input is an event-driven gather instead of the sparse matmul (`flybrain/device.py`). On MPS the gather,
the LIF update, the optic lobe's sparse products and the ray tracer are hand-written Metal kernels
compiled at first use through `torch.mps.compile_shader` (`flybrain/metal.py`; `FLYBRAIN_METAL=0` for
plain torch). Spike trains match the torch path exactly; continuous state and radiance agree to ~1e-4.

## What is simulated

| stage | neurons | model | file |
|---|---|---|---|
| photoreceptors R1-R6, R7 (UV), R8 (blue / green) | 5,895 placed on 1,466 real hex columns of the two eyes | ray-traced spectral radiance [UV,B,G,R] per ommatidium, low-pass + contrast adaptation | `retina.py`, `world.py` |
| optic lobe (lamina, medulla, lobula, lobula plate) | 89,390 `ol_intrinsic` | graded rate units on the signed, input-normalised connectome (flyvis-style); T4/T5 rectify with strong delayed inhibition and are **direction selective** with the correct preferred direction for all eight subtypes -- on the T5 side that "delayed inhibition" entry is mostly a **drive gain**: 78 % of the 101,619 edges it multiplies are cholinergic Tm9 / Tm4 input, so it is documented as a stop-gap rather than a mechanism (`docs/audits/optic_measures.md`) | `optic.py` |
| everything else: visual projection neurons, central brain, VNC, motor neurons | 71,625 | Shiu et al. 2024 leaky integrate-and-fire on the GPU, plus adaptation, a per-connection saturation cap, a fan-in cap for giant neurons, same-type synapse damping and antennal-lobe-only depression; synapse signs from the presynaptic transmitter, corrected per postsynaptic type by the receptor-expression table where six transcriptomic sources decide it (26 % of the weight; `LIFParams.receptor_model`, `None` restores the presynaptic rule; `docs/NT_INTEGRATION.md`); one type gain (LC4 / LPLC2 -> DNp01 x3) and two pathway gains (DN -> VNC x3, visual projection -> DN x2). The central-complex ring is silent at these defaults; under experiment gains a bump persists with the senses on but does not track heading and does not steer (`docs/audits/compass_room.md`, `cx_shift.md`), and `--program cx` food-finding fails in the last few centimetres of the approach (`docs/audits/feeding_horizon.md`) | `brain.py` |
| taste | 165 labellar sugar GRNs, found by connectivity to the known sweet interneurons | Poisson while touching fruit -> Usnea / Rattle / Phantom / G2N-1 -> proboscis MN9 | `scripts/find_sweet_grns.py`, `flybrain/data/taste_grns.csv` |
| smell | 2,639 ORNs in 53 glomeruli, sided to the left / right antenna by their PN targets | every fruit is a **wind-blown plume** (Gaussian, puffing) sampled by two antennae 1 mm apart | `air.py` |
| wind | Johnston's organ C / E neurons, sided by their AMMC/WED targets | antennal deflection per side from the wind vector in the body frame | `air.py` |
| body | walking on any surface (table top, sides, underside, legs, walls, ceiling: the fly sticks to what it stands on, walks over edges and climbs corners), escape jumps, flight with pitch and roll that lands on the first surface it meets | named readout from measured groups: DNp04 + LPT27/30 (optomotor), DNp18 / DNp33 (wind direction, gated by the odour signal), DNa02 (goal steering), MDN (back up), MN9 (proboscis); giant fibre -> escape jump; DLMn / DVMn -> wingbeat; wing steering MNs -> yaw and roll | `body.py` |

Batched brains (`Brain(c, batch=64)`) run 64 flies at 1.8 ms per fly-frame -- one sparse matmul
serves them all; single-fly speed is in "Run it".

## What the connectome does, unprompted

These are measured behaviours of the wiring under the model, each with a probe script that reproduces it:

* **Direction selectivity** (`probe_motion.py`): T4a/T5a prefer front-to-back, b back-to-front, c up,
  d down, from the one-column offsets of their Mi4 / Mi9 inputs (DSI 0.16-0.26, speed-tuned).
* **Looming escape** (`probe_loom.py`): a black ball approaching at 1 m/s drives LC4 / LPLC2 -> the
  giant fibre, which spikes at ~3.5 cm range; TTMn (the jump muscle) follows it 1:1. Walking through a
  textured room leaves the giant fibre silent.
* **Sugar -> proboscis, bitter shuts it off** (`probe_taste.py`, `probe_bitter.py`): the labellar
  sweet GRNs drive the known second-order neurons (Usnea 67 Hz, Rattle 49, Phantom 47, G2N-1 28) and
  MN9; adding the bitter GRNs suppresses it. Under Shiu et al.'s uniform-synapse rules on MaleCNS:
  MN9 124 Hz on sugar, 2 Hz with bitter (they report 78 -> 3 on FlyWire); under this project's
  calibration 4.6 -> 0.
* **Wind direction** (`probe_wind.py`): the JO -> AMMC / WED -> DN pathway is the strongest lateralised
  signal in the model: DNp18 fires on the side the wind comes from (+60 Hz over its partner), DNp33 on
  the opposite side (+64), then DNge016, DNg99, DNge175, DNg05_a, DNp19 and DNpe017.
* **Rotation** (`benchmark.py`): DNp04, LPT27/30 and DNp20 flip their left-right asymmetry with the
  direction of yaw rotation -- the optomotor signal the body reads. DNa02, by contrast, takes 80% of
  its input from the central-complex steering output (PFL3 / LAL) and is read as goal steering.
* **Measured motor map** (`screen_dns.py`, every DN type stimulated in its own batched brain copy):
  DNg02 -> wing power muscles at 146 Hz with no leg drive (Namiki's wingbeat-amplitude cluster), DNa08
  and DNp31 likewise; giant fibre -> TTMn 47 Hz; DNa02_L -> ipsilateral leg motor neurons; MDN -> the
  backward-walking premotor set; DNge080 / DNge062 -> proboscis.
* **Odour code** (`probe_smell.py`): glomerulus-specific PN responses (apple: DM1 / VA2 / DM4; banana:
  DM2 / VM2), sparse Kenyon cells, MBONs at 1-4 Hz.

`scripts/benchmark.py` scores any parameter set on all of these at once (14 sections, ~4 min on a 4090; table and
references in `docs/audits/benchmark_suite.md`, `--sections` / `--json` / `--fast`); every default in
`brain.py` / `optic.py` was chosen with it. Runs are chaotic -- repeat before trusting a 20% change.

## What we had to add to the point model, and why

Shiu et al.'s LIF with one 0.275 mV synapse per contact reproduces sugar -> proboscis but, on the whole
CNS with sensory input, it has two regimes: silent or epileptic. The notes document each finding; the
short version: neurons without a neurotransmitter prediction and monoamines are treated as non-additive
(they were the first 300 Hz loops); giant connections are capped at 60 synapse-equivalents; same-type
synapses (gap-junction-coupled populations) are damped; adaptation is 1.5 mV/spike; depression lives
only in the antennal lobe, where it is documented -- globally it blocked every descending command. The
optic lobe up to T4/T5 is graded in the animal and is a rate model here; a spiking lamina/medulla does
not propagate at all. Two pathway gains (descending -> VNC x3, visual projection -> descending x2)
stand in for per-cell-type synaptic strengths; they were the difference between motor commands that
reach the legs and ones that do not.

What is *not* added is a fix for a behaviour the model fails: the remaining deficits are now **localized rather than
tuned** -- named population, named link, and what kind of fact the loss is (missing input, wiring, dynamics,
operating point) with a data-driven next measurement and an explicit list of the hand-crafting that was not done
(`docs/audits/deficit_{turning,object,rotation}.md`). The procedure to run when a behaviour fails is
[`docs/INTERP.md` section 10](docs/INTERP.md); the tools it uses never edit the model.

**What the body does not send back, and the module that tests it.** Every `vnc_sensory` and
`sensory_ascending` proprioceptor in MaleCNS is wired into this model and, in the plain fly, sits at 0 Hz:
the walking VNC runs open-loop. `senses.Proprioception` (opt-in, **off by default**) closes that loop the
way `Wind` feeds Johnston's organ -- leg chordotonal / hair-plate / campaniform afferents from the leg
motor-neuron rates and ground contact, haltere afferents from the haltere motor-neuron rate, every rate law
inside a published range recorded as an unscored ledger row. Turning it on makes the wiring carry: the
ascending cells fire, the efference-copy chain into the compass fires for the first time, and a sided
excitatory term appears on the steering neuron DNa02. It does not make the fly turn (DNa02 moves a fifth of
the way to threshold, and the term is symmetric because the body model has no leg cycle) and it does not
make the compass follow a self-turn (the report arrives without a sign, because the haltere motor readout is
a single bilateral number). It is shipped as a **module, not a default**: with it on, the suite's `rest`
check fails by construction -- a fly standing still has firing proprioceptors, and that check is defined as
"no input". `docs/audits/proprioception_transducer.md`, `docs/audits/vnc_drive.md`.

## Food-finding, and what is the brain's and what is not

The default model is the connectome plus a **plain body**: rates in, motion out (forward DNs ->
speed, DNa02 -> turning, the optomotor DNs -> stabilisation, MN9 -> proboscis, the giant fibre ->
jump, wing motor neurons -> flight), contact at table edges, an energy state. Nothing in that path
decides behaviour; what the fly does is what the wiring does.

Foraging by odour-gated anemotaxis -- surge upwind on an odour hit, cast when it is lost, search
when hungry -- is a **behaviour program** (`flybrain/programs.py`), an explicit, swappable stand-in
for the lateral-accessory-lobe / central-complex steering circuit, off by default and enabled with
`--program anemotaxis` (`--escape-gating` adds habituation of the escape). It reads only brain
signals the model carries -- the wind-direction DNs (DNp18 / DNp33) and the odour signal of six
lateral-horn types (`motor.LH_ODOUR_TYPES`, found by a screen: ~23 Hz next to fruit, ~5 Hz away,
whichever way the fly faces) -- and supplies the integration the model does not (yet) produce.
`scripts/probe_sustain.py` measures the fly for minutes with and without it. Where things stand
(5 min, three seeds): on the full table every configuration loses the table to an escape hop within
minutes; on a fenced table with a single apple 40 cm upwind the plain model never finds it, the body
program gets to 6 cm, the CX module feeds in 2 of 6 runs, and CX + `KlinotaxisProgram` (a sensor-side
near-field subsystem, `--program cx+klinotaxis`) in 2 of 3. Read those as descriptions of single runs,
not as a ranking: meals are too rare to score anything at this exposure (0.13-0.50 per fly at every
horizon and metabolic drain tested, and identical to plain arrivals), so they cannot separate two models
(`docs/audits/feeding_horizon.md`). The two open model questions behind the rest are mapped in the
notes: the compass that receives no signed rotation signal, and the small-object channel. On the
latter, round 2 ran the controlled assay -- object elevation, distance, angular size and angular
speed held constant per frame, blank and object radiance recorded in the loop -- and the answer is
that **no size preference is detected in LC11 or LC10a at six runs per arm on a predeclared
per-body statistic**, while the small-field medulla stage upstream carries a large object figure
that grows with size. A fixed-anatomy comparison of eight physiological arms (per-stream
rectification, fast adaptation, centre-surround suppression and combinations, all opt-in and off
by default) found **no mechanism that produces a small-object figure while keeping the specificity
the literature requires**: the one arm that carries the figure also makes LC11 respond to bars,
gratings and full-field flicker. Nothing was adopted and no default changed.

The principled replacement is a **module that plugs into the brain**: the screens (below) showed
the model's central complex is silent -- no compass, no goal comparison -- while its inputs (wind
DNs, the LH odour signal) and its output (PFL3 -> DNa02 -> legs) work. `flybrain/cx.py`
`CompassSteering` fills exactly that hole: it reads the brain's signals and drives PFL3 by
stimulation; the connectome turns the fly (`--program cx`). Nothing is injected into the body.

The tooling for finding where such functions live is `flybrain/screen.py`: record every cell type
under contrasting conditions, rank by separability with heading / wind controls, ablate or stimulate
a candidate to test it causally. `scripts/screen_odour.py` reproduces the lateral-horn result;
`scripts/screen_steering.py` asks whether any population already carries the odour x wind-side
interaction the program computes.

## RL on top of the brain

`flybrain/env.py` `FlyRoomEnv(batch=B)` is a vectorised environment (PufferLib convention; PufferLib
itself does not build on Windows/py3.13): observations are brain activity (descending-neuron rates, or
the per-glomerulus odour code), actions are walking commands, reward is progress to fruit + tasting.
`scripts/train_decoder.py` runs evolution strategies over a linear decoder. Results so far are negative
and documented: a hand-written klinotaxis policy on the odour code beats chance (93 vs 47 tasted
frames), ES did not find it in 40 generations.

## Use the brain in your own simulation

The connectome model is a control system with one small surface (`docs/CONTROL_SURFACE.md`,
`docs/ARCHITECTURE.md`): the environment supplies physical sensor values, the brain returns named
rates, the body classes (or your own) turn rates into motion.

```python
from flybrain import FlyBrain
from flybrain.body import FlyState, Locomotion

fb = FlyBrain(modules=["antennal_lobe", "mushroom_body", "gustatory", "mechanosensory", "central", "descending", "vnc"])   # modules=None: everything
fb.smell({"DM1": 0.4, "VA2": 0.2}, {"DM1": 0.2, "VA2": 0.1})   # concentration per glomerulus, left / right antenna
fb.wind(0.3, 0.3); fb.taste(0.0)                              # antennal deflection; sugar contact
fb.step(10.0)                                                 # 10 ms of brain
motor = fb.motor()                                            # MotorRates: fwd_dn, turn_L/R, wind_ipsi_L/R, lh_odour, gf, power, ...
pose, legs = FlyState(), Locomotion()
cmd = legs.readout(motor, dt_s=0.01); legs.step(pose, cmd, 0.01, bounds=(-1, 1, -1, 1))
```

`modules` picks the parts of the CNS to simulate (`flybrain/regions.py`: optic, visual_projection,
antennal_lobe, mushroom_body, gustatory, mechanosensory, central, descending, vnc); retained synapses
keep the strength they have in the full model. `FlyBrain(cuda_graphs=True)` replays captured frames,
`fb.step_budget(wall_ms)` fits the brain into a game tick and reports the time dilation, and
`flybrain.async_brain.AsyncFlyBrain` runs it on its own thread so a fixed-tick host never waits on
the GPU. `tests/` covers the surface (`python -m pytest tests -q`).

If you need the brain to do something it does not do, you can add code to it rather than fork it:
`fb.add_hook` runs a named callable around each step, `fb.attach` registers a module that reads
selected cells and writes drive or Poisson forcing between frames (including a small Torch network,
or a whole synthetic spiking sub-brain), `Connectome.extend` adds synthetic cells with negative
bodyIds beside the biological graph, and `LIFParams(surrogate_grad=True)` backpropagates through a
short window so a boundary encoder or motor decoder can be trained against the connectome. All of it
is opt-in, recorded in provenance and checkpoints with a declared `kind`, and inert until used: with
nothing attached the simulation is byte-identical to the model above. See
[Optional extensions](docs/EXTENSIBILITY.md), and
[Hooks, modules, graph extension](docs/CONTROL_SURFACE.md#hooks-modules-graph-extension) for the
shape of the surface.

## Layout

```
flybrain/connectome.py   load + compile the three feather files -> signed CSR (cached in cache/)
flybrain/retina.py       photoreceptor -> hex column -> viewing direction; spectral sensitivities
flybrain/world.py        torch ray tracer: room, table, fruit, 4-channel light, fly-scale textures
flybrain/optic.py        graded optic lobe + photoreceptor contrast stage + interface to the LIF
flybrain/brain.py        whole-CNS LIF (torch sparse, batched)
flybrain/metal.py        Metal kernels for the MPS backend: event scatter, fused LIF update, CSR spmv, optic substep, ray tracer
flybrain/air.py          wind, plumes, bilateral olfaction, Johnston's organ wind sense
flybrain/regions.py      named brain modules, Connectome subsets, path-based paring
flybrain/fly.py          FlyBrain: the control surface (senses in, MotorRates out, step / budget / state)
flybrain/senses.py       vision / smell / wind / taste encoders onto the connectome's sensory neurons
flybrain/motor.py        named readout groups and MotorRates (incl. the lateral-horn odour signal)
flybrain/async_brain.py  the brain on its own thread / CUDA stream for fixed-tick hosts
flybrain/body.py         fly pose (3-D), walking / flight / metabolism: MotorRates -> motion, nothing decided
flybrain/surfaces.py     walkable faces: edges, corners, landings
flybrain/programs.py     hand-designed behaviour programs (anemotaxis, escape gating), opt-in stand-ins for circuits
flybrain/cx.py           CompassSteering: a simulated central-complex stage that drives PFL3 inside the brain
flybrain/screen.py       condition screens, ranking, ablation: which cells carry what
flybrain/interp/         the interpretability toolkit: eight tools that localize a deficit on the shipped weights (never edit them)
  decompose.py           what drives a cell set, per frame, by presynaptic type / transmitter / receptor tier
  trace.py               where along the depth from a sensory population a stimulus is lost
  paths.py               effective k-step signed gains A -> B, and which links are silent (sign 0, never firing)
  lesion.py              check x lesion delta matrices with scatter, and the double dissociations
  atlas.py               what every motor readout does when population X is stimulated
  health.py              per-type operating point of a rollout: silent, at threshold, refractory-limited, E/I, fan-in
  ledger.py              measured per-type responses against the curated expectations (flybrain/data/expected_responses.csv)
  export.py              the Neurome read-only probe export (manifest, tables, SHA-256)
  common.py              shared by all eight: selection grammar, shaped-weight accessor, Result schema, provenance, null helpers
flybrain/brainmap.py     soma projections for the --brain-map panel
flybrain/room_ui.py      dense room console, controls and neural telemetry
flybrain/env.py          vectorised RL environment
scripts/room_demo.py     the interactive demo
scripts/benchmark.py     the benchmark suite (14 sections, JSON for regression diffs);  scripts/probe_*.py  one behaviour each
scripts/audit_nt.py, scripts/cx_wedge.py, scripts/retire_measures.py   the session-9 audits (reports in docs/audits/)
scripts/interp_*.py      one CLI per interpretability tool (record / run on the GPU, analyse on the CPU)
scripts/interp_apply_*.py   the three deficit applications: turning, object, rotation
scripts/cluster_run.py   run a batch of commands on a GPU cluster job manager (config in a git-ignored .cluster.json)
scripts/screen_dns.py    the DN activation screen;  scripts/find_sweet_grns.py  sugar GRNs
scripts/screen_odour.py  the lateral-horn odour screen;  scripts/screen_steering.py  odour x wind steering
scripts/profile_room.py  per-frame profile of the demo loop;  scripts/profile_brain.py  the brain alone
tests/                   control-surface, world and integration tests;  tests/test_interp.py  the interpretability toolkit's CPU suite (65 tests)
docs/NOTES.md            everything learned, session by session, with numbers
docs/ARCHITECTURE.md, docs/CONTROL_SURFACE.md, docs/PERFORMANCE.md   the control surface and its cost
docs/BENCHMARK_BATTERY.md   behavioural assays and how the plain model scores on each
docs/INTERP.md              the interpretability toolkit: contract, the procedure to run when a behaviour fails (section 10), open defects (11)
docs/audits/interp_*.md     one validation record per tool;  docs/audits/deficit_*.md  the turning / object / rotation localizations
docs/audits/receptor_integration.md, docs/audits/receptor_verification.md   the receptor integration's scoring record and the skeptics' verdicts (rounds 1-5)
docs/NT_INTEGRATION.md      receptor-expression data integration: findings, sources, task outline
```

![retina](docs/retina_map.png)
*The two eyes reconstructed from the connectome: 1,466 hex columns with R1-R6 (yellow), R7 (purple),
R8 (green) and dorsal-rim (red) photoreceptors placed by their strongest lamina/medulla partner.*

Data: CC-BY 4.0, https://male-cns.janelia.org. Inspirations: stonkfly, doomfly (nftechie), fly-escape (dzhng).
