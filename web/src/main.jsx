import { createRoot } from 'react-dom/client';
import '@fontsource/ibm-plex-sans/400.css';
import '@fontsource/ibm-plex-sans/500.css';
import '@fontsource/ibm-plex-sans/600.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import './styles.css';
import { createStore } from './store.js';
import { connect } from './net.js';
import { createScene } from './scene.js';
import { createBrain } from './brain.js';
import { App } from './ui.jsx';

const store = createStore({ connected: false, connectFailures: 0, scene: null, state: null, toasts: [], spikes: [],
  tool: null, view: 'follow', flyScale: 3, fanSpeed: 0.8, flash: 0, pathway: null, top: null, brainBig: false, sparks: true, dinoEvent: null });
const brain = createBrain();
let world = null;
const send = connect(store, {
  onScene: (m) => world?.onScene(m),
  onSomata: (xyz) => brain.setSomata(xyz),
  onActivity: (a) => brain.setActivity(a),
  onRegions: (r) => brain.setRegions(r),
  onPathway: (s, d) => brain.highlight(s, d),
  onEdges: (e) => brain.edges(e),
  onSpikes: (s) => brain.sparks(s),
});
world = createScene(document.getElementById('scene'), store, send);
if (store.get().scene) world.onScene(store.get().scene);
window.flybrain = { store, send, world };

const stim = (preset) => () => { send({ cmd: 'stim', preset }); store.set({ flash: performance.now() }); };
const keys = { ' ': () => send({ cmd: 'pause' }), r: () => send({ cmd: 'reset' }), l: () => store.set({ tool: 'loom' }),
  f: stim('escape'), w: stim('flight'), b: stim('backward'), q: stim('steer_left'), e: stim('steer_right'),
  s: stim('sugar_grns'), x: stim('bitter_grns'), t: stim('antenna'), n: () => store.set((st) => ({ brainBig: !st.brainBig })),
  c: () => store.set({ view: 'follow' }), v: () => store.set({ view: 'eye' }), h: () => store.set({ view: 'free' }),
  g: () => send({ cmd: 'dino', on: !store.get().state?.dino }),
  escape: () => store.set({ tool: null }) };
window.addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLInputElement || e.metaKey || e.ctrlKey) return;
  const k = keys[e.key.toLowerCase()];
  if (k) { e.preventDefault(); k(); }
});

createRoot(document.getElementById('ui')).render(<App store={store} send={send} brain={brain} />);
