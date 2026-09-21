import { useEffect, useRef, useState } from 'react';
import { BorderBeam } from 'border-beam';
import { ThinkingOrb } from 'thinking-orbs';
import { MetalText } from 'metal-fx';
import { useStore } from './store.js';

const TOOLS = [
  { id: 'sugar', label: 'Sugar', swatch: '#f4f1ea', hint: 'Sweet taste neurons fire when the fly touches it' },
  { id: 'bitter', label: 'Bitter drop', swatch: '#f3e3a0', hint: 'Bitter neurons; watch the proboscis stay in' },
  { id: 'apple', label: 'Apple', swatch: '#c83a34', hint: 'Sweet, and smells of apple' },
  { id: 'banana', label: 'Banana', swatch: '#f0cf4a', hint: 'Sweet, strong fruity smell' },
  { id: 'orange', label: 'Orange', swatch: '#f08a2c' },
  { id: 'lime', label: 'Lime', swatch: '#8cc63f' },
  { id: 'grape', label: 'Grape', swatch: '#6a2f7d' },
  { id: 'blueberry', label: 'Blueberry', swatch: '#3b4a8c' },
  { id: 'vinegar', label: 'Vinegar dish', swatch: '#9a5a1a', hint: 'Smell only: flies love vinegar' },
  { id: 'rotten', label: 'Mouldy fruit', swatch: '#5b4a2a', hint: 'Geosmin: the smell of mould' },
  { id: 'fan', label: 'Fan', swatch: '#b9c7d6', hint: 'Blows air at the fly: wind neurons in the antennae' },
  { id: 'loom', label: 'Loom', swatch: '#15171a', hint: 'A ball swings at the fly from where you are looking' },
  { id: 'remove', label: 'Remove', swatch: 'transparent', hint: 'Click something you placed' },
];

const POP_LABELS = { ol_intrinsic: 'optic lobe', visual_projection: 'visual projection', cb_intrinsic: 'central brain',
  descending_neuron: 'descending', vnc_intrinsic: 'nerve cord', vnc_motor: 'motor (legs, wings)', cb_motor: 'motor (head)', vnc_sensory: 'body sensors' };

function Panel({ title, children, className = '', aside }) {
  return (
    <section className={`panel ${className}`}>
      {title && <header><h3>{title}</h3>{aside}</header>}
      {children}
    </section>
  );
}

function Splash({ store }) {
  const connected = useStore(store, (s) => s.connected);
  const scene = useStore(store, (s) => s.scene);
  const state = useStore(store, (s) => s.state);
  const connectFailures = useStore(store, (s) => s.connectFailures);
  if (scene && state) return null;
  const lost = !connected && connectFailures > 3;
  return (
    <div className="splash">
      <div className="splash-card">
        <MetalText font="600 44px 'IBM Plex Sans'" color="#e6e9ee" theme="dark">FlyBrain</MetalText>
        <ThinkingOrb state={lost ? 'searching' : connected ? 'working' : 'connecting'} size={64} theme="dark" />
        <p>{lost ? "Can't reach the simulation. Start FlyBrain, then this page reconnects by itself."
          : connected ? 'Loading 167,106 neurons and the room…' : 'Connecting to the simulation…'}</p>
      </div>
    </div>
  );
}

function TopBar({ store, send }) {
  const s = useStore(store, (x) => x.state);
  const scene = useStore(store, (x) => x.scene);
  const connected = useStore(store, (x) => x.connected);
  const speed = s?.speed ?? 1;
  return (
    <div className="topbar panel">
      <span className={`dot ${connected ? 'on' : ''}`} />
      <strong className="brand">FlyBrain</strong>
      <span className="clock">{s ? `${s.t.toFixed(1).padStart(6, ' ')} s` : '—'}</span>
      <span className="muted">{s ? `${s.ratio.toFixed(2)}× real time` : ''}</span>
      <span className="spacer" />
      <span className="muted small">{scene?.backend}</span>
      <div className="seg">
        {[[0.5, '½×'], [1, '1×'], [0, 'max']].map(([v, l]) => (
          <button key={l} className={speed === v ? 'on' : ''} onClick={() => send({ cmd: 'speed', value: v })}>{l}</button>
        ))}
      </div>
      <button className={s?.paused ? 'on' : ''} onClick={() => send({ cmd: 'pause' })}>{s?.paused ? 'Resume' : 'Pause'}<kbd>space</kbd></button>
    </div>
  );
}

function Tools({ store }) {
  const tool = useStore(store, (s) => s.tool);
  const scene = useStore(store, (s) => s.scene);
  const pick = (id) => store.set({ tool: tool === id ? null : id });
  const active = TOOLS.find((t) => t.id === tool);
  return (
    <Panel title="Put in the room">
      <div className="tools">
        {TOOLS.filter((t) => ['fan', 'loom', 'remove'].includes(t.id) || scene?.kinds?.[t.id]).map((t) => {
          const btn = (
            <button className={`tool ${tool === t.id ? 'on' : ''}`} title={t.hint || t.label} onClick={() => pick(t.id)}>
              <i className={`swatch ${t.id === 'remove' ? 'x' : ''}`} style={{ background: t.swatch }} />{t.label}
            </button>
          );
          return tool === t.id ? <BorderBeam key={t.id} size="sm" colorVariant="ocean" theme="dark">{btn}</BorderBeam> : <span key={t.id}>{btn}</span>;
        })}
      </div>
      <p className="hint">{active ? (active.hint || `Click the table or floor to place a ${active.label.toLowerCase()}`) + ' · Esc to stop' : 'Pick something, then click the table.'}</p>
    </Panel>
  );
}

function Neurons({ store, send }) {
  const scene = useStore(store, (s) => s.scene);
  if (!scene?.presets) return null;
  const labels = { escape: 'Escape jump', flight: 'Fly', backward: 'Walk backwards', steer_left: 'Steer (left)', steer_right: 'Steer (right)',
    sugar_grns: 'Taste sugar', bitter_grns: 'Taste bitter', antenna: 'Tickle antennae', reward: 'Reward (dopamine)', punish: 'Punish (dopamine)' };
  return (
    <Panel title="Stimulate neurons">
      <div className="presets">
        {Object.entries(scene.presets).map(([k, text]) => (
          <button key={k} title={text} onClick={() => { send({ cmd: 'stim', preset: k }); store.set({ flash: performance.now() }); }}>
            {labels[k] || k}{PRESET_KEYS[k] && <kbd>{PRESET_KEYS[k]}</kbd>}
          </button>
        ))}
      </div>
    </Panel>
  );
}

function RoomControls({ store, send }) {
  const s = useStore(store, (x) => x.state); const prog = (s?.behaviour?.program || 'none').split('+');
  const fanSpeed = useStore(store, (x) => x.fanSpeed);
  const [light, setLight] = useState(1);
  useEffect(() => { if (s && Math.abs((s.light ?? 1) - light) > 0.01 && !lightDrag.current) setLight(s.light ?? 1); }, [s?.light]); // eslint-disable-line
  const lightDrag = useRef(false);
  return (
    <Panel title="Room">
      <label className="slider">Lights <input type="range" min="0" max="1.5" step="0.05" value={light}
        onPointerDown={() => { lightDrag.current = true; }} onPointerUp={() => { lightDrag.current = false; }}
        onChange={(e) => { const v = +e.target.value; setLight(v); send({ cmd: 'light', level: v }); }} /><span>{Math.round(light * 100)}%</span></label>
      <label className="slider">Fan <input type="range" min="0.1" max="2" step="0.1" value={fanSpeed}
        onChange={(e) => { const v = +e.target.value; store.set({ fanSpeed: v }); if (s?.fan) send({ cmd: 'fan', x: s.fan.x, y: s.fan.y, speed: v }); }} /><span>{fanSpeed.toFixed(1)} m/s</span></label>
      <div className="toggles">
        <label title="Smell-guided steering: the wind and odour signals the brain carries drive its PFL3 steering neurons (a stand-in for the silent central complex)">
          <input type="checkbox" checked={prog.includes('cx')} onChange={(e) => send({ cmd: 'behaviour', program: setProg(prog, 'cx', e.target.checked) })} />
          Walk upwind on a smell</label>
        <label title="Klinotaxis: the smell difference between the two antennae steers the fly toward the stronger side (a stand-in for the silent central complex)">
          <input type="checkbox" checked={prog.includes('klinotaxis')} onChange={(e) => send({ cmd: 'behaviour', program: setProg(prog, 'klinotaxis', e.target.checked) })} />
          Turn toward smells</label>
        <label title="Escape habituation: the giant-fibre threshold rises with recent activity, so approaching fruit stops triggering jumps">
          <input type="checkbox" checked={!!s?.behaviour?.gating} onChange={(e) => send({ cmd: 'behaviour', gating: e.target.checked })} />
          Calm the escape reflex</label>
      </div>
      <div className="row-buttons">
        <button disabled={!s?.fan} onClick={() => send({ cmd: 'fan_off' })}>Fan off</button>
        <button onClick={() => send({ cmd: 'clear' })}>Clear room</button>
        <button onClick={() => send({ cmd: 'reset' })}>Reset fly<kbd>R</kbd></button>
      </div>
    </Panel>
  );
}

// The Chrome dino game, drawn from the same game the fly is playing: the cactus is where the 3D cactus is,
// the dino is in the air exactly when the fly is. Sprite sheet from Chromium's offline page (BSD licence).
const dinoSprite = new Image(); dinoSprite.src = 'assets/dino/sprite.png';
function DinoScreen({ store }) {
  const on = useStore(store, (x) => !!x.state?.dino);
  const ev = useStore(store, (x) => x.dinoEvent);
  const ref = useRef(null);
  useEffect(() => {
    if (!on) return undefined;
    const g = ref.current.getContext('2d'); g.imageSmoothingEnabled = false;
    const PX = 1450;                                   // pixels per metre: the cactus appears at the right edge
    let raf, ground = 0, last = performance.now(), cx = null;
    const digits = (n, x) => String(Math.min(99999, n)).padStart(5, '0').split('').forEach((c, i) => g.drawImage(dinoSprite, 655 + 10 * +c, 2, 10, 13, x + 11 * i, 8, 10, 13));
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const st = store.get(), s = st.state, d = s?.dino; if (!d || !dinoSprite.complete) return;
      const now = performance.now(), dt = (now - last) / 1000; last = now;
      const rate = s.paused ? 0 : Math.min(1.5, s.ratio || 0), over = d.state === 'over';
      if (!over) ground = (ground + dt * rate * d.speed * PX) % 600;
      g.fillStyle = '#f7f7f7'; g.fillRect(0, 0, 600, 150);
      g.drawImage(dinoSprite, 2 + ground, 54, 600 - ground, 12, 0, 127, 600 - ground, 12);
      g.drawImage(dinoSprite, 2, 54, ground, 12, 600 - ground, 127, ground, 12);
      g.drawImage(dinoSprite, 86, 2, 46, 14, 420 - ground / 4, 30, 46, 14);
      if (d.along != null) cx = d.along - (now - (st.stateAt || now)) / 1000 * rate * d.speed;
      else if (cx != null && !over) cx -= dt * rate * d.speed;          // scored: it slides on past, like the real game
      if (cx != null && cx * PX < -90) cx = null;
      if (cx != null) g.drawImage(dinoSprite, 228, 2, 17, 35, 64 + cx * PX, 105, 17, 35);
      const air = s.fly.airborne, frame = over ? 220 : air ? 0 : (Math.floor(s.t * 10) % 2 ? 88 : 132);
      g.drawImage(dinoSprite, 848 + frame, 2, 44, 47, 50, 93 - (air ? 90 * (1 - Math.exp(-Math.max(d.fly_h, 0.003) / 0.004)) : 0), 44, 47);   // any hop lifts the dino clear over the cactus: airborne = cleared, the game's rule
      digits(d.score, 540);
      if (d.mode !== 'train') { g.globalAlpha = 0.6; g.drawImage(dinoSprite, 755, 2, 20, 13, 450, 8, 20, 13); digits(Math.max(d.best, d.score), 475); g.globalAlpha = 1; }
      // reward and punishment, loud: a running tally, and the last one floats up from the dino
      const p = d.pilot, wins = p ? p.history.reduce((a, b) => a + b, 0) : d.score, e = st.dinoEvent;
      g.font = '700 13px "IBM Plex Mono", monospace'; g.textAlign = 'left';
      if (p) { g.fillStyle = '#1f9d55'; g.fillText(`REWARD +${wins * p.reward}`, 170, 19); g.fillStyle = '#d64545'; g.fillText(`PUNISHMENT -${(p.history.length - wins + (d.falses || 0)) * p.punish}`, 290, 19); }
      const age = e ? (now - e.at) / 1000 : 9;
      if (age < 1.2) {
        const good = e.dino === 'clear';
        g.globalAlpha = Math.min(1, 2.4 - 2 * age); g.fillStyle = good ? '#1f9d55' : '#d64545'; g.font = '700 22px "IBM Plex Mono", monospace';
        g.fillText(good ? `+${p ? p.reward : 1} REWARD` : e.dino === 'false' ? `-${p ? p.punish : 1} JUMPED AT NOTHING` : `-${p ? p.punish : 1} PUNISHMENT`, 150, 84 - 30 * age);
        g.globalAlpha = 1;
      }
      if (over) { g.drawImage(dinoSprite, 655, 15, 191, 11, 204, 45, 191, 11); g.drawImage(dinoSprite, 2, 2, 36, 32, 282, 70, 36, 32); }
    };
    draw();
    return () => cancelAnimationFrame(raf);
  }, [on]);
  if (!on) return null;
  const kind = ev ? (ev.dino === 'clear' ? 'clear' : 'hit') : '';
  return (
    <>
      {ev && ['clear', 'hit', 'false'].includes(ev.dino) && <div key={ev.at} className={`pulse ${kind}`} />}
      <canvas ref={ref} className="dino-screen" width="600" height="150" aria-label="The same game as the Chrome dino game" />
    </>
  );
}

function DinoPanel({ store, send }) {
  const d = useStore(store, (x) => x.state?.dino);
  const flies = useStore(store, (x) => x.state?.flies) || [];
  const ev = useStore(store, (x) => x.dinoEvent);
  const [, tick] = useState(0);
  const [o, setO] = useState({ inputs: 'loom', types: '', reward: 1, punish: 1, speed_min: 0.45, speed_max: 1.2, load: '', name: 'my-fly' });
  const set = (k) => (e) => setO({ ...o, [k]: e.target.value });
  useEffect(() => { if (!ev) return undefined; const t = setTimeout(() => tick((x) => x + 1), 800); return () => clearTimeout(t); }, [ev]);
  const recent = ev && performance.now() - ev.at < 700 ? (ev.dino === 'false' ? 'hit' : ev.dino) : '';
  const words = { wait: 'next cactus coming', cactus: 'cactus!', over: 'game over', lap: 'back to the start' };
  const p = d?.pilot, train = d?.mode === 'train';
  const last = p ? p.history.slice(-20) : [];
  const opts = () => ({ inputs: o.inputs === 'custom' ? o.types : o.inputs, reward: +o.reward, punish: +o.punish, speed_min: +o.speed_min, speed_max: +o.speed_max });
  const wmax = p ? Math.max(0.01, ...p.top.map((t) => Math.abs(t[1]))) : 1;
  return (
    <Panel title="Training ground" className={`dino ${recent}`} aside={<span className="muted small">{!d ? 'dino game' : train ? 'practice: learning' : p ? 'trained fly plays' : 'reflex only'}</span>}>
      {d ? (
        <>
          <div className="dino-score"><span className="big">{d.score}</span>
            <span className="muted small">{train ? `cleared · ${p.cacti} cacti seen` : `best ${d.best} · round ${d.round}`}</span></div>
          <div className="muted small">{words[d.state]} · {(d.speed * 100).toFixed(0)} cm/s</div>
          {p && (
            <>
              <div className="ticks" title="Each cactus: green = cleared (reward), red = hit (punishment)">
                {p.history.map((h, i) => <i key={i} className={h ? 'ok' : 'bad'} />)}</div>
              <div className="muted small">{last.length ? `${Math.round(100 * last.reduce((a, b) => a + b, 0) / last.length)}% of the last ${last.length} cleared` : 'no cactus yet: an untrained fly never jumps'}</div>
              <div className="muted small" style={{ marginTop: 6 }}>listening most to</div>
              {p.top.map(([n, w]) => (
                <div className="weight" key={n}><span>{n}</span><b className={w < 0 ? 'neg' : ''} style={{ width: `${60 * Math.abs(w) / wmax}%` }} /></div>))}
            </>
          )}
        </>
      ) : (
        <>
          <p className="hint" style={{ margin: '0 0 8px' }}>Cacti come at the fly. Play with its built-in escape reflex, or train a fly: a readout of its brain learns when to jump, rewarded for every cactus cleared and punished for every hit. The brain itself is never changed.</p>
          <details className="opts"><summary>Training options</summary>
            <label>Listens to <select value={o.inputs} onChange={set('inputs')}>
              <option value="loom">loom detectors + escape neurons</option><option value="gf">giant fibre only</option>
              <option value="visual">all lobula columnar cells</option><option value="custom">my own cell types</option></select></label>
            {o.inputs === 'custom' && <label>Cell types <input type="text" placeholder="LC4, LPLC2, DNp01" value={o.types} onChange={set('types')} /></label>}
            <label>Reward for a clear <input type="number" step="0.5" min="0" value={o.reward} onChange={set('reward')} /></label>
            <label>Punishment for a hit <input type="number" step="0.5" min="0" value={o.punish} onChange={set('punish')} /></label>
            <label>Cactus speed (m/s) <span><input type="number" step="0.05" min="0.1" value={o.speed_min} onChange={set('speed_min')} /> to <input type="number" step="0.05" min="0.15" value={o.speed_max} onChange={set('speed_max')} /></span></label>
          </details>
        </>
      )}
      <div className="row-buttons">
        {!d && <button onClick={() => send({ cmd: 'dino', on: true })}>Play reflex<kbd>G</kbd></button>}
        {!d && <button onClick={() => send({ cmd: 'dino', on: true, mode: 'train', ...opts() })}>Train a fly</button>}
        {d && p && <button onClick={() => send({ cmd: 'dino_mode', mode: train ? 'play' : 'train' })}>{train ? 'Test in the real game' : 'Back to practice'}</button>}
        {d && <button className="on" onClick={() => send({ cmd: 'dino', on: false })}>Stop<kbd>G</kbd></button>}
      </div>
      {d && p && (
        <div className="row-buttons"><input type="text" className="name" value={o.name} onChange={set('name')} aria-label="Name of this fly" />
          <button onClick={() => send({ cmd: 'dino_save', name: o.name })}>Save fly</button></div>)}
      {!d && flies.length > 0 && (
        <div className="row-buttons"><select value={o.load || flies[0]} onChange={set('load')} aria-label="Saved fly">{flies.map((f) => <option key={f}>{f}</option>)}</select>
          <button onClick={() => send({ cmd: 'dino', on: true, load: o.load || flies[0] })}>Play</button>
          <button onClick={() => send({ cmd: 'dino', on: true, mode: 'train', load: o.load || flies[0], ...opts() })}>Keep training</button></div>)}
    </Panel>
  );
}

function Meter({ label, value, max, unit, digits = 1 }) {
  const frac = Math.max(0, Math.min(1, value / max));
  return (
    <div className="meter">
      <span className="name">{label}</span><span className="val">{value.toFixed(digits)} {unit}</span>
      <span className="bar"><i style={{ transform: `scaleX(${frac})` }} /></span>
    </div>
  );
}

function FlyPanel({ store }) {
  const s = useStore(store, (x) => x.state);
  if (!s) return null;
  const f = s.fly;
  const walking = !f.airborne && Math.abs(f.speed) > 0.0008;
  const flags = [['walking', walking], ['flying', f.airborne], ['tasting sugar', f.tasting > 0], ['bitter', f.bitter > 0], ['feeding', f.feeding]];
  return (
    <Panel title="The fly">
      <div className="flags">{flags.map(([n, on]) => <span key={n} className={`flag ${on ? 'on' : ''}`}>{n}</span>)}</div>
      <Meter label="energy (eats when hungry)" value={(f.energy ?? 0) * 100} max={100} unit="%" digits={0} />
      <Meter label="walking speed" value={Math.abs(f.speed) * 1000} max={20} unit="mm/s" />
      <Meter label="proboscis (MN9)" value={f.proboscis} max={10} unit="Hz" />
      <Meter label="giant fibre" value={s.flight?.gf ?? 0} max={100} unit="Hz" digits={0} />
      <Meter label="wing power" value={s.flight?.power ?? 0} max={150} unit="Hz" digits={0} />
      <div className="kv">
        <b>nearest</b><span>{f.nearest?.[0] ? `${f.nearest[0]} · ${Math.max(0, f.nearest[1] * 100).toFixed(1)} cm` : '—'}</span>
        <b>wind</b><span>{s.wind.speed.toFixed(1)} m/s{s.fan ? ' (fan)' : ''}</span>
        <b>heading</b><span>{Math.round(((f.heading % 360) + 360) % 360)}°</span>
        <b>meals eaten</b><span>{f.meals ?? 0}</span>
      </div>
    </Panel>
  );
}

function Populations({ store }) {
  const s = useStore(store, (x) => x.state);
  if (!s) return null;
  return (
    <Panel title="Brain regions" aside={<span className="muted small">mean Hz</span>}>
      {Object.entries(s.rates).map(([k, v]) => (
        <Meter key={k} label={POP_LABELS[k] || k} value={v} max={k === 'ol_intrinsic' ? 30 : 8} unit={k === 'ol_intrinsic' ? '%' : 'Hz'} digits={2} />
      ))}
    </Panel>
  );
}

function Spikes({ store }) {
  const spikes = useStore(store, (x) => x.spikes);
  const ref = useRef(null);
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const dpr = window.devicePixelRatio || 1; const w = c.clientWidth, h = c.clientHeight;
    if (c.width !== w * dpr) { c.width = w * dpr; c.height = h * dpr; }
    const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    if (spikes.length < 2) return;
    const max = Math.max(60, ...spikes);
    g.beginPath(); g.strokeStyle = '#9fd3a4'; g.lineWidth = 1.2;
    spikes.forEach((v, i) => { const x = (i / (spikes.length - 1)) * w, y = h - (v / max) * (h - 4) - 2; if (i) g.lineTo(x, y); else g.moveTo(x, y); });
    g.stroke();
  }, [spikes]);
  return (
    <Panel title="Spikes per step" aside={<span className="big">{spikes.at(-1)?.toFixed(0) ?? 0}</span>}>
      <canvas ref={ref} className="spikes" />
    </Panel>
  );
}

const REGION_COLORS = ['#3d5f8a', '#5d4a80', '#4a6b5c', '#8a5f3d', '#8a4444', '#77773a'];
const REGION_NAMES = ['optic lobe', 'central brain', 'nerve cord', 'descending', 'motor', 'sensory'];

const PRESET_KEYS = { escape: 'F', flight: 'W', backward: 'B', steer_left: 'Q', steer_right: 'E', sugar_grns: 'S', bitter_grns: 'X', antenna: 'T' };

function BrainPanel({ store, brain }) {
  const host = useRef(null);
  const big = useStore(store, (x) => x.brainBig);
  const sparksOn = useStore(store, (x) => x.sparks);
  const flash = useStore(store, (x) => x.flash);
  const pathway = useStore(store, (x) => x.pathway);
  const top = useStore(store, (x) => x.top);
  const [stats, setStats] = useState({ count: 0, lit: 0 });
  const [, tick] = useState(0);
  useEffect(() => { brain.mount(host.current); return brain.onStats(setStats); }, [brain]);
  useEffect(() => { if (!flash) return undefined; const t = setTimeout(() => tick((x) => x + 1), 1600); return () => clearTimeout(t); }, [flash]);
  const pulsing = !!flash && performance.now() - flash < 1500;
  const ev = useStore(store, (x) => x.dinoEvent);
  useEffect(() => { if (!ev) return undefined; const t = setTimeout(() => tick((x) => x + 1), 800); return () => clearTimeout(t); }, [ev]);
  const grade = ev && performance.now() - ev.at < 700 ? ev.dino : '';
  return (
    <>
      <section className={`panel brain ${big ? 'big' : ''} ${grade}`}>
        <header><span className="hd"><h3>Brain</h3><span className="muted small">{stats.count ? `${(stats.lit / 1000).toFixed(0)}k of ${(stats.count / 1000).toFixed(0)}k firing` : 'loading'}</span></span>
          <span className="brain-buttons">
            {['top', 'side', 'front'].map((v) => <button key={v} className="mini" onClick={() => brain.view(v)}>{v}</button>)}
            <button className={`mini ${sparksOn ? 'on' : ''}`} title="Flash every neuron the moment it fires; the steady glow is dimmed" onClick={() => { store.set({ sparks: !sparksOn }); brain.setSparksMode(!sparksOn); }}>sparks</button>
            <button className="mini" onClick={() => store.set({ brainBig: !big })}>{big ? 'shrink' : 'split'}<kbd>N</kbd></button>
          </span></header>
        <div ref={host} className="brain-host" />
        <div className="legend">{REGION_NAMES.map((n, i) => <span key={n}><i style={{ background: REGION_COLORS[i] }} />{n}</span>)}</div>
        {pulsing && <BorderBeam size="pulse-inner" colorVariant="sunset" theme="dark" className="beam-overlay"><div className="beam-fill" /></BorderBeam>}
      </section>
      <Panel title="What lit up" aside={pathway && <span className="muted small">last stimulation</span>}>
        {pathway ? (
          <div className="pathway">
            <p><b>{pathway.text}</b></p>
            <p><i className="sw stim" />{pathway.stimulated.toLocaleString()} neurons stimulated <i className="sw down" />{pathway.downstream.toLocaleString()} receive their synapses</p>
            {pathway.shown === 0 && <p className="muted">These are sensory neurons: their cell bodies sit outside the brain, so only their targets light up.</p>}
            <p className="muted">Main targets: {pathway.targets.join(', ')}</p>
          </div>
        ) : <p className="muted">Press a button under "Stimulate neurons": the stimulated cells turn cyan and everything they connect to turns amber.</p>}
        {top && top.length > 0 && (
          <div className="top">
            <div className="muted small" style={{ marginBottom: 4 }}>Most active cell types right now</div>
            {top.map(([name, v, n]) => <div className="meter" key={name}><span className="name">{name} <span className="muted">×{n}</span></span><span className="val">{(v * 40).toFixed(0)} Hz</span><span className="bar"><i style={{ transform: `scaleX(${Math.min(1, v)})` }} /></span></div>)}
          </div>
        )}
      </Panel>
    </>
  );
}

function ViewBar({ store }) {
  const view = useStore(store, (x) => x.view);
  const flyScale = useStore(store, (x) => x.flyScale);
  return (
    <div className="viewbar panel">
      {[['follow', 'Follow', 'C'], ['eye', "Fly's view", 'V'], ['free', 'Room', 'H']].map(([v, l, k]) => (
        <button key={v} className={view === v ? 'on' : ''} onClick={() => store.set({ view: v })}>{l}<kbd>{k}</kbd></button>
      ))}
      <label className="slider compact">Fly size <input type="range" min="1" max="8" step="0.5" value={flyScale}
        onChange={(e) => store.set({ flyScale: +e.target.value })} /><span>{flyScale}×</span></label>
    </div>
  );
}

function Toasts({ store }) {
  const toasts = useStore(store, (x) => x.toasts);
  useEffect(() => {
    if (!toasts.length) return undefined;
    const t = setTimeout(() => store.set((s) => ({ toasts: s.toasts.slice(1) })), 2600);
    return () => clearTimeout(t);
  }, [toasts, store]);
  return <div className="toasts">{toasts.map((t) => <div key={t.id} className="toast">{t.text}</div>)}</div>;
}

const setProg = (prog, part, on) => { const parts = prog.filter((x) => x !== part); if (on) parts.push(part); return ['cx', 'klinotaxis'].filter((x) => parts.includes(x)).join('+') || 'none'; };

export function App({ store, send, brain }) {
  const big = useStore(store, (x) => x.brainBig);
  return (
    <div className={big ? 'split' : ''}>
      <TopBar store={store} send={send} />
      <aside className="col left">
        <DinoPanel store={store} send={send} />
        <Tools store={store} />
        <Neurons store={store} send={send} />
        <RoomControls store={store} send={send} />
      </aside>
      <aside className="col right">
        <FlyPanel store={store} />
        <BrainPanel store={store} brain={brain} />
        <Spikes store={store} />
        <Populations store={store} />
      </aside>
      <DinoScreen store={store} />
      <ViewBar store={store} />
      <Toasts store={store} />
      <Splash store={store} />
    </div>
  );
}
