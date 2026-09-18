// Websocket client for scripts/serve.py: JSON "scene" once, JSON "state" ~30/s, binary somata (0x01) once and
// binary activity (0x02) ~10/s. Commands go back as {"cmd": ...}.
export function connect(store, { onScene, onSomata, onActivity, onRegions, onPathway, onEdges, onSpikes }) {
  let ws = null;
  let attempts = 0;
  const open = () => {
    const port = Number(location.port || 8765) + 1;
    ws = new WebSocket(`ws://${location.hostname || 'localhost'}:${port}`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => { attempts = 0; store.set({ connected: true }); };
    ws.onclose = () => {
      attempts += 1;
      store.set({ connected: false, connectFailures: attempts });
      setTimeout(open, Math.min(4000, 800 * attempts));
    };
    ws.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        const u8 = new Uint8Array(ev.data);
        if (u8[0] === 1) {
          const n = new DataView(ev.data).getUint32(1, true);
          onSomata(new Float32Array(ev.data.slice(5), 0, n * 3));
        } else if (u8[0] === 2) onActivity(u8.subarray(1));
        else if (u8[0] === 3) {
          const dv = new DataView(ev.data); const ns = dv.getUint32(1, true), nd = dv.getUint32(5, true);
          onPathway(new Uint32Array(ev.data.slice(9, 9 + ns * 4)), new Uint32Array(ev.data.slice(9 + ns * 4, 9 + (ns + nd) * 4)));
        } else if (u8[0] === 4) onRegions(u8.subarray(1));
        else if (u8[0] === 5) onSpikes(new Uint32Array(ev.data.slice(1)));
        else if (u8[0] === 6) onEdges(new Uint32Array(ev.data.slice(1)));
        return;
      }
      const msg = JSON.parse(ev.data);
      if (msg.type === 'scene') { store.set({ scene: msg }); onScene(msg); }
      else if (msg.type === 'state') {
        const s = store.get();
        let pathway = s.pathway, dino = s.dinoEvent; const plain = [];
        for (const e of msg.events || []) {
          if (e.startsWith('{')) { const p = JSON.parse(e); if (p.pathway) { pathway = { ...p, at: Date.now() }; plain.push(p.text); continue; } if (p.dino) { dino = { ...p, at: performance.now() }; continue; } }
          plain.push(e);
        }
        const toasts = plain.length ? [...s.toasts, ...plain.map((text) => ({ text, id: Math.random() }))].slice(-4) : s.toasts;
        const spikes = [...s.spikes, msg.spikes].slice(-240);
        store.set({ state: msg, stateAt: performance.now(), toasts, spikes, pathway, dinoEvent: dino, top: msg.top || s.top });
      }
    };
  };
  open();
  return (cmd) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(cmd)); };
}
