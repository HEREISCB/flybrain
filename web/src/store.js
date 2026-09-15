import { useSyncExternalStore } from 'react';

// A tiny shared store: the websocket writes, the three.js scene and the React panels read.
export function createStore(initial) {
  let state = initial;
  const subs = new Set();
  return {
    get: () => state,
    set(patch) { state = { ...state, ...(typeof patch === 'function' ? patch(state) : patch) }; subs.forEach((f) => f(state)); },
    subscribe(f) { subs.add(f); return () => subs.delete(f); },
  };
}

export function useStore(store, select) {
  return useSyncExternalStore(store.subscribe, () => select(store.get()));
}
