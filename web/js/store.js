// Shared live state, fed by the server's event stream.
const listeners = new Map();

export const store = {
  comfy: { online: false },
  supervisor: { state: "stopped" },
  queue: { running: 0, pending: 0 },
  stats: {},
  jobs: new Map(),
  downloads: new Map(),
  counts: {},
  secrets: {},
  settings: {},
  app: {},
  connected: false,
};

export function on(kind, fn) {
  if (!listeners.has(kind)) listeners.set(kind, new Set());
  listeners.get(kind).add(fn);
  return () => listeners.get(kind).delete(fn);
}

export function emit(kind, data) {
  (listeners.get(kind) || []).forEach((fn) => { try { fn(data); } catch (e) { console.error(e); } });
  (listeners.get("*") || []).forEach((fn) => { try { fn(kind, data); } catch (e) { console.error(e); } });
}

function applySnapshot(s) {
  Object.assign(store, { comfy: s.comfy, supervisor: s.supervisor, queue: s.queue, counts: s.counts,
                         secrets: s.secrets, settings: s.settings, app: s.app });
  store.jobs = new Map((s.jobs || []).map((j) => [j.id, j]));
  store.ready = true;
  store.downloads = new Map((s.downloads || []).map((d) => [d.id, d]));
}

let source = null;
export function connect() {
  if (source) source.close();
  source = new EventSource("/api/events");
  const handlers = {
    hello: (d) => { applySnapshot(d); store.connected = true; emit("snapshot", d); },
    comfy: (d) => { store.comfy = d; if (d.supervisor) store.supervisor = d.supervisor; },
    supervisor: (d) => { store.supervisor = d; },
    queue: (d) => { store.queue = d; },
    stats: (d) => { store.stats = d; Object.assign(store.comfy, d); },
    job: (d) => { store.jobs.set(d.id, d); },
    download: (d) => { store.downloads.set(d.id, d); },
    download_removed: (d) => { store.downloads.delete(d.id); },
    downloads_cleared: () => { for (const [k, v] of store.downloads) if (["done", "duplicate", "error", "cancelled"].includes(v.state)) store.downloads.delete(k); },
  };
  const kinds = ["hello", "comfy", "supervisor", "queue", "stats", "job", "job_outputs", "preview", "download",
                 "download_removed", "downloads_cleared", "models_changed", "addons", "texture", "hash", "hash_done", "toast", "settings",
                 "gallery_removed", "gallery_added", "describe", "video_done", "model3d_done", "update", "prompt_inbox", "studio", "materials"];
  for (const k of kinds) {
    source.addEventListener(k, (ev) => {
      let data = null;
      try { data = JSON.parse(ev.data); } catch { return; }
      handlers[k]?.(data);
      emit(k, data);
    });
  }
  source.onerror = () => { store.connected = false; emit("disconnected"); };
  source.onopen = () => { store.connected = true; emit("connected"); };
}
