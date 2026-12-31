// "Tell me when it's done": once the queue empties while Atelier isn't the window in front,
// show a Windows notification and play a short chime. One notification per batch, not per image.
import { store, on } from "./store.js";

const FINISHED = new Set(["done", "error", "interrupted", "lost"]);
let batch = { done: 0, failed: 0, videos: 0, models: 0, started: 0 };
const seen = new Set();

function chime() {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const notes = [[659.25, 0], [880, 0.12]];          // E5 then A5, soft
    for (const [freq, at] of notes) {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = "sine"; o.frequency.value = freq;
      g.gain.setValueAtTime(0.0001, ctx.currentTime + at);
      g.gain.exponentialRampToValueAtTime(0.18, ctx.currentTime + at + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + at + 0.6);
      o.connect(g).connect(ctx.destination);
      o.start(ctx.currentTime + at); o.stop(ctx.currentTime + at + 0.65);
    }
    setTimeout(() => ctx.close().catch(() => {}), 1200);
  } catch { /* no audio device */ }
}

function busy() {
  for (const j of store.jobs?.values() || []) if (!FINISHED.has(j.state)) return true;
  return false;
}

function announce() {
  const { done, failed, videos, models } = batch;
  batch = { done: 0, failed: 0, videos: 0, models: 0, started: 0 };
  if (!store.settings?.notify_done || (!document.hidden && document.hasFocus())) return;
  const images = done - videos - models;
  const parts = [videos ? `${videos} video${videos === 1 ? "" : "s"}` : null,
    models ? `${models} 3D model${models === 1 ? "" : "s"}` : null, images > 0 ? `${images} image${images === 1 ? "" : "s"}` : null].filter(Boolean);
  const title = failed && !done ? "Atelier: it didn't work" : "Atelier: done";
  const body = [parts.length ? `${parts.join(" and ")} ready.` : null, failed ? `${failed} failed.` : null].filter(Boolean).join(" ");
  chime();
  if ("Notification" in window && Notification.permission === "granted") {
    const n = new Notification(title, { body, tag: "atelier-done", icon: "/img/favicon.svg" });
    n.onclick = () => { window.focus(); n.close(); };
  }
}

export function startNotifier() {
  on("job", (j) => {
    if (!FINISHED.has(j.state) || seen.has(j.id)) return;
    seen.add(j.id);
    if (j.state === "done") { batch.done++; if (j.summary?.video) batch.videos++; else if (j.summary?.model3d) batch.models++; }
    else if (j.state === "error") batch.failed++;
    else return;
    setTimeout(() => { if (!busy() && (batch.done || batch.failed)) announce(); }, 400);
  });
}
