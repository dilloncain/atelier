// Boot: live connection, router, top bar.
import { $, $$, h, icon, fmtBytes, clear } from "./dom.js";
import { api } from "./api.js";
import { store, on, emit, connect } from "./store.js";
import { toast, popover, closePopover, confirmDialog, errorToast } from "./ui.js";
import { startNotifier } from "./notify.js";
import { openInCreate, quitAtelier } from "./shared.js";

const VIEWS = {
  create: () => import("./views/create.js"),
  describe: () => import("./views/describe.js"),
  t2v: () => import("./views/video.js"),
  i2v: () => import("./views/video.js"),
  studio: () => import("./views/studio.js"),
  texture: () => import("./views/texture.js"),
  materials: () => import("./views/materials.js"),
  model3d: () => import("./views/model3d.js"),
  library: () => import("./views/library.js"),
  gallery: () => import("./views/gallery.js"),
  krita: () => import("./views/krita.js"),
  system: () => import("./views/system.js"),
  settings: () => import("./views/settings.js"),
};

const TITLES = { create: "Create", studio: "Studio", t2v: "Text to video", i2v: "Image to video", texture: "Texture", materials: "Materials", model3d: "Image to 3D", describe: "Image to prompt", library: "Library", gallery: "Gallery", krita: "Krita", system: "System", settings: "Settings" };

let current = null; // {name, view}

async function route() {
  const hash = location.hash.replace(/^#\/?/, "");
  const [name, ...rest] = hash.split("/");
  const viewName = VIEWS[name] ? name : "create";
  $$("[data-route]").forEach((a) => a.dataset.route.split(" ").includes(viewName) ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  if (current && current.name === viewName) { current.view.route?.(rest); return; }
  current?.view.unmount?.();
  const root = $("#view");
  clear(root);
  const mod = await VIEWS[viewName]();
  const view = mod.mount(root, rest, viewName);
  current = { name: viewName, view };
  document.title = `${TITLES[viewName] || viewName} · Atelier`;
}

// ---------- status capsule ----------
function statusLabel() {
  const s = store.supervisor?.state;
  const c = store.comfy;
  if (!store.connected) return ["off", "Atelier offline"];
  if (s === "starting") return ["busy", "ComfyUI starting…"];
  if (s === "stopping") return ["busy", "Stopping…"];
  if (s === "crashed" && !c.online) return ["off", "ComfyUI stopped"];
  if (!c.online) return ["off", "ComfyUI offline"];
  const busy = (store.queue.running || 0) + (store.queue.pending || 0);
  if (busy) return ["busy", `Generating · ${busy} in queue`.replace(" · 1 in queue", "")];
  return ["on", "ComfyUI ready"];
}

function renderStatus() {
  if (!$("#status-dot")) return;              // Atelier was closed from this page
  const [cls, text] = statusLabel();
  $("#status-dot").className = `dot ${cls}`;
  $("#status-text").textContent = text;
  const total = store.comfy.vram_total, free = store.comfy.vram_free;
  const bar = $("#status-vram");
  if (total && store.comfy.online) {
    bar.classList.remove("hidden");
    bar.firstChild.style.width = `${Math.round(100 * (1 - free / total))}%`;
    bar.title = `VRAM ${fmtBytes(total - free)} of ${fmtBytes(total)}`;
  } else bar.classList.add("hidden");
}

async function comfyAction(path, body = {}) {
  try {
    const res = await api.post(path, body);
    if (res?.message) toast(res.message, "success");
  } catch (e) {
    if (e.code === "confirm_external") {
      const ok = await confirmDialog("ComfyUI was started elsewhere",
        "This ComfyUI wasn't started by Atelier (for example from start_comfyui.bat). Stop it and let Atelier manage it from now on? Anything it's generating will be cancelled.",
        { confirm: "Stop it", danger: true });
      if (ok) return comfyAction(path, { force: true });
    } else errorToast(e);
  }
}

function openStatusMenu(anchor) {
  const s = store.supervisor || {};
  const c = store.comfy || {};
  const running = c.online;
  const content = h("div", { style: { width: "300px" } },
    h("div", { class: "row", style: { padding: "4px 4px 10px" } },
      h("span", { class: `dot ${statusLabel()[0]}` }),
      h("strong", {}, statusLabel()[1])),
    running ? h("dl", { class: "kv", style: { padding: "0 4px 10px" } },
      h("dt", {}, "GPU"), h("dd", {}, c.gpu || "–"),
      h("dt", {}, "VRAM used"), h("dd", {}, c.vram_total ? `${fmtBytes(c.vram_total - c.vram_free)} of ${fmtBytes(c.vram_total)}` : "–"),
      h("dt", {}, "Managed by"), h("dd", {}, s.managed ? "Atelier" : (s.state === "external" ? "started outside Atelier" : "–")),
      h("dt", {}, "Queue"), h("dd", {}, `${store.queue.running || 0} running, ${store.queue.pending || 0} waiting`)) : null,
    s.message ? h("p", { class: "muted", style: { margin: "0 4px 10px", fontSize: "12.5px" } }, s.message) : null,
    h("div", { class: "menu-sep" }),
    !running ? menuBtn("play", "Start ComfyUI", () => comfyAction("/api/comfy/start")) : null,
    running ? menuBtn("rotate-cw", "Restart ComfyUI", () => comfyAction("/api/comfy/restart")) : null,
    running ? menuBtn("zap", "Free VRAM (unload models)", () => comfyAction("/api/comfy/free")) : null,
    running && (store.queue.running || store.queue.pending) ? menuBtn("ban", "Stop all generations", () => comfyAction("/api/jobs/cancel-all")) : null,
    running ? menuBtn("square", "Stop ComfyUI", () => comfyAction("/api/comfy/stop")) : null,
    h("div", { class: "menu-sep" }),
    menuBtn("external-link", "Open ComfyUI's own editor", () => window.open(c.url || "http://127.0.0.1:8188", "_blank")),
    menuBtn("activity", "System & logs", () => { location.hash = "#/system"; }),
    store.connected ? h("div", { class: "menu-sep" }) : null,
    store.connected ? menuBtn("power", "Quit Atelier", quitAtelier) : null);
  popover(anchor, content, { align: "end" });
}

function menuBtn(ico, label, run) {
  return h("button", { class: "menu-item", type: "button", onclick: () => { closePopover(); run(); } }, icon(ico), label);
}

// ---------- updates ----------
function showUpdate(u) {
  const pill = $("#update-pill");
  if (!pill) return;
  pill.classList.toggle("hidden", !(u && u.available) || u.restarting);
  if (u && u.available) { pill.lastChild.textContent = `Update ${u.latest.version}`; pill.title = `Atelier ${u.latest.version} is available`; }
  if (u && u.restarting) {
    document.body.append(h("div", { class: "restart-veil" }, h("div", {}, h("h2", {}, u.message || "Restarting…"), h("p", {}, "This page reloads by itself in a moment."))));
    const wait = () => setTimeout(async () => {
      try { const r = await fetch("/api/health"); if (r.ok) { const j = await r.json(); if (j.version === (u.target || u.latest?.version)) return location.reload(); } } catch { /* still restarting */ }
      wait();
    }, 1500);
    setTimeout(wait, 2500);
  }
}

// ---------- prompts sent by other programs (POST /api/prompt/send) ----------
function receivePrompt(item) {
  const prompt = { positive: item.positive, negative: item.negative, append: item.append };
  if (item.target === "create") openInCreate({ prompt });
  else if (item.target === "texture") {
    store.pendingTexturePrompt = prompt;
    if (location.hash.startsWith("#/texture")) emit("texture:prompt", prompt); else location.hash = "#/texture";
  } else {
    store.pendingVideoPrompt = prompt;
    const want = `#/${item.target}`;
    if (location.hash.startsWith(want)) emit("video:prompt", prompt); else location.hash = want;
  }
  try { window.focus(); } catch { /* not allowed */ }
  toast(`Prompt received${item.from ? ` from ${item.from}` : ""}. Check it, then generate.`, "success");
}

// ---------- boot ----------
function boot() {
  $("#settings-link").append(icon("settings"));
  $("#update-pill").prepend(icon("download"));
  $("#status-capsule").addEventListener("click", (e) => openStatusMenu(e.currentTarget));
  for (const k of ["snapshot", "comfy", "supervisor", "queue", "stats", "connected", "disconnected"]) on(k, renderStatus);
  on("toast", (t) => toast(t.message, t.level || "info"));
  on("update", (u) => showUpdate(u));
  startNotifier();
  on("prompt_inbox", receivePrompt);
  api.get("/api/prompt/inbox").then((r) => r.item && receivePrompt(r.item)).catch(() => {});
  api.get("/api/update").then(showUpdate).catch(() => {});
  let wasOnline = null;
  on("comfy", (c) => {
    if (wasOnline === false && c.online) toast("ComfyUI is ready.", "success");
    wasOnline = c.online;
  });
  connect();
  window.addEventListener("hashchange", route);
  route();
  renderStatus();
}

boot();
