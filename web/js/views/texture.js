// Texture: an AI detail pass over a UV albedo atlas, tile by tile, only inside the UV islands.
import { h, icon, iconBtn, btn, clear, append, stem, fmtAgo } from "../dom.js";
import { api, qs } from "../api.js";
import { store, on } from "../store.js";
import { toast, errorToast } from "../ui.js";
import { ProfileBar } from "../profiles.js";
import { materialFrom } from "../shared.js";

export function mount(root) { const v = new TextureView(root); v.init(); return v; }

const img = (token, w = 0) => "/api/texture/image?" + qs({ t: token, w: w || "" });
const ACTIVE = ["preparing", "running", "blending"];
const TABS = [["tiles", "Tiles"], ["mask", "Skin mask"], ["seeds", "Seed check"], ["result", "Result"], ["maps", "Maps"]];
// Overlap follows as a quarter of the tile (still editable). Tile numbers change with the size.
const TILE_PRESETS = [[512, "Fine: more tiles, little context per tile"], [768, "Medium: between fine and default"],
  [1024, "Default: what SDXL is trained for"], [1536, "Wide: more context, fewer odd shapes on big flat areas; more VRAM"]];

class TextureView {
  constructor(root) {
    this.root = root; this.offs = [];
    this.o = null;                 // settings (defaults come from the server)
    this.src = null;               // the open atlas
    this.grid = null;              // {tile, overlap, tiles: [[n, y, x, cover]]}
    this.sel = new Set();          // chosen tile numbers (every tile when an atlas opens)
    this.tab = "tiles";
    this.box = null;               // seed-check crop [x, y, size] in atlas pixels
    this.run = null;
    this.jobProgress = {};         // job id -> 0..1 for the run's tiles
    this.mk = { points: [], tolerance: 12, grow: 0, holes: 0, connected: true, draft: null, cover: null, busy: false };
    this.mo = null;                // Maps tab settings
    this.mapsOut = null; this.packOut = null; this.seamOut = null;
    this.profiles = new ProfileBar({ kind: "texture", capture: () => structuredClone(this.o), apply: (settings) => {
      Object.assign(this.o, settings); this.save(); this.renderLeft();
      if (this.src) this.loadGrid();
    } });
  }

  async init() {
    append(this.root, h("div", { class: "page wide" },
      h("div", { class: "page-head" },
        h("div", {}, h("h1", {}, "Texture"),
          h("p", {}, "An AI detail pass over a UV albedo, tile by tile, inside the islands only. Alpha and everything outside the islands stay exactly as they are.")),
        this.tabsEl = h("div", { class: "seg", role: "tablist", "aria-label": "Texture view" })),
      h("div", { class: "describe-grid texture-grid" },
        this.left = h("section", { class: "panel panel-pad tex-left" }),
        this.right = h("section", { class: "tex-right" }))));
    this.offs.push(on("texture", (r) => this.onRun(r)));
    this.offs.push(on("job", (j) => this.onJob(j)));
    this.offs.push(on("models_changed", () => this.loadStatus()));
    this.offs.push(on("texture:prompt", (p) => { store.pendingTexturePrompt = null; if (this.o) this.takePrompt(p); }));
    this.offs.push(on("comfy", (c) => { if (c?.online && this.st && !this.st.samplers.length) this.loadStatus(); else this.renderAction(); }));
    let saved = {};
    try { saved = (await api.get("/api/ui-state")).texture || {}; } catch { /* first run */ }
    await this.loadStatus(saved.settings);
    this.tab = TABS.some(([k]) => k === saved.tab) ? saved.tab : "tiles";
    this.lastPath = saved.path || "";
    this.lastMask = saved.mask || "";
    this.mo = { ...structuredClone(this.st.map_defaults), ...(saved.maps || {}) };
    this.pk = saved.pack || [{ path: "", fill: "255" }, { path: "", fill: "255" }, { path: "", fill: "255" }, { path: "", fill: "255" }];
    this.sm = { ref: "", band: "", ref_band: "", reach: 256, strength: 1, contrast: false, ...(saved.seam || {}) };
    if (this.st.run) this.run = this.st.run;
    if (store.pendingTexturePrompt) { this.takePrompt(store.pendingTexturePrompt); store.pendingTexturePrompt = null; }
    this.renderTabs(); this.renderLeft(); this.renderRight();
    if (saved.path) this.openSource({ path: saved.path, mask: saved.mask || "" }, { quiet: true, tiles: saved.tiles, box: saved.box });
  }

  unmount() { this.flush(); this.offs.forEach((f) => f()); }

  save() { clearTimeout(this.timer); this.timer = setTimeout(() => this.flush(), 400); this.profiles.refresh?.(); }
  flush() {
    clearTimeout(this.timer);
    if (!this.o) return;
    api.post("/api/ui-state", { key: "texture", value: { settings: this.o, path: this.src?.path || this.lastPath, tab: this.tab,
      tiles: [...this.sel], box: this.box, mask: this.src ? this.src.mask || "" : this.lastMask, maps: this.mo, pack: this.pk, seam: this.sm } }).catch(() => {});
  }

  async loadStatus(savedSettings) {
    try { this.st = await api.get("/api/texture/status"); } catch (e) { return errorToast(e); }
    if (!this.o) {
      this.o = { ...structuredClone(this.st.defaults), ...(savedSettings || {}) };
      if (!savedSettings) { this.o.model = this.st.default_model || ""; this.o.controlnet = this.st.default_controlnet || ""; }
    }
    const byName = (list, name) => list.find((x) => x.name === name) ? name
      : (list.find((x) => baseName(x.name) === baseName(name || "")) || {}).name || name;
    this.o.model = byName(this.st.models, this.o.model);
    this.o.controlnet = byName(this.st.controlnets, this.o.controlnet);
    if (!this.o.model && this.st.default_model) this.o.model = this.st.default_model;
    if (!this.o.controlnet && this.st.default_controlnet) this.o.controlnet = this.st.default_controlnet;
    if (this.left) this.renderLeft();
  }

  // ------------------------------------------------------------------ source and grid
  async openSource(body, { quiet = false, tiles = null, box = null } = {}) {
    this.opening = true; this.renderLeft();
    try {
      const prevPath = this.src?.path;
      this.src = await api.post("/api/texture/open", body);
      this.lastPath = this.src.path; this.lastMask = this.src.mask || "";
      if (prevPath !== this.src.path) { this.mk.points = []; this.mk.draft = null; this.mk.cover = null; this.mapsOut = null; this.seamOut = null; }
      this.box = box && box[2] ? box : this.defaultBox();
      await this.loadGrid({ keep: tiles && tiles.length ? tiles : null });
      if (this.src.note && !quiet) toast(this.src.note, "info");
    } catch (e) { if (!quiet) errorToast(e); this.src = null; }
    this.opening = false; this.save(); this.renderLeft(); this.renderRight();
  }

  defaultBox() {
    const size = Math.min(768, this.src.width, this.src.height);
    return [Math.round((this.src.width - size) / 2), Math.round((this.src.height - size) / 2), size];
  }

  async loadGrid({ keep = null } = {}) {
    if (!this.src) return;
    const before = this.grid;
    const partial = before && this.sel.size && this.sel.size < before.tiles.length;
    try {
      this.grid = await api.post("/api/texture/grid", { source: this.src.key, tile: this.o.tile, overlap: this.o.overlap, min_cover: this.o.min_cover });
      const all = this.grid.tiles.map((t) => t[0]);
      const sameGrid = before && before.tile === this.grid.tile && before.overlap === this.grid.overlap && before.tiles.length === this.grid.tiles.length;
      if (keep) this.sel = new Set(keep.filter((n) => all.includes(n)));
      else if (!sameGrid) {
        this.sel = new Set(all);       // new tile numbers: start with every tile chosen
        if (partial) toast("The tile numbers changed, so every tile is chosen again.", "info");
      }
      if (!this.sel.size && keep) this.sel = new Set(all);
    } catch (e) { errorToast(e); this.grid = null; }
    this.renderRight(); this.renderAction();
  }

  async uploadFile(file) {
    if (file.size > 90 * 1024 * 1024) return toast("That file is over 90 MB. Paste its path instead (Copy as path in Explorer).", "warn");
    try {
      const res = await api.upload("/api/upload?" + qs({ name: file.name }), file);
      this.openSource({ upload: res.name });
    } catch (e) { errorToast(e); }
  }

  // ------------------------------------------------------------------ run state
  onRun(r) {
    const was = this.run?.state;
    this.run = r;
    if (r && r.state === "done" && was !== "done") {
      if (r.kind === "pass") { this.tab = "result"; this.refreshVersions(); } else this.tab = "seeds";
      this.renderTabs(); this.save();
    }
    if (r && r.state === "error" && was !== "error") toast(r.message || "The texture pass failed.", "error");
    this.renderAction(); this.renderRight();
  }

  onJob(j) {
    if (!this.run || j.batch_id !== this.run.id) return;
    this.jobProgress[j.id] = j.state === "done" ? 1 : (j.progress || 0);
    this.renderProgress();
  }

  async refreshVersions() {
    if (!this.src) return;
    try { const s = await api.post("/api/texture/open", { path: this.src.path, mask: this.src.mask || "" }); this.src.versions = s.versions; } catch { /* keep the old list */ }
    this.renderRight();
  }

  get busy() { return this.run && ACTIVE.includes(this.run.state); }
  get toRun() { return this.grid ? this.grid.tiles.filter((t) => this.sel.has(t[0])) : []; }

  settings() { return { ...this.o }; }

  async start() {
    if (!this.src) return toast("Open an albedo atlas first.", "info");
    if (!store.comfy.online) return toast("ComfyUI isn't running yet.", "warn");
    this.jobProgress = {};
    try {
      this.run = await api.post("/api/texture/run", { source: this.src.key, settings: this.settings(), tiles: [...this.sel] });
    } catch (e) { return errorToast(e); }
    this.renderAction();
  }

  async startSeeds() {
    if (!this.src) return toast("Open an albedo atlas first.", "info");
    if (!store.comfy.online) return toast("ComfyUI isn't running yet.", "warn");
    this.jobProgress = {};
    try {
      this.run = await api.post("/api/texture/seeds", { source: this.src.key, settings: this.settings(), box: this.box, count: this.seedCount || 4 });
    } catch (e) { return errorToast(e); }
    this.renderAction(); this.renderRight();
  }

  async cancel() { try { await api.post("/api/texture/cancel", {}); } catch (e) { errorToast(e); } }

  // ------------------------------------------------------------------ left: settings
  renderTabs() {
    clear(this.tabsEl);
    append(this.tabsEl, TABS.map(([k, l]) => h("button", { type: "button", role: "tab", "aria-selected": String(this.tab === k), "aria-pressed": String(this.tab === k),
      onclick: () => { this.tab = k; this.save(); this.renderTabs(); this.renderRight(); } }, l)));
  }

  renderLeft() {
    if (!this.o || !this.st) return;
    const top = this.left.scrollTop, winTop = document.scrollingElement?.scrollTop || 0;
    this.left.style.minHeight = this.left.offsetHeight ? `${this.left.offsetHeight}px` : "";
    clear(this.left);
    const o = this.o, st = this.st;
    const model = st.models.find((m) => m.name === o.model);
    const cn = st.controlnets.find((c) => c.name === o.controlnet);
    const clash = model && cn && cn.arch !== "unknown" && !String(model.arch).startsWith(cn.arch);
    const warnEl = note(`Above ${st.strength_warn.toFixed(2)} the AI starts inventing new shapes; texture work stays between 0.25 and 0.40.`);
    warnEl.hidden = o.denoise <= st.strength_warn;
    append(this.left,
      this.profiles.el,
      this.sourceEl(),
      this.src ? this.maskBlock() : null,
      h("div", { class: "field tex-field" }, h("span", {}, "Prompt",
        resetBtn("the prompt and negative", () => this.resetKeys(["positive", "negative"]))),
        h("textarea", { rows: 3, value: o.positive, "aria-label": "Prompt", oninput: (e) => this.set("positive", e.target.value) })),
      field("Negative", h("textarea", { rows: 4, value: o.negative, "aria-label": "Negative prompt", oninput: (e) => this.set("negative", e.target.value) })),
      field("Model", select(st.models.map((m) => [m.name, `${m.label} · ${archLabel(m.arch)}`]), o.model, (v) => this.set("model", v, true), "Choose a checkpoint…")),
      model && !["sdxl", "sdxl_vpred"].includes(model.arch) ? note(`This is ${archLabel(model.arch)}. Tile ControlNets for SDXL (and Illustrious) don't work with it.`) : null,
      st.models.length ? null : note("No checkpoints in your Library yet."),
      field("Tile ControlNet", select(st.controlnets.map((c) => [c.name, c.label]), o.controlnet, (v) => this.set("controlnet", v, true), "Choose a ControlNet…")),
      st.controlnets.length ? null : note("No ControlNet models yet. The tested one is noob-sdxl-controlnet-tile.fp16 (Library → search “controlnet tile”)."),
      clash ? note(`This ControlNet is made for ${archLabel(cn.arch)}; the model is ${archLabel(model.arch)}.`) : null,
      head("Strength and seed", resetBtn("ControlNet strength, strength and seed", () => this.resetKeys(["cn_strength", "denoise", "seed"]))),
      slider("ControlNet strength", o.cn_strength, 0, 2, 0.05, (v) => this.set("cn_strength", v)),
      slider("Strength", o.denoise, 0.05, 0.75, 0.01, (v) => { this.set("denoise", v); warnEl.hidden = v <= st.strength_warn; },
        "How much the AI may change each tile (denoise). Tested: 0.25; keep it between 0.25 and 0.40."),
      warnEl,
      h("label", { class: "field" }, h("span", {}, "Seed", h("small", { class: "faint" }, "the same for every tile")),
        h("div", { class: "seed-row" },
          h("input", { type: "number", min: 0, step: 1, value: o.seed, "aria-label": "Seed", onchange: (e) => this.set("seed", Math.max(0, parseInt(e.target.value, 10) || 0)) }),
          iconBtn("rotate-ccw", "Back to the tested seed (12345)", () => this.set("seed", st.defaults.seed, true)))),
      this.advancedEl(),
      h("div", { class: "tex-action" }, this.actionEl = h("div", { style: { display: "grid", gap: "8px" } })),
      this.src ? h("p", { class: "faint tex-save" }, icon("folder"), h("span", {}, "Versions are saved as ", h("code", {}, `${stem(this.src.name).replace(/_v\d{2,}$/, "")}_v01.png`),
        ", ", h("code", {}, "_v02"), "… in ", h("span", { class: "path", title: this.src.save_folder }, this.src.save_folder),
        ". Change the folder in Settings → Generation.")) : null);
    this.renderAction();
    this.left.scrollTop = top;
    if (document.scrollingElement) document.scrollingElement.scrollTop = winTop;
    this.left.style.minHeight = "";
  }

  /** Put some settings back to the tested defaults, with Undo. */
  resetKeys(keys) {
    const before = structuredClone(this.o);
    const d = this.st.defaults;
    const changed = keys.filter((k) => JSON.stringify(this.o[k]) !== JSON.stringify(d[k]));
    if (!changed.length) return toast("Already at the tested defaults.", "info");
    for (const k of keys) this.o[k] = structuredClone(d[k]);
    this.save(); this.renderLeft();
    if (keys.some((k) => ["tile", "overlap", "min_cover"].includes(k))) this.loadGrid();
    toast("Back to the tested defaults.", "success", { action: { label: "Undo", run: () => {
      this.o = before; this.save(); this.renderLeft(); if (keys.some((k) => ["tile", "overlap", "min_cover"].includes(k))) this.loadGrid();
    } } });
  }

  /** A prompt sent from another program (POST /api/prompt/send with target "texture"). */
  takePrompt({ positive, negative, append }) {
    const join = (a, b) => { a = (a || "").trim().replace(/,\s*$/, ""); return a ? `${a}, ${b}` : b; };
    if (positive != null) this.o.positive = append ? join(this.o.positive, positive) : positive;
    if (negative != null) this.o.negative = append ? join(this.o.negative, negative) : negative;
    this.save(); this.renderLeft();
  }

  set(key, value, rerender = false) {
    this.o[key] = value; this.save();
    if (rerender) this.renderLeft();
    if (["tile", "overlap", "min_cover"].includes(key)) this.loadGrid();
  }

  sourceEl() {
    const pathIn = h("input", { type: "text", placeholder: "Paste a path, e.g. D:\\Avatar\\body_albedo.png", value: this.src ? "" : this.lastPath || "",
      "aria-label": "Path of the albedo atlas", onkeydown: (e) => { if (e.key === "Enter") go(); } });
    const go = () => { const v = pathIn.value.trim().replace(/^"|"$/g, ""); if (v) this.openSource({ path: v }); };
    const file = h("input", { type: "file", accept: "image/png,image/webp,.tga,.tif,.tiff", class: "hidden", onchange: () => file.files[0] && this.uploadFile(file.files[0]) });
    const s = this.src;
    const box = h("div", { class: "tex-source" + (s ? " has" : "") },
      s ? h("img", { src: img(s.preview, 256), alt: "" }) : icon(this.opening ? "loader-circle" : "image-plus", this.opening ? "spin" : ""),
      h("div", { class: "tex-source-info" },
        s ? [h("strong", { title: s.path }, s.name), h("span", { class: "faint num" }, `${s.width} × ${s.height} · islands ${(s.cover * 100).toFixed(1)} % · ${s.islands} island${s.islands === 1 ? "" : "s"}`)]
          : h("span", { class: "muted" }, this.opening ? "Reading the atlas… (an 8192 px atlas takes about half a minute the first time)" : "Drop an RGBA albedo PNG here, choose it, or paste its path."),
        h("div", { class: "row wrap", style: { gap: "6px" } },
          btn(s ? "Choose another" : "Choose file", () => file.click(), { cls: "small", ico: "folder-open" }),
          s ? btn("Reload", () => this.openSource({ path: s.path, mask: s.mask || "" }), { cls: "small ghost", ico: "refresh-cw", title: "Read the file again (after you changed it)" }) : null)));
    box.addEventListener("dragover", (e) => { e.preventDefault(); box.classList.add("over"); });
    box.addEventListener("dragleave", () => box.classList.remove("over"));
    box.addEventListener("drop", (e) => { e.preventDefault(); box.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) this.uploadFile(f); });
    return h("div", { style: { display: "grid", gap: "8px" } }, h("span", { class: "label-sm" }, "Albedo atlas"), box,
      h("div", { class: "row", style: { gap: "6px" } }, h("div", { class: "grow" }, pathIn), btn("Open", go, { cls: "small" })), file);
  }

  advancedEl() {
    const o = this.o, st = this.st;
    const lorasWrap = h("div", { style: { display: "grid", gap: "6px" } });
    o.loras.forEach((l, i) => append(lorasWrap, h("div", { class: "row", style: { gap: "6px", alignItems: "center" } },
      h("span", { class: "grow ellipsis", title: l.name }, stem(l.name)),
      h("input", { type: "number", step: 0.05, min: -4, max: 4, value: l.strength, style: { width: "72px" }, "aria-label": `${stem(l.name)} strength`,
        onchange: (e) => { l.strength = parseFloat(e.target.value) || 0; this.save(); } }),
      iconBtn("x", "Remove", () => { o.loras.splice(i, 1); this.save(); this.renderLeft(); }))));
    const addLora = st.loras.length ? select(st.loras.map((l) => [l.name, `${l.label} · ${archLabel(l.arch)}`]), "", (v) => {
      if (v && !o.loras.some((l) => l.name === v)) { o.loras.push({ name: v, strength: 0.6 }); this.save(); this.renderLeft(); }
    }, "Add a LoRA…") : null;
    return h("details", { class: "tex-adv", open: !!this.advOpen, ontoggle: (e) => { this.advOpen = e.target.open; } },
      h("summary", {}, icon("chevron-right", "chev"), "Advanced", h("span", { class: "faint" }, `${o.steps} steps · CFG ${o.cfg} · ${o.sampler}`),
        resetBtn("the advanced settings", () => this.resetKeys(["steps", "cfg", "sampler", "scheduler", "cn_start", "cn_end", "detail_sigma", "min_island", "clean_specks", "loras"]))),
      h("div", { class: "grid2" },
        num("Steps", o.steps, 1, 100, 1, (v) => this.set("steps", v)),
        num("CFG", o.cfg, 0, 15, 0.5, (v) => this.set("cfg", v)),
        field("Sampler", select(st.samplers.length ? st.samplers : [o.sampler], o.sampler, (v) => this.set("sampler", v))),
        field("Scheduler", select(st.schedulers.length ? st.schedulers : [o.scheduler], o.scheduler, (v) => this.set("scheduler", v))),
        num("ControlNet start", o.cn_start, 0, 0.95, 0.05, (v) => this.set("cn_start", v)),
        num("ControlNet end", o.cn_end, 0.05, 1, 0.05, (v) => this.set("cn_end", v), "0.8 leaves the last steps free to add detail."),
        num("Keep fine detail only", o.detail_sigma, 0, 20, 0.5, (v) => this.set("detail_sigma", v),
          "0 = off. At 3, only AI detail smaller than about 9 px is kept; colour and soft shading stay from the original."),
        num("Skip islands under (px)", o.min_island, 0, 100000000, 10000, (v) => this.set("min_island", v),
          "0 = change every island. For example 1000000 on a 4096 atlas leaves hands, feet and nails as they are.")),
      h("label", { class: "switch", style: { marginTop: "10px" }, title: "After blending, tiny isolated spots the AI changed a lot (white dots on skin) get the source pixels back. Counted in _check.md." },
        h("input", { type: "checkbox", checked: o.clean_specks !== false, onchange: (e) => this.set("clean_specks", e.target.checked) }), "Clean up specks"),
      h("div", { style: { display: "grid", gap: "6px", marginTop: "10px" } }, h("span", { class: "label-sm" }, "LoRAs"),
        o.loras.length ? lorasWrap : h("span", { class: "faint", style: { fontSize: "12.5px" } }, "None. Add one for this atlas if you like; default prompts never include LoRAs."),
        addLora),
      h("div", { class: "row", style: { marginTop: "10px" } }, btn("Back to the tested defaults", () => {
        const keep = { model: o.model, controlnet: o.controlnet };
        this.o = { ...structuredClone(st.defaults), ...keep, loras: [] }; this.save(); this.renderLeft(); this.loadGrid();
        toast("Settings are back to the tested defaults", "success");
      }, { cls: "small ghost", ico: "rotate-ccw" })));
  }

  renderAction() {
    if (!this.actionEl) return;
    clear(this.actionEl);
    const r = this.run;
    if (this.busy) {
      const label = r.state === "preparing" ? (r.kind === "pass" ? "Cutting tiles…" : "Cutting the crop…")
        : r.state === "blending" ? "Blending the tiles and saving…" : r.kind === "pass" ? `Tile ${Math.min(r.done + 1, r.total)} of ${r.total}` : `Seed ${Math.min(r.done + 1, r.total)} of ${r.total}`;
      this.progressBar = h("div", { class: "bar" }, h("i", { style: { width: "0%" } }));
      this.progressText = h("span", { class: "faint num" }, label);
      append(this.actionEl, this.progressBar, h("div", { class: "row", style: { justifyContent: "space-between", alignItems: "center" } }, this.progressText,
        r.state !== "blending" ? btn("Cancel", () => this.cancel(), { cls: "small ghost", ico: "x" }) : null));
      this.renderProgress();
      return;
    }
    const n = this.toRun.length;
    const blocker = !this.src ? "Open an albedo atlas first." : !this.o.model ? "Choose a model." : !this.o.controlnet ? "Choose a Tile ControlNet."
      : !store.comfy.online ? "Start ComfyUI first." : !this.grid?.tiles.length ? "No tiles touch the islands."
      : !n ? "Choose at least one tile on the grid." : "";
    const all = this.grid && this.sel.size === this.grid.tiles.length;
    append(this.actionEl,
      btn(n ? (all ? `Run all ${n} tiles` : `Run ${n} tile${n === 1 ? "" : "s"}`) : "Run", () => this.start(), { cls: "primary big", ico: "play", disabled: !!blocker }),
      h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } }, blocker || `About ${Math.max(1, Math.round(n * (4 + this.o.steps * this.o.denoise) / 60))} min on a fast card. The source file is never changed.`));
  }

  renderProgress() {
    const r = this.run;
    if (!r || !this.progressBar) return;
    const live = Object.values(this.jobProgress).filter((p) => p < 1).reduce((a, b) => Math.max(a, b), 0);
    const frac = r.state === "blending" ? 0.97 : r.total ? Math.min(0.96, (r.done + live) / r.total) : 0;
    this.progressBar.firstChild.style.width = `${Math.round(frac * 100)}%`;
  }

  // ------------------------------------------------------------------ skin mask
  maskBlock() {
    const s = this.src;
    const pathIn = h("input", { type: "text", placeholder: "Mask file: white = skin, black = keep", "aria-label": "Path of a skin mask",
      onkeydown: (e) => { if (e.key === "Enter") use(); } });
    const use = () => { const v = pathIn.value.trim().replace(/^"|"$/g, ""); if (v) this.openSource({ path: s.path, mask: v }); };
    const status = s.masked ? [icon("check"), h("span", {}, "Skin mask ", h("strong", { title: s.mask }, s.mask_name), ` · ${(s.cover * 100).toFixed(1)} % of the picture`)]
      : s.alpha ? [icon("check"), h("span", {}, "Islands come from the transparency.")]
        : [icon("triangle-alert"), h("span", {}, "No transparency: the whole picture counts, eyes and mouth too. Make a skin mask.")];
    return h("details", { class: "tex-adv tex-mask", open: !s.alpha || s.masked || !!this.maskOpen, ontoggle: (e) => { this.maskOpen = e.target.open; } },
      h("summary", {}, icon("chevron-right", "chev"), "Skin mask", h("span", { class: "faint" }, s.masked ? "on" : s.alpha ? "optional" : "needed")),
      h("p", { class: "tex-mask-status" + (s.masked || s.alpha ? "" : " warn") }, status),
      h("div", { class: "row wrap", style: { gap: "6px" } },
        btn(s.masked ? "Make a new mask" : "Make a skin mask", () => { this.tab = "mask"; this.save(); this.renderTabs(); this.renderRight(); }, { cls: "small", ico: "pipette" }),
        s.masked ? btn("Show mask", () => { this.tab = "mask"; this.mk.draft = null; this.save(); this.renderTabs(); this.renderRight(); }, { cls: "small ghost", ico: "eye" }) : null,
        s.masked ? btn("Stop using it", () => this.openSource({ path: s.path }), { cls: "small ghost", ico: "x" }) : null),
      h("div", { class: "row", style: { gap: "6px" } }, h("div", { class: "grow" }, pathIn), btn("Use", use, { cls: "small" })),
      h("p", { class: "faint", style: { margin: 0, fontSize: "12px" } }, "Only white parts change; edges fade over a few pixels, so eyes, lips and lines get no seam. The mask also limits the Maps tab."));
  }

  maskEl() {
    const s = this.src, m = this.mk;
    const pic = m.draft || (s.masked ? s.mask_preview : s.preview);
    const dots = h("div", { class: "tex-dots" });
    const place = () => {
      clear(dots);
      m.points.forEach(([x, y], i) => append(dots, h("button", { type: "button", class: "tex-dot", title: "Click to remove this point",
        style: { left: `${x / s.width * 100}%`, top: `${y / s.height * 100}%` },
        onclick: (e) => { e.stopPropagation(); m.points.splice(i, 1); place(); this.renderMaskTools(); } })));
    };
    place();
    const stageEl = this.stage(dots, pic);
    stageEl.classList.add("picking");
    stageEl.addEventListener("click", (e) => {
      if (e.target.closest(".tex-dot")) return;
      const r = stageEl.getBoundingClientRect();
      m.points.push([Math.round((e.clientX - r.left) / r.width * s.width), Math.round((e.clientY - r.top) / r.height * s.height)]);
      place(); this.renderMaskTools();
    });
    this.maskTools = h("div", { style: { display: "grid", gap: "12px" } });
    this.renderMaskTools();
    return h("div", { class: "panel panel-pad", style: { display: "grid", gap: "12px" } },
      h("div", {}, h("strong", {}, "Skin mask from colour"),
        h("div", { class: "faint", style: { fontSize: "12.5px" } }, m.draft ? "Dark red = kept as it is. Add or remove points and press Preview again, or save it."
          : "Click the skin (a few spots: lit, shaded, blush). Everything of a similar colour, connected to your clicks, becomes the mask.")),
      stageEl, this.maskTools);
  }

  renderMaskTools() {
    if (!this.maskTools) return;
    const m = this.mk;
    clear(this.maskTools);
    append(this.maskTools,
      h("div", { class: "row wrap", style: { gap: "12px", alignItems: "end" } },
        slider("Tolerance (ΔE)", m.tolerance, 2, 40, 1, (v) => { m.tolerance = v; }, "How different a colour may be from your clicks and still count as skin."),
        num("Grow / shrink (px)", m.grow, -64, 64, 1, (v) => { m.grow = v; }, "Positive grows the mask, negative shrinks it."),
        num("Fill holes under (px)", m.holes, 0, 1000000, 100, (v) => { m.holes = v; }, "Small gaps inside the skin (freckles, noise) join the mask. 0 = off."),
        h("label", { class: "switch", title: "Only areas touching your clicks. Off: every pixel of a similar colour, anywhere." },
          h("input", { type: "checkbox", checked: m.connected, onchange: (e) => { m.connected = e.target.checked; } }), "Connected to the clicks")),
      h("div", { class: "row wrap", style: { gap: "8px", alignItems: "center" } },
        btn(m.busy ? "Working…" : "Preview mask", () => this.previewMask(), { cls: "primary", ico: "scan-eye", disabled: m.busy || !m.points.length }),
        btn("Save and use", () => this.saveMask(), { ico: "save", disabled: m.busy || !m.draft }),
        btn("Clear points", () => { m.points = []; m.draft = null; m.cover = null; this.renderRight(); }, { cls: "ghost", ico: "eraser", disabled: !m.points.length }),
        h("span", { class: "faint num", style: { fontSize: "12.5px" } }, `${m.points.length} point${m.points.length === 1 ? "" : "s"}${m.cover != null ? ` · mask covers ${(m.cover * 100).toFixed(1)} %` : ""}`)),
      h("p", { class: "faint", style: { margin: 0, fontSize: "12px" } }, "Saved as ", h("code", {}, `${stem(this.src.name).replace(/_v\d{2,}$/, "")}_skinmask_v01.png`),
        " next to the versions. You can also paint a mask in Krita or Photoshop and load it on the left."));
  }

  async previewMask() {
    const m = this.mk;
    m.busy = true; this.renderMaskTools();
    try {
      const r = await api.post("/api/texture/mask/make", { source: this.src.key, points: m.points, tolerance: m.tolerance, grow: m.grow, holes: m.holes, connected: m.connected });
      m.draft = r.preview + "&v=" + Date.now(); m.cover = r.cover;
    } catch (e) { errorToast(e); }
    m.busy = false; this.renderRight();
  }

  async saveMask() {
    const m = this.mk;
    m.busy = true; this.renderMaskTools();
    try {
      const r = await api.post("/api/texture/mask/save", { source: this.src.key });
      this.src = r; this.lastMask = r.mask; m.draft = null; m.points = [];
      toast(`Saved ${r.mask_name}. Only the skin changes now.`, "success");
      this.tab = "tiles"; this.renderTabs();
      await this.loadGrid();
    } catch (e) { errorToast(e); }
    m.busy = false; this.save(); this.renderLeft(); this.renderRight();
  }

  // ------------------------------------------------------------------ maps, packing, seam
  mapsEl() {
    const s = this.src, mo = this.mo, presets = this.st.map_presets;
    const from = [[s.path, `${s.name} (the atlas)`], ...(s.versions || []).map((v) => [v.path, v.name])];
    if (!from.some(([p]) => p === mo.from)) mo.from = (s.versions && s.versions[0]?.path) || s.path;
    const setp = (k, v, re = false) => { mo[k] = v; this.save(); if (re) this.renderRight(); };
    const applyPreset = (key) => { const p = presets[key]; if (!p) return; mo.preset = key;
      for (const k of ["albedo_size", "maps_size", "albedo", "normal", "height", "strength"]) mo[k] = p[k];
      this.save(); this.renderRight(); };
    const sizes = [[0, "Same as the picture"], [4096, "4096"], [2048, "2048"], [1024, "1024"], [512, "512"]];
    const out = this.mapsOut;
    return h("div", { style: { display: "grid", gap: "12px" } },
      h("div", { class: "panel panel-pad", style: { display: "grid", gap: "12px" } },
        h("div", { class: "mat-handoff" }, icon("layers"), h("span", {}, "Want AI roughness, AO and height for cloth, leather or metal parts too? Comfy Tatami makes them from this atlas, keeping its islands."),
          btn("Open in Materials", () => materialFrom({ path: mo.from || s.path }), { cls: "small" })),
        h("div", {}, h("strong", {}, "Maps for Unity"),
          h("div", { class: "faint", style: { fontSize: "12.5px" } }, "Detail normal and height made from the albedo's own fine detail (no AI, the same every time), sized for a shader preset, with Unity import notes. AO and big shapes are better baked from the mesh in Blender.")),
        h("div", { class: "row wrap", style: { gap: "12px", alignItems: "end" } },
          field("Make them from", select(from, mo.from, (v) => setp("from", v))),
          field("Preset", select(Object.entries(presets).map(([k, p]) => [k, p.label]), mo.preset, applyPreset))),
        h("div", { class: "row wrap", style: { gap: "16px", alignItems: "center" } },
          ...[["albedo", "Albedo (resized" + (s.alpha ? ", padded edges)" : ")")], ["normal", "Detail normal"], ["height", "Height (16-bit)"]].map(([k, l]) =>
            h("label", { class: "switch" }, h("input", { type: "checkbox", checked: !!mo[k], onchange: (e) => setp(k, e.target.checked, true) }), l)),
          s.masked ? h("label", { class: "switch", title: "Outside the skin mask the normal stays flat." },
            h("input", { type: "checkbox", checked: mo.use_mask !== false, onchange: (e) => setp("use_mask", e.target.checked) }), "Only inside the skin mask") : null),
        h("div", { class: "row wrap", style: { gap: "12px", alignItems: "end" } },
          field("Albedo size", select(sizes.map(([v, l]) => [String(v), l]), String(mo.albedo_size), (v) => setp("albedo_size", parseInt(v, 10)))),
          field("Normal / height size", select(sizes.map(([v, l]) => [String(v), l]), String(mo.maps_size), (v) => setp("maps_size", parseInt(v, 10)))),
          num("Normal strength", mo.strength, 0, 3, 0.05, (v) => setp("strength", v), "Faces: 0–0.1. Bodies: 0.3–0.5."),
          num("Detail size (px)", mo.radius, 0.5, 64, 0.5, (v) => setp("radius", v), "How large the detail is, measured on a 4096 atlas. 6 ≈ pores and fine texture; 20 = softer bumps."),
          h("label", { class: "switch", title: "Off: darker = deeper (pores). On: darker = raised." },
            h("input", { type: "checkbox", checked: !!mo.invert, onchange: (e) => setp("invert", e.target.checked) }), "Invert")),
        h("div", { class: "row wrap", style: { gap: "12px", alignItems: "end" } },
          h("label", { class: "field grow", title: "A picture where the seam (neck edge) is white. The normal fades to flat towards it." },
            h("span", {}, "Seam mask (optional)"), h("input", { type: "text", value: mo.seam_mask || "", placeholder: "e.g. D:\\Avatar\\neck_seam.png",
              onchange: (e) => setp("seam_mask", e.target.value.trim().replace(/^"|"$/g, "")) })),
          num("Fade to flat over (px)", mo.seam_fade, 0, 1024, 8, (v) => setp("seam_fade", v), "Measured on a 4096 atlas.")),
        h("div", { class: "row wrap", style: { gap: "8px", alignItems: "center" } },
          btn(this.mapsBusy ? "Making maps…" : "Make maps", () => this.makeMaps(), { cls: "primary", ico: "layers", disabled: !!this.mapsBusy }),
          h("span", { class: "faint", style: { fontSize: "12.5px" } }, "Saved in a new folder ", h("code", {}, `${stem(s.name).replace(/_v\d{2,}$/, "")}_maps_v01`), " with unity_import.md.")),
        out ? h("div", { class: "tex-maps-out" },
          h("div", { class: "tex-version-list" }, Object.entries(out.files).map(([k, f]) => h("a", { class: "tex-version", href: img(f.token), target: "_blank", rel: "noopener", title: f.path },
            h("img", { src: img(f.token, 256), alt: k }), h("span", { class: "ellipsis" }, f.name), h("small", { class: "faint" }, { albedo: "Albedo", normal: "Normal map", height: "Height" }[k])))),
          h("div", { class: "row", style: { gap: "6px" } }, btn("Show in folder", () => api.post("/api/texture/reveal", { token: out.folder_token }).catch(errorToast), { cls: "small", ico: "folder-open" })),
          h("details", { open: true }, h("summary", { class: "muted" }, "Unity import settings"), h("pre", { class: "tex-note" }, out.note))) : null),
      this.packEl(), this.seamEl());
  }

  async makeMaps() {
    this.mapsBusy = true; this.renderRight();
    try {
      this.mapsOut = await api.post("/api/texture/maps", { source: this.src.key, ...this.mo });
      toast("Maps saved", "success");
    } catch (e) { errorToast(e); }
    this.mapsBusy = false; this.renderRight();
  }

  packEl() {
    const names = ["Red", "Green", "Blue", "Alpha"];
    const hint = ["e.g. shadow strength (face)", "e.g. matcap mask", "e.g. rim mask", "e.g. smoothness"];
    const out = this.packOut;
    return h("details", { class: "panel panel-pad tex-sub", open: !!this.packOpen, ontoggle: (e) => { this.packOpen = e.target.open; } },
      h("summary", {}, icon("chevron-right", "chev"), h("strong", {}, "Pack masks into one texture"), h("span", { class: "faint" }, "one RGBA texture instead of four, sRGB off")),
      h("div", { style: { display: "grid", gap: "8px", marginTop: "10px" } },
        this.pk.map((c, i) => h("div", { class: "row", style: { gap: "8px", alignItems: "center" } },
          h("span", { class: `tex-ch ch${i}` }, names[i][0]),
          h("input", { type: "text", class: "grow", value: c.path, placeholder: `${names[i]}: path of a grey picture (${hint[i]})`, "aria-label": `${names[i]} channel picture`,
            onchange: (e) => { c.path = e.target.value.trim().replace(/^"|"$/g, ""); this.save(); } }),
          select([["255", "empty = white"], ["0", "empty = black"]], c.fill, (v) => { c.fill = v; this.save(); }),
          h("label", { class: "switch", title: "Swap black and white" }, h("input", { type: "checkbox", checked: !!c.invert, onchange: (e) => { c.invert = e.target.checked; this.save(); } }), "Invert"))),
        h("div", { class: "row wrap", style: { gap: "8px", alignItems: "center" } },
          field("Size", select([["0", "Like the first picture"], ["2048", "2048"], ["1024", "1024"], ["512", "512"]], String(this.pkSize || 0), (v) => { this.pkSize = parseInt(v, 10); })),
          btn(this.packBusy ? "Packing…" : "Pack", () => this.doPack(), { cls: "primary", ico: "package", disabled: !!this.packBusy })),
        out ? h("div", { class: "row wrap", style: { gap: "10px", alignItems: "center" } },
          h("img", { src: img(out.token, 128), alt: "", class: "tex-thumb" }),
          h("span", {}, h("strong", {}, out.name), h("span", { class: "faint" }, ` · ${out.width} × ${out.height} · import notes in ${out.name.replace(/\.png$/, ".md")}`)),
          btn("Show in folder", () => api.post("/api/texture/reveal", { token: out.token }).catch(errorToast), { cls: "small ghost", ico: "folder-open" })) : null));
  }

  async doPack() {
    this.packBusy = true; this.renderRight();
    try { this.packOut = await api.post("/api/texture/pack", { source: this.src.key, channels: this.pk, size: this.pkSize || 0 }); toast(`Saved ${this.packOut.name}`, "success"); } catch (e) { errorToast(e); }
    this.packBusy = false; this.renderRight();
  }

  seamEl() {
    const sm = this.sm, out = this.seamOut, s = this.src, mo = this.mo;
    const pathField = (k, label, ph) => h("label", { class: "field" }, h("span", {}, label),
      h("input", { type: "text", value: sm[k], placeholder: ph, onchange: (e) => { sm[k] = e.target.value.trim().replace(/^"|"$/g, ""); this.save(); } }));
    const good = (v) => (v < 1.5 ? "ok" : v < 3 ? "warn" : "bad");
    return h("details", { class: "panel panel-pad tex-sub", open: !!this.seamOpen, ontoggle: (e) => { this.seamOpen = e.target.open; } },
      h("summary", {}, icon("chevron-right", "chev"), h("strong", {}, "Match colour across a seam"), h("span", { class: "faint" }, "for the neck between a face and a body atlas")),
      h("div", { style: { display: "grid", gap: "10px", marginTop: "10px" } },
        h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } }, "Paint a strip along the seam white on a black picture, once for each atlas (same size as the atlas). Atelier shifts this atlas's colour so its strip matches the other one's, fading out with distance from the seam. Saved as a new version; nothing is overwritten."),
        h("div", { class: "grid2" },
          pathField("band", "This atlas's seam strip", "e.g. D:\\Avatar\\body_neck_band.png"),
          pathField("ref", "The other atlas (to match)", "e.g. D:\\Avatar\\face_albedo.png"),
          pathField("ref_band", "The other atlas's seam strip", "e.g. D:\\Avatar\\face_neck_band.png"),
          field("Start from", select([[s.path, `${s.name} (the atlas)`], ...(s.versions || []).map((v) => [v.path, v.name])], sm.from || mo.from || s.path, (v) => { sm.from = v; this.save(); }))),
        h("div", { class: "row wrap", style: { gap: "12px", alignItems: "end" } },
          num("Fade out over (px)", sm.reach, 0, 8192, 16, (v) => { sm.reach = v; this.save(); }, "0 = shift the whole skin. 256 = only near the seam, fading out over 256 px."),
          num("Strength", sm.strength, 0, 1, 0.05, (v) => { sm.strength = v; this.save(); }),
          h("label", { class: "switch", title: "Also match how varied the colour is, not just its average. Stronger; try without first." },
            h("input", { type: "checkbox", checked: !!sm.contrast, onchange: (e) => { sm.contrast = e.target.checked; this.save(); } }), "Match contrast too"),
          btn(this.seamBusy ? "Matching…" : "Match colour", () => this.doSeam(), { cls: "primary", ico: "blend", disabled: !!this.seamBusy })),
        out ? h("div", { style: { display: "grid", gap: "8px" } },
          h("div", { class: "tex-stats" },
            stat("Seam ΔE before", out.stats.band_de_before, good(out.stats.band_de_before), "colour difference between the two strips"),
            stat("Seam ΔE after", out.stats.band_de_after, good(out.stats.band_de_after), "under 1.5 is invisible")),
          h("div", { class: "row wrap", style: { gap: "6px", alignItems: "center" } }, h("strong", {}, out.name),
            btn("Show in folder", () => api.post("/api/texture/reveal", { token: out.token }).catch(errorToast), { cls: "small", ico: "folder-open" }),
            h("a", { class: "btn small ghost", href: img(out.before_after), target: "_blank", rel: "noopener" }, icon("external-link"), "Side by side"))) : null));
  }

  async doSeam() {
    this.seamBusy = true; this.renderRight();
    try {
      const sm = this.sm;
      this.seamOut = await api.post("/api/texture/seam", { source: this.src.key, from: sm.from || "", ref: sm.ref, band: sm.band, ref_band: sm.ref_band,
        reach: sm.reach, strength: sm.strength, contrast: sm.contrast });
      this.src.versions = this.seamOut.versions;
      toast(`Saved ${this.seamOut.name}`, "success");
    } catch (e) { errorToast(e); }
    this.seamBusy = false; this.renderRight();
  }

  // ------------------------------------------------------------------ right: tiles, seed check, result
  renderRight() {
    if (!this.right || !this.st) return;
    clear(this.right);
    if (!this.src) {
      append(this.right, h("div", { class: "panel empty" }, icon("grid-3x3"), h("h2", {}, "No atlas open"),
        h("p", {}, "Open an RGBA albedo atlas. Atelier shows its tile grid here, and nothing runs until you press Run."),
        h("p", { class: "faint" }, "Islands are the parts with alpha above 0, or the white parts of a skin mask for pictures without transparency. Each tile is improved with Image to image and a Tile ControlNet, then feathered back in, inside the islands only.")));
      return;
    }
    if (this.tab === "tiles") append(this.right, this.tilesEl());
    else if (this.tab === "mask") append(this.right, this.maskEl());
    else if (this.tab === "seeds") append(this.right, this.seedsEl());
    else if (this.tab === "maps") append(this.right, this.mapsEl());
    else append(this.right, this.resultEl());
    append(this.right, this.versionsEl());
  }

  stage(content, pic = null) {
    const s = this.src;
    const src_ = pic ? (String(pic).includes("&v=") ? "/api/texture/image?t=" + pic : img(pic)) : img(s.masked && this.tab === "tiles" ? s.mask_preview : s.preview);
    const wrap = h("div", { class: "tex-stage", style: { aspectRatio: `${s.width} / ${s.height}`, width: fitWidth(s) } },
      h("img", { src: src_, alt: "The atlas", draggable: "false" }), content);
    return wrap;
  }

  tilesEl() {
    const s = this.src, g = this.grid;
    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", `0 0 ${s.width} ${s.height}`);
    svg.setAttribute("class", "tex-overlay");
    const fs = Math.max(s.width, s.height) / 34;
    for (const [n, y, x] of g?.tiles || []) {
      const gEl = document.createElementNS(NS, "g");
      gEl.setAttribute("class", `tex-tile${this.sel.has(n) ? " picked" : " off"}`);
      gEl.setAttribute("role", "button"); gEl.setAttribute("tabindex", "0");
      gEl.setAttribute("aria-label", `Tile ${n}${this.sel.has(n) ? ", chosen" : ""}`);
      const rect = document.createElementNS(NS, "rect");
      for (const [k, v] of Object.entries({ x: x + 4, y: y + 4, width: g.tile - 8, height: g.tile - 8, rx: 6 })) rect.setAttribute(k, v);
      const t = document.createElementNS(NS, "text");
      t.setAttribute("x", x + fs * 0.45); t.setAttribute("y", y + fs * 1.1); t.setAttribute("font-size", fs); t.textContent = n;
      gEl.append(rect, t);
      const toggle = () => { this.sel.has(n) ? this.sel.delete(n) : this.sel.add(n); this.save(); this.renderRight(); this.renderAction(); };
      gEl.addEventListener("click", toggle);
      gEl.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
      svg.append(gEl);
    }
    const o = this.o;
    const chosen = [...this.sel].sort((a, b) => a - b);
    return h("div", { class: "panel panel-pad", style: { display: "grid", gap: "12px" } },
      h("div", { class: "row wrap", style: { justifyContent: "space-between", gap: "10px", alignItems: "center" } },
        h("div", {}, h("strong", {}, g ? `${g.tiles.length} tiles touch islands` : "Reading the grid…"),
          h("div", { class: "faint", style: { fontSize: "12.5px" } }, !g ? "" : chosen.length === g.tiles.length ? "Every tile is chosen. Click a tile to leave it out."
            : chosen.length ? `Chosen: ${chosen.join(", ")}. The other areas stay exactly as they are.` : "No tile chosen. Click tiles, or press All.")),
        h("div", { class: "row", style: { gap: "6px" } },
          btn("All", () => { this.sel = new Set(g.tiles.map((t) => t[0])); this.save(); this.renderRight(); this.renderAction(); },
            { cls: "small ghost", disabled: !g || this.sel.size === g.tiles.length, title: "Choose every tile" }),
          btn("None", () => { this.sel = new Set(); this.save(); this.renderRight(); this.renderAction(); },
            { cls: "small ghost", disabled: !this.sel.size, title: "Clear the choice, then click the tiles you want" }),
          resetBtn("tile size, overlap and cover", () => this.resetKeys(["tile", "overlap", "min_cover"])))),
      this.stage(svg),
      h("div", { class: "tile-presets", role: "group", "aria-label": "Tile size" }, TILE_PRESETS.map(([size, note_]) =>
        h("button", { type: "button", class: "size-btn", "aria-pressed": String(o.tile === size), title: note_,
          onclick: () => { if (o.tile === size) return; o.tile = size; o.overlap = size / 4; this.save(); this.renderLeft(); this.loadGrid(); } },
          h("strong", {}, `${size}`), h("small", {}, note_.split(":")[0])))),
      h("div", { class: "row wrap", style: { gap: "12px", alignItems: "end" } },
        num("Tile size", o.tile, 256, 2048, 64, (v) => this.set("tile", v), "Pixels per tile. 1024 suits SDXL."),
        num("Overlap", o.overlap, 0, 1024, 32, (v) => this.set("overlap", v), "How far tiles overlap and fade into each other."),
        num("Min island cover", Math.round(o.min_cover * 100), 0, 100, 1, (v) => this.set("min_cover", v / 100), "A tile counts only if islands cover at least this many percent of it. The tile numbers depend on it."),
        h("span", { class: "faint", style: { fontSize: "12px", paddingBottom: "8px" } }, g && g.tile !== o.tile ? `Tiles shrink to ${g.tile} px to fit this atlas.` : "")));
  }

  seedsEl() {
    const s = this.src, r = this.run?.kind === "seeds" && this.run.source === s.key ? this.run : null;
    const boxEl = h("div", { class: "tex-box", title: "Drag to move the crop" });
    const place = () => { const [x, y, size] = this.box; Object.assign(boxEl.style, { left: `${x / s.width * 100}%`, top: `${y / s.height * 100}%`, width: `${size / s.width * 100}%`, height: `${size / s.height * 100}%` }); };
    place();
    const stageEl = this.stage(boxEl);
    let drag = null;
    stageEl.addEventListener("pointerdown", (e) => {
      const rect = stageEl.getBoundingClientRect(), k = s.width / rect.width;
      const px = (e.clientX - rect.left) * k, py = (e.clientY - rect.top) * k;
      const [x, y, size] = this.box;
      const inside = px >= x && px <= x + size && py >= y && py <= y + size;
      drag = { k, dx: inside ? px - x : size / 2, dy: inside ? py - y : size / 2, rect };
      stageEl.setPointerCapture(e.pointerId); move(e);
    });
    const move = (e) => {
      if (!drag) return;
      const size = this.box[2];
      const x = Math.round(Math.min(s.width - size, Math.max(0, (e.clientX - drag.rect.left) * drag.k - drag.dx)) / 8) * 8;
      const y = Math.round(Math.min(s.height - size, Math.max(0, (e.clientY - drag.rect.top) * drag.k - drag.dy)) / 8) * 8;
      this.box = [x, y, size]; place();
    };
    stageEl.addEventListener("pointermove", move);
    stageEl.addEventListener("pointerup", () => { if (drag) { drag = null; this.save(); } });
    const sizes = [512, 768, 1024, 1536].filter((v) => v <= Math.min(s.width, s.height));
    const results = r ? h("div", { class: "seed-grid" },
      r.images.crop ? h("figure", {}, h("img", { src: img(r.images.crop, 512), alt: "Original crop" }), h("figcaption", {}, "Original")) : null,
      r.seeds.map((seed, i) => {
        const tok = r.images[`seed${i}`];
        const used = this.o.seed === seed;
        return h("figure", { class: used ? "used" : "" },
          tok ? h("button", { type: "button", class: "seed-pick", title: `Use seed ${seed} for the full pass`, onclick: () => { this.set("seed", seed, true); toast(`Seed ${seed} will be used for the full pass`, "success"); this.renderRight(); } },
            h("img", { src: img(tok, 512), alt: `Seed ${seed}` }))
            : h("div", { class: "seed-wait" }, r.failed?.[String(i)] ? icon("circle-x") : icon("loader-circle", ACTIVE.includes(r.state) ? "spin" : "")),
          h("figcaption", { class: "num" }, h("span", {}, used ? [icon("check"), ` ${seed}`] : String(seed)),
            tok ? h("a", { href: img(tok), target: "_blank", rel: "noopener", title: "Open at full size" }, icon("maximize-2")) : null));
      })) : null;
    return h("div", { class: "panel panel-pad", style: { display: "grid", gap: "12px" } },
      h("div", {}, h("strong", {}, "Seed check"),
        h("div", { class: "faint", style: { fontSize: "12.5px" } }, "Drag the square onto a typical patch of skin, run a few seeds on just that crop, then click the one you like. The full pass uses it on every tile.")),
      stageEl,
      h("div", { class: "row wrap", style: { gap: "12px", alignItems: "end" } },
        field("Crop size", select(sizes.map((v) => [String(v), `${v} px`]), String(this.box[2]), (v) => {
          const size = parseInt(v, 10); const [x, y] = this.box;
          this.box = [Math.min(x, s.width - size), Math.min(y, s.height - size), size]; this.save(); this.renderRight();
        })),
        field("Seeds", select(["2", "4", "6", "8"].map((v) => [v, v]), String(this.seedCount || 4), (v) => { this.seedCount = parseInt(v, 10); })),
        btn(this.busy && this.run.kind === "seeds" ? "Running…" : "Run seed check", () => this.startSeeds(), { cls: "primary", ico: "dices", disabled: this.busy || !this.o.model || !this.o.controlnet })),
      h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } }, `Seeds start at ${this.o.seed} (your current seed) and step from there.`),
      results);
  }

  resultEl() {
    const r = this.run?.kind === "pass" && this.run.source === this.src.key && this.run.state === "done" ? this.run : null;
    if (!r) {
      return h("div", { class: "panel empty" }, icon("git-compare"), h("h2", {}, this.busy && this.run.kind === "pass" ? "Working on it…" : "No result yet"),
        h("p", {}, "When a pass finishes, the before and after appear here with the colour-shift check."));
    }
    const s = this.src, st = r.stats || {};
    const after = h("img", { src: img(r.images.result), alt: "After", draggable: "false" });
    const afterWrap = h("div", { class: "ba-after" }, after);
    const handle = h("div", { class: "ba-handle" });
    const cmp = h("div", { class: "ba", style: { aspectRatio: `${s.width} / ${s.height}`, width: fitWidth(s) } },
      h("img", { src: img(s.preview), alt: "Before", draggable: "false" }), afterWrap, handle,
      h("span", { class: "ba-tag left" }, "Before"), h("span", { class: "ba-tag right" }, "After"));
    const setPos = (f) => { afterWrap.style.clipPath = `inset(0 0 0 ${f * 100}%)`; handle.style.left = `${f * 100}%`; };
    setPos(0.5);
    let down = false;
    const at = (e) => { const b = cmp.getBoundingClientRect(); setPos(Math.min(1, Math.max(0, (e.clientX - b.left) / b.width))); };
    cmp.addEventListener("pointerdown", (e) => { down = true; cmp.setPointerCapture(e.pointerId); at(e); });
    cmp.addEventListener("pointermove", (e) => { if (down) at(e); });
    cmp.addEventListener("pointerup", () => { down = false; });
    const good = (v) => (v == null ? "" : v < 3 ? "ok" : v < 6 ? "warn" : "bad");
    return h("div", { class: "panel panel-pad", style: { display: "grid", gap: "12px" } },
      h("div", { class: "row wrap", style: { justifyContent: "space-between", gap: "10px", alignItems: "center" } },
        h("div", {}, h("strong", {}, r.version ? r.version.split(/[\\/]/).pop() : "Saved"),
          h("div", { class: "faint", style: { fontSize: "12.5px" } }, `${r.results.length} of ${r.tiles_total} tiles · seed ${r.params.seed} · strength ${r.params.denoise}`)),
        h("div", { class: "row", style: { gap: "6px" } },
          btn("Show in folder", () => api.post("/api/texture/reveal", { token: r.images.version }).catch(errorToast), { cls: "small", ico: "folder-open" }),
          h("a", { class: "btn small ghost", href: img(r.images.before_after), target: "_blank", rel: "noopener" }, icon("external-link"), "Side by side"))),
      r.message ? note(r.message) : null,
      cmp,
      h("div", { class: "tex-stats" },
        stat("Mean colour shift", st.mean_de, good(st.mean_de), "ΔE; under 3 is hard to see"),
        stat("95th percentile", st.p95_de, good(st.p95_de), "the strongest 5 % of changes"),
        st.changed_islands ? stat("Islands changed", `${st.changed_islands[0]} of ${st.changed_islands[1]}`, "",
          `${st.skipped_islands?.length || 0} smaller ones kept as they were (listed in _check.md)`) : null,
        st.specks ? stat("Specks cleaned", st.specks.count, st.specks.count ? "warn" : "ok", st.specks.count ? `${st.specks.px} px put back to the source` : "none found") : null),
      st.islands?.length ? h("details", {}, h("summary", { class: "muted" }, `Per island (${st.islands.length}) and per tile`),
        h("div", { class: "row wrap", style: { gap: "24px", alignItems: "start", marginTop: "8px" } },
          table(["Island", "Size (¼)", "ΔE", "ΔL", "Δb (yellow)"], st.islands.map((i) => [i.island, i.px, i.de.toFixed(2), signed(i.dl), signed(i.db)])),
          table(["Tile", "ΔE"], (st.tiles || []).map((t) => [t.tile, t.de > 3 ? `${t.de.toFixed(2)} ⚠` : t.de.toFixed(2)])))) : null,
      h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } }, "Next to the PNG: a .json with every setting, a _check.md with these numbers, and a _before_after.png."));
  }

  versionsEl() {
    const v = this.src?.versions || [];
    if (!v.length) return h("div");
    return h("div", { class: "panel panel-pad tex-versions" },
      h("div", { class: "row", style: { justifyContent: "space-between", alignItems: "center" } }, h("strong", {}, "Versions of this atlas"),
        h("span", { class: "faint", style: { fontSize: "12px" } }, v.some((x) => x.in_gallery) ? "Also in the Gallery" : "")),
      h("div", { class: "tex-version-list" }, v.map((x) => h("button", { type: "button", class: "tex-version", title: `${x.path}\nClick to show it in its folder`,
        onclick: () => api.post("/api/texture/reveal", { token: x.token }).catch(errorToast) },
        h("img", { src: img(x.token, 256), alt: "", loading: "lazy" }),
        h("span", { class: "ellipsis" }, x.name), h("small", { class: "faint num" }, `${x.mean_de != null ? `ΔE ${x.mean_de} · ` : ""}${fmtAgo(x.created)}`)))));
  }
}

// ------------------------------------------------------------------ small builders
function baseName(n) { return String(n).split(/[\\/]/).pop().toLowerCase(); }
function head(title, ...tools) { return h("div", { class: "block-head tex-head" }, h("h2", {}, title), tools.length ? h("div", { class: "tools" }, tools) : null); }
// A small "reset" button for a section. Inside a <summary> it must not open or close the section.
function resetBtn(what, run) {
  return iconBtn("rotate-ccw", `Reset ${what} to the tested defaults`, (e) => { e?.preventDefault?.(); e?.stopPropagation?.(); run(); }, "small reset-btn");
}
// As wide as the panel, but never taller than the window (the grid, crop box and slider stay aligned with the picture).
function fitWidth(s) { return `min(100%, calc((100vh - var(--topbar) - 260px) * ${s.width / s.height}))`; }
function archLabel(a) { return { sdxl: "SDXL", sdxl_vpred: "SDXL v-pred", sd15: "SD 1.5", sd2: "SD 2", zimage: "Z-Image", unknown: "unknown base" }[a] || a || "unknown"; }
function field(label, control, help = "") { return h("label", { class: "field", title: help }, h("span", {}, label), control); }
function note(text) { return h("p", { class: "lora-warn" }, icon("triangle-alert"), h("span", {}, text)); }
function select(options, value, onchange, empty = "") {
  const opts = options.map((o) => (Array.isArray(o) ? o : [o, o]));
  if (value && !opts.some(([v]) => v === value)) opts.unshift([value, `${value} (missing)`]);
  return h("select", { onchange: (e) => onchange(e.target.value) },
    empty ? h("option", { value: "", selected: !value }, empty) : null,
    opts.map(([v, l]) => h("option", { value: v, selected: v === value }, String(l).replace(/\\/g, "/"))));
}
function num(label, value, min, max, step, onchange, help = "") {
  const input = h("input", { type: "number", min, max, step, value });
  input.addEventListener("change", () => { let v = parseFloat(input.value); if (Number.isNaN(v)) v = value; v = Math.min(max, Math.max(min, v)); input.value = v; onchange(v); });
  return h("label", { class: "field", title: help }, h("span", {}, label), input);
}
function slider(label, value, min, max, step, onchange, help = "") {
  const out = h("output", { class: "num" }, Number(value).toFixed(2));
  const range = h("input", { type: "range", min, max, step, value, "aria-label": label,
    oninput: () => { out.textContent = Number(range.value).toFixed(2); onchange(parseFloat(range.value)); } });
  return h("label", { class: "field", title: help }, h("span", { class: "row", style: { justifyContent: "space-between" } }, label, out), range);
}
function stat(label, value, cls, help) {
  return h("div", { class: `tex-stat ${cls}`, title: help }, h("span", { class: "faint" }, label),
    h("strong", { class: "num" }, typeof value === "number" ? value.toFixed(2) : value ?? "–"), h("small", { class: "faint" }, help));
}
function table(head, rows) {
  return h("table", { class: "tex-table" }, h("thead", {}, h("tr", {}, head.map((x) => h("th", {}, x)))),
    h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c) => h("td", { class: "num" }, String(c)))))));
}
function signed(v) { return `${v >= 0 ? "+" : ""}${Number(v).toFixed(2)}`; }
