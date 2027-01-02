// Materials: PBR materials from a picture or a prompt with Comfy Tatami, a 3D preview, and exports for
// Unity (Built-in/VRChat, URP, HDRP), Blender, Unreal and glTF.
import { h, icon, iconBtn, btn, clear, append, fmtBytes, fmtAgo } from "../dom.js";
import { api, qs } from "../api.js";
import { openAtelierModels } from "../atelier-models.js";
import { store, on } from "../store.js";
import { toast, errorToast, confirmDialog } from "../ui.js";
import { MaterialViewer } from "../matview.js";

export function mount(root) { const v = new MaterialsView(root); v.init(); return v; }

const file = (token, w = 0) => "/api/materials/file?" + qs({ t: token, w: w || "" });
const ACTIVE = ["preparing", "running", "finishing"];
const MAP_ORDER = ["basecolor", "normal", "height", "roughness", "ao"];
const CHANNELS = [[0, "Lit"], [1, "Base colour"], [2, "Normal"], [3, "Roughness"], [4, "AO"], [5, "Height"], [6, "Metal"]];
const SHAPES = [["sphere", "Sphere"], ["cube", "Cube"], ["plane", "Tile"]];
const SURFACES = ["weathered oak floor planks", "mossy cobblestone path", "rough sandstone cliff face", "brushed steel plate with scratches",
  "red brick wall with grey mortar", "forest floor with leaves and twigs", "ceramic floor tiles, white and blue", "woven tatami mat",
  "rusty corrugated metal", "dry cracked desert ground", "old leather with creases", "polished marble with gold veins"];

class MaterialsView {
  constructor(root) {
    this.root = root; this.offs = [];
    this.mode = "picture";       // picture | prompt
    this.src = null;             // the open picture
    this.o = { maps: [...MAP_ORDER], tile: null, work_size: 0, name: "", targets: ["unity", "blender"] };
    this.tx = { prompt: "", size: 2048, count: 1, seed: "", then: false };
    this.painted = [];           // pictures painted from prompts this session
    this.sel = null;             // the material shown on the right
    this.metal = { picking: false, points: [], tolerance: 14 };
    this.busy = {};
  }

  async init() {
    append(this.root, h("div", { class: "page wide" },
      h("div", { class: "page-head" },
        h("div", {}, h("h1", {}, "Materials"),
          h("p", {}, "PBR materials from one flat picture or a prompt: base colour, normal, height, roughness and AO with Comfy Tatami, ready for Unity, Blender, Unreal and glTF.")),
        h("div", { class: "actions" }, btn("Uninstall models", () => openAtelierModels("materials"), { cls: "small", ico: "trash-2" }), this.folderBtn = btn("Materials folder", () => this.reveal(this.st?.folder), { cls: "small ghost", ico: "folder-open" }))),
      h("div", { class: "describe-grid mat-grid" },
        this.left = h("section", { class: "panel panel-pad tex-left" }),
        this.right = h("section", { class: "tex-right" }))));
    this.offs.push(on("materials", (d) => this.onEvent(d)));
    this.offs.push(on("job", (j) => this.onJob(j)));
    this.offs.push(on("download", () => this.refreshEngines()));
    this.offs.push(on("models_changed", () => this.refreshEngines()));
    this.offs.push(on("comfy", (c) => { if (c?.online !== this.wasOnline) { this.wasOnline = c?.online; this.refreshEngines(); } }));
    let saved = {};
    try { saved = (await api.get("/api/ui-state")).materials || {}; } catch { /* first run */ }
    Object.assign(this.o, saved.o || {});
    Object.assign(this.tx, saved.tx || {});
    this.mode = saved.mode === "prompt" ? "prompt" : "picture";
    this.view = { shape: "sphere", tiling: 2, channel: 0, ...(saved.view || {}) };
    await this.load();
    this.offs.push(on("materials:open", (src) => { store.pendingMaterial = null; this.openSource(src); }));
    if (store.pendingMaterial) { this.openSource(store.pendingMaterial); store.pendingMaterial = null; }
    else if (saved.path) this.openSource({ path: saved.path }, true);
    const first = this.st?.items?.find((i) => i.id === saved.sel) || this.st?.items?.[0];
    if (first) this.select(first);
    this.renderLeft(); this.renderRight();
  }

  unmount() { this.flush(); this.offs.forEach((f) => f()); this.viewer?.destroy(); }
  save() { clearTimeout(this.timer); this.timer = setTimeout(() => this.flush(), 400); }
  flush() {
    clearTimeout(this.timer);
    api.post("/api/ui-state", { key: "materials", value: { o: this.o, tx: { ...this.tx }, mode: this.mode, path: this.src?.path || "",
      sel: this.sel?.id, view: this.view } }).catch(() => {});
  }

  async load() {
    try { this.st = await api.get("/api/materials/status"); } catch (e) { errorToast(e); this.st = null; }
  }
  async refreshEngines() {
    clearTimeout(this.engTimer);
    this.engTimer = setTimeout(async () => { await this.load(); this.renderLeft(); }, 600);
  }

  // ------------------------------------------------------------------ events
  onEvent(d) {
    if (!d) return;
    if (d.item) {
      const items = this.st?.items || [];
      const i = items.findIndex((x) => x.id === d.item.id);
      if (i >= 0) items[i] = d.item; else items.unshift(d.item);
      if (this.sel?.id === d.item.id || (!this.sel && d.item)) {
        const was = this.sel?.state;
        this.select(d.item, { keepView: was === d.item.state });
      }
      this.renderLibrary();
      if (d.item.state === "error" && this.sel?.id === d.item.id) toast(d.item.message || "The material failed.", "error");
      return;
    }
    if (d.run) {
      const k = d.run.kind;
      this.busy[k] = false;
      if (d.state === "error") toast(d.message || "That didn't work.", "error");
      else if (k === "texture") {
        this.painted = [...(d.sources || []), ...this.painted].slice(0, 12);
        if (d.sources?.[0] && !d.run.then) this.useSource(d.sources[0]);
        toast(d.sources?.length > 1 ? `${d.sources.length} textures painted. Pick one.` : "Texture painted.", "success");
      } else if (k === "heal") {
        if (d.sources?.[0]) this.useSource(d.sources[0]);
        toast(`The texture tiles now${d.score_before ? ` (seam score ${d.score_before} → ${d.score_after})` : ""}.`, "success");
      }
      this.renderLeft();
    }
  }

  onJob(j) {
    if (!j?.summary?.material) return;
    this.jobs = this.jobs || {};
    this.jobs[j.id] = j;
    if (this.sel?.job === j.id) this.renderProgress();
    if (["texture", "heal"].includes(j.summary.material.kind)) this.renderActionState();
  }

  // ------------------------------------------------------------------ actions
  async openSource(body, quiet = false) {
    this.opening = true; this.renderLeft();
    try {
      const s = await api.post("/api/materials/open", body);
      this.useSource(s);
    } catch (e) { if (!quiet) errorToast(e); }
    this.opening = false; this.renderLeft();
  }

  useSource(s) {
    this.src = s; this.mode = "picture";
    this.o.tile = null;              // follow the picture's own tiling until changed
    if (!this.o.nameTouched) this.o.name = "";
    this.save(); this.renderLeft();
  }

  async upload(f) {
    if (f.size > 90 * 1024 * 1024) return toast("That file is over 90 MB. Paste its path instead.", "warn");
    try {
      const res = await api.upload("/api/upload?" + qs({ name: f.name }), f);
      this.openSource({ upload: res.name });
    } catch (e) { errorToast(e); }
  }

  async download(group) {
    try { await api.post("/api/materials/download", { group }); toast("Downloading. Progress shows in the Library's Downloads.", "info"); }
    catch (e) { errorToast(e); }
    this.refreshEngines();
  }

  tileOn() { return this.o.tile ?? (this.src ? !!this.src.tiles && !this.src.atlas : true); }

  async make() {
    if (!this.src) return toast("Choose a picture first.", "info");
    if (!store.comfy.online) return toast("ComfyUI isn't running yet.", "warn");
    this.busy.make = true; this.renderActionState();
    try {
      const rec = await api.post("/api/materials/make", { source: this.src.key, maps: this.o.maps, tile: this.tileOn(),
        work_size: this.o.work_size, name: this.o.name, targets: this.o.targets });
      (this.st.items = this.st.items || []).unshift(rec);
      this.select(rec); this.renderLibrary();
    } catch (e) { errorToast(e); }
    this.busy.make = false; this.renderActionState();
  }

  async paint() {
    if (!this.tx.prompt.trim()) return toast("Describe the surface first.", "info");
    if (!store.comfy.online) return toast("ComfyUI isn't running yet.", "warn");
    this.busy.texture = true; this.renderActionState();
    try {
      await api.post("/api/materials/texture", { prompt: this.tx.prompt, size: this.tx.size, count: this.tx.count,
        seed: this.tx.seed === "" ? undefined : this.tx.seed, tile: true,
        then: this.tx.then ? { maps: this.o.maps, work_size: this.o.work_size, name: this.o.name, targets: this.o.targets } : null });
      toast(this.tx.then ? "Painting the texture, then making the material…" : "Painting the texture…", "info");
    } catch (e) { errorToast(e); this.busy.texture = false; }
    this.renderActionState();
  }

  async heal() {
    if (!this.src) return;
    this.busy.heal = true; this.renderActionState();
    try {
      await api.post("/api/materials/heal", { source: this.src.key, prompt: this.healPrompt || "" });
      toast("Mending the seams with Z-Image…", "info");
    } catch (e) { errorToast(e); this.busy.heal = false; }
    this.renderActionState();
  }

  async reveal(pathOrToken, isToken = false) {
    if (!pathOrToken) return;
    try {
      if (isToken) await api.post("/api/materials/reveal", { token: pathOrToken });
      else if (this.sel?.folder_token) await api.post("/api/materials/reveal", { token: this.sel.folder_token });
    } catch (e) { errorToast(e); }
  }

  // ------------------------------------------------------------------ left panel
  renderLeft() {
    if (!this.left) return;
    clear(this.left);
    const st = this.st;
    if (!st) { append(this.left, h("p", { class: "muted" }, "Atelier couldn't read the Materials status.")); return; }
    append(this.left,
      this.enginesEl(),
      h("div", { class: "seg", role: "tablist", "aria-label": "Start from" },
        [["picture", "From a picture"], ["prompt", "From a prompt"]].map(([k, l]) => h("button", { type: "button", "aria-pressed": String(this.mode === k),
          onclick: () => { this.mode = k; this.save(); this.renderLeft(); } }, l))),
      this.mode === "prompt" ? this.promptEl() : this.sourceEl(),
      this.optionsEl(),
      h("div", { class: "tex-action" }, this.actionEl = h("div", { style: { display: "grid", gap: "8px" } })),
      h("p", { class: "faint tex-save" }, icon("folder"), h("span", {}, "Each material is saved as a folder in ", h("span", { class: "path" }, st.folder),
        ". Change it in Settings → Generation.")));
    this.renderActionState();
  }

  enginesEl() {
    const e = this.st.engines;
    const rows = [];
    for (const [k, g] of Object.entries(e)) {
      if (g.ready && g.nodes !== false) continue;
      const dl = g.downloading.length;
      rows.push(h("div", { class: "mat-engine" },
        h("div", {}, h("strong", {}, g.label), h("small", { class: "faint" }, ` · ${g.licence}`),
          h("p", { class: "muted", style: { margin: "2px 0 0", fontSize: "12.5px" } }, g.blurb)),
        g.nodes === false ? h("p", { class: "lora-warn" }, icon("triangle-alert"), h("span", {}, `Needs ComfyUI 0.49 or newer (yours is ${this.st.comfy_version || "older"}). Update ComfyUI.`)) : null,
        !g.ready ? h("div", { class: "row", style: { gap: "8px", alignItems: "center" } },
          btn(dl ? "Downloading…" : `Download ${fmtBytes(g.size)}`, () => this.download(k), { cls: "small primary", ico: "download", disabled: !!dl }),
          h("small", { class: "faint" }, `${g.missing.length} file${g.missing.length === 1 ? "" : "s"} missing`)) : null));
    }
    if (!rows.length) return null;
    return h("div", { class: "mat-engines" }, h("span", { class: "label-sm" }, "Models"), rows);
  }

  sourceEl() {
    const s = this.src;
    const pathIn = h("input", { type: "text", placeholder: "Paste a path, e.g. D:\\Textures\\bark.jpg", "aria-label": "Path of the picture",
      onkeydown: (e) => { if (e.key === "Enter") go(); } });
    const go = () => { const v = pathIn.value.trim().replace(/^"|"$/g, ""); if (v) this.openSource({ path: v }); };
    const input = h("input", { type: "file", accept: "image/png,image/jpeg,image/webp,.tga,.tif,.tiff", class: "hidden", onchange: () => input.files[0] && this.upload(input.files[0]) });
    const box = h("div", { class: "tex-source" + (s ? " has" : "") },
      s ? h("img", { src: file(s.preview, 256), alt: "" }) : icon(this.opening ? "loader-circle" : "image-plus", this.opening ? "spin" : ""),
      h("div", { class: "tex-source-info" },
        s ? [h("strong", { title: s.path }, s.name), h("span", { class: "faint num" }, `${s.width} × ${s.height}${s.atlas ? " · UV atlas (transparent parts)" : ""}`)]
          : h("span", { class: "muted" }, this.opening ? "Reading the picture…" : "Drop a flat, top-down picture of a surface here, choose it, or paste its path."),
        h("div", { class: "row wrap", style: { gap: "6px" } },
          btn(s ? "Choose another" : "Choose file", () => input.click(), { cls: "small", ico: "folder-open" }))));
    box.addEventListener("dragover", (e) => { e.preventDefault(); box.classList.add("over"); });
    box.addEventListener("dragleave", () => box.classList.remove("over"));
    box.addEventListener("drop", (e) => { e.preventDefault(); box.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) this.upload(f); });
    let status = null;
    if (s && s.atlas) {
      status = h("p", { class: "mat-note" }, icon("info"), h("span", {}, "A UV atlas: no tiling, the transparency is kept and every map is padded outward from the islands so mipmaps don't bleed. Tatami is trained on flat surfaces, so painted faces and eyes come out less reliably than cloth, leather, metal or skin areas."));
    } else if (s) {
      status = s.tiles
        ? h("p", { class: "mat-ok" }, icon("circle-check"), h("span", {}, `Tiles seamlessly (seam score ${s.seam_score}).`))
        : h("div", { class: "mat-note" }, icon("triangle-alert"), h("div", {},
          h("span", {}, `This picture doesn't tile (seam score ${s.seam_score}; under 1.8 tiles). Fine for a single surface or a UV texture; for floors and walls, mend the seams first.`),
          h("div", { class: "row", style: { gap: "6px", marginTop: "6px" } },
            btn(this.busy.heal ? "Mending…" : "Make it tile", () => this.heal(), { cls: "small", ico: "grid-3x3", disabled: this.busy.heal || !this.st.engines.zimage.ready,
              title: "Z-Image repaints only a cross through the middle after rolling the picture by half, so its edges meet seamlessly." }))));
    }
    const recent = this.painted.length ? h("div", { class: "mat-painted" }, h("span", { class: "label-sm" }, "Painted this session"),
      h("div", { class: "mat-thumbs" }, this.painted.map((p) => h("button", { type: "button", class: "mat-thumb" + (s?.key === p.key ? " on" : ""), title: p.name,
        onclick: () => this.useSource(p) }, h("img", { src: file(p.preview, 160), alt: "" }))))) : null;
    return h("div", { style: { display: "grid", gap: "8px" } }, box,
      h("div", { class: "row", style: { gap: "6px" } }, h("div", { class: "grow" }, pathIn), btn("Open", go, { cls: "small" })), input, status, recent);
  }

  promptEl() {
    const t = this.tx;
    const ta = h("textarea", { rows: 3, value: t.prompt, placeholder: "weathered oak floor planks with knots", "aria-label": "Describe the surface",
      oninput: (e) => { t.prompt = e.target.value; this.save(); } });
    return h("div", { style: { display: "grid", gap: "10px" } },
      h("label", { class: "field" }, h("span", {}, "Describe the surface"), ta),
      h("div", { class: "chips" }, SURFACES.slice(0, 8).map((x) => h("button", { type: "button", class: "chip suggest", onclick: () => { t.prompt = x; ta.value = x; this.save(); } }, x))),
      h("p", { class: "faint", style: { margin: 0, fontSize: "12px" } }, "A short description is wrapped in a seamless, top-down texture prompt. Write 120+ characters (or say “top-down”) to use your own words exactly."),
      h("div", { class: "grid2" },
        h("label", { class: "field" }, h("span", {}, "Size"), sel(this.st.texture_sizes.map((x) => [x, `${x} px`]), t.size, (v) => { t.size = +v; this.save(); })),
        h("label", { class: "field" }, h("span", {}, "Variations"), sel([1, 2, 3, 4].map((x) => [x, String(x)]), t.count, (v) => { t.count = +v; this.save(); })),
        h("label", { class: "field" }, h("span", {}, "Seed", h("small", { class: "faint" }, " empty = random")),
          h("input", { type: "number", min: 0, value: t.seed, onchange: (e) => { t.seed = e.target.value === "" ? "" : Math.max(0, parseInt(e.target.value, 10) || 0); this.save(); } }))),
      h("label", { class: "switch" }, h("input", { type: "checkbox", checked: t.then, onchange: (e) => { t.then = e.target.checked; this.save(); } }), "Make the material right after (first variation)"),
      this.painted.length ? h("div", { class: "mat-thumbs" }, this.painted.map((p) => h("button", { type: "button", class: "mat-thumb", title: "Use this texture",
        onclick: () => this.useSource(p) }, h("img", { src: file(p.preview, 160), alt: "" })))) : null,
      !this.st.engines.zimage.ready ? h("p", { class: "lora-warn" }, icon("triangle-alert"), h("span", {}, "Painting needs Z-Image Turbo (download it above).")) : null);
  }

  optionsEl() {
    const o = this.o, st = this.st;
    const tile = this.tileOn();
    return h("div", { style: { display: "grid", gap: "12px" } },
      h("div", { style: { display: "grid", gap: "6px" } }, h("span", { class: "label-sm" }, "Maps"),
        h("div", { class: "chips" }, MAP_ORDER.map((m) => h("button", { type: "button", class: "chip" + (o.maps.includes(m) ? " on" : ""),
          onclick: () => { o.maps = o.maps.includes(m) ? o.maps.filter((x) => x !== m) : [...o.maps, m]; this.save(); this.renderLeft(); } }, st.maps[m]))),
        !o.maps.includes("basecolor") ? h("small", { class: "faint" }, "Without Tatami's base colour, your picture is used as the base colour (its lighting stays in).") : null),
      h("div", { class: "grid2" },
        h("label", { class: "field", title: "Tatami was trained on 1024 px crops of 2048 px renders. 2048 is the sweet spot; larger works to a degree and takes longer." },
          h("span", {}, "Work size"), sel(st.work_sizes.map((x) => [x, x ? `${x} px` : "Auto (up to 2048)"]), o.work_size, (v) => { o.work_size = +v; this.save(); })),
        h("label", { class: "field" }, h("span", {}, "Name"), h("input", { type: "text", value: o.name, placeholder: this.src ? this.src.name.replace(/\.[^.]+$/, "") : "material",
          oninput: (e) => { o.name = e.target.value; o.nameTouched = !!e.target.value; this.save(); } }))),
      h("label", { class: "switch", title: this.src?.atlas ? "UV atlases never tile." : "Wraps the model's attention and the VAE around the edges so the maps tile too." },
        h("input", { type: "checkbox", checked: tile, disabled: !!this.src?.atlas, onchange: (e) => { o.tile = e.target.checked; this.save(); } }), "Seamless (the maps tile)"),
      h("div", { style: { display: "grid", gap: "6px" } }, h("span", { class: "label-sm" }, "Export for"),
        h("div", { class: "chips" }, Object.entries(st.targets).map(([k, l]) => h("button", { type: "button", class: "chip" + (o.targets.includes(k) ? " on" : ""), title: l,
          onclick: () => { o.targets = o.targets.includes(k) ? o.targets.filter((x) => x !== k) : [...o.targets, k]; this.save(); this.renderLeft(); } }, l.split(" (")[0])))));
  }

  renderActionState() {
    if (!this.actionEl) return;
    clear(this.actionEl);
    const st = this.st;
    if (this.mode === "prompt") {
      append(this.actionEl, btn(this.busy.texture ? "Painting…" : "Paint texture", () => this.paint(), { cls: "primary big", ico: "brush",
        disabled: this.busy.texture || !st?.engines.zimage.ready || !store.comfy.online }),
        h("small", { class: "faint" }, `Z-Image Turbo, ${TEXT_HINT}`));
      return;
    }
    const ready = st?.engines.tatami.ready && st.engines.tatami.nodes !== false;
    append(this.actionEl, btn(this.busy.make ? "Starting…" : "Make material", () => this.make(), { cls: "primary big", ico: "layers",
      disabled: this.busy.make || !this.src || !ready || !store.comfy.online || !this.o.maps.length }),
      h("small", { class: "faint" }, !store.comfy.online ? "ComfyUI isn't running." : !ready ? "Download Comfy Tatami first." :
        `${this.o.maps.length} map${this.o.maps.length === 1 ? "" : "s"} · about ${Math.max(15, this.o.maps.length * 12)} s on a fast GPU, plus about 30 s the first time to load the model.`));
  }

  // ------------------------------------------------------------------ right panel
  select(rec, { keepView = false } = {}) {
    const changed = this.sel?.id !== rec.id || this.sel?.state !== rec.state || JSON.stringify(this.sel?.previews) !== JSON.stringify(rec.previews);
    this.sel = rec; this.save();
    if (changed || !keepView) this.renderRight();
  }

  renderRight() {
    if (!this.right) return;
    clear(this.right);
    this.viewer?.destroy(); this.viewer = null;
    const r = this.sel;
    append(this.right, r ? this.materialEl(r) : this.emptyEl(), this.libEl = h("div"));
    this.renderLibrary();
  }

  emptyEl() {
    return h("div", { class: "panel panel-pad mat-empty" },
      h("h2", {}, "How it works"),
      h("ol", {},
        h("li", {}, "Start from a flat, top-down picture of a surface (a phone photo straight down works), or describe one and let Z-Image paint a seamless texture."),
        h("li", {}, "Comfy Tatami estimates five maps in one step each: base colour with the lighting taken out, normal, height, roughness and ambient occlusion."),
        h("li", {}, "Check it on a sphere, cube or tile, set metal parts (Tatami has no metalness map), and export for your engine.")),
      h("p", { class: "muted" }, "For avatars, open a UV texture with transparent parts: Atelier keeps the islands and pads the maps for Unity. For skin detail without AI, the Texture page's Maps tab is still there."));
  }

  materialEl(r) {
    const wrap = h("div", { style: { display: "grid", gap: "16px" } });
    const active = ACTIVE.includes(r.state);
    append(wrap, h("div", { class: "row", style: { alignItems: "baseline", gap: "10px", flexWrap: "wrap" } },
      h("h2", { class: "mat-title" }, r.name), h("span", { class: "faint num" }, `${r.width} × ${r.height}${r.tile ? " · tiles" : ""}${r.atlas ? " · UV atlas" : ""}`),
      h("span", { class: "grow" }),
      r.state === "done" ? btn("Open folder", () => this.reveal(r.folder_token, true), { cls: "small", ico: "folder-open" }) : null));
    if (active || r.state === "error") {
      append(wrap, h("div", { class: "panel panel-pad mat-progress" }, this.progEl = h("div"),
        r.state === "error" ? h("p", { class: "lora-warn" }, icon("circle-alert"), h("span", {}, r.message || "Failed")) : null));
      this.renderProgress();
      if (!r.previews?.basecolor) return wrap;
    }
    // 3D view
    const canvas = h("canvas", { class: "mat-canvas", "aria-label": "3D preview of the material. Drag to turn, Shift+drag to move the light, wheel to zoom." });
    const vw = this.view;
    const tools = h("div", { class: "mat-viewtools" },
      h("div", { class: "seg" }, SHAPES.map(([k, l]) => h("button", { type: "button", "aria-pressed": String(vw.shape === k), onclick: () => { vw.shape = k; this.viewer?.setShape(k); this.save(); this.refreshTools(); } }, l))),
      h("div", { class: "seg" }, CHANNELS.map(([k, l]) => h("button", { type: "button", "aria-pressed": String(vw.channel === k), onclick: () => { vw.channel = k; this.viewer?.set({ channel: k }); this.save(); this.refreshTools(); } }, l))),
      r.tile ? h("div", { class: "seg", title: "Hides the repeat the way the exported Unity shader and Blender material do" },
        [[0, "Plain"], [1, "Macro"], [2, "Hex"]].map(([k, l]) => h("button", { type: "button", "aria-pressed": String(this.antiView(r) === k),
          onclick: (e) => { this.antiPick = k; this.viewer?.set({ anti: k }); e.target.parentElement.querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", String(i === k))); } }, l))) : null,
      h("label", { class: "mat-range" }, h("span", { class: "faint" }, "Repeat"), h("input", { type: "range", min: 1, max: 12, step: 1, value: vw.tiling,
        oninput: (e) => { vw.tiling = +e.target.value; this.viewer?.set({ tiling: vw.tiling }); this.save(); } })));
    this.toolsEl = tools;
    append(wrap, h("div", { class: "mat-stage" }, canvas, tools,
      h("small", { class: "mat-hint faint" }, "Drag to turn · Shift+drag moves the light · wheel zooms")));
    queueMicrotask(() => this.startViewer(canvas, r));
    // maps strip
    const pv = r.previews || {};
    append(wrap, h("div", { class: "mat-maps" }, ["basecolor", "normal", "height", "roughness", "ao", "metallic", "tilesheet"].filter((k) => pv[k]).map((k) =>
      h("a", { class: "mat-map", href: file(pv[k]), target: "_blank", title: "Open full size" }, h("img", { src: file(pv[k], 256), alt: "", loading: "lazy" }),
        h("span", {}, { basecolor: "Base colour", normal: "Normal (OpenGL)", height: "Height", roughness: "Roughness", ao: "AO", metallic: "Metal", tilesheet: "Tiling check 2×2" }[k])))));
    if (r.state === "done") append(wrap, this.adjustEl(r), this.realismEl(r), this.exportEl(r));
    return wrap;
  }

  refreshTools() {
    if (!this.toolsEl) return;
    const [shapes, chans] = this.toolsEl.querySelectorAll(".seg");
    shapes.querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", String(SHAPES[i][0] === this.view.shape)));
    chans.querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", String(CHANNELS[i][0] === this.view.channel)));
  }

  startViewer(canvas, r) {
    if (!canvas.isConnected) return;
    try { this.viewer = new MaterialViewer(canvas); } catch (e) { console.error(e); return; }
    if (!this.viewer.ok) { canvas.replaceWith(h("p", { class: "muted" }, "This window has no WebGL 2, so the 3D preview is off. The maps below are fine.")); return; }
    const o = r.options || {};
    this.viewer.set({ tiling: this.view.tiling, channel: this.view.channel, normalScale: 1, metalAll: o.metal === "all", anti: this.antiView(r) });
    this.viewer.setShape(this.view.shape);
    const pv = r.previews || {};
    const u = (k) => pv[k] ? file(pv[k]) + "&v=" + (r.finished || 0) + (r.options?.metal || "") : null;
    this.viewer.load({ basecolor: u("basecolor"), normal: u("normal"), roughness: u("roughness"), ao: u("ao"), height: u("height"), metallic: u("metallic") });
  }

  antiView(r) {
    if (!r.tile) return 0;
    if (this.antiPick != null && this.antiFor === r.id) return this.antiPick;
    this.antiFor = r.id; this.antiPick = null;
    return { hex: 2, macro: 1 }[r.anti_tiling_mode] || 0;
  }

  realismEl(r) {
    const o = { ...(r.options || {}) };
    const apply = async (patch) => {
      Object.assign(o, patch);
      try { this.select(await api.post("/api/materials/export", { id: r.id, options: patch })); } catch (e) { errorToast(e); }
    };
    const s = (label, key, help) => {
      const out = h("output", { class: "num" }, `${Math.round((o[key] || 0) * 100)} %`);
      const range = h("input", { type: "range", min: 0, max: 1, step: 0.05, value: o[key] || 0, "aria-label": label,
        oninput: () => { out.textContent = `${Math.round(range.value * 100)} %`; }, onchange: () => apply({ [key]: parseFloat(range.value) }) });
      return h("label", { class: "field", title: help }, h("span", { class: "row", style: { justifyContent: "space-between" } }, label, out), range);
    };
    const hex = (c) => "#" + (c || [0.23, 0.19, 0.15]).map((v) => Math.round(v * 255).toString(16).padStart(2, "0")).join("");
    const items = this.st?.items || [];
    const family = items.filter((i) => i.id !== r.id && i.state === "done" && (i.variant_of === r.id || (r.variant_of && (i.id === r.variant_of || i.variant_of === r.variant_of))));
    const wearOn = ["wear_dirt", "wear_edges", "wear_stains", "wear_moss"].some((k) => (o[k] || 0) > 0);
    const vary = { count: 2, strength: 0.5, ...(this.vary || {}) };
    this.vary = vary;
    const antiNames = { hex: "hex tiling + macro", macro: "macro variation only", off: "off" };
    return h("details", { class: "panel panel-pad mat-adjust", open: this.realOpen !== false, ontoggle: (e) => { this.realOpen = e.target.open; } },
      h("summary", {}, icon("chevron-right", "chev"), h("strong", {}, "Realism"), h("span", { class: "faint" }, " wear, variations and hiding the repeat")),
      h("div", { style: { display: "grid", gap: "14px", marginTop: "10px" } },
        h("div", { style: { display: "grid", gap: "8px" } },
          h("span", { class: "label-sm" }, "Wear and grime ", h("small", { class: "faint" }, "baked into the maps, still seamless")),
          h("div", { class: "grid2" },
            s("Dirt in the crevices", "wear_dirt", "Darker and more matte in the joints and occluded spots, more in some areas than others."),
            s("Worn edges", "wear_edges", "Raised corners and ridges get lighter, smoother and chipped."),
            s("Stains", "wear_stains", "Big soft rain marks, damp patches and colour shifts. They repeat with the texture, so keep them low on big floors and let anti-tiling do the large-scale variation."),
            s("Moss", "wear_moss", "Green moss and damp in the crevices, in patches. For stone, brick and wood outdoors."),
            s("Patch size", "wear_scale", "Fine speckle (left) or big blotches (right).")),
          h("div", { class: "row", style: { gap: "8px", alignItems: "center", flexWrap: "wrap" } },
            h("label", { class: "row", style: { gap: "6px", alignItems: "center" } }, h("span", { class: "faint" }, "Dirt colour"),
              h("input", { type: "color", value: hex(o.wear_dirt_color), "aria-label": "Dirt colour", onchange: (e) => apply({ wear_dirt_color: e.target.value }) })),
            btn("New random pattern", () => apply({ wear_seed: Math.floor(Math.random() * 2 ** 31) }), { cls: "small ghost", ico: "dices", disabled: !wearOn }),
            wearOn ? btn("Clear wear", () => apply({ wear_dirt: 0, wear_edges: 0, wear_stains: 0, wear_moss: 0 }), { cls: "small ghost", ico: "eraser" }) : null)),
        r.tile ? h("div", { style: { display: "grid", gap: "8px" } },
          h("span", { class: "label-sm" }, "Hide the repeat in Unity and Blender ", h("small", { class: "faint" }, `now: ${antiNames[r.anti_tiling_mode] || "off"}`)),
          h("div", { class: "seg" }, [["auto", "Auto"], ["hex", "Hex tiling"], ["macro", "Macro only"], ["off", "Off"]].map(([k, l]) =>
            h("button", { type: "button", "aria-pressed": String((o.anti_tiling || "auto") === k), onclick: () => { this.antiPick = null; apply({ anti_tiling: k }); } }, l))),
          h("small", { class: "faint" }, "Hex tiling breaks the grid on ground, rock, grass, sand and plaster, but cuts the joints of bricks, tiles, planks and cobbles: those get macro variation only (soft light and dark areas and a big copy of the texture). Auto picks by the name. Unity gets ", h("code", {}, `${r.name}_antitile.mat`), " with the Atelier/Anti-Tiling Standard shader (Built-in pipeline); it can also darken walls near the ground.")) : null,
        r.tile ? h("div", { style: { display: "grid", gap: "8px" } },
          h("span", { class: "label-sm" }, "Variations ", h("small", { class: "faint" }, "new versions of this material, mixed in by big patches")),
          h("div", { class: "row", style: { gap: "10px", alignItems: "end", flexWrap: "wrap" } },
            h("label", { class: "field" }, h("span", {}, "How many"), sel([["1", "1"], ["2", "2"], ["3", "3"], ["4", "4"]], String(vary.count), (v) => { vary.count = +v; })),
            h("label", { class: "field", style: { minWidth: "180px" } }, h("span", {}, "How different"),
              h("input", { type: "range", min: 0.25, max: 0.8, step: 0.05, value: vary.strength, onchange: (e) => { vary.strength = +e.target.value; } })),
            btn("Make variations", async () => {
              try { await api.post("/api/materials/variations", { id: r.id, count: vary.count, strength: vary.strength }); toast("Painting variations; each becomes a material of its own (about a minute each).", "info"); }
              catch (e) { errorToast(e); }
            }, { cls: "small primary", ico: "copy" })),
          family.length ? h("label", { class: "field" }, h("span", {}, "Mix in Unity with"),
            sel([["", "No variation"], ...family.map((i) => [i.id, i.name])], o.mix_with || "", (v) => apply({ mix_with: v || null }))) : null,
          h("small", { class: "faint" }, "Z-Image Turbo repaints this texture (still seamless) and Tatami makes each one's maps. The first one is mixed into the anti-tiling material automatically.")) : null));
  }

  renderProgress() {
    if (!this.progEl || !this.sel) return;
    clear(this.progEl);
    const r = this.sel;
    const j = this.jobs?.[r.job] || store.jobs?.get?.(r.job);
    if (r.state === "error") { append(this.progEl, h("strong", {}, "This material failed")); return; }
    const label = r.state === "finishing" ? "Saving the maps and exports…" : j?.state === "pending" || j?.state === "queued" ? "Waiting in the queue…"
      : j?.stage_label ? `${j.stage_label}…` : "Loading Comfy Tatami (about 20 GB, the first time takes a while)…";
    const pct = r.state === "finishing" ? 100 : Math.round((j?.progress || 0) * 100);
    append(this.progEl, h("div", { class: "row", style: { justifyContent: "space-between" } }, h("strong", {}, label), h("span", { class: "num faint" }, `${pct} %`)),
      h("div", { class: "bar" }, h("i", { style: { width: `${pct}%` } })),
      h("div", { class: "row", style: { marginTop: "8px" } }, btn("Cancel", async () => { try { await api.post(`/api/jobs/${encodeURIComponent(r.job)}/cancel`); } catch (e) { errorToast(e); } }, { cls: "small ghost", ico: "ban" })));
  }

  adjustEl(r) {
    const o = { ...(r.options || {}) };
    const apply = async (patch, extra = {}) => {
      Object.assign(o, patch);
      try { const rec = await api.post("/api/materials/export", { id: r.id, options: patch, ...extra }); this.select(rec); }
      catch (e) { errorToast(e); }
    };
    const s = (label, key, min, max, step, help) => {
      const out = h("output", { class: "num" }, Number(o[key]).toFixed(2));
      const range = h("input", { type: "range", min, max, step, value: o[key], "aria-label": label,
        oninput: () => { out.textContent = Number(range.value).toFixed(2); if (key === "normal_strength") this.viewer?.set({ normalScale: range.value / (o[key] || 1) }); },
        onchange: () => apply({ [key]: parseFloat(range.value) }) });
      return h("label", { class: "field", title: help }, h("span", { class: "row", style: { justifyContent: "space-between" } }, label, out), range);
    };
    const m = this.metal;
    const pick = r.files["maps/basecolor"]?.token;
    const metalPicker = o.metal === "mask" || m.picking ? h("div", { class: "mat-metal" },
      h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } }, "Click the metal parts of the picture (bolts, trims, buckles). Every pixel within the tolerance of a clicked colour becomes metal."),
      pick ? this.metalCanvas(r, pick) : null,
      h("div", { class: "row", style: { gap: "8px", alignItems: "center", flexWrap: "wrap" } },
        h("label", { class: "mat-range" }, h("span", { class: "faint" }, "Tolerance"), h("input", { type: "range", min: 2, max: 50, step: 1, value: m.tolerance, onchange: (e) => { m.tolerance = +e.target.value; if (m.points.length) this.pickMetal(r); } })),
        btn("Undo click", () => { m.points.pop(); if (m.points.length) this.pickMetal(r); }, { cls: "small ghost", disabled: !m.points.length }),
        btn("Use a painted mask…", async () => {
          const p = prompt("Path of a mask picture (white = metal):");
          if (p) { try { this.select(await api.post("/api/materials/metal", { id: r.id, path: p })); } catch (e) { errorToast(e); } }
        }, { cls: "small ghost", ico: "folder-open" }))) : null;
    return h("details", { class: "panel panel-pad mat-adjust", open: this.adjOpen !== false, ontoggle: (e) => { this.adjOpen = e.target.open; } },
      h("summary", {}, icon("chevron-right", "chev"), h("strong", {}, "Adjust"), h("span", { class: "faint" }, " no AI, instant: only the exports are written again")),
      h("div", { class: "grid2", style: { marginTop: "10px" } },
        s("Normal strength", "normal_strength", 0, 3, 0.05, "Steeper or flatter bumps."),
        s("Height contrast", "height_contrast", 0.2, 3, 0.05, "Around 50 % grey."),
        s("Roughness contrast", "rough_contrast", 0, 3, 0.05),
        s("Roughness offset", "rough_offset", -0.5, 0.5, 0.01, "Lower = glossier everywhere (wet look), higher = more matte."),
        s("AO strength", "ao_strength", 0, 2, 0.05),
        h("label", { class: "field" }, h("span", {}, "Base colour"), sel([["tatami", "Tatami (lighting removed)"], ["source", "My picture as it is"]], o.base_from, (v) => apply({ base_from: v })))),
      h("div", { style: { display: "grid", gap: "8px", marginTop: "12px" } },
        h("span", { class: "label-sm" }, "Metal ", h("small", { class: "faint" }, "Tatami has no metalness map")),
        h("div", { class: "seg" }, [["none", "None"], ["all", "All metal"], ["mask", "Pick metal parts"]].map(([k, l]) => h("button", { type: "button", "aria-pressed": String(o.metal === k || (k === "mask" && m.picking && o.metal !== "all" && o.metal !== "none")),
          onclick: () => { if (k === "mask") { m.picking = true; this.renderRight(); if (r.metal_mask) apply({ metal: "mask" }); } else { m.picking = false; m.points = []; apply({ metal: k }); } } }, l))),
        o.metal !== "none" ? s("Metal polish", "metal_polish", 0, 0.8, 0.05, "Makes metal parts glossier than Tatami's roughness says.") : null,
        metalPicker));
  }

  metalCanvas(r, token) {
    const im = h("img", { src: file(this.metalPreview || token, 1024), alt: "Click metal parts", class: "mat-pick" });
    im.addEventListener("click", (e) => {
      const b = im.getBoundingClientRect();
      this.metal.points.push([Math.round((e.clientX - b.left) / b.width * r.width), Math.round((e.clientY - b.top) / b.height * r.height)]);
      this.pickMetal(r);
    });
    return im;
  }

  async pickMetal(r) {
    try {
      const rec = await api.post("/api/materials/metal", { id: r.id, points: this.metal.points, tolerance: this.metal.tolerance });
      this.metalPreview = rec.metal_preview; this.select(rec);
      toast(`Metal: ${(rec.metal_cover * 100).toFixed(1)} % of the picture.`, "info");
    } catch (e) { errorToast(e); }
  }

  exportEl(r) {
    const targets = this.st.targets;
    const files = r.files || {};
    const groups = { unity: "Unity Built-in / VRChat", urp: "Unity URP", hdrp: "Unity HDRP", poiyomi: "Poiyomi Toon", liltoon: "lilToon", unreal: "Unreal", gltf: "glTF", maps: "Plain maps", blender: "Blender" };
    const by = {};
    for (const [k, f] of Object.entries(files)) { const g = k.split("/")[0]; if (groups[g]) (by[g] = by[g] || []).push(f); }
    const dest = h("input", { type: "text", placeholder: "Your Unity project (or its Assets folder)", value: this.lastUnity || "", "aria-label": "Unity project folder" });
    const which = sel(["unity", "urp", "hdrp", "poiyomi", "liltoon"].map((k) => [k, targets[k].split(" (")[0]]), ["poiyomi", "liltoon", "urp"].find((k) => r.targets.includes(k)) && !r.targets.includes("unity") ? ["poiyomi", "liltoon", "urp"].find((k) => r.targets.includes(k)) : "unity", () => {});
    return h("div", { class: "panel panel-pad mat-export" },
      h("div", { class: "row", style: { justifyContent: "space-between", alignItems: "center" } }, h("strong", {}, "Exports"),
        h("div", { class: "row", style: { gap: "6px" } },
          files.readme ? btn("Read me", () => window.open(file(files.readme.token), "_blank"), { cls: "small ghost", ico: "book-open" }) : null,
          this.st.blender ? btn("Open in Blender", async () => { try { await api.post("/api/materials/blender", { id: r.id }); toast("Blender is opening with a sphere and a tile in this material.", "success"); } catch (e) { errorToast(e); } }, { cls: "small", ico: "box" }) : null)),
      h("div", { class: "chips", style: { margin: "10px 0" } }, Object.entries(targets).map(([k, l]) => h("button", { type: "button", class: "chip" + (r.targets.includes(k) ? " on" : ""), title: l,
        onclick: async () => { const t = r.targets.includes(k) ? r.targets.filter((x) => x !== k) : [...r.targets, k]; try { this.select(await api.post("/api/materials/export", { id: r.id, targets: t })); } catch (e) { errorToast(e); } } }, l.split(" (")[0]))),
      h("div", { class: "mat-files" }, Object.entries(by).map(([g, fs]) => h("div", {}, h("span", { class: "label-sm" }, groups[g]),
        h("div", { class: "mat-file-list" }, fs.map((f) => h("a", { href: file(f.token) + "&download=1", title: "Download " + f.name }, icon("download"), f.name)))))),
      h("div", { class: "mat-unity" },
        h("span", { class: "label-sm" }, "Export to a Unity project"),
        h("div", { class: "row", style: { gap: "6px" } }, h("div", { class: "grow" }, dest), which,
          btn("Copy in", async () => {
            const folder = dest.value.trim().replace(/^"|"$/g, "");
            if (!folder) return toast("Paste your Unity project's folder first.", "info");
            this.lastUnity = folder;
            try { const res = await api.post("/api/materials/copy", { id: r.id, target: which.value, folder }); toast(`Copied ${res.files} files to ${res.folder}. Unity imports them with the right settings and the material.`, "success"); }
            catch (e) { errorToast(e); }
          }, { cls: "small primary", ico: "upload" })),
        h("small", { class: "faint" }, "Goes to Assets/Atelier Materials/<name>, with .meta files (normal map type, sRGB off for data maps) and a ready .mat.")));
  }

  renderLibrary() {
    if (!this.libEl) return;
    clear(this.libEl);
    const items = this.st?.items || [];
    if (!items.length) return;
    append(this.libEl, h("div", { class: "panel panel-pad" },
      h("div", { class: "row", style: { justifyContent: "space-between" } }, h("strong", {}, "Your materials"), h("small", { class: "faint" }, `${items.length}`)),
      h("div", { class: "mat-lib" }, items.map((i) => h("div", { class: "mat-lib-item" + (this.sel?.id === i.id ? " on" : "") },
        h("button", { type: "button", class: "mat-lib-pic", onclick: () => this.select(i), title: i.name },
          i.previews?.basecolor ? h("img", { src: file(i.previews.basecolor, 160), alt: "", loading: "lazy" }) : icon(ACTIVE.includes(i.state) ? "loader-circle" : i.state === "error" ? "circle-x" : "layers", ACTIVE.includes(i.state) ? "spin" : "")),
        h("div", { class: "mat-lib-info" }, h("span", { class: "ellipsis" }, i.name), h("small", { class: "faint" }, i.state === "done" ? fmtAgo(i.finished || i.created) : i.state)),
        iconBtn("trash-2", "Remove (the folder goes to the Recycle Bin)", async () => {
          if (!await confirmDialog("Remove this material?", `${i.name}: its folder goes to the Recycle Bin.`, { confirm: "Remove", danger: true })) return;
          try { await api.post("/api/materials/forget", { id: i.id }); this.st.items = items.filter((x) => x.id !== i.id); if (this.sel?.id === i.id) { this.sel = null; this.renderRight(); } else this.renderLibrary(); }
          catch (e) { errorToast(e); }
        }, "small"))))));
  }
}

const TEXT_HINT = "seamless, about 10 s a picture at 2048 px.";

function sel(options, value, onchange) {
  return h("select", { onchange: (e) => onchange(e.target.value) },
    options.map(([v, l]) => h("option", { value: v, selected: String(v) === String(value) }, l)));
}
