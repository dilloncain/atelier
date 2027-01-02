// Image to 3D: a textured .glb model from one picture, with Pixal3D or TRELLIS.2 run by ComfyUI.
import { h, icon, iconBtn, btn, clear, fmtBytes, fmtAgo, fmtDuration, append } from "../dom.js";
import { api, qs } from "../api.js";
import { store, on } from "../store.js";
import { toast, errorToast } from "../ui.js";
import { openAtelierModels } from "../atelier-models.js";
import { glbStage } from "../glbview.js";
import { fileUrl, deleteImages, reveal, openInBlender, modelThumb, viewOf } from "../shared.js";

export function mount(root) { const v = new Model3DView(root); v.init(); return v; }

const DEFAULTS = { model: "pixal3d", detail: 1024, faces: 100000, texture: 2048, background: "remove", seed: -1 };
const LIVE = ["queued", "running"];
const count = (n) => Number(n).toLocaleString();

class Model3DView {
  constructor(root) {
    this.root = root; this.offs = []; this.o = { ...DEFAULTS };
    this.image = null;       // {ref, preview, width, height, name}
    this.jobs = new Set(); this.items = []; this.current = null; this.details = new Map();
  }

  async init() {
    try { const s = await api.get("/api/ui-state"); if (s.model3d) Object.assign(this.o, s.model3d); } catch { /* first run */ }
    this.left = h("section", { class: "panel panel-pad", style: { display: "grid", gap: "16px", alignContent: "start", gridTemplateColumns: "minmax(0, 1fr)", minWidth: 0 } });
    this.jobsEl = h("div", { style: { display: "grid", gap: "10px" } });
    this.main = h("div", {});
    this.strip = h("div", { class: "m3d-strip" });
    append(this.root, h("div", { class: "page wide" },
      h("div", { class: "page-head" }, h("div", {}, h("h1", {}, "Image to 3D"),
        h("p", {}, "Turn one picture into a textured 3D model (.glb) on your own GPU."))),
      h("div", { class: "describe-grid video-grid" }, this.left,
        h("section", { style: { display: "grid", gap: "16px", alignContent: "start", minWidth: 0 } }, this.jobsEl, this.main, this.strip, this.notes()))));
    if (store.pendingModel3d) { this.image = store.pendingModel3d; store.pendingModel3d = null; }
    if (store.pendingModel3dState) { this.take(store.pendingModel3dState); store.pendingModel3dState = null; }
    this.offs.push(
      on("model3d:load", (img) => { store.pendingModel3d = null; this.image = img; this.renderLeft(); }),
      on("model3d:reuse", (r) => { store.pendingModel3dState = null; this.take(r); this.renderLeft(); }),
      on("job", (j) => this.onJob(j)),
      on("snapshot", () => { this.resync(); this.loadStatus(); this.loadList(); }),
      on("model3d_done", (d) => this.loadList(d.items?.[0]?.id)),
      on("gallery_added", () => this.loadList()),
      on("gallery_removed", (d) => { if (d.ids.some((id) => this.items.some((x) => x.id === id))) this.loadList(); }),
      on("download", (d) => { if (["done", "error", "cancelled"].includes(d.state)) this.loadStatus(); else this.renderProgress(); }),
      on("models_changed", () => this.loadStatus()),
      on("comfy", (c) => { if (c?.online !== this.wasOnline) { this.wasOnline = c?.online; this.loadStatus(); } else this.updateButton(); }));
    this.wasOnline = store.comfy?.online;
    this.paste = (e) => {
      const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
      if (f) { e.preventDefault(); this.upload(f); }
    };
    this.keys = (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); this.generate(); } };
    document.addEventListener("paste", this.paste); document.addEventListener("keydown", this.keys);
    this.resync();
    await Promise.all([this.loadStatus(), this.loadList()]);
  }

  unmount() {
    if (this.saveTimer) { clearTimeout(this.saveTimer); this.store(); }
    this.offs.forEach((f) => f());
    document.removeEventListener("paste", this.paste); document.removeEventListener("keydown", this.keys);
    this.stage?.destroy(); this.gone = true;
  }

  store() { this.saveTimer = null; api.post("/api/ui-state", { key: "model3d", value: this.o }).catch(() => {}); }
  save() { clearTimeout(this.saveTimer); this.saveTimer = setTimeout(() => this.store(), 300); }

  /** Settings of an earlier model. */
  take(r) {
    for (const k of Object.keys(DEFAULTS)) if (r[k] !== undefined && r[k] !== null) this.o[k] = r[k];
    if (r.image) this.image = { ref: r.image, preview: r.image.endsWith(" [output]") ? fileUrl(r.image.slice(0, -9)) : null, name: r.name || r.image };
    this.save();
    toast("Settings loaded", "success");
  }

  async loadStatus() {
    try { this.st = await api.get("/api/model3d/status"); } catch (e) { return errorToast(e); }
    if (!this.st.models[this.o.model]) this.o.model = DEFAULTS.model;
    if (!this.gone) this.renderLeft();
  }

  async loadList(show = null) {
    let items;
    try { items = (await api.get("/api/gallery?" + qs({ type: "model", limit: 60 }))).items; } catch { return; }
    if (this.gone) return;
    this.items = items;
    const before = this.current;
    if (show && items.some((x) => x.id === show)) this.current = show;
    else if (!items.some((x) => x.id === this.current)) this.current = items[0]?.id || null;
    if (this.current !== before || !this.drawn) this.renderMain();
    this.renderStrip();
  }

  get m() { return this.st.models[this.o.model]; }

  // ------------------------------------------------------------------ left
  renderLeft() {
    if (!this.st) return;
    const o = this.o, st = this.st, focus = this.left.contains(document.activeElement) ? document.activeElement.getAttribute("aria-label") : null;
    const top = document.scrollingElement?.scrollTop || 0;
    this.left.style.minHeight = `${this.left.offsetHeight}px`;
    clear(this.left);
    append(this.left,
      h("div", { style: { display: "grid", gap: "6px" } },
        h("div", { class: "seg model-seg", role: "group", "aria-label": "3D model" },
          Object.entries(st.models).map(([k, x]) => h("button", { type: "button", class: "model-choice", "aria-pressed": String(o.model === k), "aria-label": x.label,
            onclick: () => { o.model = k; this.save(); this.renderLeft(); } }, h("span", {}, x.label), x.ready ? null : h("small", {}, "not set up")))),
        h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } }, this.m.blurb),
        h("div", {}, btn("Uninstall models", () => openAtelierModels("model3d"), { cls: "small", ico: "trash-2", title: "See which of these model files are on this PC and remove the ones you don't need" }))),
      st.support.ok === false ? h("div", { class: "setup-card", role: "alert" }, h("h3", { style: { margin: 0 } }, "Update ComfyUI first"),
        h("p", { class: "muted", style: { margin: 0, fontSize: "13px" } }, st.support.message)) : null,
      this.m.ready ? null : this.setupCard(), this.pictureEl(), this.settingsEl());
    this.goBtn = h("button", { type: "button", class: "btn primary big", onclick: () => this.generate() }, icon("box"), "Make 3D model");
    this.hint = h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px", textAlign: "center" } });
    append(this.left, this.goBtn, this.hint, h("p", { class: "faint", style: { margin: 0, fontSize: "12px", textAlign: "center" } },
      h("a", { href: "https://ai.meta.com/dinov3/", target: "_blank", rel: "noopener" }, "Built with DINOv3")));
    this.updateButton();
    this.left.style.minHeight = "";
    if (document.scrollingElement) document.scrollingElement.scrollTop = top;
    if (focus) this.left.querySelector(`[aria-label="${CSS.escape(focus)}"]`)?.focus({ preventScroll: true });
  }

  setupCard() {
    const m = this.m, total = m.missing.reduce((a, f) => a + f.size, 0), busy = m.downloading.length > 0;
    this.progressEl = h("div", { style: { display: "grid", gap: "6px" } });
    const card = h("div", { class: "setup-card" }, h("h3", { style: { margin: 0 } }, `Set up ${m.label}`),
      h("p", { class: "muted", style: { margin: 0, fontSize: "13px" } },
        `${m.missing.length} file${m.missing.length === 1 ? "" : "s"}, ${fmtBytes(total)}, from Comfy-Org's repacks on Hugging Face. They go into ComfyUI's model folders. `,
        "The picture encoder is Meta's DINOv3, under the ", h("a", { href: "https://ai.meta.com/resources/models-and-libraries/dinov3-license/", target: "_blank", rel: "noopener" }, "DINOv3 License"), "."),
      h("ul", { class: "file-list" }, m.missing.map((f) => h("li", {}, h("span", { title: f.file }, f.file), h("span", { class: "num faint" }, fmtBytes(f.size))))),
      this.progressEl,
      btn(busy ? "Downloading…" : `Download ${fmtBytes(total)}`, async (e) => {
        const el = e.currentTarget; el.disabled = true;
        try { const r = await api.post("/api/model3d/download", { model: this.o.model }); toast(`${r.jobs.length} download${r.jobs.length === 1 ? "" : "s"} queued`, "success"); }
        catch (err) { errorToast(err); el.disabled = false; }
      }, { cls: "primary", ico: "download", disabled: busy }));
    this.renderProgress();
    return card;
  }

  renderProgress() {
    if (!this.progressEl || !this.st) return;
    const names = new Set(this.m.missing.map((f) => f.file));
    clear(this.progressEl);
    for (const d of store.downloads.values()) {
      if (!names.has(d.filename) || !["queued", "downloading", "verifying"].includes(d.state)) continue;
      const pct = d.total ? Math.round((d.done || 0) / d.total * 100) : null;
      append(this.progressEl, h("div", { style: { fontSize: "12px" } },
        h("div", { class: "row", style: { justifyContent: "space-between" } }, h("span", { class: "muted" }, d.filename), h("span", { class: "num faint" }, pct === null ? d.state : `${pct}%`)),
        h("div", { class: "bar" }, h("i", { style: { width: `${pct || 0}%` } }))));
    }
  }

  pictureEl() {
    const o = this.o;
    const input = h("input", { type: "file", accept: "image/png,image/jpeg,image/webp", class: "hidden", onchange: () => input.files[0] && this.upload(input.files[0]) });
    const zone = this.image
      ? h("div", { class: "describe-image" }, this.image.preview ? h("img", { src: this.image.preview, alt: "Picture to turn into 3D", style: { maxHeight: "300px" } }) : null,
          h("div", { class: "row", style: { justifyContent: "space-between" } },
            h("span", { class: "muted num", style: { fontSize: "12.5px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", minWidth: 0 } },
              this.image.width ? `${this.image.width} × ${this.image.height}` : this.image.name || "Your picture"),
            btn("Choose another", () => input.click(), { cls: "small ghost", ico: "replace" })))
      : h("div", { class: "dropzone", style: { minHeight: "180px" }, tabindex: "0", role: "button", onclick: () => input.click(),
          onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } } },
          icon("image-plus"), h("div", {}, "Drop a picture, paste it, or click to choose"),
          h("small", { class: "faint" }, "Or use “Image to 3D” on any picture in the Gallery or in Create."));
    zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("over"));
    zone.addEventListener("drop", (e) => { e.preventDefault(); zone.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) this.upload(f); });
    return h("div", { style: { display: "grid", gap: "10px" } }, zone, input,
      h("p", { class: "faint", style: { margin: 0, fontSize: "12px" } }, "One whole object or character, seen slightly from the side, in even light, works best."),
      h("label", { class: "field" }, h("span", {}, "Background"),
        h("select", { "aria-label": "Background", onchange: (e) => { o.background = e.target.value; this.save(); } },
          [["remove", "Remove it for me"], ["alpha", "Already transparent (PNG or WebP)"]].map(([v, t]) => h("option", { value: v, selected: o.background === v }, t)))));
  }

  settingsEl() {
    const o = this.o, st = this.st, [min, max] = st.faces;
    const chosen = Object.entries(st.presets).find(([, p]) => ["detail", "faces", "texture"].every((k) => p[k] === o[k]))?.[0];
    const select = (label, key, list, text, title) => h("label", { class: "field grow", title }, h("span", {}, label),
      h("select", { "aria-label": label, onchange: (e) => { o[key] = Number(e.target.value); this.save(); this.renderLeft(); } },
        list.map((v) => h("option", { value: v, selected: o[key] === v }, text(v)))));
    const vram = store.comfy?.vram_total;
    return h("div", { style: { display: "grid", gap: "10px" } },
      h("div", { style: { display: "grid", gap: "6px" } }, h("span", { class: "muted", style: { fontSize: "var(--step--1)" } }, "Quality"),
        h("div", { class: "seg", role: "group", "aria-label": "Quality" }, Object.entries(st.presets).map(([k, p]) =>
          h("button", { type: "button", "aria-label": p.label, "aria-pressed": String(chosen === k), title: `Up to ${count(p.faces)} triangles, ${p.texture} px textures`,
            onclick: () => { Object.assign(o, { detail: p.detail, faces: p.faces, texture: p.texture }); this.save(); this.renderLeft(); } }, p.label)))),
      h("div", { class: "row wrap", style: { gap: "12px" } },
        h("label", { class: "field grow", title: "The finished model is reduced to about this many triangles" }, h("span", {}, "Triangles"),
          h("input", { type: "number", "aria-label": "Triangles", min, max, step: 1000, value: o.faces, style: { width: "100%" },
            onchange: (e) => { o.faces = Math.max(min, Math.min(max, Math.round(Number(e.target.value)) || DEFAULTS.faces)); this.save(); this.renderLeft(); } })),
        select("Shape detail", "detail", st.details, (v) => String(v), "The grid the shape is built on. Higher finds finer parts and needs more graphics memory and time."),
        select("Texture size", "texture", st.textures, (v) => `${v} px`, "Each texture map's width and height")),
      h("div", { class: "row wrap", style: { gap: "6px" }, role: "group", "aria-label": "Low triangle counts" }, h("span", { class: "faint", style: { fontSize: "12px" } }, "Low-poly"),
        [5000, 10000, 20000, 50000].map((n) => h("button", { type: "button", class: `chip ${o.faces === n ? "on" : ""}`, onclick: () => { o.faces = n; this.save(); this.renderLeft(); } }, h("span", {}, count(n))))),
      h("label", { class: "field" }, h("span", {}, "Seed"), h("div", { class: "row" },
        h("input", { type: "number", "aria-label": "Seed", min: -1, value: o.seed, style: { width: "100%" }, onchange: (e) => { o.seed = Math.max(-1, Math.round(Number(e.target.value)) || 0); this.save(); } }),
        iconBtn("dice-5", "Random seed each time", () => { o.seed = -1; this.save(); this.renderLeft(); }, "small"))),
      h("p", { class: "mat-note" }, icon("info"), h("span", {}, vram && vram < 13 * 2 ** 30
        ? `Your graphics card has ${fmtBytes(vram)}. Start with Light. Cards with 8 GB are untested: it may be slow or run out of memory.`
        : "For smaller graphics cards, use Light. Cards with 8 GB are untested.")));
  }

  updateButton() {
    if (!this.goBtn || !this.st) return;
    const why = this.blocker();
    this.goBtn.disabled = !!why || !!this.sending;
    this.hint.textContent = why || "Ctrl+Enter also starts it. The first model takes longer, while the files load.";
  }

  blocker() {
    if (this.st.support.ok === false) return "Update ComfyUI first.";
    if (!this.m.ready) return "Download the model files first.";
    if (!store.comfy?.online) return "ComfyUI isn't running.";
    if (!this.image) return "Choose a picture.";
    return null;
  }

  async upload(file) {
    if (file.size > 90 * 1024 * 1024) return toast("That image is too large (over 90 MB).", "error");
    try {
      const r = await api.upload("/api/upload?" + qs({ name: file.name }), file);
      this.image = { ref: r.name, preview: URL.createObjectURL(file), width: r.width, height: r.height, name: file.name };
      this.renderLeft();
    } catch (e) { errorToast(e); }
  }

  async generate() {
    if (!this.st || this.sending) return;
    const why = this.blocker();
    if (why) return toast(why, "info");
    this.sending = true; this.updateButton();
    try {
      const r = await api.post("/api/model3d/generate", { ...this.o, image: this.image.ref, name: this.image.name || "" });
      store.jobs.set(r.job.id, r.job); this.jobs.add(r.job.id);
      this.renderJobs(); this.renderMain();
    } catch (e) { errorToast(e); }
    finally { this.sending = false; this.updateButton(); }
  }

  // ------------------------------------------------------------------ jobs
  resync() {
    this.jobs = new Set([...store.jobs.values()].filter((j) => j.summary?.model3d && LIVE.includes(j.state)).map((j) => j.id));
    this.renderJobs();
  }

  onJob(j) {
    if (!j.summary?.model3d) return;
    if (LIVE.includes(j.state)) this.jobs.add(j.id);
    else if (this.jobs.delete(j.id) && j.state === "error") toast(j.error || "The 3D model failed", "error");
    this.renderJobs();
    if (!this.current) this.renderMain();
  }

  renderJobs() {
    clear(this.jobsEl);
    for (const id of this.jobs) {
      const j = store.jobs.get(id);
      if (!j) continue;
      const pct = Math.round((j.progress || 0) * 100);
      append(this.jobsEl, h("div", { class: "panel panel-pad", style: { display: "grid", gap: "8px" } },
        h("div", { class: "row", style: { justifyContent: "space-between" } },
          h("strong", {}, j.state === "queued" ? "Waiting in the queue" : (j.stage_label || "Starting…")),
          h("span", { class: "num muted" }, j.state === "running" ? `${pct}%` : "")),
        h("div", { class: `bar ${j.state === "queued" ? "indet" : ""}` }, h("i", { style: { width: `${pct}%` } })),
        h("div", { class: "row", style: { justifyContent: "space-between", minWidth: 0 } },
          h("span", { class: "faint", style: { fontSize: "12px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", flex: 1, minWidth: 0 } },
            `${j.summary.name || ""} · ${j.summary.model || ""} · ${count(j.summary.faces || 0)} triangles`),
          btn("Stop", () => api.post(`/api/jobs/${encodeURIComponent(id)}/cancel`).catch(errorToast), { cls: "small ghost", ico: "square" }))));
    }
  }

  // ------------------------------------------------------------------ right
  renderMain() {
    this.drawn = true;
    this.stage?.destroy(); this.stage = null;
    clear(this.main);
    const it = this.items.find((x) => x.id === this.current);
    if (!it) {
      if (!this.jobs.size) append(this.main, h("div", { class: "empty panel" }, icon("box"), h("h2", {}, "No 3D models yet"),
        h("p", {}, "Your models appear here and in the Gallery, and are saved in ComfyUI's output\\atelier\\3d folder.")));
      return;
    }
    const facts = h("div", { class: "faint num", style: { fontSize: "12px" } }, fmtBytes(it.size)), extra = h("span", {});
    this.stage = glbStage(fileUrl(it.id), viewOf(it));
    append(this.main, h("div", { class: "panel", style: { overflow: "hidden" } }, this.stage.el,
      h("div", { class: "m3d-bar" },
        h("div", { style: { minWidth: 0, flex: 1 } }, h("div", { style: { fontSize: "13.5px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }, title: it.id }, it.name), facts),
        h("div", { class: "row wrap" },
          btn("Open in Blender", () => openInBlender(it.id), { cls: "small primary", ico: "box" }), extra,
          h("a", { class: "btn small ghost", href: fileUrl(it.id) + "&download=1", download: it.name }, icon("download"), "Save"),
          iconBtn("folder-open", "Show in folder", () => reveal(it.id), "small"),
          iconBtn("trash-2", "Move to Recycle Bin", async () => { const r = await deleteImages([it.id], "3D model"); if (r) this.loadList(); }, "small")))));
    api.get(`/api/gallery/details?id=${encodeURIComponent(it.id)}`).then((d) => {
      const i = d.info || {}, made = d.model3d || {};
      facts.textContent = [i.faces ? `${count(i.faces)} triangles` : null, i.texture ? `${i.texture} px textures` : null, this.st?.models && made.request ? this.st.models[made.request.model]?.label : null,
        i.seed != null ? `seed ${i.seed}` : null, fmtBytes(d.size), made.elapsed ? `made in ${fmtDuration(made.elapsed)}` : null, fmtAgo(d.mtime)].filter(Boolean).join(" · ");
      if (made.request) append(extra, btn("Reuse settings", () => { this.take(made.request); this.renderLeft(); }, { cls: "small ghost", ico: "rotate-ccw" }));
    }).catch(() => {});
  }

  renderStrip() {
    clear(this.strip);
    if (this.items.length < 2) return;
    append(this.strip, this.items.map((it) => h("button", { type: "button", class: `tile ${it.id === this.current ? "on" : ""}`, title: it.name, "aria-label": it.name,
      onclick: () => { this.current = it.id; this.renderMain(); this.renderStrip(); } },
      modelThumb(it, 256))));
  }

  notes() {
    return h("details", { class: "panel panel-pad", open: true }, h("summary", { class: "muted", style: { cursor: "pointer" } }, "What you get, and what you don't"),
      h("ul", { class: "m3d-notes", style: { marginTop: "10px" } },
        h("li", {}, "One .glb file with colour, metal, roughness, soft-shadow and normal textures. Windows 3D Viewer, Blender and Godot open it directly."),
        h("li", {}, "Pixal3D keeps the picture's camera angle, so a picture taken from above gives a model that leans. Turn it upright in Blender, or use TRELLIS.2, which stands its models up."),
        h("li", {}, "The back and other sides the picture doesn't show are guessed."),
        h("li", {}, "Characters: faces come out softer than in the picture, fingers often merge, and thin hair or cloth can show dark specks in ray-traced renders. If TRELLIS.2 makes one too dark or red, try Pixal3D."),
        h("li", {}, "No skeleton and no blend shapes, so it isn't a ready VRChat avatar. Props and scenery fit best; a character still needs cleaning up, rigging and weights in Blender."),
        h("li", {}, "Unity doesn't import .glb by itself. Add a glTF importer such as Unity's glTFast package, or open the model in Blender and export an FBX.")));
  }
}
