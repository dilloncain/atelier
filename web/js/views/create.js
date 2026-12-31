// Create: the main canvas. Controls on the left, the easel on the right.
import { h, icon, iconBtn, btn, clear, debounce, fmtDuration, stem, append } from "../dom.js";
import { api, qs } from "../api.js";
import { store, on } from "../store.js";
import { toast, errorToast, picker, menu, popover, closePopover, dialog, promptDialog, confirmDialog } from "../ui.js";
import { PromptEditor, entries, invalidatePromptCaches } from "../prompt.js";
import { ProfileBar } from "../profiles.js";
import { modelOptions, thumbUrl, fileUrl, modelPreviewUrl, reuseSettings, useAsSource, openInKrita, setFavorite,
         reveal, copyText, invalidateOptions, describeFromGallery, videoFromGallery, modelFromGallery, embeddingToken, improvePrompt } from "../shared.js";

const DEFAULTS = {
  mode: "txt2img", model: "", model_kind: "checkpoint", arch: "", clip: "", clip_type: "lumina2", vae: "", shift: 3,
  clip_skip: 1, loras: [], positive: "", negative: "", styles: [], quality: true, negative_preset: true,
  width: 832, height: 1216, batch: 1, steps: 28, cfg: 6, sampler: "euler", scheduler: "normal", seed: -1,
  denoise: 0.6, source_image: "", source_preview: "", source_w: null, source_h: null,
  hires: { enabled: false, method: "model", upscaler: "", scale: 1.5, denoise: 0.4, steps: 14 },
  upscale: { upscaler: "", scale: 2, refine: false, denoise: 0.25, steps: 12 },
  controlnets: [], tiled_vae: false,
};
const UI_DEFAULTS = { count: 1, seed_mode: "random", seed_locked: false, prompt_view: "text",
  compare: { enabled: false, x: { param: "cfg", values: "4, 5.5, 7" }, y: { param: "", values: "" } } };

const COMPARE_PARAMS = {
  cfg: "CFG", steps: "Steps", sampler: "Sampler", scheduler: "Scheduler", seed: "Seed",
  lora_strength: "LoRA strength", denoise: "Denoise", "hires.denoise": "Hi-res denoise", model: "Model",
};
const NUMERIC = new Set(["cfg", "steps", "seed", "lora_strength", "denoise", "hires.denoise"]);

export function mount(root) {
  const view = new CreateView(root);
  view.init();
  return view;
}

class CreateView {
  constructor(root) {
    this.root = root;
    this.s = structuredClone(DEFAULTS);
    this.ui = structuredClone(UI_DEFAULTS);
    this.opts = { models: [], loras: [], vae: [], text_encoders: [], upscale_models: [], controlnets: [], samplers: [], schedulers: [], clip_types: [] };
    this.profile = null;
    this.session = [];          // [{id, jobId, batch, ...}] newest first
    this.current = null;        // gallery item id shown on the easel
    this.activeJob = null;      // job id that drives the frame
    this.myJobs = new Set();
    this.compare = null;        // {batch, xs, ys, cells: Map(jobId -> {xi, yi}), images: Map("xi,yi" -> id)}
    this.previewSeq = 0;
    this.lastSeed = null;
    this.offs = [];
    this.save = debounce(() => this.persist(), 600);
    this.profiles = new ProfileBar({ kind: "image", capture: () => this.request(),
      apply: (settings) => this.applyLoad({ request: settings, partial: true, quiet: true }) });
  }

  async init() {
    append(this.root, h("div", { class: "create" },
      this.controlsEl = h("section", { class: "controls", "aria-label": "Generation settings" }),
      this.easelEl = h("section", { class: "easel", "aria-label": "Canvas" })));
    try {
      const saved = await api.get("/api/ui-state");
      if (saved.create) this.s = deepMerge(structuredClone(DEFAULTS), saved.create);
      if (saved.create_ui) this.ui = deepMerge(structuredClone(UI_DEFAULTS), saved.create_ui);
      if (Array.isArray(saved.session)) this.session = saved.session.slice(0, 40);
    } catch { /* first run */ }
    this.renderControls();
    this.renderEasel();
    await this.loadOptions();
    this.loadFavorites();
    if (store.pendingCreate) { this.applyLoad(store.pendingCreate); store.pendingCreate = null; }
    const latest = this.session.find((s) => s.id);
    if (latest) this.show(latest.id);
    this.resumeActive();
    this.wire();
    if (store.ready) this.resync();     // otherwise the first snapshot does it
  }

  unmount() { this.offs.forEach((f) => f()); document.removeEventListener("keydown", this.keyHandler); clearTimeout(this.cmpTimer); this.persist(); }

  wire() {
    this.offs.push(on("job", (j) => this.onJob(j)));
    this.offs.push(on("job_outputs", (d) => this.onOutputs(d)));
    this.offs.push(on("preview", (p) => this.onPreview(p)));
    this.offs.push(on("models_changed", () => { invalidateOptions(); this.loadOptions(); }));
    this.offs.push(on("comfy", () => this.updateGenerateButton()));
    this.offs.push(on("queue", () => this.updateGenerateButton()));
    this.offs.push(on("supervisor", () => this.updateGenerateButton()));
    this.offs.push(on("snapshot", () => this.resync()));
    this.offs.push(on("create:load", (p) => { this.applyLoad(p); store.pendingCreate = null; }));
    this.offs.push(on("gallery_removed", (d) => this.forget(d.ids)));
    const favHandler = (e) => this.posEditor.setFavorites(e.detail.tags);
    document.addEventListener("atelier:favorites", favHandler);
    this.offs.push(() => document.removeEventListener("atelier:favorites", favHandler));
    this.keyHandler = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); this.generate(); }
      else if (e.key === "Escape" && this.activeJob && !document.querySelector("dialog[open]")) this.cancel(this.activeJob);
    };
    document.addEventListener("keydown", this.keyHandler);
  }

  persist() {
    this.profiles?.refresh();
    const { source_preview, ...rest } = this.s;
    api.post("/api/ui-state", { key: "create", value: { ...rest, source_preview } }).catch(() => {});
    api.post("/api/ui-state", { key: "create_ui", value: this.ui }).catch(() => {});
  }

  persistSession() {
    api.post("/api/ui-state", { key: "session", value: this.session.slice(0, 40) }).catch(() => {});
  }

  async loadOptions() {
    try {
      this.opts = await modelOptions();
      if (!this.s.model && this.opts.models.length) await this.selectModel(this.opts.models.find((m) => m.arch !== "unknown") || this.opts.models[0], { silent: true });
      else if (this.s.model) {
        const m = this.opts.models.find((x) => x.name === this.s.model);
        if (m) this.profile = await api.get("/api/profiles?" + qs({ model: m.name, arch: m.arch })).catch(() => null);
        else if (/animegen|wan2[._]?[12]/i.test(this.s.model) && this.opts.models.length) {
          // A video model was picked before Create learned to hide them: move to an image model
          const pick = this.opts.models.find((x) => x.arch !== "unknown") || this.opts.models[0];
          await this.selectModel(pick, { silent: true });
          toast(`Switched to ${stem(pick.name)}: video models only work on the Video page.`, "info");
        }
      }
      this.renderControls();
    } catch (e) { errorToast(e, "Couldn't load your models"); }
  }

  async loadFavorites() {
    try { const f = await api.get("/api/prompt/favorites"); this.favorites = f; this.posEditor?.setFavorites(f.tags); } catch { /* ignore */ }
  }

  // ------------------------------------------------------------------ controls
  renderControls() {
    const scroll = this.controlsEl.querySelector(".controls-scroll");
    const top = scroll ? scroll.scrollTop : 0;
    clear(this.controlsEl);
    const s = this.s;
    const body = h("div", { class: "controls-scroll" },
      this.profiles.el,
      this.modeBlock(),
      s.mode !== "upscale" || s.upscale.refine ? this.modelBlock() : null,
      s.mode !== "txt2img" ? this.sourceBlock() : null,
      s.mode !== "upscale" || s.upscale.refine ? this.promptBlock() : null,
      s.mode !== "upscale" ? this.sizeBlock() : null,
      s.mode === "upscale" ? this.upscaleBlock() : null,
      s.mode === "img2img" || (s.mode === "upscale" && s.upscale.refine) ? this.controlNetBlock() : null,
      s.mode !== "upscale" || s.upscale.refine ? this.samplingBlock() : null,
      s.mode === "txt2img" ? this.hiresBlock() : null,
      s.mode !== "upscale" ? this.compareBlock() : null);
    append(this.controlsEl, body, this.footer());
    body.scrollTop = top;
  }

  set(path, value, { rerender = false } = {}) {
    const keys = path.split(".");
    let o = this.s;
    while (keys.length > 1) o = o[keys.shift()];
    o[keys[0]] = value;
    this.save();
    if (rerender) this.renderControls();
    this.updateGenerateButton();
  }

  modeBlock() {
    const modes = [["txt2img", "Text to image"], ["img2img", "Image to image"], ["upscale", "Upscale"]];
    return h("div", { class: "block" },
      h("div", { class: "seg", role: "group", "aria-label": "Mode", style: { width: "100%", display: "flex" } },
        modes.map(([m, label]) => h("button", { type: "button", style: { flex: "1 1 auto" }, "aria-pressed": String(this.s.mode === m),
          onclick: () => this.set("mode", m, { rerender: true }) }, label))));
  }

  modelBlock() {
    const s = this.s;
    const m = this.opts.models.find((x) => x.name === s.model);
    const head = h("div", { class: "block-head" }, h("h2", {}, "Model"),
      h("div", { class: "tools" },
        this.profile?.custom ? h("span", { class: "badge gilt", title: "Your saved defaults are applied" }, "Your defaults") : null,
        iconBtn("bookmark", "Save these settings as this model's defaults", () => this.saveProfile()),
        iconBtn("refresh-cw", "Rescan model folders", async () => { await api.post("/api/models/refresh"); invalidateOptions(); this.loadOptions(); })));
    const pick = h("button", { type: "button", class: "picker-btn", "aria-haspopup": "listbox",
      onclick: (e) => this.openModelPicker(e.currentTarget) },
      m?.has_preview ? h("img", { class: "thumb", src: modelPreviewUrl(m.kind === "diffusion" ? "diffusion_models" : "checkpoints", m.name), alt: "" }) : h("span", { class: "thumb" }),
      h("span", { class: "pk-main" },
        h("span", { class: "pk-title" }, m ? m.label : (s.model ? stem(s.model) : "Choose a model")),
        h("span", { class: "pk-sub" }, m ? `${m.arch_label}${m.base_model ? " · " + m.base_model : ""}` : (this.opts.models.length ? "" : "No models found — add some in Library"))),
      icon("chevrons-up-down"));
    const block = h("div", { class: "block" }, head, pick);
    if (s.arch === "zimage" || s.model_kind === "diffusion") {
      append(block, h("div", { class: "grid2", style: { marginTop: "10px" } },
        this.selectField("Text encoder", s.clip, this.opts.text_encoders.map((e) => e.name), (v) => this.set("clip", v)),
        this.selectField("VAE", s.vae, this.opts.vae.map((e) => e.name), (v) => this.set("vae", v)),
        this.numberField("Shift", s.shift, { min: 0, max: 20, step: 0.1 }, (v) => this.set("shift", v)),
        this.selectField("Encoder type", s.clip_type, this.opts.clip_types, (v) => this.set("clip_type", v))));
    }
    if (this.profile?.hint) append(block, h("p", { class: "model-hint" }, icon("info"), this.profile.hint));
    append(block, this.lorasEl());
    return block;
  }

  openModelPicker(anchor) {
    const items = this.opts.models.map((m) => ({
      value: m.name, title: m.label, sub: m.file, group: m.arch_label, badge: m.vpred ? "v-pred" : null, badgeClass: "info",
      thumb: m.has_preview ? modelPreviewUrl(m.kind === "diffusion" ? "diffusion_models" : "checkpoints", m.name) : null, m }));
    items.sort((a, b) => a.group.localeCompare(b.group) || a.title.localeCompare(b.title));
    picker(anchor, items, (it) => this.selectModel(it.m), { placeholder: "Search models…", selected: this.s.model,
      empty: "No models. Download one from the Library." });
  }

  async selectModel(m, { silent = false } = {}) {
    const before = structuredClone(this.s);
    this.s.model = m.name;
    this.s.model_kind = m.kind;
    this.s.arch = m.arch;
    if (m.kind !== "diffusion") { this.s.clip = ""; this.s.vae = ""; }
    else {
      const enc = this.opts.text_encoders.find((e) => e.arch === "qwen3_4b") || this.opts.text_encoders[0];
      const vae = this.opts.vae.find((e) => e.latent_channels === 16) || this.opts.vae[0];
      if (!this.s.clip && enc) this.s.clip = enc.name;
      if (!this.s.vae && vae) this.s.vae = vae.name;
    }
    try {
      this.profile = await api.get("/api/profiles?" + qs({ model: m.name, arch: m.arch }));
      const p = this.profile;
      for (const k of ["sampler", "scheduler", "steps", "cfg", "width", "height", "clip_skip", "shift", "clip_type"]) {
        if (p[k] !== undefined && p[k] !== null) this.s[k] = p[k];
      }
      if (p.hires_denoise) this.s.hires.denoise = p.hires_denoise;
    } catch { this.profile = null; }
    this.save();
    this.renderControls();
    if (!silent) {
      const changed = ["sampler", "scheduler", "steps", "cfg", "width", "height"].filter((k) => before[k] !== this.s[k]);
      if (changed.length && before.model) {
        toast(`Applied ${this.profile?.custom ? "your saved" : "recommended"} settings for ${m.label}`, "info", {
          action: { label: "Undo", run: () => { const keep = { model: this.s.model, model_kind: this.s.model_kind, arch: this.s.arch, clip: this.s.clip, vae: this.s.vae };
            this.s = { ...before, ...keep }; this.save(); this.renderControls(); } } });
      }
      const bad = this.s.loras.filter((l) => { const lo = this.opts.loras.find((x) => x.name === l.name); return lo && !archOk(lo.arch, m.arch); });
      if (bad.length) toast(`${bad.length} LoRA${bad.length > 1 ? "s don't" : " doesn't"} match this model`, "warn");
    }
  }

  async saveProfile() {
    if (!this.s.model) return;
    const s = this.s;
    const values = { sampler: s.sampler, scheduler: s.scheduler, steps: s.steps, cfg: s.cfg, width: s.width, height: s.height, clip_skip: s.clip_skip };
    if (s.arch === "zimage") Object.assign(values, { shift: s.shift, clip_type: s.clip_type });
    try {
      await api.post("/api/profiles", { model: s.model, values });
      this.profile = await api.get("/api/profiles?" + qs({ model: s.model, arch: s.arch }));
      toast("Saved as this model's defaults", "success", { action: { label: "Reset to recommended", run: async () => {
        await api.post("/api/profiles/reset", { model: s.model }); this.profile = await api.get("/api/profiles?" + qs({ model: s.model, arch: s.arch })); this.renderControls(); } } });
      this.renderControls();
    } catch (e) { errorToast(e); }
  }

  lorasEl() {
    const wrap = h("div", { style: { marginTop: "12px" } });
    const compact = !!this.ui.loras_compact && this.s.loras.length > 0;
    const head = h("div", { class: "block-head", style: { marginBottom: "4px" } },
      this.s.loras.length ? h("button", { type: "button", class: "fold-btn", "aria-expanded": String(!compact),
        title: compact ? "Show strengths and trigger words" : "Fold: show only the switch and name of each LoRA",
        onclick: () => { this.ui.loras_compact = !compact; this.save(); this.renderControls(); } },
        icon("chevron-right", compact ? "chev" : "chev open"), h("h2", {}, "LoRAs")) : h("h2", {}, "LoRAs"),
      h("span", { class: "hint" }, this.s.loras.length ? `${this.s.loras.filter((l) => l.enabled !== false).length} active` : ""),
      h("div", { class: "tools" }, btn("Add", (e) => this.openLoraPicker(e.currentTarget), { cls: "small ghost", ico: "plus" })));
    append(wrap, head);
    const curModel = this.opts.models?.find((x) => x.name === this.s.model);
    const modelLabel = curModel?.arch_label ? `this ${curModel.arch_label} model` : "this model";
    const mism = this.s.loras.filter((l) => { if (l.enabled === false) return false; const lo = this.opts.loras.find((x) => x.name === l.name); return lo && this.s.arch && !archOk(lo.arch, this.s.arch); }).length;
    if (mism) head.querySelector(".hint").after(h("span", { class: "badge warn", title: "Some LoRAs were made for a different kind of model" }, icon("triangle-alert"), `${mism} ${mism === 1 ? "doesn't" : "don't"} match`));
    this.s.loras.forEach((l, i) => {
      const info = this.opts.loras.find((x) => x.name === l.name);
      const ok = !info || !this.s.arch || archOk(info.arch, this.s.arch);
      const triggers = info?.triggers?.length ? info.triggers : (l.allTriggers || []);
      const active = new Set(l.triggers || []);
      const out = h("output", {}, Number(l.strength).toFixed(2));
      const range = h("input", { type: "range", min: -1, max: 2, step: 0.05, value: l.strength, "aria-label": `${stem(l.name)} strength`,
        oninput: () => { l.strength = parseFloat(range.value); out.textContent = l.strength.toFixed(2); this.save(); } });
      range.addEventListener("dblclick", () => { l.strength = 1; range.value = 1; out.textContent = "1.00"; this.save(); });
      if (compact) {
        const crow = h("div", { class: `lora compact ${l.enabled === false ? "off" : ""} ${ok ? "" : "mismatch"}`, title: `${l.name}\nStrength ${Number(l.strength).toFixed(2)}` },
          h("label", { class: "switch", title: "Use this LoRA" }, h("input", { type: "checkbox", checked: l.enabled !== false,
            onchange: (e) => { l.enabled = e.target.checked; this.save(); if (ok) crow.classList.toggle("off", !l.enabled); else this.renderControls(); } })),
          h("span", { class: "lora-name" }, info?.label || stem(l.name)),
          ok ? null : h("span", { class: "badge warn", title: `Made for ${info.arch_label}` }, info.arch_label));
        append(wrap, crow);
        return;
      }
      const row = h("div", { class: `lora ${l.enabled === false ? "off" : ""} ${ok ? "" : "mismatch"}` },
        h("label", { class: "switch", title: "Use this LoRA" }, h("input", { type: "checkbox", checked: l.enabled !== false,
          onchange: (e) => { l.enabled = e.target.checked; this.save(); if (ok) row.classList.toggle("off", !l.enabled); else this.renderControls(); } })),
        h("span", { class: "lora-name", title: l.name, onclick: (e) => this.openLoraPicker(e.currentTarget, i) }, info?.label || stem(l.name)),
        ok ? h("span") : h("span", { class: "badge warn", title: `Made for ${info.arch_label}` }, info.arch_label),
        iconBtn("x", "Remove LoRA", () => { this.s.loras.splice(i, 1); this.save(); this.renderControls(); }, "small"),
        h("div", { class: "strength" }, range, out),
        triggers.length ? h("div", { class: "triggers" }, triggers.map((t) => h("button", { type: "button",
          class: `chip ${active.has(t) ? "on" : ""}`, title: active.has(t) ? "Added to the prompt — click to leave it out" : "Click to add this trigger word to the prompt",
          onclick: (e) => { active.has(t) ? active.delete(t) : active.add(t); l.triggers = [...active]; e.currentTarget.classList.toggle("on"); this.save(); } },
          h("span", {}, t)))) : null,
        ok ? null : l.enabled === false ? h("div", { class: "lora-warn muted" },
          h("span", { class: "grow" }, `Switched off. It's made for ${info.arch_label}, so it wouldn't work with ${modelLabel} anyway.`)) :
        h("div", { class: "lora-warn" }, icon("triangle-alert"),
          h("span", { class: "grow" }, `Made for ${info.arch_label}, so it won't work with ${modelLabel}. It will be ignored or spoil the image.`),
          l.enabled === false ? null : h("button", { class: "linklike", type: "button",
            onclick: () => { l.enabled = false; this.save(); this.renderControls(); } }, "Turn off")));
      append(wrap, row);
    });
    if (!this.s.loras.length) append(wrap, h("p", { class: "faint", style: { margin: "0", fontSize: "12.5px" } }, "Optional. Trigger words appear here when Atelier knows them."));
    return wrap;
  }

  openLoraPicker(anchor, replaceIndex = null) {
    const arch = this.s.arch;
    const items = this.opts.loras.map((l) => {
      const ok = !arch || archOk(l.arch, arch);
      return { value: l.name, title: l.label, sub: l.triggers.length ? l.triggers.slice(0, 4).join(", ") : l.file,
        group: ok ? "Matches this model" : "Other architectures", badge: l.arch_label, badgeClass: ok ? "" : "warn",
        thumb: l.has_preview ? modelPreviewUrl("loras", l.name) : null, l, ok };
    }).sort((a, b) => (b.ok - a.ok) || a.title.localeCompare(b.title));
    picker(anchor, items, (it) => {
      const entry = { name: it.l.name, strength: 1, enabled: true, triggers: it.l.triggers.slice(0, 1), allTriggers: it.l.triggers };
      if (replaceIndex !== null) this.s.loras[replaceIndex] = { ...this.s.loras[replaceIndex], ...entry, strength: this.s.loras[replaceIndex].strength };
      else if (this.s.loras.some((x) => x.name === entry.name)) return toast("That LoRA is already added.", "info");
      else this.s.loras.push(entry);
      this.save(); this.renderControls();
    }, { placeholder: "Search LoRAs…", empty: "No LoRAs yet. Find some in the Library." });
  }

  sourceBlock() {
    const s = this.s;
    const input = h("input", { type: "file", accept: "image/png,image/jpeg,image/webp", class: "hidden",
      onchange: () => input.files[0] && this.uploadSource(input.files[0]) });
    const zone = s.source_image
      ? h("div", { class: "source-card" },
          h("img", { src: s.source_preview || "", alt: "Source image", onerror: (e) => e.target.style.visibility = "hidden" }),
          h("div", { class: "grow" }, h("div", { style: { fontWeight: 500, wordBreak: "break-all" } }, stem(s.source_image.replace(" [output]", ""))),
            h("div", { class: "muted num", style: { fontSize: "12.5px" } }, s.source_w ? `${s.source_w} × ${s.source_h}` : "")),
          iconBtn("replace", "Choose another image", () => input.click()),
          iconBtn("x", "Remove source image", () => { Object.assign(s, { source_image: "", source_preview: "", source_w: null, source_h: null }); this.save(); this.renderControls(); }))
      : h("div", { class: "dropzone", tabindex: "0", role: "button", onclick: () => input.click(),
          onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") input.click(); } },
          icon("image-plus"), h("div", {}, "Drop an image, paste one, or click to choose"),
          h("small", { class: "faint" }, "You can also send any image here from the Gallery."));
    for (const el of [zone]) {
      el.addEventListener("dragover", (e) => { e.preventDefault(); el.classList.add("over"); });
      el.addEventListener("dragleave", () => el.classList.remove("over"));
      el.addEventListener("drop", (e) => { e.preventDefault(); el.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) this.uploadSource(f); });
    }
    if (!this.pasteHandler) {
      this.pasteHandler = (e) => {
        if (this.s.mode === "txt2img") return;
        const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
        if (f) { e.preventDefault(); this.uploadSource(f); }
      };
      document.addEventListener("paste", this.pasteHandler);
      this.offs.push(() => document.removeEventListener("paste", this.pasteHandler));
    }
    const block = h("div", { class: "block" }, h("div", { class: "block-head" }, h("h2", {}, "Source image")), zone, input);
    if (s.mode === "img2img") {
      append(block, h("div", { style: { marginTop: "12px" } }, this.sliderField("Denoise", s.denoise, { min: 0.05, max: 1, step: 0.01 },
        (v) => this.set("denoise", v), "How much to change the image: low keeps it close, high reimagines it.")));
    }
    return block;
  }

  async uploadSource(file) {
    if (file.size > 90 * 1024 * 1024) return toast("That image is too large (over 90 MB).", "error");
    try {
      const res = await api.upload("/api/upload?" + qs({ name: file.name }), file);
      Object.assign(this.s, { source_image: res.name, source_preview: URL.createObjectURL(file), source_w: res.width, source_h: res.height });
      if (this.s.mode === "img2img" && res.width) this.fitSizeToSource(res.width, res.height);
      this.save(); this.renderControls();
    } catch (e) { errorToast(e); }
  }

  fitSizeToSource(w, h) {
    const target = this.s.arch === "sd15" ? 512 * 768 : 1024 * 1024;
    const k = Math.sqrt(target / (w * h));
    const m = this.s.arch === "zimage" ? 16 : 8;
    this.s.width = Math.max(256, Math.round((w * k) / m) * m);
    this.s.height = Math.max(256, Math.round((h * k) / m) * m);
  }

  promptBlock() {
    const s = this.s;
    if (!this.posEditor) {
      this.posEditor = new PromptEditor({ value: s.positive, placeholder: "Describe the image — tags or sentences. Type @ for snippets, __ for wildcards.",
        rows: 6, onChange: (v) => { this.s.positive = v; this.save(); this.schedulePreview(); } });
      this.negEditor = new PromptEditor({ value: s.negative, negative: true, placeholder: "What to avoid (optional)", rows: 3,
        onChange: (v) => { this.s.negative = v; this.save(); this.schedulePreview(); } });
      if (this.favorites) this.posEditor.setFavorites(this.favorites.tags);
    } else { this.posEditor.value = s.positive; this.negEditor.value = s.negative; }
    if (this.posEditor.mode !== this.ui.prompt_view) { this.posEditor.setMode(this.ui.prompt_view); this.negEditor.setMode(this.ui.prompt_view); }

    const viewSeg = h("div", { class: "seg", role: "group", "aria-label": "Prompt view" },
      [["text", "Text"], ["chips", "Tags"]].map(([v, label]) => h("button", { type: "button", "aria-pressed": String(this.ui.prompt_view === v),
        onclick: () => { this.ui.prompt_view = v; this.save(); this.posEditor.setMode(v); this.negEditor.setMode(v); this.renderControls(); } }, label)));
    const toolbar = h("div", { class: "prompt-toolbar" }, viewSeg,
      iconBtn("star", "Favourite tags", (e) => this.openFavorites(e.currentTarget)),
      iconBtn("palette", "Styles", (e) => this.openStyles(e.currentTarget)),
      iconBtn("at-sign", "Snippets", (e) => this.openSnippets(e.currentTarget)),
      iconBtn("shuffle", "Wildcards", (e) => this.openWildcards(e.currentTarget)),
      iconBtn("tag", "Embeddings (textual inversions)", (e) => this.openEmbeddings(e.currentTarget)),
      iconBtn("history", "Prompt history", (e) => this.openHistory(e.currentTarget)),
      iconBtn("search", "Find in the prompt (Ctrl+F)", () => this.posEditor.openFind()),
      iconBtn("eye", "See and edit the final prompt", (e) => this.openResolved(e.currentTarget)),
      iconBtn("list-checks", "Sort tags into the order this model expects", (e) => this.openSort(e.currentTarget)),
      iconBtn("wand-sparkles", "Improve: expand your idea into a fuller prompt (uses the local Qwen3.5 model)", (e) => this.improve(e.currentTarget)));

    const styleChips = s.styles.length ? h("div", { class: "chips active-styles" }, s.styles.map((id) => {
      const st = (this.stylesCache || []).find((x) => x.id === id);
      return h("button", { type: "button", class: "chip on", title: "Remove style", onclick: () => { s.styles = s.styles.filter((x) => x !== id); this.save(); this.renderControls(); } },
        icon("palette"), h("span", {}, st?.name || id), h("span", { class: "x" }, icon("x")));
    })) : null;
    if (s.styles.length && !this.stylesCache) api.get("/api/prompt/styles").then((r) => { this.stylesCache = r.items; this.renderControls(); }).catch(() => {});

    const p = this.profile;
    const toggles = h("div", { class: "row wrap", style: { marginTop: "8px", gap: "14px" } },
      h("label", { class: "switch", title: p?.quality || "" }, h("input", { type: "checkbox", checked: s.quality, onchange: (e) => { this.set("quality", e.target.checked); this.schedulePreview(); } }), "Quality tags"),
      h("label", { class: "switch", title: p?.negative || "" }, h("input", { type: "checkbox", checked: s.negative_preset, onchange: (e) => { this.set("negative_preset", e.target.checked); this.schedulePreview(); } }), "Standard negative"));
    this.notesEl = h("div", { class: "prompt-notes" });
    return h("div", { class: "block" },
      h("div", { class: "block-head" }, h("h2", {}, "Prompt"),
        h("div", { class: "tools" }, iconBtn("heart", "Save this prompt to favourites", () => this.favoritePrompt()),
          iconBtn("copy", "Copy prompt", () => copyText(s.positive, "Prompt copied")))),
      toolbar, this.posEditor.el, styleChips,
      h("div", { style: { marginTop: "10px" } }, this.negEditor.el), toggles, this.notesEl);
  }

  async openSort(anchor) {
    const text = this.posEditor.value;
    if (!text.trim()) return toast("Write or paste some tags first.", "info");
    const run = async (style) => {
      let r;
      try { r = await api.post("/api/prompt/sort", { text, style, model: this.s.model, quality: this.profile?.quality || "" }); }
      catch (e) { return errorToast(e); }
      const nl = this.s.arch && !["sdxl", "sdxl_vpred", "sd15"].includes(this.s.arch);
      const body = h("div", { style: { width: "440px", display: "grid", gap: "10px" } },
        h("h3", { style: { margin: 0 } }, "Sort tags"),
        h("div", { class: "seg", role: "group", "aria-label": "Tag order", style: { display: "flex" } },
          [["booru", "Illustrious / NoobAI"], ["pony", "Pony"]].map(([k, l]) => h("button", { type: "button", style: { flex: 1 },
            "aria-pressed": String(r.style === k), onclick: () => run(k) }, l))),
        h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } }, r.style === "pony"
          ? "Score tags first, then source and rating, then who, character, series, artist and the details. Earlier tags weigh more."
          : "Quality, then who (1girl, solo), character, series and artist, then appearance, clothing, pose, details, framing, setting, lighting and style. Earlier tags weigh more; a fixed order makes changes easy to compare."),
        nl ? h("p", { class: "model-hint", style: { margin: 0 } }, icon("info"), "This model reads sentences well, so tag order matters less for it.") : null,
        h("div", { class: "sort-groups" }, r.groups.map((g) => h("div", { class: "sort-group" },
          h("span", { class: "sg-label" }, g.label), h("span", { class: "sg-tags" }, g.tags.join(", "))))),
        h("div", { class: "row", style: { justifyContent: "flex-end" } },
          btn("Cancel", () => closePopover(), { cls: "ghost small" }),
          btn("Use this order", () => {
            closePopover();
            this.posEditor.value = r.text; this.s.positive = r.text; this.save(); this.schedulePreview();
            toast("Tags sorted", "success", { action: { label: "Undo", run: () => { this.posEditor.value = text; this.s.positive = text; this.save(); } } });
          }, { cls: "primary small", ico: "check" })));
      closePopover(); popover(anchor, body, { width: 460 });
    };
    run("auto");
  }

  async improve(button) {
    const before = this.posEditor.value;
    const text = await improvePrompt(before, "image", null, button);
    if (!text) return;
    this.posEditor.value = text; this.s.positive = text; this.save(); this.schedulePreview();
    toast("Prompt improved", "success", { action: { label: "Undo", run: () => { this.posEditor.value = before; this.s.positive = before; this.save(); } } });
  }

  schedulePreview() {
    clearTimeout(this.previewTimer);
    this.previewTimer = setTimeout(async () => {
      if (!this.notesEl) return;
      try {
        const r = await api.post("/api/prompt/preview", { request: this.request() });
        this.notesEl.textContent = r.notes.join(" ");
      } catch { /* ignore */ }
    }, 700);
  }

  // ---------- prompt popovers ----------
  async openFavorites(anchor) {
    await this.loadFavorites();
    const f = this.favorites || { tags: [], prompts: [] };
    const render = () => h("div", { style: { width: "380px" } },
      h("h3", {}, "Favourite tags"),
      f.tags.length ? h("div", { class: "chips", style: { padding: "0 4px 6px" } }, f.tags.map((t) => h("button", { type: "button",
        class: `chip ${this.posEditor.has(t) ? "on" : ""}`, title: "Click to add or remove · right-click to unfavourite",
        onclick: (e) => { const added = this.posEditor.toggleEntry(t); e.currentTarget.classList.toggle("on", added); },
        oncontextmenu: async (e) => { e.preventDefault(); await this.posEditor.favToggle(t); await this.loadFavorites(); closePopover(); this.openFavorites(anchor); } },
        h("span", {}, t))))
        : h("p", { class: "faint", style: { margin: "0 4px 8px", fontSize: "12.5px" } }, "Right-click a tag in Tags view, or add one below."),
      h("div", { class: "row", style: { padding: "0 4px 8px" } },
        h("input", { type: "text", placeholder: "Add a favourite tag…", onkeydown: async (e) => {
          if (e.key === "Enter" && e.target.value.trim()) { await this.posEditor.favToggle(e.target.value.trim()); await this.loadFavorites(); closePopover(); this.openFavorites(anchor); }
        } })),
      h("div", { class: "menu-sep" }),
      h("h3", {}, "Favourite prompts"),
      f.prompts.length ? f.prompts.map((p) => h("div", { class: "row" },
        h("button", { class: "menu-item grow", type: "button", title: p.positive, onclick: () => { closePopover(); this.setPrompt(p.positive, p.negative); } },
          icon("heart"), h("span", { style: { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } }, p.name || p.positive)),
        iconBtn("trash-2", "Remove", async () => { this.favorites = await api.post("/api/prompt/favorites/prompt/delete", { id: p.id }); closePopover(); this.openFavorites(anchor); }, "small")))
        : h("p", { class: "faint", style: { margin: "0 4px 4px", fontSize: "12.5px" } }, "Use the heart above the prompt to keep one."));
    popover(anchor, render());
  }

  async favoritePrompt() {
    if (!this.s.positive.trim()) return toast("Write a prompt first.", "info");
    const name = await promptDialog("Save prompt to favourites", { label: "Name (optional)", value: "", confirm: "Save" });
    if (name === undefined) return;
    try { this.favorites = await api.post("/api/prompt/favorites/prompt", { positive: this.s.positive, negative: this.s.negative, name }); toast("Saved to favourite prompts", "success"); }
    catch (e) { errorToast(e); }
  }

  setPrompt(pos, neg) {
    const before = [this.s.positive, this.s.negative];
    this.s.positive = pos ?? ""; if (neg !== undefined && neg !== null) this.s.negative = neg;
    this.save(); this.renderControls();
    toast("Prompt replaced", "info", { action: { label: "Undo", run: () => { [this.s.positive, this.s.negative] = before; this.save(); this.renderControls(); } } });
  }

  async openStyles(anchor) {
    const { items } = await api.get("/api/prompt/styles");
    this.stylesCache = items;
    const list = h("div", { style: { width: "360px" } }, h("h3", {}, "Styles stack on top of your prompt"),
      items.map((st) => {
        const on = this.s.styles.includes(st.id);
        return h("div", { class: "row" },
          h("button", { class: "menu-item grow", type: "button", title: st.positive, onclick: () => {
            this.s.styles = on ? this.s.styles.filter((x) => x !== st.id) : [...this.s.styles, st.id]; this.save(); closePopover(); this.renderControls(); this.schedulePreview(); } },
            icon(on ? "square-check" : "square"), st.name),
          iconBtn("pencil", "Edit style", () => { closePopover(); this.editStyle(st); }, "small"));
      }),
      h("div", { class: "menu-sep" }),
      h("button", { class: "menu-item", type: "button", onclick: () => { closePopover(); this.editStyle(null); } }, icon("plus"), "New style"));
    popover(anchor, list);
  }

  async editStyle(st) {
    const res = await dialog(st ? "Edit style" : "New style", (close) => {
      const name = h("input", { type: "text", value: st?.name || "" });
      const pos = h("textarea", { rows: 3, placeholder: "{prompt}, cinematic lighting" }); pos.value = st?.positive || "{prompt}";
      const neg = h("textarea", { rows: 2 }); neg.value = st?.negative || "";
      return { body: h("div", { style: { display: "grid", gap: "10px" } },
        h("label", { class: "field" }, h("span", {}, "Name"), name),
        h("label", { class: "field" }, h("span", {}, "Positive", h("small", { class: "faint" }, "{prompt} marks where your prompt goes")), pos),
        h("label", { class: "field" }, h("span", {}, "Negative (added)"), neg)),
        actions: [st ? h("button", { class: "btn danger", type: "button", style: { marginRight: "auto" }, onclick: () => close({ delete: true }) }, "Delete") : null,
          h("button", { class: "btn ghost", type: "button", onclick: () => close() }, "Cancel"),
          h("button", { class: "btn primary", type: "button", onclick: () => close({ name: name.value, positive: pos.value, negative: neg.value }) }, "Save style")].filter(Boolean) };
    });
    if (!res) return;
    try {
      if (res.delete) { await api.post("/api/prompt/styles/delete", { id: st.id }); this.s.styles = this.s.styles.filter((x) => x !== st.id); }
      else await api.post("/api/prompt/styles", { ...(st || {}), ...res });
      this.stylesCache = null; this.renderControls();
      toast(res.delete ? "Style deleted" : "Style saved", "success");
    } catch (e) { errorToast(e); }
  }

  async openSnippets(anchor) {
    const { items } = await api.get("/api/prompt/snippets");
    const list = h("div", { style: { width: "360px" } }, h("h3", {}, "Snippets — insert @name, expanded when you generate"),
      items.map((sn) => h("div", { class: "row" },
        h("button", { class: "menu-item grow", type: "button", title: sn.text, onclick: () => { closePopover(); this.posEditor.insert("@" + sn.name); } },
          icon("at-sign"), sn.name, h("span", { class: "mi-sub" }, sn.category || "")),
        iconBtn("pencil", "Edit snippet", () => { closePopover(); this.editSnippet(sn); }, "small"))),
      h("div", { class: "menu-sep" }),
      h("button", { class: "menu-item", type: "button", onclick: () => { closePopover(); this.editSnippet(null); } }, icon("plus"), "New snippet"),
      this.s.positive.trim() ? h("button", { class: "menu-item", type: "button", onclick: () => { closePopover(); this.editSnippet(null, this.s.positive); } }, icon("save"), "Save current prompt as a snippet") : null);
    popover(anchor, list);
  }

  async editSnippet(sn, text = "") {
    const res = await dialog(sn ? "Edit snippet" : "New snippet", (close) => {
      const name = h("input", { type: "text", value: sn?.name || "", placeholder: "e.g. soft_light" });
      const cat = h("input", { type: "text", value: sn?.category || "", placeholder: "Optional" });
      const body = h("textarea", { rows: 4 }); body.value = sn?.text ?? text;
      return { body: h("div", { style: { display: "grid", gap: "10px" } },
        h("div", { class: "grid2" }, h("label", { class: "field" }, h("span", {}, "Name (letters, numbers, _ and -)"), name), h("label", { class: "field" }, h("span", {}, "Category"), cat)),
        h("label", { class: "field" }, h("span", {}, "Text"), body)),
        actions: [sn ? h("button", { class: "btn danger", type: "button", style: { marginRight: "auto" }, onclick: () => close({ delete: true }) }, "Delete") : null,
          h("button", { class: "btn ghost", type: "button", onclick: () => close() }, "Cancel"),
          h("button", { class: "btn primary", type: "button", onclick: () => close({ name: name.value.trim(), category: cat.value.trim(), text: body.value }) }, "Save snippet")].filter(Boolean) };
    });
    if (!res) return;
    try {
      if (res.delete) await api.post("/api/prompt/snippets/delete", { id: sn.id });
      else await api.post("/api/prompt/snippets", { ...(sn || {}), ...res });
      invalidatePromptCaches();
      toast(res.delete ? "Snippet deleted" : `Saved — type @${res.name} to use it`, "success");
    } catch (e) { errorToast(e); }
  }

  async openEmbeddings(anchor) {
    let items = [];
    try { items = (await api.get("/api/models?kind=embeddings")).items; } catch (e) { return errorToast(e); }
    const add = (editor, m, where) => { closePopover(); editor.insert(embeddingToken(m)); toast(`Added to the ${where}`, "success"); };
    const arch = this.opts?.models?.find((x) => x.name === this.s.model)?.arch;
    const list = h("div", { style: { width: "340px" } }, h("h3", {}, "Embeddings add a trained word to your prompt"),
      items.length ? h("div", { class: "emb-list" }, items.slice().sort((a, b) => stem(a.file).localeCompare(stem(b.file))).map((m) => {
        const off = arch && m.arch !== "unknown" && !archOk(m.arch, arch);
        const word = stem(m.file);
        const from = m.civitai?.model_name && m.civitai.model_name !== word ? m.civitai.model_name : "";
        const tip = [embeddingToken(m), from ? `From: ${from}` : "", off ? `Made for ${m.arch_label}` : ""].filter(Boolean).join("\n");
        return h("div", { class: `emb-row ${off ? "mismatch" : ""}` },
          h("span", { class: "emb-word", title: tip }, word),
          off ? h("span", { class: "badge warn", title: `Made for ${m.arch_label}` }, m.arch_label) : null,
          h("button", { class: "emb-add", type: "button", title: "Add to the prompt", "aria-label": `Add ${word} to the prompt`,
            onclick: () => add(this.posEditor, m, "prompt") }, "+"),
          h("button", { class: "emb-add neg", type: "button", title: "Add to the negative prompt", "aria-label": `Add ${word} to the negative prompt`,
            onclick: () => add(this.negEditor, m, "negative prompt") }, "\u2212"));
      }))
        : h("p", { class: "faint", style: { margin: "0 4px 8px", fontSize: "12.5px" } }, "No embeddings yet. Put .safetensors or .pt files in ComfyUI's models\\embeddings folder, or find them on Civitai (type: Embedding)."),
      h("p", { class: "faint", style: { margin: "8px 4px 2px", fontSize: "12px" } },
        "+ adds it to the prompt, \u2212 to the negative prompt. Hover a name for details. You can also type embedding:name in either prompt and weight it like a tag, e.g. (embedding:EasyNegative:1.2)."));
    popover(anchor, list);
  }

  async openWildcards(anchor) {
    const { items, folder } = await api.get("/api/prompt/wildcards");
    const list = h("div", { style: { width: "360px" } }, h("h3", {}, "Wildcards pick a random line each image"),
      items.length ? items.map((w) => h("div", { class: "row" },
        h("button", { class: "menu-item grow", type: "button", onclick: () => { closePopover(); this.posEditor.insert(`__${w.name}__`); } },
          icon("shuffle"), w.name, h("span", { class: "mi-sub" }, `${w.count} lines`)),
        iconBtn("pencil", "Edit wildcard", () => { closePopover(); this.editWildcard(w.name); }, "small")))
        : h("p", { class: "faint", style: { margin: "0 4px 8px", fontSize: "12.5px" } }, "None yet. Each wildcard is a text file with one option per line."),
      h("div", { class: "menu-sep" }),
      h("button", { class: "menu-item", type: "button", onclick: () => { closePopover(); this.editWildcard(null); } }, icon("plus"), "New wildcard"),
      h("button", { class: "menu-item", type: "button", title: folder, onclick: () => api.post("/api/system/open", { target: "wildcards" }) }, icon("folder-open"), "Open wildcards folder"),
      h("p", { class: "faint", style: { margin: "8px 4px 2px", fontSize: "12px" } }, "Inline choices work too: {red|blue|green}, {2$$a|b|c}, {3::likely|1::rare}."));
    popover(anchor, list);
  }

  async editWildcard(name) {
    let text = "";
    if (name) { try { text = (await api.get("/api/prompt/wildcards/file?" + qs({ name }))).text; } catch (e) { return errorToast(e); } }
    const res = await dialog(name ? `Wildcard: ${name}` : "New wildcard", (close) => {
      const n = h("input", { type: "text", value: name || "", placeholder: "e.g. hair_color or colors/warm", disabled: !!name });
      const body = h("textarea", { rows: 12, placeholder: "One option per line. Lines starting with # are ignored." }); body.value = text;
      return { body: h("div", { style: { display: "grid", gap: "10px" } }, h("label", { class: "field" }, h("span", {}, "Name"), n), h("label", { class: "field" }, h("span", {}, "Options"), body)),
        actions: [name ? h("button", { class: "btn danger", type: "button", style: { marginRight: "auto" }, onclick: () => close({ delete: true }) }, "Delete") : null,
          h("button", { class: "btn ghost", type: "button", onclick: () => close() }, "Cancel"),
          h("button", { class: "btn primary", type: "button", onclick: () => close({ name: n.value.trim(), text: body.value }) }, "Save wildcard")].filter(Boolean) };
    }, { wide: true });
    if (!res) return;
    try {
      if (res.delete) await api.post("/api/prompt/wildcards/delete", { name });
      else await api.post("/api/prompt/wildcards/file", res);
      invalidatePromptCaches();
      toast(res.delete ? "Wildcard deleted" : `Saved — use __${res.name}__ in a prompt`, "success");
    } catch (e) { errorToast(e); }
  }

  async openHistory(anchor) {
    const search = h("input", { type: "search", placeholder: "Search history…" });
    const listEl = h("div");
    let starredOnly = false;
    const load = async () => {
      const { items } = await api.get("/api/prompt/history?" + qs({ q: search.value, starred: starredOnly ? 1 : "", limit: 60 }));
      clear(listEl);
      if (!items.length) append(listEl, h("p", { class: "faint", style: { margin: "6px", fontSize: "12.5px" } }, "Nothing yet — every generation is kept here."));
      items.forEach((it) => append(listEl, h("div", { class: "row", style: { alignItems: "flex-start" } },
        h("button", { class: "pk-item grow", type: "button", title: it.positive, onclick: () => {
          closePopover();
          if (it.request) this.applyLoad({ request: it.request }); else this.setPrompt(it.positive, it.negative);
        } },
          it.thumb ? h("img", { class: "thumb", src: thumbUrl(it.thumb, 96), alt: "", onerror: (e) => e.target.replaceWith(h("span", { class: "thumb" })) }) : h("span", { class: "thumb" }),
          h("span", { class: "pk-main" }, h("span", { class: "pk-title" }, it.positive || "(empty prompt)"),
            h("span", { class: "pk-sub" }, `${stem(it.model || "")}${it.count > 1 ? ` · ${it.count} images` : ""}`))),
        iconBtn("star", it.starred ? "Unstar" : "Star", async (e) => { await api.post("/api/prompt/history/star", { id: it.id, starred: !it.starred }); it.starred = !it.starred; e.currentTarget.classList.toggle("on", it.starred); }, `small ${it.starred ? "on" : ""}`))));
    };
    search.addEventListener("input", debounce(load, 200));
    const starBtn = iconBtn("star", "Starred only", () => { starredOnly = !starredOnly; starBtn.classList.toggle("on", starredOnly); load(); });
    popover(anchor, h("div", { style: { width: "420px" } }, h("div", { class: "pk-search row" }, search, starBtn), listEl));
    search.focus();
    load();
  }

  async openResolved(anchor) {
    let r;
    try { r = await api.post("/api/prompt/preview", { request: this.request() }); } catch (e) { return errorToast(e); }
    const pos = h("textarea", { rows: 6, value: r.positive || "", "aria-label": "Final prompt", spellcheck: false });
    const neg = h("textarea", { rows: 3, value: r.negative || "", "aria-label": "Final negative prompt", spellcheck: false });
    const wild = /[{}]|__\w+__/.test(this.s.positive + this.s.negative);
    const use = () => {
      // The final text already holds the quality tags, standard negative, styles and trigger words: switch those off so
      // nothing is added twice, then put the text in the prompt boxes, where it can be edited and searched like any prompt.
      const before = structuredClone(this.s);
      Object.assign(this.s, { positive: pos.value, negative: neg.value, quality: false, negative_preset: false, styles: [] });
      this.s.loras.forEach((l) => { l.triggers = []; });
      this.posEditor.value = pos.value; this.negEditor.value = neg.value;
      this.save(); this.renderControls(); closePopover();
      toast("The final prompt is now in the prompt boxes. Quality tags, standard negative, styles and trigger words are off, since the text holds them.",
        "success", { action: { label: "Undo", run: () => { this.s = before; this.posEditor.value = before.positive; this.negEditor.value = before.negative; this.save(); this.renderControls(); } } });
    };
    popover(anchor, h("div", { class: "resolved-pop", style: { width: "460px", display: "grid", gap: "10px" } },
      h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } }, "Exactly what will be sent for the first image, after snippets, wildcards, styles, quality tags and trigger words. Edit it here, then use it as your prompt."),
      h("label", { class: "field" }, h("span", {}, "Positive", iconBtn("copy", "Copy", () => copyText(pos.value, "Copied"), "small")), pos),
      h("label", { class: "field" }, h("span", {}, "Negative", iconBtn("copy", "Copy", () => copyText(neg.value, "Copied"), "small")), neg),
      wild ? h("p", { class: "model-hint", style: { margin: 0 } }, icon("info"), "Your prompt has wildcards or {a|b} choices: this text is one roll of them, and using it fixes that choice.") : null,
      r.notes.length ? h("p", { class: "prompt-notes", style: { margin: 0 } }, r.notes.join(" ")) : null,
      h("div", { class: "row", style: { justifyContent: "flex-end", gap: "8px" } },
        btn("Use as my prompt", use, { cls: "primary small", ico: "check" }))), { width: 480 });
  }

  sizeBlock() {
    const s = this.s;
    const sizes = this.profile?.sizes || [[1024, 1024], [832, 1216], [1216, 832], [896, 1152], [1152, 896]];
    const ratio = (w, h2) => { const g = gcd(w, h2); const a = w / g, b = h2 / g; return a > 30 || b > 30 ? (w / h2).toFixed(2) : `${a}:${b}`; };
    const presets = h("div", { class: "sizes" }, sizes.map(([w, hh]) => {
      const sc = 14 / Math.max(w, hh);
      return h("button", { type: "button", class: "size-btn", "aria-pressed": String(s.width === w && s.height === hh), title: `${w} × ${hh}`,
        onclick: () => { s.width = w; s.height = hh; this.save(); this.renderControls(); } },
        h("i", { style: { width: `${Math.round(w * sc)}px`, height: `${Math.round(hh * sc)}px` } }), ratio(w, hh));
    }));
    const i2i = s.mode === "img2img" && s.source_w;
    const off = i2i && Math.abs(Math.log((s.width / s.height) / (s.source_w / s.source_h))) > 0.03;
    return h("div", { class: "block" },
      h("div", { class: "block-head" }, h("h2", {}, "Size"), h("div", { class: "tools" },
        i2i ? iconBtn("crop", "Match the source image's shape", () => { this.fitSizeToSource(s.source_w, s.source_h); this.save(); this.renderControls(); }) : null,
        iconBtn("arrow-left-right", "Swap width and height", () => { [s.width, s.height] = [s.height, s.width]; this.save(); this.renderControls(); }),
        this.resetBtn("size", () => {
          const p = this.profile || {};
          Object.assign(s, { width: p.width || DEFAULTS.width, height: p.height || DEFAULTS.height, batch: 1, tiled_vae: false });
        }))),
      presets,
      i2i ? h("p", { class: "model-hint" }, icon("info"), off
        ? `The ${s.source_w} × ${s.source_h} source is cropped from the centre to fit this shape. Use the crop button to match it instead.`
        : `The ${s.source_w} × ${s.source_h} source is resized to this size.`) : null,
      h("div", { class: "grid3" },
        this.numberField("Width", s.width, { min: 256, max: this.maxSide(), step: s.arch === "zimage" ? 16 : 8 }, (v) => this.set("width", v)),
        this.numberField("Height", s.height, { min: 256, max: this.maxSide(), step: s.arch === "zimage" ? 16 : 8 }, (v) => this.set("height", v)),
        this.numberField("Images per run", s.batch, { min: 1, max: 16, step: 1 }, (v) => this.set("batch", v), "Generated together in one pass (uses more VRAM).")),
      s.mode === "img2img" ? this.tiledVaeSwitch() : null);
  }

  /** A small reset button for one section: runs ``apply`` on the settings, re-renders, and offers Undo. */
  resetBtn(what, apply) {
    return iconBtn("rotate-ccw", `Reset ${what}`, (e) => {
      e.preventDefault(); e.stopPropagation();        // inside a <summary>: don't open or close the section
      const before = structuredClone(this.s), beforeUi = structuredClone(this.ui);
      apply();
      if (JSON.stringify(before) === JSON.stringify(this.s) && JSON.stringify(beforeUi) === JSON.stringify(this.ui)) {
        return toast("Already at the defaults.", "info");
      }
      this.save(); this.renderControls();
      toast(`${what[0].toUpperCase()}${what.slice(1).replace(/ \(.*\)$/, "")} reset.`, "success", { action: { label: "Undo", run: () => {
        this.s = before; this.ui = beforeUi; this.save(); this.renderControls(); } } });
    }, "small reset-btn");
  }

  maxSide() { return this.s.tiled_vae && this.s.mode !== "txt2img" ? 8192 : 4096; }

  tiledVaeSwitch() {
    return h("label", { class: "switch", style: { marginTop: "12px" },
      title: "Encodes and decodes the picture in 512 px pieces, so 6000–8000 px images fit in graphics memory. A little slower. Allows sizes up to 8192." },
      h("input", { type: "checkbox", checked: !!this.s.tiled_vae, onchange: (e) => {
        this.s.tiled_vae = e.target.checked;
        if (!e.target.checked) { this.s.width = Math.min(this.s.width, 4096); this.s.height = Math.min(this.s.height, 4096); }
        this.save(); this.renderControls();
      } }), "Tiled VAE (for very large images)");
  }

  controlNetBlock() {
    const s = this.s;
    const list = this.opts.controlnets || [];
    const model = this.opts.models.find((x) => x.name === s.model);
    const wrap = h("details", { class: "block", open: s.controlnets.length > 0 },
      h("summary", { class: "block-head" }, h("h2", {}, "ControlNet"),
        h("span", { class: "hint" }, s.controlnets.length ? `${s.controlnets.length} on` : "off"), h("span", { class: "tools" },
          s.controlnets.length ? this.resetBtn("ControlNet (removes them)", () => { this.s.controlnets = []; }) : null, icon("chevron-right", "chev"))));
    if (!list.length) {
      append(wrap, h("p", { class: "model-hint" }, icon("info"),
        "No ControlNet models yet. A Tile ControlNet keeps the picture's layout while adding detail; get one in the Library (search “controlnet tile”)."));
      return wrap;
    }
    s.controlnets.forEach((cn, i) => {
      const info = list.find((x) => x.name === cn.name);
      const clash = info && model && info.arch !== "unknown" && model.arch && !model.arch.startsWith(info.arch);
      append(wrap, h("div", { class: "cn-row" },
        h("div", { class: "row", style: { gap: "8px", alignItems: "end" } },
          h("div", { class: "grow" }, this.selectField(`ControlNet ${i + 1}`, cn.name, list.map((x) => [x.name, x.label]), (v) => { cn.name = v; this.save(); this.renderControls(); })),
          iconBtn("x", "Remove this ControlNet", () => { s.controlnets.splice(i, 1); this.save(); this.renderControls(); })),
        clash ? h("p", { class: "lora-warn" }, icon("triangle-alert"), h("span", {}, `Made for ${info.arch === "sd15" ? "SD 1.5" : "SDXL"}; it won't work with this model.`)) : null,
        this.sliderField("Strength", cn.strength, { min: 0, max: 2, step: 0.05 }, (v) => { cn.strength = v; this.save(); }),
        h("div", { class: "grid2" },
          this.numberField("Start", cn.start, { min: 0, max: 1, step: 0.05 }, (v) => { cn.start = v; this.save(); }, "When in the steps it starts guiding (0 = from the beginning)."),
          this.numberField("End", cn.end, { min: 0.05, max: 1, step: 0.05 }, (v) => { cn.end = v; this.save(); }, "When it stops guiding (0.8 leaves the last steps free for detail)."))));
    });
    append(wrap,
      h("p", { class: "model-hint" }, icon("info"), s.mode === "upscale" ? "Guided by the upscaled picture." : "Guided by the source image."),
      s.controlnets.length < 4 ? btn("Add ControlNet", () => {
        const pick = list.find((x) => /tile/i.test(x.name) && (!model || x.arch === "unknown" || model.arch?.startsWith(x.arch))) || list[0];
        s.controlnets.push({ name: pick.name, strength: 0.7, start: 0, end: 0.8 }); this.save(); this.renderControls();
      }, { cls: "small", ico: "plus" }) : null);
    return wrap;
  }

  upscaleBlock() {
    const u = this.s.upscale;
    const ups = this.opts.upscale_models.map((m) => m.name);
    return h("div", { class: "block" },
      h("div", { class: "block-head" }, h("h2", {}, "Upscale"), h("div", { class: "tools" },
        this.resetBtn("upscale", () => { this.s.upscale = { ...structuredClone(DEFAULTS.upscale), upscaler: u.upscaler }; this.s.tiled_vae = false; }))),
      h("div", { class: "grid2" },
        this.selectField("Upscale model", u.upscaler, ups, (v) => this.set("upscale.upscaler", v), ups.length ? "" : "No upscale models yet — get one in the Library (e.g. 4x-UltraSharp)."),
        this.numberField("Scale", u.scale, { min: 1, max: 8, step: 0.25 }, (v) => this.set("upscale.scale", v, { rerender: true }))),
      h("div", { class: "sizes", style: { marginTop: "10px" } }, [1.5, 2, 3, 4].map((k) => h("button", { type: "button", class: "size-btn",
        "aria-pressed": String(u.scale === k), title: this.s.source_w ? `${Math.round(this.s.source_w * k)} × ${Math.round(this.s.source_h * k)}` : `${k}×`,
        onclick: () => this.set("upscale.scale", k, { rerender: true }) }, `${k}×`))),
      h("label", { class: "switch", style: { marginTop: "12px" } }, h("input", { type: "checkbox", checked: u.refine, onchange: (e) => this.set("upscale.refine", e.target.checked, { rerender: true }) }),
        "Refine with a model afterwards (adds detail)"),
      u.refine ? h("div", { class: "grid2", style: { marginTop: "10px" } },
        this.sliderField("Refine denoise", u.denoise, { min: 0.05, max: 0.7, step: 0.01 }, (v) => this.set("upscale.denoise", v)),
        this.numberField("Refine steps", u.steps, { min: 1, max: 80, step: 1 }, (v) => this.set("upscale.steps", v))) : null,
      u.refine ? this.tiledVaeSwitch() : null,
      this.s.source_w ? h("p", { class: "model-hint" }, icon("info"), `Result: about ${Math.round(this.s.source_w * u.scale)} × ${Math.round(this.s.source_h * u.scale)}`) : null);
  }

  samplingBlock() {
    const s = this.s;
    const avoid = this.profile?.avoid_schedulers || [];
    const block = h("details", { class: "block", open: true },
      h("summary", { class: "block-head" }, h("h2", {}, "Sampling"), h("span", { class: "hint num" }, `${s.steps} steps · CFG ${s.cfg}`), h("span", { class: "tools" },
        this.resetBtn("sampling", () => {
          const p = this.profile || {};
          for (const k of ["sampler", "scheduler", "steps", "cfg", "clip_skip", "shift"]) this.s[k] = p[k] ?? DEFAULTS[k];
          this.s.seed = -1;
          if (this.s.mode === "img2img") this.s.denoise = DEFAULTS.denoise;
        }), icon("chevron-right", "chev"))),
      h("div", { class: "grid2" },
        this.selectField("Sampler", s.sampler, this.opts.samplers, (v) => this.set("sampler", v)),
        this.selectField("Scheduler", s.scheduler, this.opts.schedulers, (v) => this.set("scheduler", v, { rerender: true }), avoid.includes(s.scheduler) ? "Not recommended for this model." : "")),
      h("div", { style: { display: "grid", gap: "10px", marginTop: "10px" } },
        this.sliderField("Steps", s.steps, { min: 1, max: 80, step: 1 }, (v) => this.set("steps", v)),
        this.sliderField("CFG", s.cfg, { min: 0, max: 15, step: 0.5 }, (v) => this.set("cfg", v), s.cfg <= 1 ? "At CFG 1 or below the negative prompt is ignored." : ""),
        s.arch === "sd15" || s.arch === "sdxl" ? this.numberField("CLIP skip", s.clip_skip, { min: 1, max: 4, step: 1 }, (v) => this.set("clip_skip", v)) : null,
        this.seedField()));
    return block;
  }

  seedField() {
    const s = this.s;
    const input = h("input", { type: "number", min: -1, step: 1, value: s.seed, "aria-label": "Seed", placeholder: "Random",
      onchange: () => { this.set("seed", input.value === "" ? -1 : parseInt(input.value, 10)); lockBtn.classList.toggle("on", s.seed >= 0); } });
    if (s.seed < 0) input.value = "";
    const lockBtn = iconBtn(s.seed >= 0 ? "lock" : "lock-open", "Keep this seed", () => {
      if (s.seed >= 0) { this.set("seed", -1); } else if (this.lastSeed !== null) { this.set("seed", this.lastSeed); } else return toast("Generate once first, then lock its seed.", "info");
      this.renderControls();
    }, s.seed >= 0 ? "on" : "");
    return h("label", { class: "field" }, h("span", {}, "Seed", h("small", { class: "faint" }, s.seed < 0 ? "random each image" : "fixed")),
      h("div", { class: "seed-row" }, input,
        iconBtn("dices", "Random seed", () => { this.set("seed", -1); this.renderControls(); }),
        iconBtn("recycle", "Reuse last seed", () => { if (this.lastSeed !== null) { this.set("seed", this.lastSeed); this.renderControls(); } }),
        lockBtn));
  }

  hiresBlock() {
    const hr = this.s.hires;
    const ups = this.opts.upscale_models.map((m) => m.name);
    return h("details", { class: "block", open: hr.enabled },
      h("summary", { class: "block-head" }, h("h2", {}, "Hi-res fix"),
        h("span", { class: "hint" }, hr.enabled ? `×${hr.scale}` : "off"), h("span", { class: "tools" },
          this.resetBtn("hi-res fix", () => {
            this.s.hires = { ...structuredClone(DEFAULTS.hires), enabled: hr.enabled, upscaler: hr.upscaler,
              denoise: this.profile?.hires_denoise || DEFAULTS.hires.denoise };
          }), icon("chevron-right", "chev"))),
      h("label", { class: "switch", style: { marginBottom: "10px" } }, h("input", { type: "checkbox", checked: hr.enabled, onchange: (e) => this.set("hires.enabled", e.target.checked, { rerender: true }) }),
        "Upscale and refine after the first pass"),
      h("div", { class: "grid2" },
        this.selectField("Method", hr.method, [["model", "Upscale model"], ["latent", "Latent (fast)"]], (v) => this.set("hires.method", v, { rerender: true })),
        hr.method === "model" ? this.selectField("Upscale model", hr.upscaler, ups, (v) => this.set("hires.upscaler", v), ups.length ? "" : "None installed — Latent will be used.") : h("span"),
        this.numberField("Scale", hr.scale, { min: 1.05, max: 4, step: 0.05 }, (v) => this.set("hires.scale", v)),
        this.numberField("Steps", hr.steps, { min: 1, max: 80, step: 1 }, (v) => this.set("hires.steps", v))),
      h("div", { style: { marginTop: "10px" } }, this.sliderField("Denoise", hr.denoise, { min: 0.05, max: 0.8, step: 0.01 }, (v) => this.set("hires.denoise", v))),
      h("p", { class: "model-hint" }, icon("info"), `Final size ${Math.round(this.s.width * hr.scale)} × ${Math.round(this.s.height * hr.scale)}`));
  }

  compareBlock() {
    const c = this.ui.compare;
    const axis = (key, label) => {
      const ax = c[key];
      return h("div", { class: "grid2", style: { gridTemplateColumns: "140px 1fr" } },
        h("label", { class: "field" }, h("span", {}, label),
          h("select", { onchange: (e) => { ax.param = e.target.value; this.save(); this.renderControls(); } },
            key === "y" ? h("option", { value: "", selected: !ax.param }, "None") : null,
            Object.entries(COMPARE_PARAMS).map(([v, l]) => h("option", { value: v, selected: ax.param === v }, l)))),
        h("label", { class: "field" }, h("span", {}, "Values", h("small", { class: "faint" }, ax.param ? "comma separated" : "")),
          h("input", { type: "text", value: ax.values, disabled: !ax.param, placeholder: ax.param === "sampler" ? "euler, dpmpp_2m" : "e.g. 4, 6, 8",
            onchange: (e) => { ax.values = e.target.value; this.save(); this.renderControls(); } })));
    };
    const variants = c.enabled ? this.variants() : null;
    return h("details", { class: "block", open: c.enabled },
      h("summary", { class: "block-head" }, h("h2", {}, "Compare grid"), h("span", { class: "hint" }, c.enabled ? `${variants.length} images` : "off"),
        h("span", { class: "tools" }, this.resetBtn("the compare grid", () => { this.ui.compare = structuredClone(UI_DEFAULTS.compare); }),
          icon("chevron-right", "chev"))),
      h("label", { class: "switch", style: { marginBottom: "10px" } }, h("input", { type: "checkbox", checked: c.enabled,
        onchange: (e) => { c.enabled = e.target.checked; this.save(); this.renderControls(); } }), "Try several values side by side (same seed)"),
      c.enabled ? h("div", { style: { display: "grid", gap: "8px" } }, axis("x", "Across"), axis("y", "Down")) : null);
  }

  axisValues(ax) {
    if (!ax?.param) return [null];
    return ax.values.split(",").map((v) => v.trim()).filter(Boolean).map((v) => NUMERIC.has(ax.param) ? Number(v) : v)
      .filter((v) => !(NUMERIC.has(ax.param) && Number.isNaN(v))).slice(0, 12);
  }

  variants() {
    const c = this.ui.compare;
    const xs = this.axisValues(c.x), ys = this.axisValues(c.y);
    const out = [];
    ys.forEach((y, yi) => xs.forEach((x, xi) => {
      const overrides = {};
      if (c.x.param && x !== null) overrides[c.x.param] = x;
      if (c.y.param && y !== null) overrides[c.y.param] = y;
      if (overrides.model) { const m = this.opts.models.find((mm) => mm.name === overrides.model || mm.label === overrides.model || stem(mm.name) === overrides.model);
        if (m) Object.assign(overrides, { model: m.name, arch: m.arch, model_kind: m.kind }); }
      const label = [c.x.param && x !== null ? `${COMPARE_PARAMS[c.x.param]} ${x}` : null, c.y.param && y !== null ? `${COMPARE_PARAMS[c.y.param]} ${y}` : null].filter(Boolean).join(", ");
      out.push({ label, overrides, xi, yi });
    }));
    return out;
  }

  footer() {
    const s = this.s, ui = this.ui;
    this.genBtn = h("button", { type: "button", class: "btn primary big", onclick: () => this.generate() }, icon("sparkles"), "Generate");
    const count = h("input", { type: "number", min: 1, max: 100, value: ui.count, style: { width: "64px" }, "aria-label": "How many runs", title: "How many runs to queue",
      onchange: () => { ui.count = Math.max(1, Math.min(100, parseInt(count.value, 10) || 1)); this.save(); this.updateGenerateButton(); } });
    const foot = h("div", { class: "controls-foot" },
      h("div", { class: "generate-row" }, this.genBtn, h("div", { class: "row" }, count,
        iconBtn("chevron-up", "More options", (e) => menu(e.currentTarget, [
          { label: "Different seed each run", icon: ui.seed_mode === "random" ? "check" : null, run: () => { ui.seed_mode = "random"; this.save(); } },
          { label: "Count up from the seed", icon: ui.seed_mode === "increment" ? "check" : null, run: () => { ui.seed_mode = "increment"; this.save(); } },
          { label: "Same seed every run", icon: ui.seed_mode === "fixed" ? "check" : null, run: () => { ui.seed_mode = "fixed"; this.save(); } },
          "-",
          { label: "Stop everything", icon: "ban", run: () => api.post("/api/jobs/cancel-all").catch(errorToast) },
          { label: "Reset settings to the model's defaults", icon: "undo-2", run: () => s.model && this.selectModel(this.opts.models.find((m) => m.name === s.model) || { name: s.model, kind: s.model_kind, arch: s.arch }) },
        ], { align: "end" })))),
      this.genMeta = h("div", { class: "gen-meta" }));
    this.updateGenerateButton();
    return foot;
  }

  updateGenerateButton() {
    if (!this.genBtn) return;
    const online = store.comfy.online;
    const c = this.ui.compare;
    const per = (c.enabled && this.s.mode !== "upscale") ? this.variants().length : this.ui.count;
    const images = per * (this.s.mode === "txt2img" ? this.s.batch : 1);
    this.genBtn.lastChild.textContent = !online ? "ComfyUI is offline" : c.enabled && this.s.mode !== "upscale" ? `Generate grid (${per})` :
      images > 1 ? `Generate ${images}` : "Generate";
    this.genBtn.disabled = !online && store.supervisor?.state !== "starting";
    const busy = (store.queue.running || 0) + (store.queue.pending || 0);
    append(clear(this.genMeta), h("span", {}, busy ? `${busy} in queue` : "Queue empty"), h("span", {}, h("kbd", {}, "Ctrl"), " ", h("kbd", {}, "Enter")));
    if (!online) this.genBtn.onclick = () => api.post("/api/comfy/start").then(() => toast("Starting ComfyUI…", "info")).catch(errorToast);
    else this.genBtn.onclick = () => this.generate();
    if (!online) this.genBtn.disabled = false, this.genBtn.lastChild.textContent = store.supervisor?.state === "starting" ? "ComfyUI is starting…" : "Start ComfyUI";
  }

  // ---------- small field builders ----------
  selectField(label, value, options, onchange, help = "") {
    const opts = options.map((o) => Array.isArray(o) ? o : [o, o]);
    if (value && !opts.some(([v]) => v === value)) opts.unshift([value, `${value} (missing)`]);
    if (!value) opts.unshift(["", "Choose…"]);
    return h("label", { class: "field" }, h("span", {}, label),
      h("select", { onchange: (e) => onchange(e.target.value) }, opts.map(([v, l]) => h("option", { value: v, selected: v === value }, l.replace(/\\/g, "/")))),
      help ? h("small", { class: "faint" }, help) : null);
  }

  numberField(label, value, { min, max, step }, onchange, help = "") {
    const input = h("input", { type: "number", min, max, step, value });
    input.addEventListener("change", () => { let v = parseFloat(input.value); if (Number.isNaN(v)) v = value; v = Math.min(max, Math.max(min, v)); input.value = v; onchange(v); });
    return h("label", { class: "field", title: help }, h("span", {}, label), input);
  }

  sliderField(label, value, { min, max, step }, onchange, help = "") {
    const num = h("input", { type: "number", min, max, step, value, "aria-label": label });
    const range = h("input", { type: "range", min, max, step, value, "aria-label": label });
    range.addEventListener("input", () => { num.value = range.value; onchange(parseFloat(range.value)); });
    num.addEventListener("change", () => { let v = parseFloat(num.value); if (Number.isNaN(v)) v = value; v = Math.min(max, Math.max(min, v)); num.value = v; range.value = v; onchange(v); });
    return h("label", { class: "field" }, h("span", {}, label, help ? h("small", { class: "faint", style: { textAlign: "right" } }, help) : null),
      h("div", { class: "slider-field" }, range, num));
  }

  // ------------------------------------------------------------------ loading settings
  applyLoad(patch) {
    if (!patch) return;
    if (patch.appendPrompt) {
      const base = (this.s.positive || "").trim().replace(/,\s*$/, "");
      this.s.positive = base ? `${base}, ${patch.appendPrompt}` : patch.appendPrompt;
      toast("Added to the prompt", "success");
    }
    if (patch.appendNegative) {
      const base = (this.s.negative || "").trim().replace(/,\s*$/, "");
      this.s.negative = base ? `${base}, ${patch.appendNegative}` : patch.appendNegative;
      toast("Added to the negative prompt", "success");
    }
    if (patch.prompt) {                 // from another program: replace or add to the prompt, keep everything else
      const join = (a, b) => { a = (a || "").trim().replace(/,\s*$/, ""); return a ? `${a}, ${b}` : b; };
      const { positive, negative, append } = patch.prompt;
      if (positive != null) this.s.positive = append ? join(this.s.positive, positive) : positive;
      if (negative != null) this.s.negative = append ? join(this.s.negative, negative) : negative;
      if (this.s.mode === "upscale") this.s.mode = "txt2img";
    }
    if (patch.request) {
      const r = patch.request;
      const merged = deepMerge(structuredClone(patch.partial ? this.s : DEFAULTS), r);
      merged.loras = (r.loras || (patch.partial ? this.s.loras : [])).map((l) => ({ ...l, enabled: l.enabled !== false }));
      if (!patch.keepSource) Object.assign(merged, { source_image: this.s.source_image, source_preview: this.s.source_preview, source_w: this.s.source_w, source_h: this.s.source_h });
      if (r.mode && r.mode !== "txt2img" && !r.source_image) merged.mode = "txt2img";
      this.s = merged;
      const m = this.opts.models.find((x) => x.name === this.s.model);
      if (m) { this.s.arch = m.arch; this.s.model_kind = m.kind; api.get("/api/profiles?" + qs({ model: m.name, arch: m.arch })).then((p) => { this.profile = p; this.renderControls(); }).catch(() => {}); }
      else if (this.s.model) toast(`Model “${stem(this.s.model)}” isn't installed.`, "warn");
      if (!patch.quiet) toast("Settings loaded", "success");
    }
    if (patch.source) {
      Object.assign(this.s, { source_image: patch.source.name, source_preview: patch.source.preview, source_w: patch.source.width, source_h: patch.source.height });
      this.s.mode = patch.mode || "img2img";
      if (this.s.mode === "img2img" && patch.source.width) this.fitSizeToSource(patch.source.width, patch.source.height);
    }
    this.save();
    if (this.posEditor) { this.posEditor.value = this.s.positive; this.negEditor.value = this.s.negative; }
    this.renderControls();
  }

  request() {
    if (this.posEditor) { this.s.positive = this.posEditor.value; this.s.negative = this.negEditor.value; }
    const s = this.s;
    const loras = s.loras.map((l) => ({ name: l.name, strength: l.strength, enabled: l.enabled !== false, triggers: l.triggers || [] }));
    const req = { ...s, loras, hires: s.mode === "txt2img" ? s.hires : { ...s.hires, enabled: false },
      controlnets: s.mode === "img2img" || (s.mode === "upscale" && s.upscale.refine) ? (s.controlnets || []).filter((c) => c.name) : [],
      tiled_vae: s.mode !== "txt2img" && !!s.tiled_vae };
    delete req.source_preview; delete req.source_w; delete req.source_h;
    return req;
  }

  // ------------------------------------------------------------------ generation
  async generate() {
    if (this.generating) return;
    if (!store.comfy.online) return toast("ComfyUI isn't running yet.", "warn", { action: { label: "Start it", run: () => api.post("/api/comfy/start").catch(errorToast) } });
    const c = this.ui.compare;
    const useGrid = c.enabled && this.s.mode !== "upscale";
    const variants = useGrid ? this.variants() : null;
    if (useGrid && variants.length < 2) return toast("Add at least two values to compare.", "info");
    const body = { request: this.request(), count: useGrid ? 1 : this.ui.count, seed_mode: this.ui.seed_mode,
      variants: useGrid ? variants.map((v) => ({ label: v.label, overrides: v.overrides })) : null };
    this.generating = true;
    this.genBtn.disabled = true;
    try {
      const res = await api.post("/api/generate", body);
      res.jobs.forEach((j) => { this.myJobs.add(j.id); store.jobs.set(j.id, j); });
      if (res.jobs[0]) { this.lastSeed = res.jobs[0].summary.seed; this.activeJob = res.jobs[0].id; }
      if (useGrid) {
        const xs = this.axisValues(c.x), ys = this.axisValues(c.y);
        this.compare = { batch: res.batch_id, xs, ys, xParam: c.x.param, yParam: c.y.param, cells: new Map(), images: new Map(), stopped: new Set(),
          ar: `${this.s.width} / ${this.s.height}` };
        res.jobs.forEach((j, i) => this.compare.cells.set(j.id, { xi: variants[i].xi, yi: variants[i].yi }));
        variants.slice(res.jobs.length).forEach((v) => this.compare.stopped.add(`${v.xi},${v.yi}`));   // never queued
      } else this.compare = null;
      res.jobs.forEach((j) => this.session.unshift({ pending: j.id, batch: res.batch_id }));
      this.persistSession();            // so results that finish while another page is open are found again
      res.notes.forEach((n) => toast(n, "warn"));
      this.renderStrip();
      this.renderStage();
    } catch (e) {
      if (e.code === "comfy_offline") toast(e.message, "warn", { action: { label: "Start ComfyUI", run: () => api.post("/api/comfy/start").catch(errorToast) } });
      else errorToast(e);
    } finally {
      this.generating = false;
      this.updateGenerateButton();
    }
  }

  cancel(jobId) {
    if (store.jobs.get(jobId)?.stopping) return;
    api.post(`/api/jobs/${jobId}/cancel`).catch(errorToast);
  }

  /** An image didn't load. Only forget it if it's really gone, not because Atelier is restarting. */
  async checkGone(id) {
    try { await api.get(`/api/gallery/details?id=${encodeURIComponent(id)}`); }
    catch (e) { if (e.status === 404) this.forget([id]); }
  }

  /** Images that no longer exist: drop them from the strip, the grid and the canvas. */
  forget(ids) {
    const gone = new Set(ids);
    const at = this.session.findIndex((s) => s.id === this.current);
    const had = this.session.length;
    this.session = this.session.filter((s) => !gone.has(s.id));
    let grid = false;
    if (this.compare) for (const [cell, id] of this.compare.images) if (gone.has(id)) { this.compare.images.delete(cell); this.compare.stopped.add(cell); grid = true; }
    const shown = gone.has(this.current);
    if (shown) {                        // show the neighbour instead of leaving the deleted picture up
      const rest = this.session.filter((s) => s.id);
      this.current = (rest[Math.min(Math.max(at, 0), rest.length - 1)] || {}).id || null;
    }
    if (this.session.length !== had) this.persistSession();
    if (grid || (shown && !this.activeJob && !this.compare)) this.renderStage();
    this.renderStrip();
  }

  /** The live connection came back: catch up with whatever happened while it was gone. */
  resync() {
    for (const j of store.jobs.values()) if (["running", "queued"].includes(j.state) && isImageJob(j)) this.myJobs.add(j.id);
    const live = (id) => ["running", "queued"].includes(store.jobs.get(id)?.state);
    const next = [];
    for (const it of this.session) {
      if (!it.pending || live(it.pending)) { next.push(it); continue; }
      const j = store.jobs.get(it.pending);
      if (j?.state !== "done") { this.stopCell(it.pending); continue; }
      for (const o of j.outputs || []) {
        const id = [o.subfolder, o.filename].filter(Boolean).join("/").replace(/\\/g, "/");
        if (!next.some((s) => s.id === id)) next.push({ id, job: j.id, batch: j.batch_id, variant: j.variant });
        const cell = this.compare?.cells.get(j.id);
        if (cell) this.compare.images.set(`${cell.xi},${cell.yi}`, id);
      }
    }
    this.session = next;
    this.persistSession();
    if (!live(this.activeJob)) {
      const had = this.activeJob;
      this.activeJob = null;
      if (had) this.current = next.find((s) => s.job === had)?.id || this.current;
    }
    this.pickNextActive();
    this.renderStrip();
    this.updateGenerateButton();
  }

  stopCell(jobId) {
    const cell = this.compare?.cells.get(jobId);
    if (!cell) return false;
    this.compare.stopped.add(`${cell.xi},${cell.yi}`);
    return true;
  }

  /** This page's unfinished jobs, in the order they run. */
  liveJobs() {
    const rank = (j) => (j.state === "running" ? 0 : 1);
    return [...store.jobs.values()].filter((j) => this.myJobs.has(j.id) && (j.state === "running" || j.state === "queued"))
      .sort((a, b) => rank(a) - rank(b) || a.created - b.created);
  }

  resumeActive() {
    for (const j of store.jobs.values()) if (["running", "queued"].includes(j.state) && isImageJob(j)) this.myJobs.add(j.id);
    const next = this.liveJobs()[0];
    if (next) { this.activeJob = next.id; this.renderStage(); }
  }

  onJob(j) {
    if (!isImageJob(j)) return;
    if (!this.myJobs.has(j.id)) { if (j.state === "running" || j.state === "queued") this.myJobs.add(j.id); else return; }
    if (j.state === "running" && this.activeJob !== j.id) {
      const cur = store.jobs.get(this.activeJob);
      if (!cur || !["running"].includes(cur.state)) this.activeJob = j.id;
    }
    if (["error", "interrupted", "lost"].includes(j.state)) {
      const idx = this.session.findIndex((x) => x.pending === j.id);
      if (idx >= 0) this.session.splice(idx, 1);
      if (this.stopCell(j.id) && this.activeJob !== j.id) this.renderStage();
      if (j.state === "error") toast(j.error || "Generation failed", "error");
      this.renderStrip();
      if (this.activeJob === j.id) this.pickNextActive();
    }
    if (j.id === this.activeJob) this.updateFrame(j);
    this.updateGenerateButton();
  }

  pickNextActive() {
    const next = this.liveJobs()[0];
    this.activeJob = next ? next.id : null;
    this.renderStage();
  }

  onOutputs(d) {
    if (!this.myJobs.has(d.job)) return;
    const idx = this.session.findIndex((x) => x.pending === d.job);
    const entries2 = d.items.map((it) => ({ id: it.id, w: it.width, h: it.height, job: d.job, batch: d.batch, variant: d.variant }));
    if (idx >= 0) this.session.splice(idx, 1, ...entries2); else this.session.unshift(...entries2);
    this.session = this.session.slice(0, 60);
    this.persistSession();
    if (this.compare && this.compare.cells.has(d.job) && d.items[0]) {
      const { xi, yi } = this.compare.cells.get(d.job);
      this.compare.images.set(`${xi},${yi}`, d.items[0].id);
    }
    const wasActive = d.job === this.activeJob;
    if (wasActive || !this.activeJob) {
      this.current = d.items[0]?.id || this.current;
      this.justFinished = true;
      this.pickNextActive();
    } else this.renderStrip();
    if (!this.activeJob) this.renderStage();
    this.renderStrip();
  }

  onPreview(p) {
    const job = this.activeJob;
    if (!job || (p.job && p.job !== job) || store.jobs.get(job)?.state !== "running") return;
    if (this.compare) return;
    this.previewSeq = p.seq;
    if (this.previewLoading) return;
    this.previewLoading = true;
    const img = new Image();
    img.onload = () => {
      this.previewLoading = false;
      const el = this.stage?.querySelector(".frame-img");
      if (el && this.activeJob === job && this.frame && !this.frame.classList.contains("done")) { el.src = img.src; el.classList.add("preview"); el.classList.remove("hidden"); this.fitFrame(img.naturalWidth, img.naturalHeight); }
      if (this.previewSeq > p.seq && this.activeJob === job) this.onPreview({ seq: this.previewSeq, job });
    };
    img.onerror = () => { this.previewLoading = false; };
    img.src = `/api/preview?seq=${p.seq}`;
  }

  // ------------------------------------------------------------------ easel
  renderEasel() {
    clear(this.easelEl);
    this.stage = h("div", { class: "stage" });
    this.infoEl = h("div", { class: "stage-info", "aria-live": "polite" });
    this.actionsEl = h("div", { class: "result-actions" });
    this.stripEl = h("div", { class: "strip", role: "list", "aria-label": "This session" });
    append(this.easelEl, this.stage, h("div", {}, this.infoEl, this.actionsEl), this.stripEl);
    this.renderStage();
    this.renderStrip();
  }

  renderStage() {
    if (!this.stage) return;
    clear(this.stage); clear(this.actionsEl); clear(this.infoEl);
    if (this.compare) return this.renderCompare();
    const job = this.activeJob ? store.jobs.get(this.activeJob) : null;
    if (!job && !this.current) {
      append(this.stage, h("div", { class: "canvas-empty" }, easelArt(),
        h("h2", {}, "Your canvas"),
        h("p", {}, store.comfy.online ? "Choose a model, describe what you want and press Generate." :
          "ComfyUI isn't running. Atelier can start it for you.")));
      if (!store.comfy.online) this.stage.querySelector(".canvas-empty").append(btn("Start ComfyUI", () => api.post("/api/comfy/start").catch(errorToast), { cls: "primary", ico: "play" }));
      return;
    }
    const img = h("img", { class: "frame-img hidden", alt: job ? "Live preview" : "Generated image" });
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "frame-svg");
    svg.innerHTML = '<rect class="track" x="1" y="1" pathLength="100"/><rect class="leaf" x="1" y="1" pathLength="100" stroke-dasharray="100" stroke-dashoffset="100"/>';
    this.frame = h("div", { class: `frame ${job ? "" : "done"} ${!job && this.justFinished ? "just-finished" : ""}` }, img, svg);
    this.justFinished = false;
    append(this.stage, this.frame);
    if (job) {
      this.updateFrame(job);
    } else {
      const it = this.session.find((x) => x.id === this.current);
      img.onload = () => { img.classList.remove("hidden"); this.fitFrame(img.naturalWidth, img.naturalHeight); this.setLeaf(1); };
      const id = this.current;
      img.onerror = () => { if (this.current === id) this.checkGone(id); };
      img.src = fileUrl(this.current);
      img.addEventListener("click", () => window.open(fileUrl(this.current), "_blank"));
      this.renderResultInfo(it);
    }
  }

  fitFrame(w, hgt) {
    const svg = this.frame?.querySelector(".frame-svg");
    if (!svg) return;
    const img = this.frame.querySelector(".frame-img");
    requestAnimationFrame(() => {
      const r = img.getBoundingClientRect();
      const W = r.width + 14, H = r.height + 14;
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      for (const rect of svg.querySelectorAll("rect")) { rect.setAttribute("width", W - 2); rect.setAttribute("height", H - 2); }
    });
  }

  setLeaf(fraction) {
    const leaf = this.frame?.querySelector(".leaf");
    if (leaf) leaf.setAttribute("stroke-dashoffset", String(100 - 100 * Math.max(0, Math.min(1, fraction))));
  }

  updateFrame(job) {
    if (!this.frame || this.frame.classList.contains("done")) { if (job.state === "running" || job.state === "queued") this.renderStage(); return; }
    const img = this.frame.querySelector(".frame-img");
    if (img.classList.contains("hidden")) {
      // placeholder at the target aspect ratio until the first preview arrives
      const w = job.summary?.width || 1024, hh = job.summary?.height || 1024;
      const maxH = this.stage.clientHeight - 60, maxW = this.stage.clientWidth - 60;
      const k = Math.min(maxW / w, maxH / hh, 1);
      this.frame.style.width = `${Math.round(w * k)}px`; this.frame.style.height = `${Math.round(hh * k)}px`;
      this.frame.style.background = "var(--sunken)";
      const svg = this.frame.querySelector(".frame-svg");
      const W = Math.round(w * k) + 14, H = Math.round(hh * k) + 14;
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      for (const rect of svg.querySelectorAll("rect")) { rect.setAttribute("width", W - 2); rect.setAttribute("height", H - 2); }
    } else { this.frame.style.width = ""; this.frame.style.height = ""; this.frame.style.background = ""; }
    this.setLeaf(job.state === "queued" ? 0 : job.progress || 0);
    clear(this.infoEl);
    const queuedAhead = job.state === "queued" ? (job.number ?? null) : null;
    append(this.infoEl, 
      h("span", { class: "dot busy" }),
      h("strong", {}, job.stopping ? "Stopping…" : job.state === "queued" ? (queuedAhead ? `Waiting · ${queuedAhead} ahead` : "Waiting in queue") : (job.stage_label || "Working")),
      job.state === "running" && job.max ? h("span", { class: "num" }, `${job.value}/${job.max}`) : null,
      job.eta ? h("span", { class: "num" }, `about ${fmtDuration(job.eta)} left`) : null,
      h("span", { class: "num faint" }, `seed ${job.summary?.seed ?? ""}`),
      btn("Stop", () => this.cancel(job.id), { cls: "small ghost", ico: "square", disabled: !!job.stopping }));
    const more = [...store.jobs.values()].filter((x) => this.myJobs.has(x.id) && x.id !== job.id && (x.state === "queued" || x.state === "running")).length;
    if (more) append(this.infoEl, h("span", { class: "faint" }, `+${more} more queued`));
  }

  renderResultInfo(it) {
    if (!this.current) return;
    const id = this.current;
    append(this.infoEl, h("span", { class: "num" }, it?.w ? `${it.w} × ${it.h}` : ""), it?.variant && typeof it.variant === "string" ? h("span", {}, it.variant) : null);
    api.get(`/api/gallery/details?id=${encodeURIComponent(id)}`).then((d) => {
      if (this.current !== id) return;
      this.currentDetails = d;
      clear(this.infoEl);
      const info = d.info || {};
      append(this.infoEl, 
        h("span", { class: "num" }, d.width ? `${d.width} × ${d.height}` : ""),
        info.seed !== undefined ? h("button", { class: "btn ghost small num", type: "button", title: "Copy seed", onclick: () => copyText(String(info.seed), "Seed copied") }, `seed ${info.seed}`) : null,
        info.model ? h("span", {}, stem(info.model)) : null,
        info.steps ? h("span", { class: "num faint" }, `${info.steps} steps · CFG ${info.cfg} · ${info.sampler}`) : null);
      this.renderActions(d);
    }).catch(() => {});
  }

  renderActions(d) {
    clear(this.actionsEl);
    const id = d.id;
    const fav = iconBtn("star", d.favorite ? "Unfavourite" : "Favourite", async () => {
      d.favorite = !d.favorite; await setFavorite([id], d.favorite); fav.classList.toggle("on", d.favorite);
    }, d.favorite ? "on" : "");
    append(this.actionsEl, 
      fav,
      btn("Reuse settings", () => reuseSettings(id), { cls: "small ghost", ico: "rotate-ccw" }),
      btn("Vary", () => this.vary(d), { cls: "small ghost", ico: "shuffle", title: "Same settings, new seed" }),
      btn("Image to image", () => useAsSource(id, "img2img"), { cls: "small ghost", ico: "image" }),
      btn("Upscale", () => useAsSource(id, "upscale"), { cls: "small ghost", ico: "maximize-2" }),
      btn("Krita", () => openInKrita(id), { cls: "small ghost", ico: "brush" }),
      btn("Image to prompt", () => describeFromGallery(id, d), { cls: "small ghost", ico: "scan-search" }),
      btn("Image to video", () => videoFromGallery(id, d), { cls: "small ghost", ico: "clapperboard" }),
      btn("Image to 3D", () => modelFromGallery(id, d), { cls: "small ghost", ico: "box" }),
      iconBtn("download", "Download", () => { const a = h("a", { href: fileUrl(id) + "&download=1", download: d.name }); append(document.body, a); a.click(); a.remove(); }),
      iconBtn("folder-open", "Show in folder", () => reveal(id)),
      iconBtn("lock", "Lock this seed", () => { const seed = d.info?.seed; if (seed !== undefined) { this.set("seed", seed); this.renderControls(); toast(`Seed ${seed} locked`, "success"); } }));
  }

  vary(d) {
    const req = d.info?.atelier?.request;
    if (req) { this.applyLoad({ request: { ...req, seed: -1 }, keepSource: true }); }
    else { this.set("seed", -1); }
    this.generate();
  }

  show(id) {
    this.compare = null;
    this.current = id;
    if (!this.activeJob || !store.jobs.get(this.activeJob) || !["running", "queued"].includes(store.jobs.get(this.activeJob).state)) this.activeJob = null;
    this.renderStage();
    this.renderStrip();
  }

  renderStrip() {
    if (!this.stripEl) return;
    clear(this.stripEl);
    for (const it of this.session.slice(0, 60)) {
      if (it.pending) {
        append(this.stripEl, h("button", { type: "button", class: "pending", title: "Waiting…", role: "listitem",
          onclick: () => { this.compare = null; this.activeJob = it.pending; this.renderStage(); } }, icon("loader-circle")));
        continue;
      }
      append(this.stripEl, h("button", { type: "button", role: "listitem", "aria-current": String(it.id === this.current && !this.activeJob && !this.compare), title: it.variant && typeof it.variant === "string" ? it.variant : "",
        onclick: () => this.show(it.id) },
        h("img", { src: thumbUrl(it.id, 256), alt: "", loading: "lazy", onerror: () => this.checkGone(it.id) })));
    }
    if (this.compare) {
      this.stripEl.prepend(h("button", { type: "button", title: "Back to the compare grid", "aria-current": "true", onclick: () => this.renderStage() }, icon("layout-grid")));
    }
  }

  renderCompare() {
    const c = this.compare;
    const cols = c.xs.length, rows = c.ys.length;
    const grid = h("div", { class: "compare-grid", style: { gridTemplateColumns: `${c.yParam ? "90px " : ""}repeat(${cols}, minmax(120px, 1fr))`, "--ar": c.ar, width: "100%" } });
    if (c.yParam) append(grid, h("div"));
    c.xs.forEach((x) => append(grid, h("div", { class: "axis" }, `${COMPARE_PARAMS[c.xParam]} ${x}`)));
    c.ys.forEach((y, yi) => {
      if (c.yParam) append(grid, h("div", { class: "axis" }, `${COMPARE_PARAMS[c.yParam]} ${y}`));
      c.xs.forEach((x, xi) => {
        const id = c.images.get(`${xi},${yi}`);
        append(grid, h("div", { class: "cell" }, id
          ? h("img", { src: thumbUrl(id, 512), alt: `${x ?? ""} ${y ?? ""}`, onclick: () => this.show(id) })
          : c.stopped.has(`${xi},${yi}`) ? h("div", { class: "ph", title: "Stopped or deleted" }, icon("ban"))
          : h("div", { class: "ph" }, icon("loader-circle", "spinner"))));
      });
    });
    this.stage.style.placeItems = "start center";
    append(this.stage, grid);
    const done = c.images.size, total = cols * rows, waiting = total - done - c.stopped.size > 0;
    append(this.infoEl, h("strong", {}, done < total ? `Compare grid · ${done} of ${total}${waiting ? "" : ", stopped"}` : "Compare grid"),
      h("span", { class: "faint" }, "Click an image to open it"),
      waiting ? btn("Stop", () => api.post("/api/jobs/cancel-all").catch(errorToast), { cls: "small ghost", ico: "square" }) : null);
    requestAnimationFrame(() => { this.stage.style.placeItems = ""; });
    if (waiting) { clearTimeout(this.cmpTimer); this.cmpTimer = setTimeout(() => this.compare && this.renderStage(), 1500); }
  }
}

/** Create shows its own pictures; Video, Studio, Texture and Materials jobs have their own pages. */
function isImageJob(j) {
  const s = j.summary || {};
  return !(s.video || s.studio || s.texture || s.material || s.describe || s.model3d);
}

function archOk(loraArch, modelArch) {
  if (!loraArch || loraArch === "unknown" || !modelArch) return true;
  const fam = (a) => (a === "sdxl_vpred" || a === "sdxl" || a === "pony" || a === "illustrious") ? "sdxl" : a;
  return fam(loraArch) === fam(modelArch);
}

function gcd(a, b) { return b ? gcd(b, a % b) : a; }

function deepMerge(base, patch) {
  for (const [k, v] of Object.entries(patch || {})) {
    if (v && typeof v === "object" && !Array.isArray(v) && base[k] && typeof base[k] === "object" && !Array.isArray(base[k])) deepMerge(base[k], v);
    else if (v !== undefined) base[k] = v;
  }
  return base;
}

function easelArt() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 120 120"); svg.setAttribute("class", "easel-art"); svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = `<g fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round">
    <path d="M60 10 L30 112 M60 10 L90 112 M60 10 L60 104"/><path d="M34 86 H86"/></g>
    <rect x="28" y="26" width="64" height="52" rx="2" fill="#1f1f23" stroke="#d2a64a" stroke-width="2.5"/>`;
  return svg;
}
