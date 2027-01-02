// Text to video and Image to video, with Wan 2.2 run by ComfyUI.
import { h, icon, iconBtn, btn, clear, fmtBytes, fmtAgo, stem, append } from "../dom.js";
import { api, qs } from "../api.js";
import { store, on } from "../store.js";
import { toast, errorToast, confirmDialog, picker, menu } from "../ui.js";
import { openAtelierModels } from "../atelier-models.js";
import { ProfileBar } from "../profiles.js";
import { copyText, improvePrompt, openInCreate } from "../shared.js";

export function mount(root, rest, mode) { const v = new VideoView(root, mode); v.init(); return v; }

// Camera moves Wan 2.2 follows well when they're written into the prompt.
const CAMERA = [["Still", "static camera"], ["Push in", "the camera slowly pushes in"], ["Pull back", "the camera slowly pulls back"],
  ["Pan left", "the camera pans left"], ["Pan right", "the camera pans right"], ["Tilt up", "the camera tilts up"],
  ["Orbit", "the camera orbits around the subject"], ["Tracking", "tracking shot following the subject"],
  ["Handheld", "handheld camera, slight shake"], ["Crane up", "crane shot rising upward"]];

const DEFAULTS = { model: "wan22_5b", positive: "", negative: "", size: 0, seconds: 5, fast: true, seed: -1, steps: "", cfg: "", loras: [],
  shift: "", split: "", sampler: "", scheduler: "", interp: 0, custom: {} };
export const videoUrl = (id, download = false) => "/api/video/file?" + qs({ id, download: download ? 1 : "", r: 2 });

class VideoView {
  constructor(root, mode) {
    this.root = root; this.mode = mode; this.offs = [];
    this.o = { ...DEFAULTS };
    this.image = null;      // {ref, preview, width, height}
    this.endImage = null;   // optional last frame (Image to video on the 14B models)
    this.profiles = new ProfileBar({ kind: "video", capture: () => structuredClone(this.o), apply: (settings) => {
      Object.assign(this.o, settings);
      if (!Array.isArray(this.o.loras)) this.o.loras = [];
      if (!this.st?.models[this.o.model]?.modes[this.mode]) {
        toast(`That profile's model doesn't do ${this.mode === "t2v" ? "text" : "image"} to video, so Wan 2.2 5B is used`, "warn");
        this.o.model = "wan22_5b";
      }
      this.save(); this.renderLeft();
    } });
    this.jobs = new Set();
    this.current = null;    // id of the video shown in the player
  }

  async init() {
    try { const s = await api.get("/api/ui-state"); if (s.video) Object.assign(this.o, s.video); } catch { /* first run */ }
    if (store.pendingVideoState) { Object.assign(this.o, store.pendingVideoState); store.pendingVideoState = null; this.save(); }
    if (store.pendingVideoPrompt) { this.takePrompt(store.pendingVideoPrompt); store.pendingVideoPrompt = null; }
    this.left = h("section", { class: "panel panel-pad", style: { display: "grid", gap: "16px", alignContent: "start", gridTemplateColumns: "minmax(0, 1fr)", minWidth: 0 } });
    this.right = h("section", { style: { display: "grid", gap: "16px", alignContent: "start", minWidth: 0 } });
    const t2v = this.mode === "t2v";
    append(this.root, h("div", { class: "page wide" },
      h("div", { class: "page-head" }, h("div", {}, h("h1", {}, t2v ? "Text to video" : "Image to video"),
        h("p", {}, t2v ? "Describe a shot and Wan 2.2 films it: a few seconds of video, made on your GPU."
          : "Bring a still image to life. Describe the motion and the camera, and Wan 2.2 animates it.")),
        h("div", { class: "seg", role: "tablist", "aria-label": "Video mode" },
          [["t2v", "Text to video"], ["i2v", "Image to video"]].map(([k, l]) => h("a", { href: `#/${k}`, role: "tab",
            class: "seg-link", "aria-selected": String(this.mode === k), "aria-pressed": String(this.mode === k) }, l)))),
      h("div", { class: "describe-grid video-grid" }, this.left, this.right)));
    if (!t2v && store.pendingVideo) { this.image = store.pendingVideo; store.pendingVideo = null; }
    this.offs.push(on("video:prompt", (p) => { store.pendingVideoPrompt = null; this.takePrompt(p); this.renderLeft(); }));
    this.offs.push(on("video:load", (img) => { this.image = img; store.pendingVideo = null; this.renderLeft(); }));
    this.offs.push(on("job", (j) => this.onJob(j)));
    this.offs.push(on("snapshot", () => this.resync()));
    this.focus = () => this.loadList({ quiet: true });          // clips deleted in Explorer disappear
    window.addEventListener("focus", this.focus);
    this.resync(false);
    this.offs.push(on("video_done", () => this.loadList()));
    this.offs.push(on("download", (d) => { if (["done", "error"].includes(d.state)) this.loadStatus(); else this.renderSetupProgress(); }));
    this.offs.push(on("models_changed", () => this.loadStatus()));
    this.offs.push(on("addons", () => this.loadStatus()));
    this.offs.push(on("comfy", (c) => { if (c?.online && this.st && this.st.comfy_online !== true) this.loadStatus(); }));
    this.offs.push(on("comfy", () => this.updateButton()));
    this.paste = (e) => {
      if (this.mode !== "i2v") return;
      const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
      if (f) { e.preventDefault(); this.upload(f); }
    };
    document.addEventListener("paste", this.paste);
    this.keys = (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); this.generate(); } };
    document.addEventListener("keydown", this.keys);
    await Promise.all([this.loadStatus(), this.loadList()]);
  }

  unmount() {
    if (this.saveTimer) { clearTimeout(this.saveTimer); api.post("/api/ui-state", { key: "video", value: this.o }).catch(() => {}); }
    this.offs.forEach((f) => f()); document.removeEventListener("paste", this.paste); document.removeEventListener("keydown", this.keys);
    window.removeEventListener("focus", this.focus); }
  save() {
    clearTimeout(this.saveTimer);
    this.saveTimer = setTimeout(() => { this.profiles.refresh(); api.post("/api/ui-state", { key: "video", value: this.o }).catch(() => {}); }, 300);
  }

  async loadStatus() {
    try { this.st = await api.get("/api/video/status"); } catch (e) { return errorToast(e); }
    if (!this.st.models[this.o.model]?.modes[this.mode]) this.o.model = "wan22_5b";
    if (!Array.isArray(this.o.loras)) this.o.loras = [];
    if (!this.o.custom || typeof this.o.custom !== "object") this.o.custom = {};
    this.renderLeft();
  }

  /** Which videos are being made: picks up ones started earlier, and drops ones that ended while disconnected. */
  resync(reload = true) {
    const live = (j) => !!j && ["queued", "running"].includes(j.state);
    for (const j of store.jobs.values()) if (j.summary?.video && live(j)) this.jobs.add(j.id);
    let ended = false;
    for (const id of [...this.jobs]) if (!live(store.jobs.get(id))) { this.jobs.delete(id); ended = true; }
    if (reload && ended) this.loadList();
    this.renderJobs();
  }

  async loadList({ quiet = false } = {}) {
    const sig = (list) => (list || []).map((x) => x.id).join("|");
    const before = sig(this.items);
    try { this.items = (await api.get("/api/video/list?limit=60")).items; } catch { this.items = this.items || []; }
    if (quiet && sig(this.items) === before) return;            // nothing changed: don't restart the video that's playing
    if (!this.items.some((x) => x.id === this.current)) this.current = this.items[0]?.id || null;
    this.renderRight();
  }

  get m() { return this.st.models[this.o.model]; }
  get ms() { return this.m.modes[this.mode]; }
  // The chosen custom model's entry, and whether the job runs as a one-part 5B (smaller sizes, no fast mode, no end frame).
  get highInfo() { return (this.st.custom?.models || []).find((x) => x.name === this.o.custom.high); }
  get five() { return this.o.model === "wan22_5b" || (this.o.model === "custom" && this.highInfo?.variant === "ti2v"); }
  get sizes() { return this.o.model === "custom" && this.five ? this.st.sizes_5b : this.m.sizes; }
  get fps() { return this.five ? 24 : this.m.defaults.fps; }
  get gguf() {
    if (this.m.requires === "gguf") return true;
    return this.o.model === "custom" && ["high", "low", "te"].some((k) => (this.o.custom[k] || "").toLowerCase().endsWith(".gguf"));
  }

  // ------------------------------------------------------------------ left
  renderLeft() {
    if (!this.st) return;
    // Rebuilding empties the panel for a moment; hold its height and put every scroll position back so clicks don't jump the view.
    const scrollers = [];
    for (let el = this.left; el; el = el.parentElement) if (el.scrollTop) scrollers.push([el, el.scrollTop]);
    const root = document.scrollingElement, rootTop = root ? root.scrollTop : 0;
    this.left.style.minHeight = this.left.offsetHeight ? `${this.left.offsetHeight}px` : "";
    const focusLabel = document.activeElement && this.left.contains(document.activeElement)
      ? document.activeElement.getAttribute("aria-label") : null;
    try { this.buildLeft(); } finally {
      this.left.style.minHeight = "";
      for (const [el, top] of scrollers) el.scrollTop = top;
      if (root) root.scrollTop = rootTop;
      if (focusLabel) this.left.querySelector(`[aria-label="${CSS.escape(focusLabel)}"]`)?.focus({ preventScroll: true });
    }
  }

  buildLeft() {
    const o = this.o, m = this.m, ms = this.ms;
    clear(this.left);
    append(this.left, this.profiles.el);
    const modelSeg = h("div", { style: { display: "grid", gap: "6px" } },
      h("div", { class: "seg model-seg", role: "group", "aria-label": "Video model" },
        Object.entries(this.st.models).filter(([, x]) => x.modes[this.mode]).map(([k, x]) => h("button", { type: "button", "aria-pressed": String(o.model === k),
          onclick: () => { o.model = k; o.size = 0; this.save(); this.renderLeft(); }, title: x.label, class: "model-choice" },
          h("span", {}, x.short || x.label), x.modes[this.mode].ready ? null : h("small", {}, "not set up")))),
      h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } }, m.blurb),
      h("div", {}, btn("Uninstall models", () => openAtelierModels("video"), { cls: "small", ico: "trash-2", title: "See which of these model files are on this PC and remove the ones you don't need" })));
    append(this.left, modelSeg);
    if (o.model === "custom") append(this.left, this.customEl());
    if (!ms.ready || (ms.has_fast && !ms.fast_ready && o.fast && !this.five)) append(this.left, this.setupCard());
    if (this.gguf && !this.st.gguf.loaded) append(this.left, this.ggufCard());

    if (this.mode === "i2v") {
      const input = h("input", { type: "file", accept: "image/png,image/jpeg,image/webp", class: "hidden",
        onchange: () => input.files[0] && this.upload(input.files[0]) });
      const zone = this.image
        ? h("div", { class: "describe-image" }, h("img", { src: this.image.preview, alt: "Starting frame" }),
            h("div", { class: "row", style: { justifyContent: "space-between" } },
              h("span", { class: "muted num", style: { fontSize: "12.5px" } }, this.image.width ? `${this.image.width} × ${this.image.height}` : "Starting frame"),
              h("div", { class: "row" },
                this.image.width ? btn("Match its shape", () => this.matchShape(), { cls: "small ghost", ico: "crop", title: "Pick the size closest to this image's aspect ratio" }) : null,
                btn("Choose another", () => input.click(), { cls: "small ghost", ico: "replace" }))))
        : h("div", { class: "dropzone", style: { minHeight: "180px" }, tabindex: "0", role: "button", onclick: () => input.click(),
            onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") input.click(); } },
            icon("image-plus"), h("div", {}, "Drop the starting image, paste it, or click to choose"),
            h("small", { class: "faint" }, "Or use “Image to video” on any picture in the Gallery or in Create."));
      zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
      zone.addEventListener("dragleave", () => zone.classList.remove("over"));
      zone.addEventListener("drop", (e) => { e.preventDefault(); zone.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) this.upload(f); });
      append(this.left, zone, input);
      if (this.image && !this.five && this.st.end_frame !== false) append(this.left, this.endFrameEl());
    }

    const pos = h("textarea", { rows: 5, value: o.positive, "aria-label": "Prompt",
      placeholder: this.mode === "t2v" ? "A red fox trots through fresh snow at dawn, low tracking shot, breath visible in the cold air, soft golden light."
        : "She turns toward the camera and smiles, hair moving in the wind; slow push-in.",
      oninput: (e) => { o.positive = e.target.value; this.save(); } });
    const neg = h("textarea", { rows: 3, value: o.negative, "aria-label": "Negative prompt",
      placeholder: "Leave empty to use Wan's recommended negative prompt.", oninput: (e) => { o.negative = e.target.value; this.save(); } });
    append(this.left,
      h("div", { class: "field" }, h("div", { class: "row", style: { justifyContent: "space-between" } }, h("span", {}, "Prompt"),
          btn("Improve", async (e) => {
            const before = pos.value;
            const text = await improvePrompt(before, this.mode, this.mode === "i2v" ? this.image?.ref : null, e.currentTarget);
            if (!text) return;
            o.positive = text; pos.value = text; this.save();
            toast("Prompt improved", "success", { action: { label: "Undo", run: () => { o.positive = before; pos.value = before; this.save(); } } });
          }, { cls: "small ghost", ico: "wand-sparkles", title: "Expand your idea into a full video prompt with the local Qwen3.5 model" })),
        h("div", { class: "prompt-wrap" }, pos,
          iconBtn("x", "Clear the prompt", () => { o.positive = ""; pos.value = ""; this.save(); pos.focus(); }, "small prompt-clear"))),
      h("p", { class: "faint", style: { margin: "-8px 0 0", fontSize: "12px" } },
        "Describe the subject, the motion and the camera. Wan likes full sentences more than tags."),
      h("div", { class: "camera-chips", role: "group", "aria-label": "Camera moves" }, h("span", { class: "faint" }, "Camera"),
        CAMERA.map(([label, phrase]) => {
          const on = o.positive.toLowerCase().includes(phrase);
          return h("button", { type: "button", class: `chip ${on ? "on" : ""}`, title: on ? "Remove from the prompt" : `Adds “${phrase}” to the prompt`,
            onclick: () => {
              let t = pos.value;
              if (t.toLowerCase().includes(phrase)) t = t.replace(new RegExp(`[,;.]?\\s*${phrase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`, "i"), "").trim();
              else t = t.trim() ? `${t.trim().replace(/[,.;]\s*$/, "")}, ${phrase}` : phrase;
              o.positive = t; pos.value = t; this.save(); this.renderLeft();
            } }, h("span", {}, label));
        })),
      h("details", {}, h("summary", { class: "muted", style: { cursor: "pointer" } }, "Negative prompt"), neg));

    const sizes = this.sizes;
    if (o.size >= sizes.length) o.size = 0;
    const d = m.defaults;
    const fastOn = ms.has_fast && o.fast;
    const secs = h("output", { class: "num muted", style: { width: "64px", textAlign: "right", fontSize: "12.5px" } }, `${o.seconds} s`);
    append(this.left,
      h("div", { class: "row wrap", style: { gap: "12px" } },
        h("label", { class: "field grow" }, h("span", {}, "Size"),
          h("select", { onchange: (e) => { o.size = Number(e.target.value); this.save(); } },
            sizes.map((s, i) => h("option", { value: i, selected: i === o.size }, s.label)))),
        h("label", { class: "field grow" }, h("span", {}, "Length"),
          h("div", { class: "row" }, h("input", { type: "range", min: 2, max: 10, step: 1, value: o.seconds, "aria-label": "Length in seconds",
            oninput: (e) => { o.seconds = Number(e.target.value); secs.textContent = `${o.seconds} s`; this.save(); } }), secs))),
      this.motionEl(),
      ms.has_fast && !this.five ? h("label", { class: "switch", title: "LightX2V 4-step LoRAs: about ten times faster, with slightly calmer motion" },
        h("input", { type: "checkbox", checked: o.fast, onchange: (e) => { o.fast = e.target.checked; this.save(); this.renderLeft(); } }),
        "Fast mode (4 steps)") : null,
      this.lorasEl(),
      h("details", { open: !!this.advOpen, ontoggle: (e) => { this.advOpen = e.target.open; } },
        h("summary", { class: "muted vid-summary" }, "Advanced",
          this.resetBtn("the advanced settings", () => Object.assign(this.o, { steps: "", cfg: "", shift: "", split: "", sampler: "", scheduler: "", seed: -1 }))),
        h("div", { class: "row wrap", style: { gap: "12px", marginTop: "10px" } },
          numField("Steps", o.steps, fastOn ? 4 : d.steps, (v) => { o.steps = v; this.save(); }),
          numField("CFG", o.cfg, fastOn ? 1 : d.cfg, (v) => { o.cfg = v; this.save(); }, 0.5),
          numField("Shift", o.shift, fastOn ? 5 : d.shift, (v) => { o.shift = v; this.save(); }, 0.5,
            "How much of the work goes to big shapes and motion. Higher suits larger, busier videos."),
          this.five ? null : numField("Switch at", o.split, "half", (v) => { o.split = v; this.save(); }, 1,
            "The step where the high-noise part hands over to the low-noise part. Empty means halfway."),
          h("label", { class: "field grow" }, h("span", {}, "Seed"),
            h("div", { class: "row" }, h("input", { type: "number", value: o.seed, min: -1, style: { width: "100%" },
              onchange: (e) => { o.seed = Number(e.target.value); this.save(); } }),
              iconBtn("dice-5", "Random seed each time", () => { o.seed = -1; this.save(); this.renderLeft(); }, "small")))),
        h("div", { class: "row wrap", style: { gap: "12px", marginTop: "10px" } },
          this.comboField("Sampler", "sampler", this.st.samplers, this.st.sampler_defaults[this.five ? "5b" : "14b"][0]),
          this.comboField("Scheduler", "scheduler", this.st.schedulers, this.st.sampler_defaults[this.five ? "5b" : "14b"][1])),
        h("p", { class: "faint", style: { fontSize: "12px", margin: "8px 0 0" } },
          "Leave a box empty to use the model's default. Seed −1 picks a new one each time.")));

    this.goBtn = h("button", { type: "button", class: "btn primary big", onclick: () => this.generate() }, icon("clapperboard"), "Make video");
    this.hint = h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px", textAlign: "center" } });
    append(this.left, this.goBtn, this.hint);
    this.updateButton();
  }

  customEl() {
    const o = this.o, c = this.st.custom, cu = o.custom;
    const want = this.mode === "t2v" ? ["t2v", "ti2v", null] : ["i2v", "ti2v", null];
    const usable = c.models.filter((x) => want.includes(x.variant));
    const wrap = h("div", { class: "custom-models" });
    if (!usable.length) {
      append(wrap, h("p", { class: "muted", style: { margin: 0, fontSize: "13px" } },
        `No ${this.mode === "t2v" ? "text" : "image"} to video Wan 2.2 models in your Library yet. Put merges or fine-tunes from Civitai `,
        "(the High and Low files of a 14B, or a single 5B file) in ComfyUI\\models\\diffusion_models, or ",
        h("button", { class: "linklike", type: "button", onclick: () => this.findLoras("", "checkpoint") }, "find them on Civitai"), "."));
      return wrap;
    }
    const label = (x) => `${x.label}${x.variant === "ti2v" ? " (5B)" : ""}${x.file.toLowerCase().endsWith(".gguf") ? " · GGUF" : ""}`;
    const pick = (key, list, emptyLabel, onpick) => h("select", { "aria-label": key, onchange: (e) => { cu[key] = e.target.value || null; onpick?.(); this.save(); this.renderLeft(); } },
      emptyLabel ? h("option", { value: "" }, emptyLabel) : null,
      list.map((x) => h("option", { value: x.name, selected: cu[key] === x.name }, label(x))));
    if (!usable.some((x) => x.name === cu.high)) cu.high = (usable.find((x) => x.expert !== "low") || usable[0]).name;
    const hi = this.highInfo;
    const partner = () => {
      const now = this.highInfo; if (!now || now.variant === "ti2v") return;
      const guess = now.file.toLowerCase().replace(/high/g, "low");
      const mate = usable.find((x) => x.name !== now.name && x.file.toLowerCase() === guess)
        || usable.find((x) => x.name !== now.name && x.expert === "low" && x.variant === now.variant);
      if (mate) cu.low = mate.name;
    };
    if (hi && hi.variant !== "ti2v" && !usable.some((x) => x.name === cu.low && x.name !== cu.high)) partner();
    const highs = usable.filter((x) => x.expert !== "low");
    const lows = usable.filter((x) => x.variant !== "ti2v" && x.name !== cu.high);
    const te = h("select", { "aria-label": "Text encoder", onchange: (e) => { cu.te = e.target.value || null; this.save(); this.renderLeft(); } },
      h("option", { value: "" }, `Default (${stem(c.default_te)})`),
      c.text_encoders.filter((n) => n !== c.default_te).map((n) => h("option", { value: n, selected: cu.te === n }, stem(n))));
    const defVae = c.default_vae[this.five ? "5b" : "14b"];
    const vae = h("select", { "aria-label": "VAE", onchange: (e) => { cu.vae = e.target.value || null; this.save(); this.renderLeft(); } },
      h("option", { value: "" }, `Default (${stem(defVae)})`),
      c.vaes.filter((n) => n !== defVae).map((n) => h("option", { value: n, selected: cu.vae === n }, stem(n))));
    const missingHelpers = !c.text_encoders.includes(c.default_te) && !cu.te || !c.vaes.includes(defVae) && !cu.vae;
    append(wrap,
      h("label", { class: "field" }, h("span", {}, hi?.variant === "ti2v" ? "Model (5B, one part)" : "High-noise part"),
        pick("high", highs.length ? highs : usable, null, partner)),
      hi && hi.variant !== "ti2v" ? h("label", { class: "field" }, h("span", {}, "Low-noise part"),
        pick("low", lows, "Choose…")) : null,
      h("details", {}, h("summary", { class: "muted vid-summary" }, "Text encoder and VAE",
          this.resetBtn("the text encoder and VAE", () => { cu.te = null; cu.vae = null; })),
        h("div", { class: "row wrap", style: { gap: "12px", marginTop: "8px" } },
          h("label", { class: "field grow" }, h("span", {}, "Text encoder"), te),
          h("label", { class: "field grow" }, h("span", {}, "VAE"), vae))),
      missingHelpers ? h("div", { class: "setup-card" },
        h("p", { class: "muted", style: { margin: "0 0 8px", fontSize: "13px" } },
          "Your models also need Wan's text encoder and VAE (about 6.9 GB, from Comfy-Org on Hugging Face)."),
        btn("Download them", async (e) => {
          const el = e.currentTarget; el.disabled = true;
          try { await api.post("/api/video/download", { model: "custom", mode: this.mode, fast: false }); toast("Downloads queued", "success"); }
          catch (err) { errorToast(err); el.disabled = false; }
        }, { cls: "primary small", ico: "download" })) : null);
    return wrap;
  }

  ggufCard() {
    const g = this.st.gguf;
    return h("div", { class: "setup-card" },
      h("h3", { style: { margin: "0 0 4px" } }, g.needs_restart ? "Restart ComfyUI to finish" : "GGUF support needed"),
      h("p", { class: "muted", style: { margin: "0 0 8px", fontSize: "13px" } },
        g.needs_restart ? (g.can_restart ? "GGUF support is installed. Restart ComfyUI to load it."
          : "GGUF support is installed. Close and start ComfyUI again to load it.")
          : ["GGUF models are compressed copies that need less graphics memory. ComfyUI reads them with the free add-on ",
            h("a", { href: g.page, target: "_blank", rel: "noopener" }, g.name), ` (${g.license}). Atelier can install it for you.`]),
      g.error ? h("p", { class: "lora-warn", style: { margin: "0 0 8px" } }, icon("triangle-alert"), h("span", {}, g.error)) : null,
      g.needs_restart && g.can_restart
        ? btn("Restart ComfyUI", async (e) => {
            e.currentTarget.disabled = true;
            try { await api.post("/api/comfy/restart", {}); toast("Restarting ComfyUI…", "info"); } catch (err) { errorToast(err); }
          }, { cls: "primary", ico: "rotate-cw" })
        : g.needs_restart ? null : btn(g.installing ? "Installing…" : "Install GGUF support", async (e) => {
            const el = e.currentTarget; el.disabled = true;
            try { const r = await api.post("/api/addons/gguf/install", {}); toast(r.message, "info"); }
            catch (err) { errorToast(err); el.disabled = false; }
          }, { cls: "primary", ico: "puzzle", disabled: g.installing }));
  }

  endFrameEl() {
    const input = h("input", { type: "file", accept: "image/png,image/jpeg,image/webp", class: "hidden",
      onchange: () => input.files[0] && this.upload(input.files[0], "end") });
    const e = this.endImage;
    const zone = e
      ? h("div", { class: "end-frame" }, h("img", { src: e.preview, alt: "Last frame" }),
          h("div", { style: { display: "grid", gap: "4px", minWidth: 0 } }, h("strong", {}, "Last frame"),
            h("span", { class: "faint", style: { fontSize: "12px" } }, "The video ends on this picture."),
            h("div", { class: "row" }, btn("Change", () => input.click(), { cls: "small ghost", ico: "replace" }),
              btn("Remove", () => { this.endImage = null; this.renderLeft(); }, { cls: "small ghost", ico: "x" }))))
      : h("button", { type: "button", class: "end-frame empty", onclick: () => input.click(),
          title: "Wan animates from the starting image to this one: good for transitions and loops (use the same image twice)." },
          icon("image-plus"), h("span", {}, "Add a last frame (optional)"));
    zone.addEventListener("dragover", (ev) => { ev.preventDefault(); zone.classList.add("over"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("over"));
    zone.addEventListener("drop", (ev) => { ev.preventDefault(); zone.classList.remove("over"); const f = ev.dataTransfer.files[0]; if (f) this.upload(f, "end"); });
    return h("div", {}, zone, input);
  }

  motionEl() {
    const o = this.o, it = this.st.interp;
    if (it.nodes === false) return null;
    if (!it.choices.includes(o.interp)) o.interp = 0;
    const out = h("span", { class: "faint num", style: { fontSize: "12px" } }, o.interp ? `${this.fps * o.interp} fps` : `${this.fps} fps`);
    return h("div", { class: "row wrap", style: { gap: "10px", alignItems: "end" } },
      h("label", { class: "field", style: { minWidth: "150px" },
        title: "Adds in-between frames with RIFE after filming, for smoother playback. Takes a few extra seconds; the length stays the same." },
        h("span", {}, "Smoother motion"),
        h("select", { onchange: (e) => { o.interp = Number(e.target.value); this.save(); this.renderLeft(); } },
          it.choices.map((n) => h("option", { value: n, selected: o.interp === n }, n ? `${n}× frames` : "Off")))),
      out,
      o.interp && !it.ready ? btn(it.downloading ? "Downloading…" : `Download (${fmtBytes(it.size)})`, async (e) => {
        const el = e.currentTarget; el.disabled = true;
        try { await api.post("/api/video/download", { model: o.model, mode: this.mode, fast: false, extra: "interp" }); toast("Download queued", "success"); }
        catch (err) { errorToast(err); el.disabled = false; }
      }, { cls: "small", ico: "download", disabled: it.downloading }) : null);
  }

  /** A small reset button for one section, with Undo. Inside a <summary> it must not open or close it. */
  resetBtn(what, apply) {
    return iconBtn("rotate-ccw", `Reset ${what} to the model's defaults`, (e) => {
      e.preventDefault(); e.stopPropagation();
      const before = structuredClone(this.o);
      apply();
      if (JSON.stringify(before) === JSON.stringify(this.o)) return toast("Already at the defaults.", "info");
      this.save(); this.renderLeft();
      toast("Reset to the model's defaults.", "success", { action: { label: "Undo", run: () => { this.o = before; this.save(); this.renderLeft(); } } });
    }, "small reset-btn");
  }

  comboField(label, key, list, def) {
    const o = this.o;
    return h("label", { class: "field grow" }, h("span", {}, label),
      h("select", { onchange: (e) => { o[key] = e.target.value; this.save(); }, disabled: !list.length,
        title: list.length ? "" : "Start ComfyUI to see the choices" },
        h("option", { value: "" }, `Default (${def})`),
        list.filter((x) => x !== def).map((x) => h("option", { value: x, selected: o[key] === x }, x))));
  }

  lowStrength(l) {
    const v = l.strength_low ?? l.strength;
    const out = h("output", {}, Number(v).toFixed(2));
    const range = h("input", { type: "range", min: -1, max: 2, step: 0.05, value: v, "aria-label": `${stem(l.name)} strength on the low-noise part`,
      oninput: () => { l.strength_low = parseFloat(range.value); out.textContent = l.strength_low.toFixed(2); this.save(); } });
    return h("div", { class: "strength low", title: "Strength on the low-noise part (detail). The slider above sets the high-noise part (motion)." },
      h("span", { class: "faint", style: { fontSize: "11.5px", width: "28px" } }, "Low"), range, out);
  }

  lorasEl() {
    const o = this.o, two = !this.five;
    const known = new Map((this.st.loras || []).map((l) => [l.name, l]));
    const wrap = h("div", { class: "video-loras" });
    append(wrap, h("div", { class: "block-head", style: { marginBottom: "2px" } }, h("h2", {}, "LoRAs"),
      h("span", { class: "hint" }, o.loras.length ? `${o.loras.filter((l) => l.enabled !== false).length} active` : ""),
      h("div", { class: "tools" },
        btn("Find", () => this.findLoras(""), { cls: "small ghost", ico: "search", title: "Find Wan 2.2 LoRAs for this model on Civitai" }),
        btn("Add", (e) => this.pickLora(e.currentTarget), { cls: "small ghost", ico: "plus" }))));
    o.loras.forEach((l, i) => {
      const info = known.get(l.name);
      const split = two && (l.expert || "both") === "both";
      const out = h("output", {}, Number(l.strength).toFixed(2));
      const range = h("input", { type: "range", min: -1, max: 2, step: 0.05, value: l.strength, "aria-label": `${stem(l.name)} strength`,
        oninput: () => { l.strength = parseFloat(range.value); out.textContent = l.strength.toFixed(2); this.save(); } });
      append(wrap, h("div", { class: `lora ${l.enabled === false ? "off" : ""} ${info ? "" : "mismatch"}` },
        h("label", { class: "switch", title: "Use this LoRA" }, h("input", { type: "checkbox", checked: l.enabled !== false,
          onchange: (e) => { l.enabled = e.target.checked; this.save(); this.renderLeft(); } })),
        h("span", { class: "lora-name", title: l.name }, info?.label && info.label !== stem(l.name) ? `${info.label} (${stem(l.name)})` : stem(l.name)),
        two ? h("select", { class: "small-select", "aria-label": "Which model part it goes on", title: "Wan 2.2 14B has a high-noise part (motion and layout) and a low-noise part (detail). Most LoRAs come as a High and a Low file.",
          onchange: (e) => { l.expert = e.target.value; this.save(); } },
          [["both", "Both"], ["high", "High noise"], ["low", "Low noise"]].map(([v, t]) => h("option", { value: v, selected: (l.expert || "both") === v }, t))) : h("span"),
        iconBtn("x", "Remove LoRA", () => { o.loras.splice(i, 1); this.save(); this.renderLeft(); }, "small"),
        h("div", { class: "strength" }, split ? h("span", { class: "faint", style: { fontSize: "11.5px", width: "28px" } }, "High") : null, range, out),
        split ? this.lowStrength(l) : null,
        info?.triggers?.length ? h("div", { class: "triggers" }, info.triggers.map((t) => h("button", { type: "button", class: "chip",
          title: "Add this trigger word to the prompt", onclick: () => this.addTrigger(t) }, h("span", {}, t)))) : null,
        info ? null : h("div", { class: "lora-warn" }, icon("triangle-alert"), h("span", {}, "This LoRA isn't in your Library any more."))));
    });
    if (!o.loras.length) {
      append(wrap, h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } },
        "Optional. LoRAs made for Wan 2.2 add a style, a character or a kind of motion. ",
        h("button", { class: "linklike", type: "button", onclick: () => this.findLoras("") }, "Find them on Civitai"),
        o.model === "wan22_14b_anime" ? "." : [" or ", h("button", { class: "linklike", type: "button", onclick: () => this.findLoras("anime") }, "look for anime styles"), "."],
        " Download both the High and Low file, then press Add."));
    }
    return wrap;
  }

  pickLora(anchor) {
    const have = new Set(this.o.loras.map((l) => l.name));
    const items = (this.st.loras || []).filter((l) => !have.has(l.name)).map((l) => ({ value: l.name, title: l.label, l,
      sub: [l.file !== l.label ? l.file : null, l.triggers.slice(0, 3).join(", ") || null].filter(Boolean).join(" · "),
      group: l.arch === "wan" ? "Wan LoRAs" : "Type unknown (may not be for Wan)",
      badge: l.expert === "both" ? null : (l.expert === "high" ? "High" : "Low") }));
    picker(anchor, items, (it) => {
      const add = (l) => this.o.loras.push({ name: l.name, strength: 1, expert: l.expert, enabled: true });
      add(it.l);
      // Wan 2.2 14B LoRAs come in pairs: add the other half too when its file is next to this one.
      if (it.l.expert !== "both") {
        const other = it.l.expert === "high" ? "low" : "high";
        const want = it.l.file.toLowerCase().replace(it.l.expert, other);
        const mate = (this.st.loras || []).find((x) => x.expert === other && x.file.toLowerCase() === want && !have.has(x.name));
        if (mate) { add(mate); toast(`Added the ${other}-noise half too`, "info"); }
      }
      this.save(); this.renderLeft();
    }, { placeholder: "Search LoRAs…", empty: "No Wan LoRAs yet. In the Library, use Paste a link with a Civitai link." });
  }

  takePrompt({ positive, negative, append }) {
    const join = (a, b) => { a = (a || "").trim().replace(/[,.]\s*$/, ""); return a ? `${a}. ${b}` : b; };
    if (positive != null) this.o.positive = append ? join(this.o.positive, positive) : positive;
    if (negative != null) this.o.negative = append ? join(this.o.negative, negative) : negative;
    this.save();
  }

  findLoras(words, kind = "") {
    const preset = kind === "checkpoint" ? "wan-models" : this.five ? "wan-5b" : (this.mode === "t2v" ? "wan-t2v" : "wan-i2v");
    location.hash = `#/library/_find/${preset}${words ? "/" + encodeURIComponent(words) : ""}`;
  }

  addTrigger(t) {
    const o = this.o;
    if (o.positive.toLowerCase().includes(t.toLowerCase())) return toast("Already in the prompt", "info");
    o.positive = o.positive.trim() ? `${t}, ${o.positive.trim()}` : t;
    this.save(); this.renderLeft();
  }

  setupCard() {
    const ms = this.ms, o = this.o;
    const files = [...ms.missing, ...(o.fast && ms.has_fast ? ms.fast_missing : [])];
    const total = files.reduce((a, f) => a + f.size, 0);
    this.setupProgress = h("div", { style: { display: "grid", gap: "6px" } });
    const card = h("div", { class: "setup-card" },
      h("h3", { style: { margin: "0 0 4px" } }, ms.ready ? "Fast mode needs two small files" : `Set up ${this.m.label} for ${this.mode === "t2v" ? "text" : "image"} to video`),
      h("p", { class: "muted", style: { margin: "0 0 8px", fontSize: "13px" } },
        `${files.length} file${files.length === 1 ? "" : "s"}, ${fmtBytes(total)}, ${{ wan22_14b_anime: "from AIdeaLab (AnimeGen, Apache-2.0) and Comfy-Org on Hugging Face",
        wan22_14b_small: "from QuantStack's GGUF conversions and Comfy-Org on Hugging Face" }[this.o.model] || "from Comfy-Org's official repacks on Hugging Face"}. They go into ComfyUI's model folders.`),
      h("ul", { class: "file-list" }, files.map((f) => h("li", {}, h("span", {}, f.file), h("span", { class: "num faint" }, fmtBytes(f.size))))),
      this.setupProgress,
      btn(ms.downloading.length ? "Downloading…" : `Download ${fmtBytes(total)}`, async (e) => {
        const el = e.currentTarget; el.disabled = true;
        try { const r = await api.post("/api/video/download", { model: o.model, mode: this.mode, fast: o.fast }); toast(`${r.jobs.length} download${r.jobs.length === 1 ? "" : "s"} queued`, "success"); }
        catch (err) { errorToast(err); el.disabled = false; }
      }, { cls: "primary", ico: "download", disabled: ms.downloading.length > 0 }));
    this.renderSetupProgress();
    return card;
  }

  renderSetupProgress() {
    if (!this.setupProgress || !this.st) return;
    const names = new Set([...this.ms.missing, ...this.ms.fast_missing].map((f) => f.file));
    const active = [...store.downloads.values()].filter((d) => names.has(d.filename) && ["queued", "downloading", "verifying"].includes(d.state));
    clear(this.setupProgress);
    active.forEach((d) => append(this.setupProgress, h("div", { style: { fontSize: "12px" } },
      h("div", { class: "row", style: { justifyContent: "space-between" } }, h("span", { class: "muted" }, d.filename),
        h("span", { class: "num faint" }, d.total ? `${Math.round((d.done || 0) / d.total * 100)}%` : d.state)),
      h("div", { class: "bar" }, h("i", { style: { width: d.total ? `${(d.done || 0) / d.total * 100}%` : "0" } })))));
  }

  updateButton() {
    if (!this.goBtn || !this.st) return;
    const why = this.blocker();
    this.goBtn.disabled = !!why;
    const fast = this.ms.has_fast && this.o.fast;
    this.hint.textContent = why || `Ctrl+Enter also starts it. A 5-second clip takes ${fast ? "about a minute" : "several minutes"} on a fast GPU.`;
  }

  blocker() {
    if (!this.ms.ready) return "Download the model files first.";
    if (!store.comfy?.online) return "ComfyUI isn't running.";
    if (this.st.nodes === false) return "This ComfyUI is too old for Wan 2.2 video. Update ComfyUI first.";
    if (this.mode === "i2v" && !this.image) return "Choose a starting image.";
    if (this.o.model === "custom" && !this.highInfo) return "Choose one of your Wan models.";
    if (this.o.model === "custom" && !this.five && !this.o.custom.low) return "Choose the low-noise part too.";
    if (this.gguf && !this.st.gguf.loaded) return "Install GGUF support first.";
    if (this.o.interp && !this.st.interp.ready) return "Download the smoothing model, or turn Smoother motion off.";
    return null;
  }

  async upload(file, which = "start") {
    if (file.size > 90 * 1024 * 1024) return toast("That image is too large (over 90 MB).", "error");
    try {
      const res = await api.upload("/api/upload?" + qs({ name: file.name }), file);
      const img = { ref: res.name, preview: URL.createObjectURL(file), width: res.width, height: res.height };
      if (which === "end") this.endImage = img; else this.image = img;
      this.renderLeft();
    } catch (e) { errorToast(e); }
  }

  matchShape() {
    const r = this.image.width / this.image.height;
    let best = 0, diff = Infinity;
    this.sizes.forEach((s, i) => { const d = Math.abs(Math.log((s.width / s.height) / r)); if (d < diff) { diff = d; best = i; } });
    this.o.size = best; this.save(); this.renderLeft();
  }

  async generate() {
    if (this.blocker()) return toast(this.blocker(), "info");
    const o = this.o, s = this.sizes[o.size] || this.sizes[0];
    if (!o.positive.trim()) return toast("Describe the video first.", "info");
    const body = { mode: this.mode, model: o.model, positive: o.positive, negative: o.negative, width: s.width, height: s.height,
      seconds: o.seconds, fast: this.ms.has_fast && o.fast, seed: o.seed, image: this.mode === "i2v" ? this.image.ref : null,
      loras: o.loras.filter((l) => l.enabled !== false).map((l) => ({ name: l.name, strength: l.strength,
        strength_low: this.five || l.strength_low == null ? undefined : l.strength_low, expert: this.five ? "both" : (l.expert || "both") })),
      interp: o.interp || 0, sampler: o.sampler || null, scheduler: o.scheduler || null,
      end_image: this.mode === "i2v" && !this.five && this.endImage ? this.endImage.ref : null };
    if (o.model === "custom") body.custom = { high: o.custom.high, low: this.five ? null : o.custom.low, te: o.custom.te || null, vae: o.custom.vae || null };
    if (o.shift !== "" && o.shift != null) body.shift = Number(o.shift);
    if (o.split !== "" && o.split != null && !this.five) body.split = Number(o.split);
    if (o.steps !== "" && o.steps != null) body.steps = Number(o.steps);
    if (o.cfg !== "" && o.cfg != null) body.cfg = Number(o.cfg);
    this.goBtn.disabled = true;
    try {
      const r = await api.post("/api/video/generate", body);
      this.jobs.add(r.job.id);
      store.jobs.set(r.job.id, r.job);
      toast(`Filming ${r.frames} frames${r.fast ? " in fast mode" : ""}…`, "info");
      this.renderRight();
    } catch (e) { errorToast(e); }
    finally { this.updateButton(); }
  }

  onJob(j) {
    if (!this.jobs.has(j.id)) { if (j.summary?.video && ["queued", "running"].includes(j.state)) this.jobs.add(j.id); else return; }
    if (j.state === "error") toast(j.error || "The video failed", "error");
    if (["done", "error", "interrupted", "lost"].includes(j.state)) {
      this.jobs.delete(j.id);
      if (j.state === "done") setTimeout(() => this.loadList().then(() => { if (this.items[0]) { this.current = this.items[0].id; this.renderRight(); } }), 600);
    }
    this.renderJobs();
  }

  // ------------------------------------------------------------------ right
  renderRight() {
    clear(this.right);
    this.jobsEl = h("div", { style: { display: "grid", gap: "10px" } });
    append(this.right, this.jobsEl);
    this.renderJobs();
    const items = this.items || [];
    const cur = items.find((x) => x.id === this.current);
    if (cur) {
      const meta = cur.meta || {};
      append(this.right, h("div", { class: "panel video-player" },
        this.playerEl = h("video", { src: videoUrl(cur.id), controls: true, autoplay: true, loop: true, muted: true, playsinline: true }),
        h("div", { class: "row wrap", style: { justifyContent: "space-between", padding: "10px 14px", gap: "10px" } },
          h("div", { style: { minWidth: 0, flex: 1 } },
            h("div", { style: { fontSize: "13.5px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }, title: meta.positive || "" }, meta.positive || cur.name),
            h("div", { class: "faint num", style: { fontSize: "12px" } }, [meta.model, meta.width ? `${meta.width}×${meta.height}` : null,
              meta.seconds ? `${meta.seconds} s` : null, meta.seed != null ? `seed ${meta.seed}` : null, fmtBytes(cur.size), fmtAgo(cur.mtime)].filter(Boolean).join(" · "))),
          h("div", { class: "row" },
            btn("Continue", () => this.continueFrom(cur), { cls: "small ghost", ico: "fast-forward",
              title: "Make the next clip: Image to video starting from this clip's last frame, with the same settings" }),
            iconBtn("image", "Use a frame of this clip", (e) => this.frameMenu(e.currentTarget, cur), "small"),
            meta.request ? btn("Reuse settings", () => this.reuse(meta.request), { cls: "small ghost", ico: "rotate-ccw" }) : null,
            meta.positive ? iconBtn("copy", "Copy prompt", () => copyText(meta.positive, "Prompt copied"), "small") : null,
            h("a", { class: "btn small ghost", href: videoUrl(cur.id, true), download: cur.name }, icon("download"), "Save"),
            iconBtn("trash-2", "Move to Recycle Bin", () => this.remove(cur), "small")))));
    } else if (!this.jobs.size) {
      append(this.right, h("div", { class: "empty panel" }, icon("film"), h("h2", {}, "No videos yet"),
        h("p", {}, "Your clips appear here, and are saved in ComfyUI's output\\atelier\\video folder.")));
    }
    if (items.length > 1 || (items.length && !cur)) {
      append(this.right, h("div", { class: "video-strip" }, items.map((it) => {
        const v = h("video", { src: videoUrl(it.id) + "#t=0.5", muted: true, preload: "metadata", playsinline: true, loop: true });
        return h("button", { type: "button", class: `video-thumb ${it.id === this.current ? "on" : ""}`, title: it.meta?.positive || it.name,
          onmouseenter: () => v.play().catch(() => {}), onmouseleave: () => { v.pause(); },
          onclick: () => { this.current = it.id; this.renderRight(); } }, v);
      })));
    }
  }

  renderJobs() {
    if (!this.jobsEl) return;
    clear(this.jobsEl);
    for (const id of this.jobs) {
      const j = store.jobs.get(id);
      if (!j) continue;
      const pct = Math.round((j.progress || 0) * 100);
      append(this.jobsEl, h("div", { class: "panel panel-pad", style: { display: "grid", gap: "8px" } },
        h("div", { class: "row", style: { justifyContent: "space-between" } },
          h("strong", {}, j.state === "queued" ? "Waiting in the queue" : (j.stage_label || "Starting…")),
          h("span", { class: "num muted" }, j.state === "running" ? `${pct}%${j.eta ? ` · about ${fmtEta(j.eta)} left` : ""}` : "")),
        h("div", { class: `bar ${j.state === "queued" ? "indet" : ""}` }, h("i", { style: { width: `${pct}%` } })),
        h("div", { class: "row", style: { justifyContent: "space-between", minWidth: 0 } },
          h("span", { class: "faint", title: j.summary?.positive || "", style: { fontSize: "12px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", flex: 1, minWidth: 0 } }, j.summary?.positive || ""),
          btn("Stop", () => api.post(`/api/jobs/${encodeURIComponent(id)}/cancel`).catch(errorToast), { cls: "small ghost", ico: "square" }))));
    }
  }

  /** A PNG of the player's current frame, or the last frame when last=true. */
  async grabFrame(last) {
    const v = this.playerEl;
    if (!v) throw new Error("No clip is open");
    if (v.readyState < 1) await new Promise((r) => v.addEventListener("loadedmetadata", r, { once: true }));
    v.pause();
    if (last) {
      const target = Math.max(0, v.duration - 0.04);
      if (Math.abs(v.currentTime - target) > 0.01) {
        await new Promise((r) => { v.addEventListener("seeked", r, { once: true }); v.currentTime = target; });
      }
    }
    if (v.readyState < 2) await new Promise((r) => v.addEventListener("loadeddata", r, { once: true }));
    const c = h("canvas", { width: v.videoWidth, height: v.videoHeight });
    c.getContext("2d").drawImage(v, 0, 0);
    const blob = await new Promise((r) => c.toBlob(r, "image/png"));
    const t = v.currentTime.toFixed(2).replace(".", "_");
    return new File([blob], `${stem(this.items.find((x) => x.id === this.current)?.name || "clip")}_frame_${t}.png`, { type: "image/png" });
  }

  async continueFrom(cur) {
    let file;
    try { file = await this.grabFrame(true); } catch (e) { return errorToast(e); }
    const req = cur.meta?.request || {};
    try {
      const res = await api.upload("/api/upload?" + qs({ name: file.name }), file);
      const img = { ref: res.name, preview: URL.createObjectURL(file), width: res.width, height: res.height };
      const model = req.model && this.st.models[req.model]?.modes.i2v ? req.model : this.o.model;
      const next = { ...this.o, model, positive: req.positive || this.o.positive, negative: req.negative ?? this.o.negative,
        seconds: req.seconds || this.o.seconds, fast: req.fast !== false, seed: -1,
        loras: req.model === model && req.mode === "i2v" ? (req.loras || []).map((l) => ({ ...l, enabled: true })) : this.o.loras };
      const i = (this.st.models[model]?.sizes || []).findIndex((s) => s.width === req.width && s.height === req.height);
      next.size = i >= 0 ? i : 0;
      if (this.mode === "i2v") {
        Object.assign(this.o, next); this.image = img; this.save(); this.renderLeft();
      } else {
        Object.assign(this.o, next);          // saved again when this page closes, so it can't be overwritten
        store.pendingVideoState = next;
        store.pendingVideo = img;
        location.hash = "#/i2v";
      }
      toast("Starting from the last frame. Describe what happens next, then Generate.", "success");
    } catch (e) { errorToast(e); }
  }

  frameMenu(anchor, cur) {
    const take = async (last, then) => { try { then(await this.grabFrame(last)); } catch (e) { errorToast(e); } };
    const toCreate = async (file) => {
      const res = await api.upload("/api/upload?" + qs({ name: file.name }), file);
      openInCreate({ source: { name: res.name, preview: URL.createObjectURL(file), width: res.width, height: res.height }, mode: "img2img" });
    };
    const save = (file) => {
      const a = h("a", { href: URL.createObjectURL(file), download: file.name }); append(document.body, a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    };
    menu(anchor, [
      { label: "Save the frame on screen as PNG", icon: "download", run: () => take(false, save) },
      { label: "Save the last frame as PNG", icon: "download", run: () => take(true, save) },
      { label: "Frame on screen to Image to image", icon: "image", run: () => take(false, (f) => toCreate(f).catch(errorToast)) },
      { label: "Frame on screen to Image to video", icon: "film", run: () => take(false, async (f) => {
        try {
          const res = await api.upload("/api/upload?" + qs({ name: f.name }), f);
          const img = { ref: res.name, preview: URL.createObjectURL(f), width: res.width, height: res.height };
          if (this.mode === "i2v") { this.image = img; this.renderLeft(); } else { store.pendingVideo = img; location.hash = "#/i2v"; }
        } catch (e) { errorToast(e); }
      }) },
    ]);
    if (cur) this.playerEl?.pause();
  }

  reuse(req) {
    const o = this.o;
    Object.assign(o, { model: req.model || o.model, positive: req.positive || "", negative: req.negative || "", seconds: req.seconds || o.seconds,
      fast: req.fast !== false, seed: req.seed ?? -1, loras: (req.loras || []).map((l) => ({ ...l, enabled: true })),
      sampler: req.sampler || "", scheduler: req.scheduler || "", shift: req.shift ?? "", split: req.split ?? "",
      interp: req.interp || 0, custom: req.custom ? { ...req.custom } : o.custom });
    if (!this.st.models[o.model]?.modes[this.mode]) o.model = "wan22_5b";
    const i = (this.st.models[o.model] ? this.sizes : []).findIndex((s) => s.width === req.width && s.height === req.height);
    o.size = i >= 0 ? i : 0;
    this.save(); this.renderLeft();
    toast("Settings loaded", "success");
  }

  async remove(item) {
    if (!(await confirmDialog("Move this video to the Recycle Bin?", item.name, { confirm: "Move to Recycle Bin", danger: true }))) return;
    try {
      await api.post("/api/video/delete", { id: item.id });
      if (this.current === item.id) this.current = null;
      await this.loadList();
    } catch (e) { errorToast(e); }
  }
}

function numField(label, value, placeholder, onchange, step = 1, title = "") {
  return h("label", { class: "field", style: { width: "96px" }, title }, h("span", {}, label),
    h("input", { type: "number", value: value ?? "", placeholder: String(placeholder), step, min: step < 1 ? 1 : 1,
      onchange: (e) => onchange(e.target.value === "" ? "" : Number(e.target.value)) }));
}

function fmtEta(s) { return s >= 90 ? `${Math.round(s / 60)} min` : `${Math.max(1, Math.round(s))} s`; }
