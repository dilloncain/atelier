// Text to video and Image to video, with Wan 2.2 run by ComfyUI.
import { h, icon, iconBtn, btn, clear, fmtBytes, fmtAgo, stem, append } from "../dom.js";
import { api, qs } from "../api.js";
import { store, on } from "../store.js";
import { toast, errorToast, confirmDialog, picker } from "../ui.js";
import { openAtelierModels } from "../atelier-models.js";
import { copyText, improvePrompt } from "../shared.js";

export function mount(root, rest, mode) { const v = new VideoView(root, mode); v.init(); return v; }

const DEFAULTS = { model: "wan22_5b", positive: "", negative: "", size: 0, seconds: 5, fast: true, seed: -1, steps: "", cfg: "", loras: [] };
export const videoUrl = (id, download = false) => "/api/video/file?" + qs({ id, download: download ? 1 : "", r: 2 });

class VideoView {
  constructor(root, mode) {
    this.root = root; this.mode = mode; this.offs = [];
    this.o = { ...DEFAULTS };
    this.image = null;      // {ref, preview, width, height}
    this.jobs = new Set();
    this.current = null;    // id of the video shown in the player
  }

  async init() {
    try { const s = await api.get("/api/ui-state"); if (s.video) Object.assign(this.o, s.video); } catch { /* first run */ }
    this.left = h("section", { class: "panel panel-pad", style: { display: "grid", gap: "16px", alignContent: "start" } });
    this.right = h("section", { style: { display: "grid", gap: "16px", alignContent: "start", minWidth: 0 } });
    const t2v = this.mode === "t2v";
    append(this.root, h("div", { class: "page", style: { maxWidth: "1400px" } },
      h("div", { class: "page-head" }, h("div", {}, h("h1", {}, t2v ? "Text to video" : "Image to video"),
        h("p", {}, t2v ? "Describe a shot and Wan 2.2 films it: a few seconds of video, made on your GPU."
          : "Bring a still image to life. Describe the motion and the camera, and Wan 2.2 animates it.")),
        h("div", { class: "seg", role: "tablist", "aria-label": "Video mode" },
          [["t2v", "Text to video"], ["i2v", "Image to video"]].map(([k, l]) => h("a", { href: `#/${k}`, role: "tab",
            class: "seg-link", "aria-selected": String(this.mode === k), "aria-pressed": String(this.mode === k) }, l)))),
      h("div", { class: "describe-grid video-grid" }, this.left, this.right)));
    if (!t2v && store.pendingVideo) { this.image = store.pendingVideo; store.pendingVideo = null; }
    this.offs.push(on("video:load", (img) => { this.image = img; store.pendingVideo = null; this.renderLeft(); }));
    this.offs.push(on("job", (j) => this.onJob(j)));
    this.offs.push(on("video_done", () => this.loadList()));
    this.offs.push(on("download", (d) => { if (["done", "error"].includes(d.state)) this.loadStatus(); else this.renderSetupProgress(); }));
    this.offs.push(on("models_changed", () => this.loadStatus()));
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

  unmount() { this.offs.forEach((f) => f()); document.removeEventListener("paste", this.paste); document.removeEventListener("keydown", this.keys); }
  save() { api.post("/api/ui-state", { key: "video", value: this.o }).catch(() => {}); }

  async loadStatus() {
    try { this.st = await api.get("/api/video/status"); } catch (e) { return errorToast(e); }
    if (!this.st.models[this.o.model]?.modes[this.mode]) this.o.model = "wan22_5b";
    if (!Array.isArray(this.o.loras)) this.o.loras = [];
    this.renderLeft();
  }

  async loadList() {
    try { this.items = (await api.get("/api/video/list?limit=60")).items; } catch { this.items = []; }
    if (!this.current && this.items.length) this.current = this.items[0].id;
    this.renderRight();
  }

  get m() { return this.st.models[this.o.model]; }
  get ms() { return this.m.modes[this.mode]; }

  // ------------------------------------------------------------------ left
  renderLeft() {
    if (!this.st) return;
    const o = this.o, m = this.m, ms = this.ms;
    clear(this.left);
    const modelSeg = h("div", { style: { display: "grid", gap: "6px" } },
      h("div", { class: "seg", role: "group", "aria-label": "Video model", style: { display: "flex" } },
        Object.entries(this.st.models).filter(([, x]) => x.modes[this.mode]).map(([k, x]) => h("button", { type: "button", style: { flex: 1 }, "aria-pressed": String(o.model === k),
          onclick: () => { o.model = k; o.size = 0; this.save(); this.renderLeft(); }, title: x.label, class: "model-choice" },
          h("span", {}, x.short || x.label), x.modes[this.mode].ready ? null : h("small", {}, "not set up")))),
      h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } }, m.blurb, " ",
        h("button", { class: "linklike", type: "button", onclick: () => openAtelierModels("video") }, "Manage video models")));
    append(this.left, modelSeg);
    if (!ms.ready || (ms.has_fast && !ms.fast_ready && o.fast)) append(this.left, this.setupCard());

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
      h("details", {}, h("summary", { class: "muted", style: { cursor: "pointer" } }, "Negative prompt"), neg));

    const sizes = m.sizes;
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
      ms.has_fast ? h("label", { class: "switch", title: "LightX2V 4-step LoRAs: about ten times faster, with slightly calmer motion" },
        h("input", { type: "checkbox", checked: o.fast, onchange: (e) => { o.fast = e.target.checked; this.save(); this.renderLeft(); } }),
        "Fast mode (4 steps)") : null,
      this.lorasEl(),
      h("details", {}, h("summary", { class: "muted", style: { cursor: "pointer" } }, "Advanced"),
        h("div", { class: "row wrap", style: { gap: "12px", marginTop: "10px" } },
          numField("Steps", o.steps, fastOn ? 4 : d.steps, (v) => { o.steps = v; this.save(); }),
          numField("CFG", o.cfg, fastOn ? 1 : d.cfg, (v) => { o.cfg = v; this.save(); }, 0.5),
          h("label", { class: "field grow" }, h("span", {}, "Seed"),
            h("div", { class: "row" }, h("input", { type: "number", value: o.seed, min: -1, style: { width: "100%" },
              onchange: (e) => { o.seed = Number(e.target.value); this.save(); } }),
              iconBtn("dice-5", "Random seed each time", () => { o.seed = -1; this.save(); this.renderLeft(); }, "small")))),
        h("p", { class: "faint", style: { fontSize: "12px", margin: "8px 0 0" } }, "Leave Steps and CFG empty to use the model's defaults. Seed −1 picks a new one each time.")));

    this.goBtn = h("button", { type: "button", class: "btn primary big", onclick: () => this.generate() }, icon("clapperboard"), "Make video");
    this.hint = h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px", textAlign: "center" } });
    append(this.left, this.goBtn, this.hint);
    this.updateButton();
  }

  lorasEl() {
    const o = this.o, two = this.o.model !== "wan22_5b";
    const known = new Map((this.st.loras || []).map((l) => [l.name, l]));
    const wrap = h("div", { class: "video-loras" });
    append(wrap, h("div", { class: "block-head", style: { marginBottom: "2px" } }, h("h2", {}, "LoRAs"),
      h("span", { class: "hint" }, o.loras.length ? `${o.loras.filter((l) => l.enabled !== false).length} active` : ""),
      h("div", { class: "tools" }, btn("Add", (e) => this.pickLora(e.currentTarget), { cls: "small ghost", ico: "plus" }))));
    o.loras.forEach((l, i) => {
      const info = known.get(l.name);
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
        h("div", { class: "strength" }, range, out),
        info?.triggers?.length ? h("div", { class: "triggers" }, info.triggers.map((t) => h("button", { type: "button", class: "chip",
          title: "Add this trigger word to the prompt", onclick: () => this.addTrigger(t) }, h("span", {}, t)))) : null,
        info ? null : h("div", { class: "lora-warn" }, icon("triangle-alert"), h("span", {}, "This LoRA isn't in your Library any more."))));
    });
    if (!o.loras.length) {
      append(wrap, h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } },
        "Optional. Add LoRAs made for Wan 2.2 for a style, a character or a kind of motion. For anime, the ",
        h("a", { href: "https://civitai.com/models/2222779", target: "_blank", rel: "noopener" }, "Anime Style (I2V)"), " and ",
        h("a", { href: "https://civitai.com/models/2200950", target: "_blank", rel: "noopener" }, "Anime Style (T2V)"),
        " LoRAs on Civitai work well: paste the link in Library → Paste a link, then add both the High and Low files here."));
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
        `${files.length} file${files.length === 1 ? "" : "s"}, ${fmtBytes(total)}, ${this.o.model === "wan22_14b_anime" ? "from AIdeaLab (AnimeGen I2V, Apache-2.0) and Comfy-Org on Hugging Face" : "from Comfy-Org's official repacks on Hugging Face"}. They go into ComfyUI's model folders.`),
      h("ul", { class: "file-list" }, files.map((f) => h("li", {}, h("span", {}, f.file), h("span", { class: "num faint" }, fmtBytes(f.size))))),
      this.setupProgress,
      btn(ms.downloading.length ? "Downloading…" : `Download ${fmtBytes(total)}`, async (e) => {
        e.currentTarget.disabled = true;
        try { const r = await api.post("/api/video/download", { model: o.model, mode: this.mode, fast: o.fast }); toast(`${r.jobs.length} download${r.jobs.length === 1 ? "" : "s"} queued`, "success"); }
        catch (err) { errorToast(err); e.currentTarget.disabled = false; }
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
    return null;
  }

  async upload(file) {
    if (file.size > 90 * 1024 * 1024) return toast("That image is too large (over 90 MB).", "error");
    try {
      const res = await api.upload("/api/upload?" + qs({ name: file.name }), file);
      this.image = { ref: res.name, preview: URL.createObjectURL(file), width: res.width, height: res.height };
      this.renderLeft();
    } catch (e) { errorToast(e); }
  }

  matchShape() {
    const r = this.image.width / this.image.height;
    let best = 0, diff = Infinity;
    this.m.sizes.forEach((s, i) => { const d = Math.abs(Math.log((s.width / s.height) / r)); if (d < diff) { diff = d; best = i; } });
    this.o.size = best; this.save(); this.renderLeft();
  }

  async generate() {
    if (this.blocker()) return toast(this.blocker(), "info");
    const o = this.o, s = this.m.sizes[o.size] || this.m.sizes[0];
    if (!o.positive.trim()) return toast("Describe the video first.", "info");
    const body = { mode: this.mode, model: o.model, positive: o.positive, negative: o.negative, width: s.width, height: s.height,
      seconds: o.seconds, fast: this.ms.has_fast && o.fast, seed: o.seed, image: this.mode === "i2v" ? this.image.ref : null,
      loras: o.loras.filter((l) => l.enabled !== false).map((l) => ({ name: l.name, strength: l.strength, expert: o.model === "wan22_5b" ? "both" : (l.expert || "both") })) };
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
        h("video", { src: videoUrl(cur.id), controls: true, autoplay: true, loop: true, muted: true, playsinline: true }),
        h("div", { class: "row wrap", style: { justifyContent: "space-between", padding: "10px 14px", gap: "10px" } },
          h("div", { style: { minWidth: 0, flex: 1 } },
            h("div", { style: { fontSize: "13.5px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }, title: meta.positive || "" }, meta.positive || cur.name),
            h("div", { class: "faint num", style: { fontSize: "12px" } }, [meta.model, meta.width ? `${meta.width}×${meta.height}` : null,
              meta.seconds ? `${meta.seconds} s` : null, meta.seed != null ? `seed ${meta.seed}` : null, fmtBytes(cur.size), fmtAgo(cur.mtime)].filter(Boolean).join(" · "))),
          h("div", { class: "row" },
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
        h("div", { class: "row", style: { justifyContent: "space-between" } },
          h("span", { class: "faint", style: { fontSize: "12px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } }, j.summary?.positive || ""),
          btn("Stop", () => api.post(`/api/jobs/${encodeURIComponent(id)}/cancel`).catch(errorToast), { cls: "small ghost", ico: "square" }))));
    }
  }

  reuse(req) {
    const o = this.o;
    Object.assign(o, { model: req.model || o.model, positive: req.positive || "", negative: req.negative || "", seconds: req.seconds || o.seconds,
      fast: req.fast !== false, seed: req.seed ?? -1, loras: (req.loras || []).map((l) => ({ ...l, enabled: true })) });
    if (!this.st.models[o.model]?.modes[this.mode]) o.model = "wan22_5b";
    const i = (this.st.models[o.model]?.sizes || []).findIndex((s) => s.width === req.width && s.height === req.height);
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

function numField(label, value, placeholder, onchange, step = 1) {
  return h("label", { class: "field", style: { width: "96px" } }, h("span", {}, label),
    h("input", { type: "number", value: value ?? "", placeholder: String(placeholder), step, min: step < 1 ? 1 : 1,
      onchange: (e) => onchange(e.target.value === "" ? "" : Number(e.target.value)) }));
}

function fmtEta(s) { return s >= 90 ? `${Math.round(s / 60)} min` : `${Math.max(1, Math.round(s))} s`; }
