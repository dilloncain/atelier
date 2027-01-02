// Image to prompt: read Danbooru tags (WD tagger) and/or a written description
// (a vision model run by ComfyUI) back out of a picture.
import { h, icon, iconBtn, btn, clear, fmtBytes, append } from "../dom.js";
import { api, qs } from "../api.js";
import { openAtelierModels } from "../atelier-models.js";
import { store, on } from "../store.js";
import { toast, errorToast, confirmDialog } from "../ui.js";
import { openInCreate, copyText, thumbUrl } from "../shared.js";

export function mount(root) { const v = new DescribeView(root); v.init(); return v; }

const DEFAULTS = { method: "tags", general: 0.35, character: 0.85, rating: false, spaces: true, exclude: "",
  style: "prompt", custom: "", model: "" };

class DescribeView {
  constructor(root) {
    this.root = root; this.offs = [];
    this.o = { ...DEFAULTS };
    this.image = null;      // {ref, preview, width, height}
    this.tags = null;       // tagger result
    this.text = "";         // description result
    this.off = new Set();   // tags switched off by the user
    this.busy = false;
  }

  async init() {
    try { const s = await api.get("/api/ui-state"); if (s.describe) Object.assign(this.o, s.describe); } catch { /* first run */ }
    this.left = h("section", { class: "panel panel-pad", style: { display: "grid", gap: "16px", alignContent: "start" } });
    this.right = h("section", { style: { display: "grid", gap: "16px", alignContent: "start", minWidth: 0 } });
    append(this.root, h("div", { class: "page wide" },
      h("div", { class: "page-head" }, h("div", {}, h("h1", {}, "Image to prompt"),
        h("p", {}, "Read a prompt back out of any picture, as Danbooru tags, a written description, or both."))),
      h("div", { class: "describe-grid" }, this.left, this.right)));
    if (store.pendingDescribe) { this.image = store.pendingDescribe; store.pendingDescribe = null; }
    this.offs.push(on("describe:load", (img) => { this.image = img; store.pendingDescribe = null; this.reset(); this.render(); }));
    this.offs.push(on("download", (d) => { if (["done", "error"].includes(d.state)) this.loadStatus(); }));
    this.offs.push(on("describe", () => this.loadStatus()));
    this.offs.push(on("models_changed", () => this.loadStatus()));
    this.paste = (e) => {
      const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
      if (f) { e.preventDefault(); this.upload(f); }
    };
    document.addEventListener("paste", this.paste);
    await this.loadStatus();
  }

  unmount() { this.offs.forEach((f) => f()); document.removeEventListener("paste", this.paste); }

  save() { api.post("/api/ui-state", { key: "describe", value: this.o }).catch(() => {}); }
  reset() { this.tags = null; this.text = ""; this.off.clear(); }

  async loadStatus() {
    try { this.st = await api.get("/api/describe/status"); } catch (e) { errorToast(e); return; }
    if (!this.o.model || !this.st.vlm.models.includes(this.o.model)) this.o.model = this.st.vlm.models[0] || "";
    this.render();
  }

  // ------------------------------------------------------------------ left: image + options
  render() {
    if (!this.st) return;
    this.renderLeft();
    this.renderRight();
  }

  renderLeft() {
    const o = this.o, st = this.st;
    clear(this.left);
    const input = h("input", { type: "file", accept: "image/png,image/jpeg,image/webp", class: "hidden",
      onchange: () => input.files[0] && this.upload(input.files[0]) });
    const zone = this.image
      ? h("div", { class: "describe-image" },
          h("img", { src: this.image.preview, alt: "Image to read" }),
          h("div", { class: "row", style: { justifyContent: "space-between" } },
            h("span", { class: "muted num", style: { fontSize: "12.5px" } }, this.image.width ? `${this.image.width} × ${this.image.height}` : ""),
            h("div", { class: "row" }, btn("Choose another", () => input.click(), { cls: "small ghost", ico: "replace" }))))
      : h("div", { class: "dropzone", style: { minHeight: "220px" }, tabindex: "0", role: "button", onclick: () => input.click(),
          onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") input.click(); } },
          icon("image-plus"), h("div", {}, "Drop an image, paste one, or click to choose"),
          h("small", { class: "faint" }, "Or use “Image to prompt” on any picture in the Gallery."));
    for (const el of [zone]) {
      el.addEventListener("dragover", (e) => { e.preventDefault(); el.classList.add("over"); });
      el.addEventListener("dragleave", () => el.classList.remove("over"));
      el.addEventListener("drop", (e) => { e.preventDefault(); el.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) this.upload(f); });
    }
    const method = h("div", { class: "seg", role: "group", "aria-label": "Method", style: { display: "flex" } },
      [["tags", "Tags"], ["text", "Description"], ["both", "Both"]].map(([m, l]) => h("button", { type: "button", style: { flex: 1 },
        "aria-pressed": String(o.method === m), onclick: () => { o.method = m; this.save(); this.render(); } }, l)));
    const useTags = o.method !== "text", useText = o.method !== "tags";
    const tagOpts = useTags ? h("div", { style: { display: "grid", gap: "10px" } },
      h("h3", { style: { margin: 0 } }, "Tags"),
      slider("General tags: keep above", o.general, 0.15, 0.9, (v) => { o.general = v; this.save(); this.renderRight(); }),
      slider("Character tags: keep above", o.character, 0.3, 0.99, (v) => { o.character = v; this.save(); this.renderRight(); }),
      h("label", { class: "switch" }, h("input", { type: "checkbox", checked: o.spaces, onchange: (e) => { o.spaces = e.target.checked; this.save(); this.renderRight(); } }), "Write tags with spaces (prompt style)"),
      h("label", { class: "switch" }, h("input", { type: "checkbox", checked: o.rating, onchange: (e) => { o.rating = e.target.checked; this.save(); this.renderRight(); } }), "Include the rating tag"),
      h("label", { class: "field" }, h("span", {}, "Leave out these tags"),
        h("input", { type: "text", value: o.exclude, placeholder: "e.g. simple background, signature",
          onchange: (e) => { o.exclude = e.target.value; this.save(); this.renderRight(); } }))) : null;
    const instr = st.instructions || {};
    const textOpts = useText ? h("div", { style: { display: "grid", gap: "10px" } },
      h("h3", { style: { margin: 0 } }, "Description"),
      st.vlm.models.length ? h("label", { class: "field" }, h("span", {}, "Model"),
        h("select", { onchange: (e) => { o.model = e.target.value; this.save(); } },
          st.vlm.models.map((m) => h("option", { value: m, selected: m === o.model }, m.replace(/\.safetensors$/, ""))))) : null,
      st.vlm.models.length ? h("div", {}, btn("Uninstall models", () => openAtelierModels("describe"), { cls: "small", ico: "trash-2" })) : null,
      h("div", { class: "seg", role: "group", "aria-label": "Description style", style: { display: "flex" } },
        [["prompt", "Prompt"], ["detailed", "Detailed"], ["short", "Short"], ["custom", "Custom"]].map(([k, l]) => h("button", { type: "button", style: { flex: 1 },
          "aria-pressed": String(o.style === k), title: instr[k] || "Write your own instruction",
          onclick: () => { o.style = k; this.save(); this.renderLeft(); } }, l))),
      o.style === "custom" ? h("textarea", { rows: 4, placeholder: "Tell the model what to write, e.g. “List the clothing and colours as comma-separated tags.”",
        value: o.custom, oninput: (e) => { o.custom = e.target.value; this.save(); } }) : null) : null;
    this.goBtn = h("button", { type: "button", class: "btn primary big", disabled: !this.image || this.busy, onclick: () => this.run() },
      icon(this.busy ? "loader-circle" : "scan-search"), this.busy ? "Reading…" : "Read prompt");
    if (this.busy) this.goBtn.firstChild.classList.add("spinner");
    append(this.left, zone, input, method, tagOpts, textOpts, this.goBtn);
  }

  async upload(file) {
    if (file.size > 90 * 1024 * 1024) return toast("That image is too large (over 90 MB).", "error");
    try {
      const res = await api.upload("/api/upload?" + qs({ name: file.name }), file);
      this.image = { ref: res.name, preview: URL.createObjectURL(file), width: res.width, height: res.height };
      this.reset(); this.render();
    } catch (e) { errorToast(e); }
  }

  // ------------------------------------------------------------------ running
  ready() {
    const o = this.o, st = this.st;
    const needTags = o.method !== "text", needText = o.method !== "tags";
    const t = st.tagger;
    if (needTags && !(t.model && t.deps)) return "Set up the tagger first (on the right).";
    if (needText && !st.vlm.models.length) return "Download a description model first (on the right).";
    if (needText && !st.vlm.comfy_online) return "ComfyUI needs to be running for descriptions.";
    return null;
  }

  async run() {
    if (!this.image || this.busy) return;
    const problem = this.ready();
    if (problem) return toast(problem, "warn");
    const o = this.o;
    this.busy = true; this.reset(); this.renderLeft(); this.renderRight();
    const jobs = [];
    if (o.method !== "text") jobs.push(api.post("/api/describe/tags", { image: this.image.ref }).then((r) => { this.tags = r; }));
    if (o.method !== "tags") {
      const instruction = o.style === "custom" ? o.custom : (this.st.instructions || {})[o.style];
      jobs.push(api.post("/api/describe/text", { image: this.image.ref, model: o.model, instruction,
        max_length: o.style === "detailed" ? 768 : 384, seed: Math.floor(Math.random() * 1e9) }).then((r) => { this.text = r.text; }));
    }
    const results = await Promise.allSettled(jobs);
    results.filter((r) => r.status === "rejected").forEach((r) => errorToast(r.reason));
    this.busy = false;
    this.renderLeft(); this.renderRight();
  }

  // ------------------------------------------------------------------ right: setup + results
  renderRight() {
    if (!this.right) return;
    clear(this.right);
    const o = this.o, st = this.st;
    const needTags = o.method !== "text", needText = o.method !== "tags";
    if (needTags && !(st.tagger.model && st.tagger.deps)) append(this.right, this.tagSetupCard());
    if (needText && !st.vlm.models.length) append(this.right, this.vlmSetupCard());
    if (needText && st.vlm.models.length && !st.vlm.comfy_online) append(this.right, h("div", { class: "panel panel-pad muted" }, "ComfyUI isn't running, so descriptions are unavailable. Start it from the status menu at the top right."));

    if (this.busy) { append(this.right, h("div", { class: "panel panel-pad empty" }, icon("loader-circle", "spinner"), " Reading the image…",
      h("p", { class: "faint", style: { marginTop: "8px" } }, "The first run loads the models, which takes a little longer."))); return; }
    if (!this.tags && !this.text) {
      if (!this.right.children.length) append(this.right, h("div", { class: "panel empty" }, h("h2", {}, "Nothing read yet"),
        h("p", {}, this.image ? "Press Read prompt." : "Choose an image on the left, then press Read prompt.")));
      return;
    }
    const promptBox = h("textarea", { rows: 7, class: "describe-out", "aria-label": "Prompt" });
    promptBox.value = this.composed();
    append(this.right, h("div", { class: "panel panel-pad", style: { display: "grid", gap: "10px" } },
      h("div", { class: "row" }, h("h2", { class: "section grow", style: { margin: 0 } }, "Prompt"),
        iconBtn("copy", "Copy prompt", () => copyText(promptBox.value, "Prompt copied"))),
      promptBox,
      h("div", { class: "row wrap" },
        btn("Use in Create", () => this.toCreate(promptBox.value, false), { cls: "primary", ico: "sparkles", title: "Replace the prompt on the Create page" }),
        btn("Add to Create prompt", () => this.toCreate(promptBox.value, true), { ico: "plus" }),
        btn("Remix this image", () => this.toCreate(promptBox.value, false, true), { ico: "image", title: "Image to image with this prompt" }))));
    if (this.tags) append(this.right, this.tagsPanel(() => { promptBox.value = this.composed(); }));
    if (this.text) {
      const ta = h("textarea", { rows: 6, oninput: (e) => { this.text = e.target.value; promptBox.value = this.composed(); } });
      ta.value = this.text;
      append(this.right, h("div", { class: "panel panel-pad", style: { display: "grid", gap: "8px" } },
        h("div", { class: "row" }, h("h3", { class: "grow", style: { margin: 0 } }, "Description"),
          h("span", { class: "faint", style: { fontSize: "12.5px" } }, (o.model || "").replace(/\.safetensors$/, ""))), ta));
    }
  }

  filteredTags() {
    const o = this.o, t = this.tags;
    if (!t) return { character: [], general: [], rating: null };
    const excl = new Set(o.exclude.split(",").map((s) => s.trim().toLowerCase().replace(/ /g, "_")).filter(Boolean));
    const keep = (x, thr) => x.score >= thr && !excl.has(x.tag.toLowerCase());
    const rating = Object.entries(t.rating || {}).sort((a, b) => b[1] - a[1])[0] || null;
    return { character: t.character.filter((x) => keep(x, o.character)), general: t.general.filter((x) => keep(x, o.general)), rating };
  }

  composed() {
    const o = this.o, parts = [];
    if (this.tags) {
      const f = this.filteredTags();
      const fmt = (x) => (o.spaces ? x.prompt : x.tag);
      if (o.rating && f.rating) parts.push(f.rating[0]);
      parts.push(...f.character.filter((x) => !this.off.has(x.tag)).map(fmt));
      parts.push(...f.general.filter((x) => !this.off.has(x.tag)).map(fmt));
    }
    let out = parts.join(", ");
    if (this.text) out = out ? `${out}\n\n${this.text}` : this.text;
    return out;
  }

  tagsPanel(onChange) {
    const f = this.filteredTags();
    const chip = (x, cls = "") => {
      const offNow = this.off.has(x.tag);
      return h("button", { type: "button", class: `chip ${cls} ${offNow ? "off" : ""}`, title: `${Math.round(x.score * 100)}% confident. Click to ${offNow ? "include" : "leave out"}.`,
        onclick: (e) => { offNow ? this.off.delete(x.tag) : this.off.add(x.tag); e.currentTarget.classList.toggle("off"); onChange(); this.renderRight(); } },
        h("span", {}, this.o.spaces ? x.prompt.replace(/\\/g, "") : x.tag),
        h("span", { class: "score" }, `${Math.round(x.score * 100)}`));
    };
    return h("div", { class: "panel panel-pad", style: { display: "grid", gap: "10px" } },
      h("div", { class: "row" }, h("h3", { class: "grow", style: { margin: 0 } }, "Tags"),
        f.rating ? h("span", { class: "badge", title: "Content rating" }, `${f.rating[0]} ${Math.round(f.rating[1] * 100)}%`) : null,
        h("span", { class: "faint", style: { fontSize: "12.5px" } }, `${f.character.length + f.general.length} tags · ${this.tags.device === "cuda" ? "GPU" : "CPU"}`)),
      f.character.length ? h("div", {}, h("div", { class: "faint", style: { fontSize: "12.5px", marginBottom: "6px" } }, "Characters"),
        h("div", { class: "chips" }, f.character.map((x) => chip(x, "on")))) : null,
      h("div", { class: "chips" }, f.general.map((x) => chip(x))),
      h("p", { class: "faint", style: { margin: 0, fontSize: "12px" } }, "Numbers are confidence. Lower the slider on the left to see more tags, raise it for fewer."));
  }

  tagSetupCard() {
    const t = this.st.tagger;
    const dl = this.st.downloads.find((d) => d.kind === "taggers");
    const pct = dl && dl.total ? Math.round((100 * dl.done) / dl.total) : 0;
    return h("div", { class: "panel panel-pad", style: { display: "grid", gap: "10px" } },
      h("h3", { style: { margin: 0 } }, "Set up the tagger"),
      h("p", { class: "muted", style: { margin: 0 } }, `Tags come from ${t.label}, the standard Danbooru tagger for anime models such as Illustrious, NoobAI and Pony. It runs on your PC.`),
      h("ul", { class: "describe-steps" },
        h("li", { class: t.model ? "ok" : "" }, icon(t.model ? "circle-check" : "circle-dashed"), `Model (${fmtBytes(t.size)} from Hugging Face)`),
        h("li", { class: t.deps ? "ok" : "" }, icon(t.deps ? "circle-check" : "circle-dashed"),
          t.installing ? "Installing the timm Python package…" : "The timm Python package, added to ComfyUI's Python (nothing else is changed)")),
      dl ? h("div", { class: "bar" }, h("i", { style: { width: `${pct}%` } })) : null,
      btn(dl || t.installing ? "Setting up…" : "Set up tagger", async (e) => {
        const el = e.currentTarget; el.disabled = true;
        try { const r = await api.post("/api/describe/setup"); toast(r.message, "info"); this.loadStatus(); }
        catch (err) { errorToast(err); el.disabled = false; }
      }, { cls: "primary", ico: "download", disabled: !!dl || t.installing }));
  }

  vlmSetupCard() {
    const dls = this.st.downloads;
    return h("div", { class: "panel panel-pad", style: { display: "grid", gap: "10px" } },
      h("h3", { style: { margin: 0 } }, "Download a description model"),
      h("p", { class: "muted", style: { margin: 0 } }, "Descriptions are written by a vision-language model that ComfyUI runs with its built-in Generate Text node. No extra nodes are needed. Pick one:"),
      this.st.vlm.downloads.map((m) => {
        const d = dls.find((x) => x.filename === m.file);
        return h("div", { class: "row", style: { padding: "6px 0", borderTop: "1px solid var(--line-soft)" } },
          h("div", { class: "grow" }, h("div", { style: { fontWeight: 500 } }, m.label), h("div", { class: "faint", style: { fontSize: "12.5px" } }, `${m.file} · ${fmtBytes(m.size)}`)),
          d ? h("span", { class: "badge warn" }, d.total ? `${Math.round((100 * d.done) / d.total)}%` : "Starting")
            : btn("Download", async (e) => {
              const el = e.currentTarget; el.disabled = true;
              try { await api.post("/api/describe/vlm-download", { file: m.file }); toast(`Downloading ${m.label}`, "success"); this.loadStatus(); }
              catch (err) { errorToast(err); el.disabled = false; }
            }, { cls: "small", ico: "download" }));
      }),
      h("p", { class: "faint", style: { margin: 0, fontSize: "12px" } }, "Already have Qwen3.5, Qwen3-VL or Gemma in ComfyUI's text_encoders folder? It shows up here automatically."));
  }

  toCreate(text, appendIt, remix = false) {
    if (!text.trim()) return toast("The prompt is empty.", "info");
    const patch = appendIt ? { appendPrompt: text } : { request: { positive: text }, partial: true };
    if (remix && this.image) Object.assign(patch, { source: { name: this.image.ref, preview: this.image.preview, width: this.image.width, height: this.image.height }, mode: "img2img" });
    openInCreate(patch);
  }
}

function slider(label, value, min, max, onchange) {
  const out = h("output", { class: "num muted", style: { width: "40px", textAlign: "right", fontSize: "12.5px" } }, value.toFixed(2));
  const r = h("input", { type: "range", min, max, step: 0.01, value, "aria-label": label,
    oninput: () => { out.textContent = Number(r.value).toFixed(2); onchange(Number(r.value)); } });
  return h("label", { class: "field" }, h("span", {}, label), h("div", { class: "row" }, r, out));
}

export function describeImage(img) { store.pendingDescribe = img; location.hash = "#/describe"; }
