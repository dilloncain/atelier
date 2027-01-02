// Library: your model folders, Civitai search, links and downloads.
import { h, icon, iconBtn, btn, clear, debounce, fmtBytes, fmtAgo, stem, append } from "../dom.js";
import { api, qs } from "../api.js";
import { store, on } from "../store.js";
import { toast, errorToast, menu, confirmDialog, promptDialog, dialog } from "../ui.js";
import { modelPreviewUrl, invalidateOptions, openInCreate, embeddingToken } from "../shared.js";
import { openModelFinder } from "../locate.js";
import { openAtelierModels } from "../atelier-models.js";

const KIND_ICONS = { checkpoints: "box", diffusion_models: "box", loras: "layers", vae: "aperture", text_encoders: "type",
  upscale_models: "maximize-2", controlnet: "git-branch", clip_vision: "scan-eye", ipadapter: "image", embeddings: "tag", inpaint: "eraser" };
const CIV_TYPES = [["Checkpoint", "Checkpoints"], ["LORA", "LoRAs"], ["LoCon", "LyCORIS"], ["TextualInversion", "Embeddings"], ["VAE", "VAE"], ["Upscaler", "Upscalers"], ["Controlnet", "ControlNet"]];
const CIV_BASES = ["Illustrious", "NoobAI", "Pony", "SDXL 1.0", "SD 1.5", "ZImageTurbo", "Flux.1 D",
  "Wan Video 2.2 T2V-A14B", "Wan Video 2.2 I2V-A14B", "Wan Video 2.2 TI2V-5B"];
const BASE_LABELS = { "Wan Video 2.2 T2V-A14B": "Wan 2.2 text to video", "Wan Video 2.2 I2V-A14B": "Wan 2.2 image to video",
  "Wan Video 2.2 TI2V-5B": "Wan 2.2 5B" };
// #/library/_find/<preset>[/<words>]: open Civitai search already filtered (used by the Video page)
const FIND_PRESETS = {
  "wan-t2v": { types: ["LORA"], base: ["Wan Video 2.2 T2V-A14B"] },
  "wan-i2v": { types: ["LORA"], base: ["Wan Video 2.2 I2V-A14B"] },
  "wan-5b": { types: ["LORA"], base: ["Wan Video 2.2 TI2V-5B"] },
  "wan-models": { types: ["Checkpoint"], base: ["Wan Video 2.2 T2V-A14B", "Wan Video 2.2 I2V-A14B", "Wan Video 2.2 TI2V-5B"] },
};

export function mount(root, rest) {
  const v = new LibraryView(root);
  v.init(rest);
  return v;
}

class LibraryView {
  constructor(root) { this.root = root; this.kind = "checkpoints"; this.q = ""; this.items = []; this.offs = []; }

  async init(rest) {
    const find = this.findPreset(rest);
    if (rest?.[0] && !find) this.kind = rest[0];
    append(this.root, h("div", { class: "page" },
      h("div", { class: "page-head" },
        h("div", {}, h("h1", {}, "Library"), h("p", {}, "Every model ComfyUI can see, identified against Civitai by its exact file hash.")),
        h("div", { class: "actions" },
          btn("Atelier's downloads", () => openAtelierModels(), { ico: "package", title: "The models Atelier downloaded for its features (video, 3D, Studio, Materials, Image to prompt), to review or remove" }),
          btn("Paste a link", () => this.pasteLink(), { ico: "link" }),
          btn("Find on Civitai", () => this.openSearch(), { cls: "primary", ico: "search" }))),
      h("div", { class: "split" }, this.side = h("nav", { class: "side-nav", "aria-label": "Model folders" }), this.main = h("div"))));
    this.drawer = h("aside", { class: "drawer", "aria-label": "Civitai" });
    append(document.body, this.drawer);
    this.offs.push(on("models_changed", debounce(() => this.load(), 400)));
    this.offs.push(on("download", () => this.renderDownloadsBadge()));
    this.offs.push(on("hash", (d) => this.onHash(d)));
    await this.load();
    if (find) this.openFind(find);
  }

  findPreset(rest) {
    if (rest?.[0] !== "_find" || !FIND_PRESETS[rest[1]]) return null;
    return { ...FIND_PRESETS[rest[1]], q: decodeURIComponent(rest[2] || "") };
  }

  openFind(f) {
    this.kind = "loras";
    this.searchState = { q: f.q, types: f.types, base: f.base, sort: "Highest Rated", period: "AllTime", nsfw: false, items: [], cursor: null };
    history.replaceState(null, "", "#/library/loras");
    this.load();
    this.openSearch();
  }

  unmount() { this.offs.forEach((f) => f()); this.drawer.remove(); }
  route(rest) {
    const find = this.findPreset(rest);
    if (find) return this.openFind(find);
    if (rest?.[0] && rest[0] !== this.kind) { this.kind = rest[0]; this.load(); }
  }

  async load() {
    try {
      const data = await api.get("/api/models");
      this.all = data.items; this.kinds = data.kinds; this.counts = data.counts; this.hashing = data.hashing?.path || null; this.hashQueue = data.hash_queue;
      this.renderSide(); this.renderMain();
    } catch (e) { errorToast(e, "Couldn't read the model folders"); }
  }

  renderSide() {
    clear(this.side);
    for (const [k, label] of Object.entries(this.kinds)) {
      if (!this.counts[k] && !["checkpoints", "loras", "vae", "upscale_models", "diffusion_models", "text_encoders"].includes(k)) continue;
      append(this.side, h("button", { type: "button", "aria-current": String(this.kind === k), onclick: () => { location.hash = `#/library/${k}`; } },
        icon(KIND_ICONS[k] || "folder"), label, h("span", { class: "count" }, this.counts[k] || 0)));
    }
    append(this.side, h("div", { class: "sep" }),
      this.dlBtn = h("button", { type: "button", "aria-current": String(this.kind === "_downloads"), onclick: () => { location.hash = "#/library/_downloads"; } }, icon("download"), "Downloads", h("span", { class: "count" })),
      h("button", { type: "button", "aria-current": String(this.kind === "_duplicates"), onclick: () => { location.hash = "#/library/_duplicates"; } }, icon("copy"), "Duplicates"),
      h("button", { type: "button", onclick: () => openModelFinder(() => { invalidateOptions(); this.load(); }) }, icon("link"), "Use models from other apps"),
      h("button", { type: "button", onclick: () => api.post("/api/system/open", { target: "models" }).catch(errorToast) }, icon("folder-open"), "Open models folder"));
    this.renderDownloadsBadge();
  }

  renderDownloadsBadge() {
    if (!this.dlBtn) return;
    const active = [...store.downloads.values()].filter((d) => ["queued", "downloading", "verifying"].includes(d.state)).length;
    this.dlBtn.querySelector(".count").textContent = active ? `${active} active` : "";
    if (this.kind === "_downloads") this.renderDownloads();
  }

  renderMain() {
    clear(this.main);
    if (this.kind === "_downloads") return this.renderDownloads();
    if (this.kind === "_duplicates") return this.renderDuplicates();
    const items = this.all.filter((m) => m.kind === this.kind);
    const search = h("input", { type: "search", placeholder: `Filter ${this.kinds[this.kind]?.toLowerCase() || "models"}…`, value: this.q,
      oninput: debounce(() => { this.q = search.value; this.renderList(); }, 120) });
    const unhashed = items.filter((m) => !m.sha256).length;
    append(this.main, h("div", { class: "row", style: { marginBottom: "14px" } }, h("div", { class: "grow" }, search),
      unhashed ? btn(`Identify all (${unhashed})`, async () => {
        const r = await api.post("/api/models/hash-all", { kind: this.kind }); toast(`Hashing ${r.queued} file${r.queued === 1 ? "" : "s"} in the background. Identify each one afterwards to fetch Civitai details.`, "info");
      }, { ico: "fingerprint", title: "Hash every file so duplicates and Civitai matches can be found" }) : null,
      iconBtn("refresh-cw", "Rescan", async () => { await api.post("/api/models/refresh"); invalidateOptions(); this.load(); })));
    this.listEl = h("div");
    append(this.main, this.listEl);
    this.renderList();
  }

  renderList() {
    clear(this.listEl);
    const q = this.q.toLowerCase();
    const items = this.all.filter((m) => m.kind === this.kind && (!q || `${m.display} ${m.civitai?.model_name || ""} ${m.arch_label} ${(m.triggers || []).join(" ")}`.toLowerCase().includes(q)));
    if (!items.length) {
      append(this.listEl, h("div", { class: "empty panel" }, h("h2", {}, q ? "No matches" : "Nothing here yet"),
        h("p", {}, q ? "Try another word." : "Find models on Civitai, or paste a Civitai or Hugging Face link."),
        q ? null : btn("Find on Civitai", () => this.openSearch(), { cls: "primary", ico: "search" })));
      return;
    }
    const list = h("div", { class: "model-list" });
    for (const m of items) append(list, this.row(m));
    append(this.listEl, list);
  }

  row(m) {
    const c = m.civitai;
    const blur = c?.nsfw && store.settings.blur_nsfw;
    const thumb = m.has_preview ? h("img", { class: `thumb ${blur ? "blur" : ""}`, src: modelPreviewUrl(m.kind, m.name), alt: "", loading: "lazy" })
      : h("div", { class: "thumb" }, icon(KIND_ICONS[m.kind] || "box"));
    const hashing = this.hashing && this.hashing.endsWith(m.file);
    const el = h("div", { class: "model-row", dataset: { name: m.name } }, thumb,
      h("div", { style: { minWidth: 0 } },
        h("div", { class: "m-title" }, c?.model_name || stem(m.file), c?.version_name ? h("span", { class: "muted", style: { fontWeight: 400 } }, ` · ${c.version_name}`) : null),
        h("div", { class: "m-file" }, m.display),
        h("div", { class: "m-meta" },
          h("span", { class: `badge ${m.arch === "unknown" ? "" : "info"}` }, m.arch_label),
          h("span", { class: "badge num" }, fmtBytes(m.size)),
          c ? h("a", { class: "badge gilt", href: c.url, target: "_blank", rel: "noopener" }, icon("external-link"), c.source_label || "Civitai") : null,
          !c && m.sha256 ? h("span", { class: "badge", title: m.sha256 }, "Hashed") : null,
          hashing ? h("span", { class: "badge warn" }, "Hashing…") : null,
          (m.triggers || []).slice(0, 5).map((t) => h("span", { class: "badge", title: "Trigger word" }, t)))),
      h("div", { class: "m-actions" },
        m.kind === "embeddings" ? btn("Prompt", () => openInCreate({ appendPrompt: embeddingToken(m) }),
          { cls: "small", ico: "plus", title: `Adds ${embeddingToken(m)} to the prompt in Create` }) : null,
        m.kind === "embeddings" ? btn("Negative", () => openInCreate({ appendNegative: embeddingToken(m) }),
          { cls: "small", ico: "minus", title: `Adds ${embeddingToken(m)} to the negative prompt in Create` }) : null,
        c ? null : btn("Identify", (e) => this.identify(m, e.currentTarget), { cls: "small", ico: "scan-search", title: "Hash the file and look it up on Civitai and CivArchive (Tensor.Art, Hugging Face, deleted Civitai models)" }),
        iconBtn("ellipsis", "More", (e) => menu(e.currentTarget, [
          { label: c ? "Refresh details" : "Identify online", icon: "scan-search", run: () => this.identify(m) },
          m.kind === "embeddings" ? { label: "Add to prompt", icon: "tag", run: () => openInCreate({ appendPrompt: embeddingToken(m) }) } : null,
          m.kind === "embeddings" ? { label: "Add to negative prompt", icon: "circle-minus", run: () => openInCreate({ appendNegative: embeddingToken(m) }) } : null,
          { label: "Rename", icon: "pencil", run: () => this.rename(m) },
          c ? { label: `Open on ${c.source_label || "Civitai"}`, icon: "external-link", run: () => window.open(c.url, "_blank") } : null,
          m.sha256 ? { label: "Copy SHA-256", icon: "copy", run: () => navigator.clipboard.writeText(m.sha256).then(() => toast("Copied", "success")) } : null,
          "-",
          { label: "Move to Recycle Bin", icon: "trash-2", run: () => this.remove(m) },
        ].filter(Boolean), { align: "end" }))));
    return el;
  }

  onHash(d) {
    if (!this.listEl) return;
    this.hashing = d?.path || null;
  }

  async identify(m, button) {
    if (button) { button.disabled = true; button.lastChild.textContent = "Checking…"; }
    try {
      const r = await api.post("/api/models/identify", { kind: m.kind, name: m.name });
      if (r.found) toast(`Identified: ${r.model?.civitai?.model_name || m.file}${r.model?.civitai?.source_label && r.model.civitai.source_label !== "Civitai" ? ` (via ${r.model.civitai.source_label})` : ""}`, "success");
      else toast(r.message, "info");
      await this.load();
    } catch (e) { errorToast(e); if (button) { button.disabled = false; button.lastChild.textContent = "Identify"; } }
  }

  async rename(m) {
    const name = await promptDialog("Rename model", { label: "New file name", value: m.file, help: "Its preview and Civitai details move with it. Prompts that use the old name won't find it." });
    if (!name || name === m.file) return;
    try { await api.post("/api/models/rename", { kind: m.kind, name: m.name, new_name: name }); invalidateOptions(); toast("Renamed", "success"); this.load(); }
    catch (e) { errorToast(e); }
  }

  async remove(m) {
    const ok = await confirmDialog(`Delete ${m.file}?`, `It goes to the Recycle Bin with its preview and info files, freeing ${fmtBytes(m.size)} once you empty it.`, { confirm: "Move to Recycle Bin", danger: true });
    if (!ok) return;
    try { await api.post("/api/models/delete", { kind: m.kind, name: m.name }); invalidateOptions(); toast("Moved to the Recycle Bin", "success"); this.load(); }
    catch (e) { errorToast(e); }
  }

  // ---------- downloads ----------
  renderDownloads() {
    if (this.kind !== "_downloads") return;
    clear(this.main);
    const items = [...store.downloads.values()].sort((a, b) => (b.created || 0) - (a.created || 0));
    append(this.main, h("div", { class: "row", style: { marginBottom: "14px" } }, h("h2", { class: "section grow", style: { margin: 0 } }, "Downloads"),
      items.some((d) => ["done", "duplicate", "error", "cancelled"].includes(d.state)) ? btn("Clear finished", () => api.post("/api/downloads/clear").catch(errorToast), { cls: "small" }) : null));
    if (!items.length) {
      append(this.main, h("div", { class: "empty panel" }, h("h2", {}, "No downloads"), h("p", {}, "Downloads resume if interrupted and are checked against their published hash before they're kept.")));
      return;
    }
    const list = h("div", { class: "dl-list" });
    for (const d of items) append(list, this.dlItem(d));
    append(this.main, list);
  }

  dlItem(d) {
    const pct = d.total ? Math.min(100, (100 * d.done) / d.total) : 0;
    const active = ["queued", "downloading", "verifying"].includes(d.state);
    const stateText = { queued: "Waiting", downloading: d.total ? `${pct.toFixed(0)}%` : "Downloading", verifying: "Checking the file…",
      done: "Done", duplicate: "Already had it", error: "Failed", cancelled: "Cancelled", paused: "Paused" }[d.state] || d.state;
    const cls = { done: "ok", duplicate: "info", error: "bad", cancelled: "" }[d.state] ?? "warn";
    return h("div", { class: "dl-item" },
      h("div", { class: "dl-top" }, h("span", { class: "dl-name", title: d.url }, d.label || d.filename || d.url),
        h("span", { class: `badge ${cls}` }, stateText),
        active ? iconBtn("x", "Cancel", () => api.post(`/api/downloads/${d.id}/cancel`, { discard: true }).catch(errorToast), "small") : null,
        ["error", "cancelled"].includes(d.state) ? iconBtn("rotate-cw", "Retry", () => api.post(`/api/downloads/${d.id}/retry`).catch(errorToast), "small") : null,
        !active ? iconBtn("trash-2", "Remove from list", () => api.post(`/api/downloads/${d.id}/dismiss`).catch(errorToast), "small") : null),
      active ? h("div", { class: `bar ${d.total ? "" : "indet"}` }, h("i", { style: { width: `${pct}%` } })) : null,
      h("div", { class: "dl-sub" },
        h("span", {}, d.kind_label),
        d.filename ? h("span", {}, d.filename) : null,
        d.total ? h("span", { class: "num" }, `${fmtBytes(d.done)} of ${fmtBytes(d.total)}`) : null,
        d.speed && d.state === "downloading" ? h("span", { class: "num" }, `${fmtBytes(d.speed)}/s`) : null,
        d.error ? h("span", { style: { color: "var(--madder)" } }, d.error) : null,
        d.message && !d.error ? h("span", {}, d.message) : null));
  }

  // ---------- duplicates ----------
  async renderDuplicates() {
    clear(this.main);
    append(this.main, h("h2", { class: "section", style: { marginTop: 0 } }, "Duplicates"),
      h("p", { class: "muted" }, "Files with identical contents (same SHA-256). Only hashed files are compared — use “Identify all” in each folder first."));
    try {
      const d = await api.get("/api/models/duplicates");
      const groups = d.groups || [];
      if (!groups.length) append(this.main, h("div", { class: "empty panel" }, h("h2", {}, "No duplicates found"), h("p", {}, "Every hashed file is unique.")));
      for (const g of groups) {
        append(this.main, h("div", { class: "panel panel-pad", style: { marginBottom: "10px" } },
          h("div", { class: "muted num", style: { fontSize: "12.5px", marginBottom: "6px" } }, `${fmtBytes(g.size)} each, ${fmtBytes(g.wasted)} wasted`),
          g.files.map((f) => h("div", { class: "row", style: { padding: "4px 0" } }, h("span", { class: "grow", style: { wordBreak: "break-all" } }, `${this.kinds[f.kind] || f.kind} / ${f.name}`),
            btn("Delete this copy", async () => { await this.remove({ kind: f.kind, name: f.name, file: f.name, size: g.size }); this.renderDuplicates(); }, { cls: "small danger", ico: "trash-2" })))));
      }
      if ((d.unverified || []).length) {
        append(this.main, h("h2", { class: "section" }, "Same size, not yet compared"),
          h("p", { class: "muted" }, "These files are exactly the same size, which often means a duplicate. Hash them to be sure."),
          btn("Hash these now", async () => { await api.post("/api/models/hash-all", {}); toast("Hashing in the background — check back in a few minutes.", "info"); }, { ico: "fingerprint" }));
        for (const g of d.unverified) append(this.main, h("div", { class: "panel panel-pad", style: { marginTop: "10px" } },
          h("div", { class: "muted num", style: { fontSize: "12.5px", marginBottom: "6px" } }, fmtBytes(g.size)),
          g.files.map((f) => h("div", { style: { padding: "2px 0", wordBreak: "break-all" } }, `${this.kinds[f.kind] || f.kind} / ${f.name}`))));
      }
    } catch (e) { errorToast(e); }
  }

  // ---------- links ----------
  async pasteLink() {
    const res = await dialog("Add from a link", (close) => {
      const url = h("input", { type: "url", placeholder: "https://civitai.com/models/…  or  https://huggingface.co/…/resolve/main/file.safetensors" });
      const kind = h("select", {}, Object.entries(this.kinds).map(([k, l]) => h("option", { value: k, selected: k === (this.kind.startsWith("_") ? "checkpoints" : this.kind) }, l)));
      return { body: h("div", { style: { display: "grid", gap: "10px" } },
        h("label", { class: "field" }, h("span", {}, "Link"), url),
        h("label", { class: "field" }, h("span", {}, "Save to (for Hugging Face and direct links)"), kind),
        h("p", { class: "faint", style: { fontSize: "12.5px" } }, "Civitai links open the model so you can pick a version. Atelier checks your library first, so you won't download a file you already have.")),
        actions: [h("button", { class: "btn ghost", type: "button", onclick: () => close() }, "Cancel"),
          h("button", { class: "btn primary", type: "button", onclick: () => close({ url: url.value.trim(), kind: kind.value }) }, "Continue")] };
    });
    if (!res?.url) return;
    if (/civitai\.(com|red)|^urn:air|^\d+(@\d+)?$/i.test(res.url)) {
      this.openSearch();
      this.showModel(res.url);
      return;
    }
    try {
      const r = await api.post("/api/downloads/url", res);
      if (r.duplicate) toast(r.message, "info");
      else { toast("Download started", "success"); location.hash = "#/library/_downloads"; }
    } catch (e) { errorToast(e); }
  }

  // ---------- Civitai drawer ----------
  openSearch() {
    if (!this.searchState) this.searchState = { q: "", types: ["Checkpoint", "LORA"], base: [], sort: "Highest Rated", period: "AllTime", nsfw: false, items: [], cursor: null };
    this.renderDrawer();
    this.drawer.classList.add("open");
    if (!this.searchState.items.length) this.runSearch();
    this.drawer.querySelector("input[type=search]")?.focus();
    if (!this.escHandler) {
      this.escHandler = (e) => { if (e.key === "Escape" && this.drawer.classList.contains("open") && !document.querySelector("dialog[open], .popover")) this.drawer.classList.remove("open"); };
      document.addEventListener("keydown", this.escHandler);
      this.offs.push(() => document.removeEventListener("keydown", this.escHandler));
    }
  }

  renderDrawer() {
    const st = this.searchState;
    clear(this.drawer);
    const q = h("input", { type: "search", placeholder: "Search Civitai…", value: st.q, onkeydown: (e) => { if (e.key === "Enter") { st.q = q.value; this.runSearch(); } } });
    const sort = h("select", { onchange: () => { st.sort = sort.value; this.runSearch(); }, style: { width: "auto" } },
      ["Highest Rated", "Most Downloaded", "Newest"].map((s) => h("option", { value: s, selected: st.sort === s }, s)));
    const chip = (label, on, toggle) => h("button", { type: "button", class: `chip ${on ? "on" : ""}`, onclick: () => { toggle(); this.renderDrawer(); this.runSearch(); } }, h("span", {}, label));
    this.resultsEl = h("div", { class: "civ-grid" });
    append(this.drawer, 
      h("div", { class: "drawer-head" }, h("h2", {}, this.detailRef ? "Civitai model" : "Find on Civitai"),
        this.detailRef ? btn("Back to results", () => { this.detailRef = null; this.renderDrawer(); this.renderResults(); }, { cls: "small ghost", ico: "arrow-left" }) : null,
        iconBtn("x", "Close", () => this.drawer.classList.remove("open"))),
      h("div", { class: "drawer-body" },
        this.detailRef ? null : h("div", {},
          h("div", { class: "search-bar" }, q, sort, btn("Search", () => { st.q = q.value; this.runSearch(); }, { cls: "primary" })),
          h("div", { class: "filters" }, CIV_TYPES.map(([t, l]) => chip(l, st.types.includes(t), () => { st.types = st.types.includes(t) ? st.types.filter((x) => x !== t) : [...st.types, t]; }))),
          h("div", { class: "filters" }, CIV_BASES.map((b) => chip(BASE_LABELS[b] || b, st.base.includes(b), () => { st.base = st.base.includes(b) ? st.base.filter((x) => x !== b) : [...st.base, b]; })),
            h("label", { class: "switch", style: { marginLeft: "auto" } }, h("input", { type: "checkbox", checked: st.nsfw, onchange: (e) => { st.nsfw = e.target.checked; this.runSearch(); } }), "Include mature results")),
          !store.secrets.civitai ? h("p", { class: "model-hint" }, icon("key-round"), "Some models need a Civitai API key to download. Add one in ", h("a", { href: "#/settings" }, "Settings"), ".") : null),
        this.resultsEl));
    if (this.detailRef) this.renderDetail(this.detailModel);
  }

  async runSearch(more = false) {
    const st = this.searchState;
    const run = this.searchRun = (this.searchRun || 0) + 1;    // a slower, older search must not add to newer results
    if (!more) { st.items = []; st.cursor = null; }
    this.detailRef = null;
    if (!more) { append(clear(this.resultsEl), h("div", { class: "empty" }, icon("loader-circle", "spinner"), " Searching…")); }
    try {
      const r = await api.get("/api/civitai/search?" + qs({ q: st.q, types: st.types.join(","), base: st.base.join(","), sort: st.sort, period: st.period, nsfw: st.nsfw ? 1 : "", cursor: more ? st.cursor : "" }));
      if (run !== this.searchRun || st !== this.searchState) return;
      st.items.push(...r.items); st.cursor = r.next_cursor;
      if (this.detailRef) return;                 // a model was opened meanwhile; "Back to results" shows these
      this.renderResults();
    } catch (e) {
      if (run !== this.searchRun || this.detailRef) return;
      append(clear(this.resultsEl), h("div", { class: "empty" }, h("h2", {}, "Civitai didn't answer"), h("p", {}, e.message), btn("Try again", () => this.runSearch(), { cls: "primary" })));
    }
  }

  renderResults() {
    const st = this.searchState;
    clear(this.resultsEl);
    if (!st.items.length) { append(this.resultsEl, h("div", { class: "empty" }, h("h2", {}, "No results"), h("p", {}, "Try fewer filters or another word."))); return; }
    for (const m of st.items) append(this.resultsEl, this.card(m, false));
    if (st.cursor) append(this.resultsEl, btn("Load more", (e) => { e.currentTarget.remove(); this.runSearch(true); }, { cls: "small" }));
  }

  card(m, detailed) {
    const blur = (m.nsfw || (m.cover && Number(m.cover.nsfw_level) > 1)) && store.settings.blur_nsfw;
    const publicFirst = m.versions.find((v) => !v.early_access) || m.versions[0];
    const versions = detailed ? m.versions : (publicFirst ? [publicFirst] : []);
    const skippedEarly = !detailed && m.versions[0] && publicFirst && m.versions[0] !== publicFirst ? m.versions[0] : null;
    return h("div", { class: "civ-card" },
      m.cover ? h("img", { class: `cover ${blur ? "blur" : ""}`, src: m.cover.url, alt: "", loading: "lazy", referrerpolicy: "no-referrer" }) : h("div", { class: "cover" }),
      h("div", { style: { minWidth: 0 } },
        h("h3", {}, m.name),
        h("div", { class: "row wrap", style: { gap: "5px", marginBottom: "6px" } },
          h("span", { class: "badge info" }, m.type), versions[0]?.base_model ? h("span", { class: "badge" }, versions[0].base_model) : null,
          m.creator ? h("span", { class: "badge" }, `by ${m.creator}`) : null,
          m.downloads ? h("span", { class: "badge num" }, `${compact(m.downloads)} downloads`) : null,
          h("a", { class: "badge gilt", href: m.url, target: "_blank", rel: "noopener" }, icon("external-link"), "Page")),
        skippedEarly ? h("div", { class: "row", style: { gap: "6px", fontSize: "12.5px", marginTop: "2px" } },
          h("span", { class: "badge warn" }, "Early access"),
          h("span", { class: "faint" }, `The newest version (${skippedEarly.name}) is early access, so this shows ${publicFirst.name}.`)) : null,
        versions.map((v) => h("div", { class: "civ-files" },
          detailed ? h("div", { class: "muted", style: { fontSize: "12.5px", marginTop: "6px" } }, `${v.name}${v.base_model ? " · " + v.base_model : ""}${v.trained_words.length ? " · triggers: " + v.trained_words.slice(0, 6).join(", ") : ""}`) : null,
          v.early_access ? h("div", { class: "row", style: { gap: "6px", fontSize: "12.5px", marginTop: "4px" } },
            h("span", { class: "badge warn", title: "The creator charges for early downloads of this version on Civitai" }, "Early access"),
            h("span", { class: "faint" }, v.early_access_ends ? `Free from ${new Date(v.early_access_ends).toLocaleDateString()}. ` : "", "Unlock it on Civitai, or pick an earlier version.")) : null,
          v.files.filter((f) => ["Model", "Pruned Model", "VAE", "Archive"].includes(f.type) || detailed).slice(0, detailed ? 8 : 2).map((f) => h("div", { class: "civ-file" },
            h("span", { class: "f-name", title: f.name }, f.name, f.fp ? h("span", { class: "faint" }, ` · ${f.fp}`) : null, f.pickle ? h("span", { class: "badge warn", style: { marginLeft: "6px" } }, "pickle") : null),
            h("span", { class: "faint num" }, fmtBytes(f.size)),
            f.owned ? h("span", { class: "badge ok", title: f.owned }, "In library")
              : btn("Download", (e) => this.download(m, v, f, e.currentTarget), { cls: "small primary", ico: "download" }))))),
        !detailed && m.versions.length > 1 ? btn(`All ${m.versions.length} versions`, () => this.showModel(String(m.id), m), { cls: "small ghost" }) : null));
  }

  async showModel(ref, known = null) {
    this.detailRef = ref;
    this.detailModel = known;
    this.renderDrawer();
    if (!known) append(clear(this.resultsEl), h("div", { class: "empty" }, icon("loader-circle", "spinner"), " Loading…"));
    try {
      const m = await api.get("/api/civitai/resolve?" + qs({ ref }));
      if (this.detailRef !== ref) return;
      this.detailModel = m;
      this.renderDetail(m);
    } catch (e) { append(clear(this.resultsEl), h("div", { class: "empty" }, h("h2", {}, "Couldn't open that"), h("p", {}, e.message))); }
  }

  renderDetail(m) {
    if (!m) return;
    append(clear(this.resultsEl), this.card(m, true));
  }

  watchDownload(jobId, button, model) {
    const off = on("download", (d) => {
      if (d.id !== jobId) return;
      if (d.state === "downloading" && d.total) button.lastChild.textContent = `${Math.round((100 * d.done) / d.total)}%`;
      else if (d.state === "verifying") button.lastChild.textContent = "Checking";
      else if (d.state === "done" || d.state === "duplicate") { off(); button.replaceWith(h("span", { class: "badge ok" }, "In library")); }
      else if (["error", "cancelled"].includes(d.state)) {
        off(); button.disabled = false; button.lastChild.textContent = "Download";
        if (d.state === "error") toast(d.error || "Download failed", "error", { action: { label: "Open on Civitai", run: () => window.open(model.url, "_blank") } });
      }
    });
    this.offs.push(off);
  }

  async download(m, v, f, button) {
    if (f.pickle && !store.settings.allow_pickle_downloads) {
      const ok = await confirmDialog("This file uses the older pickle format", "Pickle files (.ckpt/.pt) can run code when loaded. Atelier blocks them unless you allow them in Settings. Prefer the .safetensors version if there is one.", { confirm: "Open Settings" });
      if (ok) location.hash = "#/settings";
      return;
    }
    button.disabled = true;
    try {
      const r = await api.post("/api/downloads/civitai", { version_id: v.id, file_id: f.id });
      if (r.duplicate) { toast(r.message, "info"); button.replaceWith(h("span", { class: "badge ok" }, "In library")); }
      else {
        toast(`Downloading ${r.job.label || f.name}`, "success", { action: { label: "Show", run: () => { this.drawer.classList.remove("open"); location.hash = "#/library/_downloads"; } } });
        button.lastChild.textContent = "Queued";
        this.watchDownload(r.job.id, button, m);
      }
    } catch (e) { errorToast(e); button.disabled = false; }
  }
}

function compact(n) { return n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? Math.round(n / 1e3) + "k" : String(n); }
