// Gallery: everything in ComfyUI's output folder, with favourites, boards and a lightbox.
import { h, icon, iconBtn, btn, clear, debounce, fmtBytes, fmtAgo, stem, append } from "../dom.js";
import { api, qs } from "../api.js";
import { on } from "../store.js";
import { toast, errorToast, menu, promptDialog, confirmDialog } from "../ui.js";
import { thumbUrl, fileUrl, reuseSettings, useAsSource, openInKrita, setFavorite, deleteImages, reveal, copyText, describeFromGallery, videoFromGallery, materialFrom,
         modelFromGallery, reuseModel3d, openInBlender, modelThumb, viewOf } from "../shared.js";
import { glbStage } from "../glbview.js";

const PAGE = 80;

export function mount(root) { const v = new GalleryView(root); v.init(); return v; }

class GalleryView {
  constructor(root) {
    this.root = root; this.items = []; this.total = 0; this.offset = 0; this.loading = false;
    this.filter = { q: "", favorites: false, board: "", model: "", type: "all" };
    this.selecting = false; this.selected = new Set(); this.offs = []; this.boards = [];
  }

  async init() {
    this.toolbar = h("div", { class: "gal-toolbar" });
    this.grid = h("div", { class: "gal-grid" });
    this.sentinel = h("div", { class: "sentinel" });
    this.countEl = h("p", {});
    append(this.root, h("div", { class: "page wide" },
      h("div", { class: "page-head" }, h("div", {}, h("h1", {}, "Gallery"), this.countEl),
        h("div", { class: "actions" }, btn("Open output folder", () => api.post("/api/system/open", { target: "output" }).catch(errorToast), { ico: "folder-open" }))),
      this.toolbar, this.grid, this.sentinel));
    this.observer = new IntersectionObserver((e) => { if (e[0].isIntersecting) this.loadMore(); }, { rootMargin: "800px" });
    this.observer.observe(this.sentinel);
    const fresh = debounce(() => this.refresh(), 600);
    this.offs.push(on("job_outputs", fresh));
    this.offs.push(on("gallery_added", fresh));
    this.offs.push(on("model3d_done", (d) => this.pictured(d.items || [])));
    this.offs.push(on("gallery_removed", (d) => this.removed(d.ids)));
    this.offs.push(on("snapshot", fresh));
    this.keys = (e) => this.lightboxKey(e);
    document.addEventListener("keydown", this.keys);
    await Promise.all([this.loadBoards(), this.loadModels()]);
    this.renderToolbar();
    this.reload();
  }

  unmount() { this.offs.forEach((f) => f()); this.observer.disconnect(); document.removeEventListener("keydown", this.keys); this.closeLightbox(); }

  async loadBoards() { try { this.boards = (await api.get("/api/gallery/boards")).items; } catch { this.boards = []; } }
  async loadModels() { try { this.models = (await api.get("/api/gallery/models")).items; } catch { this.models = []; } }

  renderToolbar() {
    const f = this.filter;
    clear(this.toolbar);
    const q = h("input", { type: "search", placeholder: "Search prompts, models, LoRAs…", value: f.q, oninput: debounce(() => { f.q = q.value; this.reload(); }, 250) });
    const board = h("select", { "aria-label": "Board", onchange: () => { f.board = board.value; this.reload(); this.renderToolbar(); } },
      h("option", { value: "" }, "All boards"), this.boards.map((b) => h("option", { value: b.id, selected: f.board === b.id }, `${b.name} (${b.count ?? (b.items || []).length})`)));
    const model = h("select", { "aria-label": "Model", onchange: () => { f.model = model.value; this.reload(); } },
      h("option", { value: "" }, "Any model"), (this.models || []).map((m) => h("option", { value: m, selected: f.model === m }, stem(m))));
    const type = h("select", { "aria-label": "Type", onchange: () => { f.type = type.value; this.reload(); } },
      [["all", "Images and 3D"], ["image", "Images"], ["model", "3D models"]].map(([v, t]) => h("option", { value: v, selected: f.type === v }, t)));
    append(this.toolbar, q, type, board, model,
      h("button", { type: "button", class: `chip ${f.favorites ? "on" : ""}`, onclick: () => { f.favorites = !f.favorites; this.reload(); this.renderToolbar(); } }, icon("star"), h("span", {}, "Favourites")),
      h("div", { class: "grow" }),
      f.board ? iconBtn("ellipsis", "Board options", (e) => menu(e.currentTarget, [
        { label: "Rename board", icon: "pencil", run: () => this.renameBoard(f.board) },
        { label: "Delete board", icon: "trash-2", run: () => this.deleteBoard(f.board) }], { align: "end" })) : null,
      btn("New board", () => this.newBoard(), { cls: "small ghost", ico: "folder-plus" }),
      this.selecting
        ? h("div", { class: "row" }, h("span", { class: "muted num" }, `${this.selected.size} selected`),
            btn("Favourite", () => this.bulk("fav"), { cls: "small", ico: "star", disabled: !this.selected.size }),
            btn("Add to board", (e) => this.bulk("board", e.currentTarget), { cls: "small", ico: "folder-plus", disabled: !this.selected.size }),
            f.board ? btn("Remove from board", () => this.bulk("unboard"), { cls: "small", disabled: !this.selected.size }) : null,
            btn("Delete", () => this.bulk("delete"), { cls: "small danger", ico: "trash-2", disabled: !this.selected.size }),
            btn("Done", () => { this.selecting = false; this.selected.clear(); this.renderToolbar(); this.renderGrid(); }, { cls: "small primary" }))
        : btn("Select", () => { this.selecting = true; this.renderToolbar(); this.renderGrid(); }, { cls: "small", ico: "square-check" }));
  }

  async reload() {
    this.gen = (this.gen || 0) + 1;      // an answer to an older search is ignored
    this.items = []; this.offset = 0; this.total = 0; this.done = false; this.loading = false;
    clear(this.grid);
    await this.loadMore();
  }

  page(offset, limit) {
    const f = this.filter;
    return api.get("/api/gallery?" + qs({ offset, limit, q: f.q, favorites: f.favorites ? 1 : "", board: f.board, model: f.model, type: f.type }));
  }

  async loadMore() {
    if (this.loading || this.done) return;
    const gen = this.gen;
    this.loading = true;
    try {
      const r = await this.page(this.offset, PAGE);
      if (gen !== this.gen) return;
      const known = new Set(this.items.map((i) => i.id));
      const items = r.items.filter((i) => !known.has(i.id));
      this.items.push(...items); this.total = r.total; this.offset += r.items.length;
      this.done = r.items.length < PAGE;
      this.appendTiles(items);
      this.showCount();
      if (!this.items.length) this.renderGrid();
    } catch (e) { if (gen === this.gen) errorToast(e); } finally { if (gen === this.gen) this.loading = false; }
  }

  showCount() { this.countEl.textContent = this.total ? `${this.total} ${this.noun(this.total)}` : ""; }
  noun(n) { return { image: n === 1 ? "image" : "images", model: n === 1 ? "3D model" : "3D models" }[this.filter.type] || (n === 1 ? "item" : "items"); }
  whatOf(ids) { return ids.every((id) => isModel(id)) ? "3D model" : ids.some((id) => isModel(id)) ? "item" : "image"; }

  /** New pictures arrived: add them at the top and keep the scroll position and the rest of the list. */
  async refresh() {
    if (this.loading) { setTimeout(() => this.root.isConnected && this.refresh(), 500); return; }
    const gen = this.gen;
    try {
      const r = await this.page(0, PAGE);
      if (gen !== this.gen || this.loading) return;
      const known = new Set(this.items.map((i) => i.id));
      const added = r.items.filter((i) => !known.has(i.id));
      if (added.length === r.items.length || !this.items.length) { await this.reload(); return; }
      this.total = r.total;
      this.showCount();
      if (!added.length) return;
      this.items.unshift(...added); this.offset += added.length;
      const shown = this.lb ? this.lbIndex + added.length : null;
      this.renderGrid();
      if (shown !== null) this.lbIndex = shown;
    } catch { /* the next change tries again */ }
  }

  /** A 3D model's file can be listed a moment before its preview exists: draw those tiles again. */
  pictured(done) {
    const ids = new Set(done.map((x) => x.id));
    const listed = this.items.filter((x) => ids.has(x.id) && !x.thumb);
    if (!listed.length) return;
    listed.forEach((x) => { x.thumb = true; });
    this.renderGrid();
  }

  /** Pictures were deleted, here or in Explorer. */
  removed(ids) {
    const gone = new Set(ids);
    const open = this.lb ? this.items[this.lbIndex] : null;
    const had = this.items.length;
    this.items = this.items.filter((i) => !gone.has(i.id));
    ids.forEach((id) => this.selected.delete(id));
    const n = had - this.items.length;
    if (!n) return;
    this.offset = Math.max(0, this.offset - n); this.total = Math.max(0, this.total - n);
    this.showCount(); this.renderToolbar(); this.renderGrid();
    if (open && !gone.has(open.id)) this.lbIndex = this.items.indexOf(open);
    else if (open) this.items.length ? this.openLightbox(Math.min(this.lbIndex, this.items.length - 1)) : this.closeLightbox();
    if (this.items.length < PAGE) this.loadMore();
  }

  emptyEl() {
    const f = this.filter;
    const filtered = f.q || f.favorites || f.board || f.model || f.type !== "all";
    const el = h("div", { class: "gal-grid" }, h("div", { class: "empty", style: { gridColumn: "1 / -1" } },
      h("h2", {}, filtered ? "Nothing matches" : "No images yet"),
      h("p", {}, filtered ? "Try clearing a filter." : "Images you make in Atelier, ComfyUI or Krita land here."),
      filtered ? null : btn("Start creating", () => { location.hash = "#/create"; }, { cls: "primary", ico: "sparkles" })));
    return el;
  }

  renderGrid() {
    const fresh = h("div", { class: `gal-grid ${this.selecting ? "selecting" : ""}` });
    this.grid.replaceWith(fresh); this.grid = fresh;
    if (!this.items.length) { const e = this.emptyEl(); fresh.replaceWith(e); this.grid = e; return; }
    this.appendTiles(this.items);
  }

  appendTiles(items) {
    this.grid.classList.toggle("selecting", this.selecting);
    for (const it of items) {
      const tile = h("div", { class: `tile ${it.favorite ? "is-fav" : ""} ${this.selected.has(it.id) ? "selected" : ""}`, tabindex: "0", role: "button",
        "aria-label": it.prompt || it.name, dataset: { id: it.id },
        onclick: (e) => this.tileClick(it, tile, e),
        onkeydown: (e) => { if (e.key === "Enter") this.tileClick(it, tile, e); },
        oncontextmenu: (e) => { e.preventDefault(); this.tileMenu(it, tile); } },
        it.kind === "model" ? modelThumb(it, 384) : h("img", { src: thumbUrl(it.id, 384), alt: "", loading: "lazy", decoding: "async" }),
        it.kind === "model" ? h("span", { class: "badge-3d" }, "3D") : null,
        h("span", { class: "fav" }, icon("star")),
        h("span", { class: "check" }, icon("check")));
      append(this.grid, tile);
    }
  }

  tileClick(it, tile, e) {
    if (this.selecting || e.shiftKey || e.ctrlKey) {
      if (!this.selecting) { this.selecting = true; this.renderToolbar(); this.grid.classList.add("selecting"); }
      this.selected.has(it.id) ? this.selected.delete(it.id) : this.selected.add(it.id);
      tile.classList.toggle("selected", this.selected.has(it.id));
      this.renderToolbar();
      return;
    }
    this.openLightbox(this.items.indexOf(it));
  }

  tileMenu(it, tile) {
    if (it.kind === "model") {
      return menu(tile, [
        { label: it.favorite ? "Unfavourite" : "Favourite", icon: "star", run: async () => { it.favorite = !it.favorite; await setFavorite([it.id], it.favorite); tile.classList.toggle("is-fav", it.favorite); } },
        { label: "Open in Blender", icon: "box", run: () => openInBlender(it.id) },
        { label: "Show in folder", icon: "folder-open", run: () => reveal(it.id) },
        "-",
        { label: "Delete", icon: "trash-2", run: async () => { const r = await deleteImages([it.id], "3D model"); if (r) this.removed(r); } },
      ]);
    }
    menu(tile, [
      { label: it.favorite ? "Unfavourite" : "Favourite", icon: "star", run: async () => { it.favorite = !it.favorite; await setFavorite([it.id], it.favorite); tile.classList.toggle("is-fav", it.favorite); } },
      { label: "Reuse settings", icon: "rotate-ccw", run: () => reuseSettings(it.id) },
      { label: "Image to image", icon: "image", run: () => useAsSource(it.id, "img2img") },
      { label: "Upscale", icon: "maximize-2", run: () => useAsSource(it.id, "upscale") },
      { label: "Open in Krita", icon: "brush", run: () => openInKrita(it.id) },
      { label: "Image to prompt", icon: "scan-search", run: () => describeFromGallery(it.id, it) },
      { label: "Image to video", icon: "clapperboard", run: () => videoFromGallery(it.id, it) },
      { label: "Image to 3D", icon: "box", run: () => modelFromGallery(it.id, it) },
      { label: "Make a material", icon: "layers", run: () => materialFrom({ gallery: it.id }) },
      { label: "Show in folder", icon: "folder-open", run: () => reveal(it.id) },
      "-",
      { label: "Delete", icon: "trash-2", run: async () => { const r = await deleteImages([it.id]); if (r) this.removed(r); } },
    ]);
  }

  async bulk(action, anchor) {
    const ids = [...this.selected];
    if (!ids.length) return;
    try {
      if (action === "fav") { await setFavorite(ids, true); this.items.forEach((i) => { if (this.selected.has(i.id)) i.favorite = true; }); toast(`Favourited ${ids.length}`, "success"); }
      else if (action === "delete") { const removed = await deleteImages(ids, this.whatOf(ids)); if (removed) this.removed(removed); }
      else if (action === "unboard") { await api.post(`/api/gallery/boards/${this.filter.board}`, { remove: ids }); this.selected.clear(); this.reload(); await this.loadBoards(); }
      else if (action === "board") {
        return menu(anchor, [...this.boards.map((b) => ({ label: b.name, icon: "folder", run: async () => {
          await api.post(`/api/gallery/boards/${b.id}`, { add: ids }); toast(`Added ${ids.length} to ${b.name}`, "success"); await this.loadBoards(); this.renderToolbar(); } })),
          "-", { label: "New board…", icon: "folder-plus", run: async () => { const b = await this.newBoard(); if (b) { await api.post(`/api/gallery/boards/${b.id}`, { add: ids }); await this.loadBoards(); this.renderToolbar(); toast(`Added ${ids.length} to ${b.name}`, "success"); } } }]);
      }
      this.renderToolbar(); this.renderGrid();
    } catch (e) { errorToast(e); }
  }

  async newBoard() {
    const name = await promptDialog("New board", { label: "Name", placeholder: "e.g. Keepers, Concepts, Wallpapers", confirm: "Create board" });
    if (!name) return null;
    try { const b = await api.post("/api/gallery/boards", { name }); await this.loadBoards(); this.renderToolbar(); return b; } catch (e) { errorToast(e); return null; }
  }

  async renameBoard(id) {
    const b = this.boards.find((x) => x.id === id);
    const name = await promptDialog("Rename board", { label: "Name", value: b?.name || "" });
    if (!name) return;
    await api.post(`/api/gallery/boards/${id}`, { name }).catch(errorToast); await this.loadBoards(); this.renderToolbar();
  }

  async deleteBoard(id) {
    const b = this.boards.find((x) => x.id === id);
    if (!await confirmDialog(`Delete board “${b?.name}”?`, "The images stay in your gallery — only the board goes.", { confirm: "Delete board", danger: true })) return;
    await api.post(`/api/gallery/boards/${id}`, { delete: true }).catch(errorToast);
    this.filter.board = ""; await this.loadBoards(); this.renderToolbar(); this.reload();
  }

  // ---------- lightbox ----------
  async openLightbox(index) {
    if (index < 0 || index >= this.items.length) return;
    this.lbIndex = index;
    const it = this.items[index];
    this.closeLightbox();
    const side = h("aside", { class: "lb-side" }, h("p", { class: "muted" }, "Loading…"));
    if (it.kind === "model") this.stage3d = glbStage(fileUrl(it.id), viewOf(it));
    const img = this.stage3d ? this.stage3d.el : h("img", { src: fileUrl(it.id), alt: it.prompt || it.name });
    this.lb = h("div", { class: "lightbox", role: "dialog", "aria-modal": "true", "aria-label": it.kind === "model" ? "3D model viewer" : "Image viewer" },
      h("div", { class: "lb-stage", onclick: (e) => { if (e.target === e.currentTarget) this.closeLightbox(); } }, img,
        index > 0 ? iconBtn("chevron-left", "Previous", () => this.openLightbox(this.lbIndex - 1), "lb-nav prev") : null,
        index < this.items.length - 1 ? iconBtn("chevron-right", "Next", () => this.openLightbox(this.lbIndex + 1), "lb-nav next") : null),
      side);
    append(document.body, this.lb);
    if (index >= this.items.length - 6) this.loadMore();
    try { this.renderSide(side, it, await api.get(`/api/gallery/details?id=${encodeURIComponent(it.id)}`)); }
    catch (e) { append(clear(side), h("p", { class: "muted" }, e.message)); }
  }

  closeLightbox() { this.stage3d?.destroy(); this.stage3d = null; this.lb?.remove(); this.lb = null; }

  lightboxKey(e) {
    if (!this.lb || document.querySelector("dialog[open]")) return;
    if (e.key === "Escape") this.closeLightbox();
    else if (e.key === "ArrowLeft") this.openLightbox(this.lbIndex - 1);
    else if (e.key === "ArrowRight") this.openLightbox(this.lbIndex + 1);
    else if (e.key.toLowerCase() === "f") this.lb.querySelector("[data-fav]")?.click();
  }

  renderSide(side, it, d) {
    clear(side);
    const info = d.info || {};
    const fav = iconBtn("star", "Favourite (F)", async () => { it.favorite = !it.favorite; await setFavorite([it.id], it.favorite); fav.classList.toggle("on", it.favorite);
      this.grid.querySelector(`[data-id="${CSS.escape(it.id)}"]`)?.classList.toggle("is-fav", it.favorite); }, it.favorite ? "on" : "");
    fav.dataset.fav = "1";
    const close = () => this.closeLightbox();
    const boards = this.boardChips(side, it, d);
    if (d.kind === "model") return this.renderModelSide(side, it, d, fav, boards);
    append(side,
      h("div", { class: "row" }, fav, h("div", { class: "grow", style: { minWidth: 0 } },
        h("div", { style: { fontWeight: 700, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }, title: d.id }, d.name),
        h("div", { class: "muted num", style: { fontSize: "12.5px" } }, `${d.width || "?"} × ${d.height || "?"} · ${fmtBytes(d.size)} · ${fmtAgo(d.mtime)}`)),
        iconBtn("x", "Close (Esc)", close)),
      h("div", { class: "lb-actions" },
        info.source ? btn("Reuse settings", () => { close(); reuseSettings(it.id); }, { cls: "small primary", ico: "rotate-ccw" }) : null,
        btn("Image to image", () => { close(); useAsSource(it.id, "img2img"); }, { cls: "small", ico: "image" }),
        btn("Upscale", () => { close(); useAsSource(it.id, "upscale"); }, { cls: "small", ico: "maximize-2" }),
        btn("Krita", () => openInKrita(it.id), { cls: "small", ico: "brush" }),
        btn("Image to prompt", () => { close(); describeFromGallery(it.id, d); }, { cls: "small", ico: "scan-search" }),
        btn("Image to video", () => { close(); videoFromGallery(it.id, d); }, { cls: "small", ico: "clapperboard" }),
        btn("Image to 3D", () => { close(); modelFromGallery(it.id, d); }, { cls: "small", ico: "box" }),
        btn("Make a material", () => { close(); materialFrom({ gallery: it.id }); }, { cls: "small", ico: "layers" }),
        iconBtn("download", "Download", () => { const a = h("a", { href: fileUrl(it.id) + "&download=1", download: d.name }); append(document.body, a); a.click(); a.remove(); }),
        iconBtn("folder-open", "Show in folder", () => reveal(it.id)),
        iconBtn("trash-2", "Delete", async () => { const r = await deleteImages([it.id]); if (r) this.removed(r); })),
      info.positive ? metaBlock("Prompt", info.positive) : null,
      info.negative ? metaBlock("Negative", info.negative) : null,
      h("dl", { class: "meta-grid" },
        kv("Model", info.model ? stem(info.model) : null),
        kv("LoRAs", (info.loras || []).map((l) => `${stem(l.name)} ${l.strength ?? ""}`).join(", ") || null),
        kv("Seed", info.seed), kv("Steps", info.steps), kv("CFG", info.cfg),
        kv("Sampler", [info.sampler, info.scheduler].filter(Boolean).join(" / ") || null),
        kv("Made with", { atelier: "Atelier", comfyui: "ComfyUI", a1111: "A1111-style" }[info.source] || (info.source ? info.source : "No metadata")),
        kv("Boards", d.boards?.length ? d.boards.map((id) => this.boards.find((b) => b.id === id)?.name || id).join(", ") : null)),
      boards);
  }

  boardChips(side, it, d) {
    if (!this.boards.length) return null;
    return h("div", { class: "row wrap", style: { gap: "5px" } }, this.boards.map((b) => {
      const inB = (d.boards || []).includes(b.id);
      return h("button", { type: "button", class: `chip ${inB ? "on" : ""}`, onclick: async () => {
        await api.post(`/api/gallery/boards/${b.id}`, inB ? { remove: [it.id] } : { add: [it.id] });
        d.boards = inB ? d.boards.filter((x) => x !== b.id) : [...(d.boards || []), b.id];
        await this.loadBoards(); this.renderSide(side, it, d);
      } }, icon("folder"), h("span", {}, b.name));
    }));
  }

  renderModelSide(side, it, d, fav, boards) {
    const info = d.info || {}, request = d.model3d?.request;
    append(side,
      h("div", { class: "row" }, fav, h("div", { class: "grow", style: { minWidth: 0 } },
        h("div", { style: { fontWeight: 700, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }, title: d.id }, d.name),
        h("div", { class: "muted num", style: { fontSize: "12.5px" } }, `3D model · ${fmtBytes(d.size)} · ${fmtAgo(d.mtime)}`)),
        iconBtn("x", "Close (Esc)", () => this.closeLightbox())),
      h("div", { class: "lb-actions" },
        btn("Open in Blender", () => openInBlender(it.id), { cls: "small primary", ico: "box" }),
        request ? btn("Reuse settings", () => { this.closeLightbox(); reuseModel3d(request); }, { cls: "small", ico: "rotate-ccw" }) : null,
        h("a", { class: "btn small", href: fileUrl(it.id) + "&download=1", download: d.name }, icon("download"), "Download"),
        iconBtn("folder-open", "Show in folder", () => reveal(it.id)),
        iconBtn("trash-2", "Delete", async () => { const r = await deleteImages([it.id], "3D model"); if (r) this.removed(r); })),
      h("dl", { class: "meta-grid" },
        kv("Triangles", info.faces?.toLocaleString()), kv("Vertices", info.vertices?.toLocaleString()),
        kv("Texture", info.texture ? `${info.texture} px` : null), kv("Skeleton", info.rigged ? "Yes" : "No"),
        kv("Model", info.model ? stem(info.model) : null), kv("Seed", info.seed),
        kv("Boards", d.boards?.length ? d.boards.map((id) => this.boards.find((b) => b.id === id)?.name || id).join(", ") : null)),
      boards);
  }
}

const isModel = (id) => /\.glb$/i.test(id);

function metaBlock(label, text) {
  return h("div", { class: "meta-block" }, h("div", { class: "label" }, label, iconBtn("copy", `Copy ${label.toLowerCase()}`, () => copyText(text, "Copied"), "small")),
    h("div", { class: "value" }, text));
}

function kv(k, v) { return v === null || v === undefined || v === "" ? null : [h("dt", {}, k), h("dd", {}, String(v))]; }
