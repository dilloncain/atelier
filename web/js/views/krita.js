// Krita: get the AI Diffusion plugin talking to Atelier's ComfyUI.
import { h, icon, btn, clear, append } from "../dom.js";
import { api } from "../api.js";
import { on } from "../store.js";
import { toast, errorToast, confirmDialog } from "../ui.js";

export function mount(root) { const v = new KritaView(root); v.init(); return v; }

const STATUS_ICON = { true: ["ok", "circle-check"], false: ["warn", "circle-alert"], null: ["unknown", "circle-dashed"] };

class KritaView {
  constructor(root) { this.root = root; this.offs = []; }

  async init() {
    this.body = h("div", {}, h("p", { class: "muted" }, "Checking Krita…"));
    append(this.root, h("div", { class: "page", style: { maxWidth: "980px" } },
      h("div", { class: "page-head" },
        h("div", {}, h("h1", {}, "Krita"), h("p", {}, "Paint, inpaint and refine with the Krita AI Diffusion plugin, using the same ComfyUI and models as Atelier. Atelier keeps the two in step.")),
        h("div", { class: "actions" }, this.launchBtn = btn("Open Krita", () => this.launch(), { cls: "primary", ico: "brush" }))),
      this.body));
    this.offs.push(on("models_changed", () => this.load()));
    this.offs.push(on("comfy", (c) => { if (c.online !== this.lastOnline) { this.lastOnline = c.online; this.load(); } }));
    this.offs.push(on("download", (d) => { if (d.state === "done" && this.st) this.loadSoon(); }));
    await this.load();
  }

  unmount() { this.offs.forEach((f) => f()); }
  loadSoon() { clearTimeout(this.t); this.t = setTimeout(() => this.load(), 1200); }

  async load() {
    try { this.st = await api.get("/api/krita"); this.render(); }
    catch (e) { append(clear(this.body), h("div", { class: "empty panel" }, h("h2", {}, "Couldn't check Krita"), h("p", {}, e.message))); }
  }

  render() {
    const st = this.st;
    clear(this.body);
    this.launchBtn.disabled = !st.exe;
    if (st.running) append(this.body, h("div", { class: "panel panel-pad", style: { marginBottom: "16px", display: "flex", gap: "10px", alignItems: "center" } },
      icon("info"), h("span", {}, "Krita is open. Close it before applying fixes — it rewrites its settings when it exits.")));
    const list = h("div", { class: "checklist" });
    for (const c of st.checks) {
      const [cls, ico] = STATUS_ICON[String(c.ok)] || STATUS_ICON.null;
      append(list, h("div", { class: "check-row" }, h("span", { class: `ci ${cls}` }, icon(ico)),
        h("div", {}, h("div", { class: "c-title" }, c.title), h("div", { class: "c-detail" }, c.detail)),
        c.action ? btn(c.action.label, (e) => this.fix(c.action.id, null, e.currentTarget), { cls: "small" }) : h("span")));
    }
    append(this.body, h("h2", { class: "section", style: { marginTop: 0 } }, "Setup"), list);

    append(this.body, h("h2", { class: "section" }, "Models the plugin needs"),
      h("p", { class: "muted", style: { marginTop: "-6px" } }, "The plugin looks for these files by name. Missing ones can be downloaded from their official sources and are verified by hash."));
    const cards = h("div", { class: "arch-cards" });
    for (const g of st.models) {
      const missing = g.items.filter((i) => !i.found);
      append(cards, h("div", { class: "panel arch-card" },
        h("div", { class: "row" }, h("h3", { class: "grow", style: { margin: 0 } }, g.name),
          h("span", { class: `badge ${g.ready ? "ok" : "warn"}` }, g.ready ? "Ready" : `${missing.length} missing`)),
        h("ul", {}, g.items.map((i) => h("li", { class: i.found ? "ok" : "missing", title: i.found || i.file || "" },
          icon(i.found ? "check" : "circle-alert"), h("span", {}, i.name)))),
        !g.ready && missing.some((i) => i.downloadable)
          ? btn(`Download ${missing.filter((i) => i.downloadable).length} file${missing.length > 1 ? "s" : ""}`, (e) => this.fix("download_models", g.id, e.currentTarget), { cls: "small primary", ico: "download" })
          : null));
    }
    append(this.body, cards,
      h("h2", { class: "section" }, "How it fits together"),
      h("div", { class: "panel panel-pad muted", style: { display: "grid", gap: "8px" } },
        h("p", { style: { margin: 0 } }, `Atelier runs ComfyUI at ${st.server}. Krita's plugin connects to that same server as a “custom server”, so models load once and both apps share the GPU queue.`),
        h("p", { style: { margin: 0 } }, "Images Krita generates are saved by ComfyUI too, so they appear in your Gallery. From any image in the Gallery, “Krita” opens it there for inpainting.")));
  }

  async fix(action, arch, button) {
    if (action === "download_models") {
      const ok = await confirmDialog("Download the missing models?", "They come from the plugin's official sources (Hugging Face) and can be several gigabytes. You can follow them in Library → Downloads.", { confirm: "Download" });
      if (!ok) return;
    }
    if (button) button.disabled = true;
    try {
      const r = await api.post("/api/krita/fix", { action, arch });
      toast(r.message || "Done", "success");
      await this.load();
    } catch (e) { errorToast(e); if (button) button.disabled = false; }
  }

  async launch() {
    try { const r = await api.post("/api/krita/open", {}); toast(r.message || "Opening Krita…", "success"); }
    catch (e) { errorToast(e); }
  }
}
