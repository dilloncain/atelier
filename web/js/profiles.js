// Profiles: named sets of settings you can switch between, at the top of Create and Video.
// Each page passes how to read its settings (capture) and how to put them back (apply).
// Profiles are stored with the old "recipes" (kind "image"); Video profiles have kind "video".
import { h, icon, iconBtn, clear, append } from "./dom.js";
import { api } from "./api.js";
import { toast, errorToast, dialog, confirmDialog, promptDialog, popover, closePopover } from "./ui.js";

const PROMPT_KEYS = ["positive", "negative"];
const SKIP_KEYS = ["seed", "source_image", "image", "mode"];   // per picture, never part of a profile

const lsGet = (k) => { try { return localStorage.getItem(k); } catch { return null; } };
const lsSet = (k, v) => { try { if (v) localStorage.setItem(k, v); else localStorage.removeItem(k); } catch { /* private mode */ } };

function stable(v) {
  if (Array.isArray(v)) return `[${v.map(stable).join(",")}]`;
  if (v && typeof v === "object") return `{${Object.keys(v).sort().map((k) => `${JSON.stringify(k)}:${stable(v[k])}`).join(",")}}`;
  return JSON.stringify(v ?? null);
}

export class ProfileBar {
  /**
   * @param {object} o
   * @param {"image"|"video"} o.kind
   * @param {() => object} o.capture  current settings as a plain object
   * @param {(settings: object, profile: object) => void} o.apply
   */
  constructor({ kind, capture, apply }) {
    this.kind = kind; this.capture = capture; this.applyFn = apply;
    this.key = `atelier.profile.${kind}`;
    this.items = [];
    this.activeId = lsGet(this.key);
    this.el = h("div", { class: "profile-bar" });
    this.load();
  }

  async load() {
    try {
      this.items = (await api.get("/api/recipes")).items.filter((p) => (p.kind || "image") === this.kind)
        .map((p) => ({ ...p, kind: p.kind || "image", include_prompt: p.include_prompt !== false }));   // recipes from before 1.5 kept their prompt
    } catch { this.items = []; }
    if (this.activeId && !this.active()) { this.activeId = null; lsSet(this.key, null); }
    this.render();
  }

  active() { return this.items.find((p) => p.id === this.activeId) || null; }

  settings(includePrompt) {
    const s = structuredClone(this.capture());
    for (const k of SKIP_KEYS) delete s[k];
    if (!includePrompt) for (const k of PROMPT_KEYS) delete s[k];
    return s;
  }

  modified() {
    const p = this.active();
    if (!p) return false;
    const now = this.settings(p.include_prompt);
    const saved = structuredClone(p.request || {});
    for (const k of SKIP_KEYS) delete saved[k];
    if (!p.include_prompt) for (const k of PROMPT_KEYS) delete saved[k];
    return stable(Object.fromEntries(Object.keys(saved).map((k) => [k, now[k]]))) !== stable(saved);
  }

  /** Call after the page's settings change, to refresh the "changed" dot. */
  refresh() { if (this.dot) this.dot.hidden = !this.modified(); }

  render() {
    clear(this.el);
    const p = this.active();
    this.dot = h("span", { class: "profile-dot", title: "Changed since the profile was saved", hidden: true });
    this.btn = h("button", { type: "button", class: "profile-btn", "aria-haspopup": "dialog", onclick: () => this.open() },
      icon("layers"), h("span", { class: "profile-label" }, h("small", {}, "Profile"), h("span", {}, p ? p.name : "None")), this.dot, icon("chevron-down"));
    append(this.el, this.btn,
      p ? iconBtn("save", `Save changes to “${p.name}”`, () => this.update(), "small") : null);
    this.refresh();
  }

  open() {
    const p = this.active();
    const item = (x) => h("div", { class: "row profile-item" },
      h("button", { class: `menu-item grow ${x.id === this.activeId ? "on" : ""}`, type: "button", onclick: () => { closePopover(); this.use(x); } },
        icon(x.id === this.activeId ? "check" : "layers"), h("span", { class: "grow" }, x.name),
        h("span", { class: "mi-sub" }, x.include_prompt ? "with prompt" : "")),
      iconBtn("pencil", "Rename", () => { closePopover(); this.rename(x); }, "small"),
      iconBtn("trash-2", "Delete", () => { closePopover(); this.remove(x); }, "small"));
    const content = h("div", { style: { width: "340px" } },
      h("h3", {}, this.kind === "video" ? "Video profiles switch the model, LoRAs, size, length and other settings at once"
        : "Profiles switch the model, LoRAs, sampler, size and other settings at once"),
      this.items.length ? this.items.map(item) : h("p", { class: "faint", style: { margin: "4px 8px 8px", fontSize: "12.5px" } }, "No profiles yet. Set things up the way you like, then save them here."),
      h("div", { class: "menu-sep" }),
      h("button", { class: "menu-item", type: "button", onclick: () => { closePopover(); this.saveNew(); } }, icon("plus"), "Save current settings as a new profile"),
      p ? h("button", { class: "menu-item", type: "button", onclick: () => { closePopover(); this.update(); } }, icon("save"), `Save changes to “${p.name}”`) : null,
      p ? h("button", { class: "menu-item", type: "button", onclick: () => { closePopover(); this.setActive(null); toast("Profile cleared; your settings stay as they are", "info"); } }, icon("x"), "Stop using a profile") : null,
      h("div", { class: "menu-sep" }),
      h("button", { class: "menu-item", type: "button", disabled: !this.items.length, onclick: () => { closePopover(); this.exportAll(); } }, icon("download"), "Export profiles to a file"),
      h("button", { class: "menu-item", type: "button", onclick: () => { closePopover(); this.importFile(); } }, icon("upload"), "Import profiles from a file"));
    popover(this.btn, content);
  }

  setActive(id) { this.activeId = id; lsSet(this.key, id); this.render(); }

  use(p) {
    const s = structuredClone(p.request || {});
    for (const k of SKIP_KEYS) delete s[k];
    if (!p.include_prompt) for (const k of PROMPT_KEYS) delete s[k];
    this.applyFn(s, p);
    this.setActive(p.id);
    toast(`Switched to “${p.name}”`, "success");
  }

  async saveNew() {
    const res = await dialog("Save as a new profile", (close) => {
      const name = h("input", { type: "text", placeholder: this.kind === "video" ? "e.g. Anime, fast" : "e.g. Illustrious portraits", maxlength: 80 });
      const withPrompt = h("input", { type: "checkbox" });
      name.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); close({ name: name.value, prompt: withPrompt.checked }); } });
      setTimeout(() => name.focus(), 30);
      return {
        body: h("div", { style: { display: "grid", gap: "12px" } },
          h("label", { class: "field" }, h("span", {}, "Name"), name),
          h("label", { class: "switch" }, withPrompt, "Include the prompt and negative prompt"),
          h("p", { class: "faint", style: { margin: 0, fontSize: "12.5px" } }, "Without the prompt, switching profiles keeps whatever you've written. The seed and any starting image are never saved.")),
        actions: [h("button", { class: "btn ghost", type: "button", onclick: () => close() }, "Cancel"),
          h("button", { class: "btn primary", type: "button", onclick: () => close({ name: name.value, prompt: withPrompt.checked }) }, "Save profile")],
      };
    });
    if (!res?.name?.trim()) return;
    try {
      const saved = await api.post("/api/recipes", { name: res.name.trim(), kind: this.kind, include_prompt: res.prompt, request: this.settings(res.prompt) });
      this.items.unshift(saved);
      this.setActive(saved.id);
      toast(`Saved “${saved.name}”`, "success");
    } catch (e) { errorToast(e); }
  }

  async update() {
    const p = this.active();
    if (!p) return this.saveNew();
    try {
      const saved = await api.post("/api/recipes", { ...p, request: this.settings(p.include_prompt) });
      this.items = this.items.map((x) => (x.id === saved.id ? saved : x));
      this.render();
      toast(`Saved changes to “${p.name}”`, "success");
    } catch (e) { errorToast(e); }
  }

  async rename(p) {
    const name = await promptDialog("Rename profile", { label: "Name", value: p.name, confirm: "Rename" });
    if (!name?.trim()) return;
    try {
      const saved = await api.post("/api/recipes", { ...p, name: name.trim() });
      this.items = this.items.map((x) => (x.id === saved.id ? saved : x));
      this.render();
    } catch (e) { errorToast(e); }
  }

  async remove(p) {
    if (!(await confirmDialog("Delete profile?", `“${p.name}” will be removed. Your current settings don't change.`, { confirm: "Delete", danger: true }))) return;
    try {
      await api.post("/api/recipes/delete", { id: p.id });
      this.items = this.items.filter((x) => x.id !== p.id);
      if (this.activeId === p.id) this.setActive(null); else this.render();
      toast("Profile deleted", "success");
    } catch (e) { errorToast(e); }
  }

  exportAll() {
    const data = { atelier_profiles: 1, kind: this.kind, items: this.items.map(({ name, kind, include_prompt, request }) => ({ name, kind, include_prompt, request })) };
    const a = h("a", { href: URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" })),
      download: `Atelier ${this.kind === "video" ? "video" : "Create"} profiles.json` });
    append(document.body, a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    toast(`Exported ${this.items.length} profile${this.items.length === 1 ? "" : "s"}. Models and LoRAs aren't included; the other PC needs the same files.`, "success");
  }

  importFile() {
    const input = h("input", { type: "file", accept: ".json,application/json", style: { display: "none" } });
    input.addEventListener("change", async () => {
      const file = input.files?.[0];
      input.remove();
      if (!file) return;
      let items;
      try {
        const data = JSON.parse(await file.text());
        items = (Array.isArray(data) ? data : data.items || []).map((x) => ({ ...x, kind: x.kind || data.kind || this.kind }));
      } catch { return toast("That file isn't an Atelier profiles file.", "error"); }
      try {
        const r = await api.post("/api/recipes/import", { items });
        const mine = r.items.filter((x) => x.kind === this.kind).length;
        toast(`Imported ${r.added} profile${r.added === 1 ? "" : "s"}${mine < r.added ? ` (${r.added - mine} for the other page)` : ""}`, "success");
        this.load();
      } catch (e) { errorToast(e); }
    });
    append(document.body, input);
    input.click();
  }
}
