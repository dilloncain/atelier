// Settings: grouped, saved as you change them.
import { h, icon, btn, clear, append } from "../dom.js";
import { api } from "../api.js";
import { store, on } from "../store.js";
import { toast, errorToast, confirmDialog } from "../ui.js";
import { openComfyFinder, openModelFinder } from "../locate.js";

export function mount(root) { const v = new SettingsView(root); v.init(); return v; }

const SECTIONS = [
  ["ComfyUI", [
    ["comfy_autostart", "Start ComfyUI with Atelier", "Launch it in the background when Atelier opens."],
    ["comfy_autorestart", "Restart it if it crashes", "Up to three times in five minutes."],
    ["comfy_stop_on_exit", "Stop ComfyUI when Atelier quits", "Off keeps it running for Krita and other tools."],
    ["free_vram_after", "Free VRAM when idle", "ComfyUI keeps the last models in your graphics card's memory so the next picture starts at once. After this long with nothing running (Krita included), Atelier unloads them so games and other apps get the memory back. ComfyUI keeps running; the next job just takes a few seconds longer to start.", "choice",
      { 0: "Never", 5: "After 5 minutes", 10: "After 10 minutes", 15: "After 15 minutes", 30: "After 30 minutes", 60: "After 1 hour" }],
    ["auto_repair", "Re-apply known fixes before launch", "Atelier keeps a small patch for a ComfyUI memory bug and re-applies it after ComfyUI updates."],
    ["comfy_dir", "ComfyUI folder", "Leave empty to detect it, or paste any path in it (a folder, main.py, its python.exe).", "path"],
    ["comfy_python", "Python for ComfyUI", "Leave empty to use ComfyUI's own venv.", "path"],
    ["comfy_port", "Port", "The port ComfyUI listens on.", "number"],
    ["comfy_extra_args", "Extra launch options", "Added to ComfyUI's command line, e.g. --fast.", "text"],
  ]],
  ["Generation", [
    ["preview_method", "Live preview", "Auto uses the sharper TAESD previews when installed (System → Health check can add them).", "choice",
      { auto: "Auto", taesd: "TAESD (sharp)", latent2rgb: "Fast (blurry)", none: "Off" }],
    ["output_prefix", "Where images are saved", "Inside ComfyUI's output folder. %date:yyyy-MM-dd% makes a folder per day.", "text"],
    ["materials_folder", "Where materials are saved", "The Materials page saves each material as a folder (<name>_v01, _v02…) with maps for Unity, Blender, Unreal and glTF. Leave empty for ComfyUI's output\\atelier\\materials.", "path"],
    ["texture_folder", "Where texture versions are saved", "The Texture page saves <atlas>_v01.png, _v02.png… (never overwriting) with a .json of the settings. Leave empty to save next to the source atlas; an uploaded atlas then goes to ComfyUI's output\\atelier\\textures, where the Gallery shows it.", "path"],
    ["tag_source", "Tag suggestions", "Autocomplete from the Danbooru tag list.", "choice", { danbooru: "Danbooru (general)", danbooru_nsfw: "Danbooru (all tags)", off: "Off" }],
  ]],
  ["Models and downloads", [
    ["download_previews", "Save preview images", "Fetch a preview from Civitai when a model is identified or downloaded."],
    ["blur_nsfw", "Blur mature previews", "Hover to reveal."],
    ["hash_new_models", "Hash new models automatically", "Lets Atelier spot duplicates. Runs in the background and pauses while you generate."],
    ["allow_pickle_downloads", "Allow pickle files (.ckpt, .pt)", "These can run code when loaded. Leave off unless you trust the source."],
    ["max_parallel_downloads", "Downloads at once", "", "number"],
  ]],
  ["Updates", [
    ["update_mode", "When an update is out", "Atelier checks GitHub twice a day. Automatic updates wait until nothing is generating or downloading.", "choice",
      { notify: "Tell me", auto: "Install it automatically", off: "Don't check" }],
    ["update_repo", "Update source", "The GitHub repository whose Releases carry Atelier updates.", "text"],
  ]],
  ["Atelier", [
    ["open_on_launch", "When Atelier starts", "", "choice", { app: "Open its own window", tab: "Open a browser tab", none: "Do nothing" }],
    ["notify_done", "Tell me when it's done", "When everything in the queue has finished and Atelier isn't the window in front, it shows a Windows notification and plays a short chime."],
    ["quit_when_closed", "Quit when the window is closed", "About half a minute after the last Atelier window closes, Atelier stops, and so does ComfyUI if Atelier started it. It waits while something is generating or downloading, or while Krita is open."],
    ["port", "Atelier's port", "Takes effect next time Atelier starts.", "number"],
    ["krita_exe", "Krita program", "Leave empty to detect it.", "path"],
  ]],
];

class SettingsView {
  constructor(root) { this.root = root; this.offs = []; }

  unmount() { this.offs.forEach((f) => f()); }

  async init2() { try { this.data = await api.get("/api/settings"); this.render(); } catch (e) { errorToast(e); } }

  async init() {
    this.body = h("div", { class: "settings-grid" });
    append(this.root, h("div", { class: "page narrow" },
      h("div", { class: "page-head" }, h("div", {}, h("h1", {}, "Settings"), h("p", {}, "Changes save as you make them."))), this.body));
    try { this.data = await api.get("/api/settings"); this.render(); } catch (e) { errorToast(e); }
    this.offs.push(on("update", (u) => { if (!u.restarting && !u.installing) this.renderUpdate(); }));
  }

  render() {
    const { settings, secrets, resolved } = this.data;
    clear(this.body);
    append(this.body, this.keysSection(secrets));
    for (const [title, rows] of SECTIONS) {
      const sec = h("section", { class: "panel settings-section" }, h("h2", {}, title));
      for (const [key, label, help, type = "bool", choices] of rows) {
        const val = settings[key];
        let control;
        if (type === "bool") control = h("label", { class: "switch", style: { justifySelf: "end" } }, h("input", { type: "checkbox", checked: !!val, "aria-label": label, onchange: (e) => this.save(key, e.target.checked) }));
        else if (type === "choice") control = h("select", { "aria-label": label, onchange: (e) => this.save(key, e.target.value) }, Object.entries(choices).map(([v, l]) => h("option", { value: v, selected: v === String(val) }, l)));
        else {
          const placeholder = key === "comfy_dir" ? resolved.comfy_dir : key === "comfy_python" ? resolved.comfy_python : key === "krita_exe" ? resolved.krita_exe : "";
          control = h("input", { type: type === "number" ? "number" : "text", value: val ?? "", placeholder, "aria-label": label, onchange: (e) => this.save(key, type === "number" ? Number(e.target.value) : e.target.value) });
        }
        append(sec, h("div", { class: "setting" }, h("div", {}, h("div", { class: "s-label" }, label), help ? h("div", { class: "s-help" }, help) : null), control));
      }
      if (title === "ComfyUI") {
        append(sec, h("div", { class: "setting" },
          h("div", {}, h("div", { class: "s-label" }, "Locate ComfyUI"),
            h("div", { class: "s-help" }, resolved.comfy_found ? `Using ${resolved.comfy_dir}` : "ComfyUI wasn't found where Atelier expected it.")),
          h("div", { class: "row" }, btn("Find it for me", async () => { const p = await openComfyFinder(); if (p) this.init2(); }, { cls: resolved.comfy_found ? "small" : "small primary", ico: "search" }))));
      }
      if (title === "Updates") append(sec, this.updateBox = h("div"));
      if (title === "Models and downloads") {
        append(sec, h("div", { class: "setting" },
          h("div", {}, h("div", { class: "s-label" }, "Models from other apps"),
            h("div", { class: "s-help" }, "Use models you already have in A1111, Forge, Stability Matrix, SwarmUI, Fooocus or another ComfyUI, without copying them.")),
          h("div", { class: "row" }, btn("Find and link", () => openModelFinder(), { cls: "small", ico: "link" }))));
      }
      append(this.body, sec);
    }
    this.renderUpdate();
    append(this.body, h("p", { class: "faint", style: { fontSize: "12.5px" } }, `Atelier ${store.app.version || ""}, made by dcain. Running on port ${this.data.port}; settings live in Atelier's data folder.`));
  }

  async renderUpdate(force = false) {
    if (!this.updateBox) return;
    const box = this.updateBox;
    let u;
    try { u = force ? await api.post("/api/update/check") : await api.get("/api/update"); }
    catch (e) { u = { ...(this.lastUpdate || {}), error: e.message }; }
    this.lastUpdate = u;
    clear(box);
    const status = u.installing ? "Installing…" : u.available ? `Atelier ${u.latest.version} is available (you have ${u.current}).`
      : u.error ? u.error : u.checked_at ? `You have the latest version (${u.current}).` : `You have Atelier ${u.current}. Not checked yet.`;
    append(box, h("div", { class: "setting" },
      h("div", {}, h("div", { class: "s-label" }, status),
        u.checked_at ? h("div", { class: "s-help" }, `Last checked ${new Date(u.checked_at * 1000).toLocaleString()}`) : null),
      h("div", { class: "row", style: { justifyContent: "flex-end" } },
        btn("Check now", async (e) => { e.currentTarget.disabled = true; await this.renderUpdate(true); }, { cls: "small", ico: "refresh-cw" }),
        u.available ? btn(`Install ${u.latest.version}`, async (e) => {
          const el = e.currentTarget; el.disabled = true;
          try { const r = await api.post("/api/update/install"); toast(r.message, "info"); } catch (err) { errorToast(err); el.disabled = false; }
        }, { cls: "small primary", ico: "download" }) : null)),
      u.available && u.latest.notes ? h("details", {}, h("summary", { class: "muted", style: { cursor: "pointer" } }, "What's new"),
        h("div", { class: "meta-block" }, h("div", { class: "value", style: { maxHeight: "260px" } }, u.latest.notes))) : null,
      u.last_installed ? h("p", { class: "faint", style: { margin: 0, fontSize: "12px" } },
        `${u.last_installed.restored ? "Went back" : "Updated"} from ${u.last_installed.from} to ${u.last_installed.version}. Replaced files were backed up in data\\updates; the two newest backups are kept.`) : null,
      u.previous ? h("div", { class: "row" }, btn("Restore previous version", async (e) => {
        const b = e.currentTarget;
        const auto = u.mode === "auto" ? " Automatic updates change to “Tell me”, so it isn't updated again straight away." : "";
        if (!await confirmDialog(`Go back to Atelier ${u.previous}?`, `Atelier replaces its own files with the backup from before the update to ${u.current}, then restarts. Your settings, pictures and models stay.${auto}`, { confirm: `Restore ${u.previous}` })) return;
        b.disabled = true;
        try { const r = await api.post("/api/update/restore"); toast(r.message, "info"); } catch (err) { errorToast(err); b.disabled = false; }
      }, { cls: "small", ico: "history", title: `Go back to Atelier ${u.previous}` })) : null);
  }

  keysSection(secrets) {
    const sec = h("section", { class: "panel settings-section" }, h("h2", {}, "Accounts"),
      h("p", { class: "s-help", style: { margin: 0 } }, "Keys are encrypted with your Windows account and never shown again in full."));
    for (const [name, s] of Object.entries(secrets)) {
      const input = h("input", { type: "password", placeholder: s.set ? s.masked : "Paste your API key", autocomplete: "off", "aria-label": `${s.label} API key` });
      const help = name === "civitai" ? h("span", {}, "Needed for some downloads. Create one at ", h("a", { href: "https://civitai.com/user/account", target: "_blank", rel: "noopener" }, "civitai.com → Account"), ".")
        : name === "fal" ? h("span", {}, "Optional. Lets the Studio send a shot to Seedance 2.5 or Kling 4.0 in the cloud, paid per second by your fal.ai account; Atelier shows the price and asks before each one. Create a key at ", h("a", { href: "https://fal.ai/dashboard/keys", target: "_blank", rel: "noopener" }, "fal.ai → Dashboard → Keys"), ".")
        : h("span", {}, "Only for gated models (LTX-2.5 needs it). Create a read token at ", h("a", { href: "https://huggingface.co/settings/tokens", target: "_blank", rel: "noopener" }, "huggingface.co → Settings → Access tokens"), ".");
      append(sec, h("div", { class: "setting" },
        h("div", {}, h("div", { class: "s-label" }, `${s.label} API key `, s.set ? h("span", { class: "badge ok" }, icon("check"), "Saved") : null), h("div", { class: "s-help" }, help)),
        h("div", { class: "row" }, input,
          btn("Save", async (e) => {
            const el = e.currentTarget; el.disabled = true;
            try { const r = await api.post("/api/settings/secret", { name, value: input.value }); this.data.secrets = r.secrets; store.secrets[name] = r.secrets[name].set; toast(r.note, r.note.includes("said") ? "warn" : "success"); this.render(); }
            catch (err) { errorToast(err); el.disabled = false; }
          }, { cls: "small" }),
          s.set ? btn("Remove", async () => { const r = await api.post("/api/settings/secret", { name, value: "" }); this.data.secrets = r.secrets; store.secrets[name] = false; toast("Removed", "success"); this.render(); }, { cls: "small ghost" }) : null)));
    }
    return sec;
  }

  async save(key, value) {
    if (key === "notify_done" && value && "Notification" in window && Notification.permission !== "granted") {
      const perm = await Notification.requestPermission().catch(() => "denied");
      if (perm !== "granted") toast("Notifications are blocked for Atelier, so you'll only hear the chime. You can allow them from the lock icon next to the address.", "warn");
    }
    if (key === "comfy_dir" && String(value).trim()) {  // accept any pasted path in or around ComfyUI
      try {
        const r = await api.post("/api/locate/check", { path: value });
        if (!r.ok) return toast(r.message, "warn");
        value = r.path;
      } catch (e) { return errorToast(e); }
    }
    try {
      const r = await api.post("/api/settings", { [key]: value });
      if (r.errors?.length) return toast(r.errors[0], "error");
      this.data = r;
      store.settings[key] = value;
      if (r.restart_required) toast("Saved. Restart Atelier for this to take effect.", "info");
      else if (r.changed?.length) toast("Saved", "success", { timeout: 1500 });
    } catch (e) { errorToast(e); }
  }
}
