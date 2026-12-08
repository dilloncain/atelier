// System: ComfyUI process, health checks and the log.
import { h, icon, btn, clear, fmtBytes, fmtDuration, append } from "../dom.js";
import { api } from "../api.js";
import { store, on } from "../store.js";
import { toast, errorToast, confirmDialog } from "../ui.js";

export function mount(root) { const v = new SystemView(root); v.init(); return v; }

const DOC_ICON = { ok: ["ok", "circle-check"], warn: ["warn", "triangle-alert"], error: ["error", "circle-x"], info: ["info", "info"] };

class SystemView {
  constructor(root) { this.root = root; this.offs = []; this.follow = true; }

  async init() {
    this.card = h("div", { class: "panel panel-pad", style: { display: "grid", gap: "14px" } });
    this.doctorEl = h("div", { class: "checklist" }, h("div", { class: "check-row" }, h("span"), h("span", { class: "muted" }, "Running checks…"), h("span")));
    this.logEl = h("pre", { class: "log", tabindex: "0", "aria-label": "ComfyUI log" });
    this.logEl.addEventListener("scroll", () => { const e = this.logEl; this.follow = e.scrollTop + e.clientHeight >= e.scrollHeight - 30; });
    append(this.root, h("div", { class: "page", style: { maxWidth: "1400px" } },
      h("div", { class: "page-head" }, h("div", {}, h("h1", {}, "System"), h("p", {}, "ComfyUI's process, a health check of your install, and the live log.")),
        h("div", { class: "actions" },
          btn("Desktop shortcut", () => api.post("/api/system/shortcut").then((r) => toast(r.message, "success")).catch(errorToast), { ico: "monitor" }),
          btn("Quit Atelier", () => this.quit(), { cls: "ghost", ico: "power" }))),
      h("div", { class: "sys-grid" },
        h("div", { style: { display: "grid", gap: "20px", alignContent: "start" } },
          this.card,
          h("div", {}, h("div", { class: "row", style: { marginBottom: "10px" } }, h("h2", { class: "section grow", style: { margin: 0 } }, "Health check"),
            btn("Run again", () => this.loadDoctor(), { cls: "small ghost", ico: "refresh-cw" })), this.doctorEl),
          h("div", { class: "panel panel-pad" }, h("h3", {}, "Folders"), h("div", { class: "row wrap" },
            ["output", "models", "input", "comfy", "logs", "atelier"].map((t) => btn({ output: "Output", models: "Models", input: "Input", comfy: "ComfyUI", logs: "Logs", atelier: "Atelier" }[t],
              () => api.post("/api/system/open", { target: t }).catch(errorToast), { cls: "small", ico: "folder-open" }))))),
        h("div", {}, h("div", { class: "row", style: { marginBottom: "10px" } }, h("h2", { class: "section grow", style: { margin: 0 } }, "ComfyUI log"),
          this.logSrc = h("span", { class: "faint", style: { fontSize: "12.5px" } }),
          btn("Copy", () => navigator.clipboard.writeText(this.logEl.textContent).then(() => toast("Log copied", "success")), { cls: "small ghost", ico: "copy" })),
          this.logEl)),
      h("p", { class: "faint", style: { fontSize: "12.5px", marginTop: "28px" } }, `Atelier ${store.app.version || ""}, made by dcain.`)));
    for (const k of ["comfy", "supervisor", "stats", "queue"]) this.offs.push(on(k, () => this.renderCard()));
    this.renderCard();
    this.loadInfo();
    this.loadDoctor();
    this.loadLog();
    this.timer = setInterval(() => this.loadLog(), 2500);
  }

  unmount() { this.offs.forEach((f) => f()); clearInterval(this.timer); }

  async loadInfo() { try { this.info = await api.get("/api/comfy/info"); this.renderCard(); } catch { /* ignore */ } }

  renderCard() {
    const c = store.comfy || {}, s = store.supervisor || {};
    const online = c.online;
    const state = { starting: "Starting…", stopping: "Stopping…", crashed: "Stopped unexpectedly", external: "Running (started outside Atelier)", running: "Running", stopped: "Stopped" }[s.state] || s.state;
    append(clear(this.card), 
      h("div", { class: "row" }, h("span", { class: `dot ${online ? "on" : s.state === "starting" ? "busy" : "off"}` }),
        h("h2", { style: { font: "600 var(--step-2)/1.2 var(--font-display)", margin: 0 }, class: "grow" }, "ComfyUI"),
        h("span", { class: "muted" }, online ? (s.state === "external" ? "Running elsewhere" : "Running") : state)),
      s.message ? h("p", { class: "muted", style: { margin: 0 } }, s.message) : null,
      h("div", { class: "row wrap" },
        !online ? btn("Start", () => this.act("/api/comfy/start"), { cls: "primary small", ico: "play", disabled: s.state === "starting" }) : null,
        online ? btn("Restart", () => this.act("/api/comfy/restart"), { cls: "small", ico: "rotate-cw" }) : null,
        online ? btn("Free VRAM", () => this.act("/api/comfy/free"), { cls: "small", ico: "zap" }) : null,
        online ? btn("Stop", () => this.act("/api/comfy/stop"), { cls: "small danger", ico: "square" }) : null,
        online ? btn("Open ComfyUI", () => window.open(c.url, "_blank"), { cls: "small ghost", ico: "external-link" }) : null),
      online && c.vram_total ? meter("VRAM", c.vram_total - c.vram_free, c.vram_total) : null,
      online && c.ram_total ? meter("System RAM", c.ram_total - c.ram_free, c.ram_total) : null,
      h("dl", { class: "kv" },
        kv("GPU", c.gpu), kv("ComfyUI", c.version ? `v${c.version}${this.info?.revision ? ` (${this.info.revision})` : ""}` : null),
        kv("PyTorch", c.torch), kv("Python", c.python), kv("Address", c.url),
        kv("Uptime", s.started_at && online ? fmtDuration(Date.now() / 1000 - s.started_at) : null),
        kv("Folder", this.info?.paths?.root), kv("Queue", `${store.queue.running || 0} running, ${store.queue.pending || 0} waiting`)));
  }

  async act(path, body = {}) {
    try { const r = await api.post(path, body); if (r?.message) toast(r.message, "success"); }
    catch (e) {
      if (e.code === "confirm_external") {
        if (await confirmDialog("ComfyUI was started elsewhere", "Stop that ComfyUI and let Atelier run it from now on? Anything generating will be cancelled.", { confirm: "Stop it", danger: true })) return this.act(path, { force: true });
      } else errorToast(e);
    }
    setTimeout(() => this.loadInfo(), 1500);
  }

  async loadDoctor() {
    try {
      const { checks } = await api.get("/api/doctor");
      clear(this.doctorEl);
      for (const c of checks) {
        const [cls, ico] = DOC_ICON[c.status] || DOC_ICON.info;
        append(this.doctorEl, h("div", { class: "check-row" }, h("span", { class: `ci ${cls}` }, icon(ico)),
          h("div", {}, h("div", { class: "c-title" }, c.title), h("div", { class: "c-detail" }, c.detail)),
          c.action ? btn(c.action.label, (e) => this.fix(c.action.id, e.currentTarget), { cls: "small" }) : h("span")));
      }
    } catch (e) { append(clear(this.doctorEl), h("div", { class: "check-row" }, h("span"), h("span", { class: "muted" }, e.message), h("span"))); }
  }

  async fix(action, button) {
    button.disabled = true;
    try {
      const r = await api.post("/api/doctor/fix", { action });
      toast(r.message || "Done", "success", r.restart_comfy ? { action: { label: "Restart ComfyUI", run: () => this.act("/api/comfy/restart") } } : {});
      this.loadDoctor();
    } catch (e) { errorToast(e); button.disabled = false; }
  }

  async loadLog() {
    try {
      const r = await api.get("/api/comfy/log?lines=600");
      const text = (r.lines || []).join("\n");
      if (text === this.lastLog) return;
      this.lastLog = text;
      this.logSrc.textContent = r.path ? r.path.split(/[\\/]/).slice(-2).join("/") : "";
      clear(this.logEl);
      for (const line of r.lines || []) {
        const cls = /error|traceback|exception|failed/i.test(line) ? "err" : /warn/i.test(line) ? "warn" : "";
        append(this.logEl, cls ? h("span", { class: cls }, line + "\n") : document.createTextNode(line + "\n"));
      }
      if (!r.lines?.length) this.logEl.textContent = "No log yet. Start ComfyUI from Atelier to capture it here.";
      if (this.follow) this.logEl.scrollTop = this.logEl.scrollHeight;
    } catch { /* ignore */ }
  }

  async quit() {
    const ok = await confirmDialog("Quit Atelier?", store.supervisor?.managed ? "ComfyUI keeps running unless you've chosen to stop it on exit in Settings. Open Atelier again from its shortcut." : "Open it again from its shortcut.", { confirm: "Quit" });
    if (!ok) return;
    await api.post("/api/system/quit").catch(() => {});
    document.body.innerHTML = '<div class="empty" style="padding-top:20vh"><h2>Atelier has closed</h2><p>You can close this window.</p></div>';
  }
}

function meter(label, used, total) {
  const pct = Math.round((100 * used) / total);
  return h("div", { class: "meter" }, h("div", { class: "m-label" }, h("span", {}, label), h("span", { class: "num" }, `${fmtBytes(used)} of ${fmtBytes(total)}`)),
    h("div", { class: "bar" }, h("i", { style: { width: `${pct}%`, background: pct > 90 ? "var(--amber)" : "var(--muted)" } })));
}
function kv(k, v) { return v === null || v === undefined || v === "" ? null : [h("dt", {}, k), h("dd", {}, String(v))]; }
