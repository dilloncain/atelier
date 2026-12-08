// Finders: locate ComfyUI installs, and link model folders from other apps.
import { h, icon, btn, clear, fmtBytes, append } from "./dom.js";
import { api } from "./api.js";
import { store } from "./store.js";
import { dialog, toast, errorToast, confirmDialog } from "./ui.js";

const KIND_LABELS = { checkpoints: "Checkpoints", diffusion_models: "Diffusion models", loras: "LoRAs", vae: "VAE",
  text_encoders: "Text encoders", upscale_models: "Upscalers", embeddings: "Embeddings", controlnet: "ControlNet",
  clip_vision: "CLIP vision", ipadapter: "IP-Adapter" };

function searching(text) {
  return h("div", { class: "empty", style: { padding: "30px 10px" } }, icon("loader-circle", "spinner"), ` ${text}`,
    h("p", { class: "faint", style: { marginTop: "8px" } }, "This checks your drives and can take up to half a minute."));
}

/** Find ComfyUI installs and let the user pick one. Resolves with the chosen path (or undefined). */
export function openComfyFinder() {
  return dialog("Find ComfyUI", (close) => {
    const list = h("div", { style: { display: "grid", gap: "8px" } }, searching("Looking for ComfyUI…"));
    const input = h("input", { type: "text", placeholder: "Paste a folder or file path, e.g. D:\\ComfyUI_windows_portable or …\\main.py",
      "aria-label": "ComfyUI folder or file path" });
    const use = async (path) => {
      try {
        await api.post("/api/settings", { comfy_dir: path, comfy_python: "" });
        store.settings.comfy_dir = path;
        toast("ComfyUI folder saved.", "success", store.comfy.online
          ? { action: { label: "Restart ComfyUI", run: () => api.post("/api/comfy/restart", { force: true }).catch(errorToast) } }
          : { action: { label: "Start ComfyUI", run: () => api.post("/api/comfy/start").catch(errorToast) } });
        close(path);
      } catch (e) { errorToast(e); }
    };
    const check = async () => {
      try {
        const r = await api.post("/api/locate/check", { path: input.value });
        if (r.ok) use(r.path); else toast(r.message, "warn");
      } catch (e) { errorToast(e); }
    };
    input.addEventListener("keydown", (e) => { if (e.key === "Enter") check(); });
    api.post("/api/locate/comfyui").then(({ items }) => {
      clear(list);
      if (!items.length) {
        append(list, h("p", { class: "muted" }, "No ComfyUI found on your drives. Paste its path above, or run “Setup Atelier.bat” to install it."));
        return;
      }
      for (const it of items) {
        append(list, h("div", { class: "row", style: { padding: "10px", background: "var(--sunken)", borderRadius: "8px", alignItems: "flex-start" } },
          h("div", { class: "grow", style: { minWidth: 0 } },
            h("div", { style: { fontWeight: 700, wordBreak: "break-all" } }, it.path),
            h("div", { class: "row wrap", style: { gap: "5px", marginTop: "5px" } },
              it.version ? h("span", { class: "badge info" }, `v${it.version}`) : null,
              h("span", { class: `badge ${it.python ? "" : "warn"}` }, it.detail),
              h("span", { class: "badge num" }, `${it.model_count} models · ${fmtBytes(it.model_bytes)}`),
              it.current ? h("span", { class: "badge ok" }, "In use") : null)),
          it.current ? null : btn("Use this", () => use(it.path), { cls: "small primary" })));
      }
    }).catch((e) => { clear(list); append(list, h("p", { class: "muted" }, e.message)); });
    return {
      body: h("div", { style: { display: "grid", gap: "12px" } },
        h("label", { class: "field" }, h("span", {}, "Know where it is? Paste the path"),
          h("div", { class: "row" }, input, btn("Use this path", check, { cls: "small primary" })),
          h("small", { class: "faint" }, "Any path inside ComfyUI works: its folder, main.py, run_nvidia_gpu.bat, its python.exe, even a model file. Tip: in Explorer, Shift + right-click a file → Copy as path.")),
        h("h3", { style: { margin: "4px 0 0" } }, "Or pick one Atelier found"),
        list),
      actions: [h("button", { class: "btn ghost", type: "button", onclick: () => close() }, "Close")],
    };
  }, { wide: true });
}

/** Find model folders from other apps (A1111/Forge, Stability Matrix, SwarmUI, Fooocus, other ComfyUIs) and link them. */
export function openModelFinder(onLinked = () => {}) {
  return dialog("Use models from other apps", (close) => {
    const found = h("div", { style: { display: "grid", gap: "10px" } }, searching("Looking for model folders…"));
    const linkedEl = h("div");
    const loadLinked = async () => {
      try {
        const { items } = await api.get("/api/locate/linked");
        clear(linkedEl);
        if (!items.length) return;
        append(linkedEl, h("h3", { style: { margin: "6px 0" } }, "Already linked"),
          items.map((s) => h("div", { class: "row", style: { padding: "6px 0", borderTop: "1px solid var(--line-soft)" } },
            h("div", { class: "grow", style: { minWidth: 0 } }, h("div", { style: { fontWeight: 500 } }, s.name.replace(/^atelier_/, "").replace(/_/g, " ")),
              h("div", { class: "faint", style: { fontSize: "12px", wordBreak: "break-all" } },
                Object.entries(s.folders).filter(([k]) => k !== "base_path").map(([k, v]) => `${KIND_LABELS[k] || k}: ${[].concat(v).join(", ")}`).join(" · "))),
            s.atelier ? btn("Unlink", async () => {
              if (!await confirmDialog("Unlink these folders?", "Atelier and ComfyUI stop listing those models. The files stay where they are.", { confirm: "Unlink" })) return;
              try { const r = await api.post("/api/locate/unlink", { name: s.name }); toast(r.message, "success"); loadLinked(); onLinked(); }
              catch (e) { errorToast(e); }
            }, { cls: "small ghost" }) : h("span", { class: "badge" }, "Set up outside Atelier"))));
      } catch { /* no ComfyUI yet */ }
    };
    loadLinked();
    api.post("/api/locate/models").then(({ items }) => {
      clear(found);
      if (!items.length) { append(found, h("p", { class: "muted" }, "No model folders from other apps found.")); return; }
      for (const it of items) {
        const checks = {};
        const rows = Object.entries(it.folders).map(([kind, paths]) => {
          const cb = h("input", { type: "checkbox", checked: true });
          checks[kind] = { cb, paths };
          return h("label", { class: "switch", style: { fontSize: "13px", alignItems: "flex-start" } }, cb,
            h("span", {}, h("strong", {}, KIND_LABELS[kind] || kind), h("span", { class: "faint", style: { display: "block", fontSize: "12px", wordBreak: "break-all" } }, paths.join(", "))));
        });
        const linkBtn = btn(it.linked ? "Linked" : "Link these", async (e) => {
          const folders = {};
          for (const [k, { cb, paths }] of Object.entries(checks)) if (cb.checked) folders[k] = paths;
          if (!Object.keys(folders).length) return toast("Tick at least one folder.", "info");
          e.currentTarget.disabled = true;
          try {
            const r = await api.post("/api/locate/link", { name: `${it.label} ${it.path.split(/[\\/]/).filter(Boolean).pop() || ""}`, folders });
            toast(r.message, "success", r.restart_comfy ? { action: { label: "Restart ComfyUI", run: () => api.post("/api/comfy/restart", { force: true }).catch(errorToast) } } : {});
            e.currentTarget.lastChild.textContent = "Linked";
            loadLinked(); onLinked();
          } catch (err) { errorToast(err); e.currentTarget.disabled = false; }
        }, { cls: `small ${it.linked ? "" : "primary"}`, ico: "link", disabled: it.linked });
        append(found, h("div", { class: "panel panel-pad", style: { display: "grid", gap: "8px", background: "var(--sunken)" } },
          h("div", { class: "row", style: { alignItems: "flex-start" } },
            h("div", { class: "grow", style: { minWidth: 0 } }, h("div", { style: { fontWeight: 700 } }, it.label),
              h("div", { class: "faint", style: { fontSize: "12.5px", wordBreak: "break-all" } }, it.path)),
            h("span", { class: "badge num" }, `${it.model_count} models · ${fmtBytes(it.model_bytes)}`)),
          rows, h("div", {}, linkBtn)));
      }
    }).catch((e) => { clear(found); append(found, h("p", { class: "muted" }, e.message)); });
    return {
      body: h("div", { style: { display: "grid", gap: "12px" } },
        h("p", { style: { margin: 0 } }, "Models you already have in Automatic1111, Forge, Stability Matrix, SwarmUI, Fooocus or another ComfyUI can be used here without copying them. Atelier adds the folders to ComfyUI's extra_model_paths.yaml, so ComfyUI and Krita see them too."),
        found, linkedEl),
      actions: [h("button", { class: "btn ghost", type: "button", onclick: () => close() }, "Done")],
    };
  }, { wide: true });
}
