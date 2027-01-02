// Things several views share: model options cache, image actions, hand-off to Create.
import { api } from "./api.js";
import { h, icon } from "./dom.js";
import { store, emit } from "./store.js";
import { toast, errorToast, confirmDialog } from "./ui.js";

let optionsPromise = null;
export function modelOptions(force = false) {
  if (force || !optionsPromise) optionsPromise = api.get("/api/models/options").catch((e) => { optionsPromise = null; throw e; });
  return optionsPromise;
}
export function invalidateOptions() { optionsPromise = null; }

// "r=2" leaves behind copies that older versions told the browser to keep for a day; the server now
// revalidates every image by ETag, so a reused file name (after deleting the newest images) can't show an old picture.
export const thumbUrl = (id, w = 384) => `/api/gallery/thumb?id=${encodeURIComponent(id)}&w=${w}&r=2`;
export const fileUrl = (id) => `/api/gallery/file?id=${encodeURIComponent(id)}&r=2`;
export const modelPreviewUrl = (kind, name) => `/api/models/preview?kind=${encodeURIComponent(kind)}&name=${encodeURIComponent(name)}`;

/** Send settings (and optionally a source image) to the Create page. */
/** "embedding:name" for an embeddings-folder entry (subfolders kept, extension dropped). */
export function embeddingToken(m) { return "embedding:" + m.display.replace(/\.(safetensors|pt|bin|pth|ckpt)$/i, ""); }
/** Negative embeddings are named that way almost always (EasyNegative, badhandv4, lazyneg, …). */
export function openInCreate(patch) {
  store.pendingCreate = patch;
  if (location.hash.startsWith("#/create") || location.hash === "" || location.hash === "#/") emit("create:load", patch);
  else location.hash = "#/create";
}

/** Ask, then close Atelier itself. ComfyUI follows the "Stop ComfyUI when Atelier quits" setting. */
export async function quitAtelier() {
  const busy = [...store.downloads.values()].some((d) => ["queued", "downloading", "verifying"].includes(d.state));
  const ok = await confirmDialog("Quit Atelier?", [
    store.supervisor?.managed ? "ComfyUI keeps running unless you've chosen to stop it on exit in Settings." : store.comfy?.online ? "ComfyUI keeps running, because it was started outside Atelier." : "",
    busy ? "Downloads that are running will stop." : "", "Open Atelier again from its shortcut."].filter(Boolean).join(" "), { confirm: "Quit" });
  if (!ok) return;
  try { await api.post("/api/system/quit"); } catch (e) { return errorToast(e); }
  document.body.innerHTML = '<div class="empty" style="padding-top:20vh"><h2>Atelier has closed</h2><p>You can close this window.</p></div>';
}

export async function reuseSettings(id) {
  try {
    const d = await api.get(`/api/gallery/details?id=${encodeURIComponent(id)}`);
    const info = d.info || {};
    if (info.source === "atelier" && info.atelier?.request) {
      openInCreate({ request: { ...info.atelier.request, seed: info.atelier.seed ?? info.atelier.request.seed } });
    } else if (info.positive || info.model) {
      const req = { positive: info.positive || "", negative: info.negative || "" };
      for (const k of ["steps", "cfg", "sampler", "scheduler", "width", "height", "seed"]) if (info[k] !== undefined && info[k] !== null) req[k] = info[k];
      if (info.model) req.model = info.model;
      openInCreate({ request: req, partial: true });
      toast("Loaded what this image's metadata contains.", "info");
    } else toast("This image has no generation settings saved in it.", "warn");
  } catch (e) { errorToast(e); }
}

export async function useAsSource(id, mode = "img2img") {
  try {
    const src = await api.post("/api/gallery/source", { id });
    openInCreate({ source: { name: src.name, width: src.width, height: src.height, preview: thumbUrl(id, 256) }, mode });
  } catch (e) { errorToast(e); }
}

export async function openInKrita(id) {
  try { const r = await api.post("/api/krita/open", { id }); toast(r.message || "Opening in Krita…", "success"); }
  catch (e) { errorToast(e); }
}

export async function setFavorite(ids, value) {
  await api.post("/api/gallery/favorite", { ids, value });
}

export async function deleteImages(ids, what = "image") {
  const ok = await confirmDialog(ids.length > 1 ? `Delete ${ids.length} ${what}s?` : `Delete this ${what}?`,
    "They go to the Recycle Bin, so you can still restore them from there.", { confirm: "Delete", danger: true });
  if (!ok) return null;
  try { const r = await api.post("/api/gallery/delete", { ids }); toast(`Moved ${r.removed.length} to the Recycle Bin`, "success"); return r.removed; }
  catch (e) { errorToast(e); return null; }
}

export async function reveal(id) {
  try { await api.post("/api/gallery/reveal", { id }); } catch (e) { errorToast(e); }
}

export async function copyText(text, what = "Copied") {
  try { await navigator.clipboard.writeText(text); toast(what, "success"); }
  catch { toast("Couldn't reach the clipboard.", "error"); }
}

/** Open a gallery image on the Image to prompt page. */
export function videoFromGallery(id, size = {}) {
  const img = { ref: `${id} [output]`, preview: fileUrl(id), width: size.width || null, height: size.height || null };
  store.pendingVideo = img;
  if (location.hash.startsWith("#/i2v")) emit("video:load", img);
  else location.hash = "#/i2v";
}

/** Open a gallery image on the Image to 3D page. */
export function modelFromGallery(id, size = {}) {
  const img = { ref: `${id} [output]`, preview: fileUrl(id), width: size.width || null, height: size.height || null, name: id.split("/").pop() };
  store.pendingModel3d = img;
  if (location.hash.startsWith("#/model3d")) emit("model3d:load", img);
  else location.hash = "#/model3d";
}

/** Settings saved with a 3D model, back on the Image to 3D page. */
export function reuseModel3d(request) {
  store.pendingModel3dState = request;
  if (location.hash.startsWith("#/model3d")) emit("model3d:reuse", request);
  else location.hash = "#/model3d";
}

/** A finished .glb's viewer options. Pixal3D keeps the picture's camera angle, so straight on it looks like the picture. */
export const viewOf = (item) => ({ label: item.name, straight: /pixal3d/i.test(item.model || "") });

/** A 3D model's picture, or a box with its name when there is none. */
export function modelThumb(item, w) {
  const box = () => h("span", { class: "tile-3d" }, icon("box"), h("small", {}, item.name));
  return item.thumb ? h("img", { src: thumbUrl(item.id, w), alt: "", loading: "lazy", decoding: "async", onerror: (e) => e.currentTarget.replaceWith(box()) }) : box();
}

export async function openInBlender(id) {
  try { await api.post("/api/model3d/blender", { id }); toast("Opening in Blender…", "success"); }
  catch (e) { errorToast(e); }
}

/** Open a picture on the Materials page: {gallery: output-relative path} or {path}. */
export function materialFrom(src) {
  store.pendingMaterial = src;
  if (location.hash.startsWith("#/materials")) emit("materials:open", src);
  else location.hash = "#/materials";
}

export function describeFromGallery(id, size = {}) {
  const img = { ref: `${id} [output]`, preview: fileUrl(id), width: size.width || null, height: size.height || null };
  store.pendingDescribe = img;
  if (location.hash.startsWith("#/describe")) emit("describe:load", img);
  else location.hash = "#/describe";
}

/** Rewrite a short idea into a fuller prompt with the local Qwen3.5 model. Returns the new text or null. */
export async function improvePrompt(prompt, target, image = null, button = null) {
  if (!prompt.trim()) { toast("Write a short idea first, then press Improve.", "info"); return null; }
  if (button) { button.disabled = true; button.classList.add("busy"); }
  try {
    const r = await api.post("/api/describe/enhance", { prompt, target, image });
    return r.prompt;
  } catch (e) {
    if (e.code === "setup") toast(e.message, "info", { action: { label: "Open Image to prompt", run: () => { location.hash = "#/describe"; } } });
    else errorToast(e);
    return null;
  } finally { if (button) { button.disabled = false; button.classList.remove("busy"); } }
}
