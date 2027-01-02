// Studio: characters, episodes of shots, takes, music and a timeline that exports the episode.
import { h, icon, iconBtn, btn, clear, fmtBytes, fmtAgo, append } from "../dom.js";
import { api, qs } from "../api.js";
import { removeAtelierGroup } from "../atelier-models.js";
import { store, on } from "../store.js";
import { toast, errorToast, confirmDialog, dialog, picker, menu, withBusy } from "../ui.js";

export function mount(root, rest) { const v = new StudioView(root); v.init(rest); return v; }

const media = (ref, download = false) => "/api/studio/media?" + qs({ ref, download: download ? 1 : "" });
const ENGINE_TABS = [
  ["ltx", "LTX-2.5", "Video with sound (voices, effects) from text, a first frame or key frames"],
  ["wan", "Wan anime", "Wan 2.2 AnimeGen with your character LoRAs; silent"],
  ["animate", "From your video", "Your character copies the motion of a video you filmed"],
  ["talk", "Lip sync", "A picture speaks a voice clip"],
  ["cloud", "Cloud", "Seedance 2.5 or Kling 4.0 with your own fal.ai key; paid per second"],
];
const ENGINE_FOR = { ltx: "ltx", animate: "animate", talk: "talk" };
const secs = (s) => (s == null ? "–" : `${(+s).toFixed(1)} s`);

class StudioView {
  constructor(root) { this.root = root; this.offs = []; this.ep = null; this.sel = null; this.chars = []; }

  async init(rest) {
    this.page = h("div", { class: "page wide studio" });
    append(this.root, this.page);
    this.offs.push(on("studio", (d) => { if (this.ep && (!d?.episode || d.episode === this.ep.id)) this.reloadSoon(); else if (!this.ep) this.reloadSoon(); }));
    this.offs.push(on("job", (j) => this.onJob(j)));
    this.offs.push(on("download", (d) => { if (["done", "error"].includes(d.state)) this.loadStatus(true); }));
    this.offs.push(on("models_changed", () => this.loadStatus(true)));
    this.offs.push(on("comfy", (c) => { if (c?.online && this.st && !this.st.comfy_online) this.loadStatus(true); }));
    await this.loadStatus();
    this.route(rest);
  }
  unmount() { this.flushEdits(); this.offs.forEach((f) => f()); clearTimeout(this.timer); this.player?.stop(); }

  route(rest = []) {
    const [kind, id] = rest;
    this.player?.stop();
    this.flushEdits();               // while this.ep is still the episode they belong to
    if (kind === "ep" && id) this.openEpisode(id); else { this.ep = null; this.home(); }
  }

  async loadStatus(rerender = false) {
    try { this.st = await api.get("/api/studio/status"); } catch (e) { errorToast(e); this.st = null; }
    try { this.chars = (await api.get("/api/studio/characters")).items; } catch { this.chars = []; }
    if (rerender) { if (this.ep) this.renderEpisode(); else this.home(); }
  }

  reloadSoon() {
    clearTimeout(this.timer);
    this.timer = setTimeout(async () => {
      const id = this.ep?.id;
      if (!id) return this.home();
      try {
        await this.flushEdits();
        const ep = await api.get(`/api/studio/episodes/${id}`);
        if (this.ep?.id !== id) return;                       // another page was opened meanwhile
        this.setEpisode(ep); this.renderEpisode();
      } catch (e) { if (e.status === 404 && this.ep?.id === id) location.hash = "#/studio"; }
    }, 250);
  }

  /** Send edits that are still waiting to be saved, and wait until they (and any already on their way) arrive. */
  flushEdits() { return Promise.all([this.saveEp.flush(), this.saveShot.flush()]); }

  /** Use the server's episode, but keep anything typed since that isn't saved yet. */
  setEpisode(ep) {
    Object.assign(ep, this.saveEp.waiting());
    for (const s of ep.shots_data || []) Object.assign(s, this.saveShot.waiting(s.id));
    this.ep = ep;
  }

  onJob(j) {
    for (const el of this.page.querySelectorAll(`[data-job="${j.id}"]`)) {
      const bar = el.querySelector(".bar i"); if (bar) bar.style.width = `${Math.round((j.progress || 0) * 100)}%`;
      const lab = el.querySelector(".pstage"); if (lab && j.stage_label) lab.textContent = j.stage_label;
    }
    if (["done", "error", "interrupted", "lost"].includes(j.state) && this.ep) this.reloadSoon();
  }

  // =========================================================== home
  async home() {
    let eps = [];
    try { eps = (await api.get("/api/studio/episodes")).items; } catch (e) { errorToast(e); }
    clear(this.page);
    append(this.page,
      h("div", { class: "page-head" }, h("div", {}, h("h1", {}, "Studio"),
        h("p", {}, "Make anime episodes shot by shot: characters with reference sheets, shots filmed by the right engine, takes you pick and trim, music, and one exported video.")),
        h("div", { class: "actions" }, btn("New character", () => this.editCharacter(), { ico: "plus" }),
          btn("New episode", () => this.newEpisode(), { ico: "clapperboard", cls: "primary" }))),
      h("h2", { class: "studio-h2" }, "Episodes"),
      eps.length ? h("div", { class: "ep-grid" }, eps.map((e) => h("a", { class: "ep-card panel", href: `#/studio/ep/${e.id}` },
        h("div", { class: "ep-cover" }, e.cover ? h("video", { src: media(e.cover) + "#t=0.5", muted: true, preload: "metadata" }) : icon("film")),
        h("div", { class: "ep-meta" }, h("strong", {}, e.title),
          h("span", { class: "faint" }, `${e.shots} shot${e.shots === 1 ? "" : "s"} · ${e.ready} filmed · ${secs(e.seconds)} · ${e.aspect}`),
          h("span", { class: "faint" }, `Changed ${fmtAgo(e.updated)}`)))))
        : h("div", { class: "empty panel" }, icon("clapperboard"), h("h2", {}, "No episodes yet"),
          h("p", {}, "Start one with three empty shots. Add your characters first so every shot knows who's in it."),
          btn("New episode", () => this.newEpisode(), { cls: "primary" })),
      h("h2", { class: "studio-h2" }, "Characters"),
      this.charGrid(),
      h("h2", { class: "studio-h2" }, "Engines"),
      this.enginesPanel());
  }

  charGrid() {
    return h("div", { class: "char-grid" }, this.chars.map((c) => h("button", { type: "button", class: "char-card panel", onclick: () => this.editCharacter(c) },
      c.images[0] ? h("img", { src: media(c.images[0].ref), alt: "" }) : h("div", { class: "char-ph" }, icon("image")),
      h("div", {}, h("strong", {}, c.name), h("span", { class: "faint" }, (c.description || "No description").slice(0, 90)),
        h("span", { class: "chips" }, c.images.length ? h("span", { class: "chip" }, `${c.images.length} picture${c.images.length > 1 ? "s" : ""}`) : null,
          c.lora ? h("span", { class: "chip" }, "LoRA") : null, c.voice ? h("span", { class: "chip" }, "Voice") : null)))),
      h("button", { type: "button", class: "char-card add panel", onclick: () => this.editCharacter() }, icon("plus"), "New character"));
  }

  enginesPanel() {
    if (!this.st) return h("p", { class: "faint" }, "Atelier couldn't read the engine status.");
    const e = this.st.engines;
    return h("div", { class: "engine-list" }, Object.entries(e).map(([k, x]) => h("div", { class: "engine panel" },
      h("div", { class: "row", style: { justifyContent: "space-between" } }, h("strong", {}, x.label),
        x.ready ? h("div", { class: "row" }, h("span", { class: "badge ok" }, icon("check"), "Ready"),
          iconBtn("trash-2", `Remove ${x.label}`, () => removeAtelierGroup(`studio:${k}`), "small"))
          : x.downloading.length ? h("span", { class: "badge" }, icon("loader-circle", "spin"), "Downloading")
            : btn(`Download ${fmtBytes(x.size)}`, (ev) => this.download(k, x, ev.currentTarget), { cls: "small", ico: "download" })),
      h("p", { class: "faint" }, x.blurb),
      h("p", { class: "tiny faint" }, `${x.licence} · ${x.source}`),
      x.gated && !x.ready ? h("p", { class: "tiny" }, "Gated: first accept the licence at ",
        h("a", { href: "https://huggingface.co/Lightricks/LTX-2.5", target: "_blank", rel: "noopener" }, "huggingface.co/Lightricks/LTX-2.5"),
        ", then add a Hugging Face read token in ", h("a", { href: "#/settings" }, "Settings"), this.st.hf_token ? " (you have one)." : ".") : null,
      x.nodes === false ? h("p", { class: "tiny warn" }, "Your ComfyUI is too old for this engine: update ComfyUI.") : null)));
  }

  async download(k, x, button) {
    const ok = await confirmDialog(`Download ${x.label}?`, `${x.missing.length} file${x.missing.length > 1 ? "s" : ""}, ${fmtBytes(x.size)} in all, from Hugging Face into your ComfyUI models folder: ${x.missing.map((m) => m.file).join(", ")}.`, { confirm: "Download" });
    if (!ok) return;
    await withBusy(button, async () => {
      try { await api.post("/api/studio/download", { engine: k }); toast(`${x.label}: downloading (see the download list)`, "success"); await this.loadStatus(true); }
      catch (e) { errorToast(e); }
    });
  }

  async newEpisode() {
    const title = await dialog("New episode", (close) => {
      const t = h("input", { type: "text", placeholder: "Episode 1: The Lantern Festival", "aria-label": "Title" });
      let aspect = "16:9";
      const seg = h("div", { class: "seg" }, Object.keys(this.st?.aspects || { "16:9": 1 }).map((a) => h("button", { type: "button", "aria-pressed": String(a === aspect),
        onclick: (e) => { aspect = a; [...seg.children].forEach((b) => b.setAttribute("aria-pressed", String(b === e.currentTarget))); } }, a)));
      t.addEventListener("keydown", (e) => { if (e.key === "Enter") close({ title: t.value, aspect }); });
      return { body: h("div", { style: { display: "grid", gap: "12px" } }, h("label", { class: "field" }, h("span", {}, "Title"), t), h("div", { class: "field" }, h("span", { class: "label-sm" }, "Shape"), seg)),
        actions: [btn("Cancel", () => close(null), { cls: "ghost" }), btn("Create", () => close({ title: t.value, aspect }), { cls: "primary" })] };
    });
    if (!title) return;
    try { const ep = await api.post("/api/studio/episodes", { ...title, shots: 3 }); location.hash = `#/studio/ep/${ep.id}`; } catch (e) { errorToast(e); }
  }

  // =========================================================== characters
  async editCharacter(c = null) {
    const d = c ? structuredClone(c) : { name: "", description: "", images: [], lora: null, voice: null };
    const loras = this.st?.wan?.loras || [];
    const saved = await dialog(c ? `Edit ${c.name}` : "New character", (close) => {
      const body = h("div", { class: "char-edit" });
      const render = () => {
        clear(body);
        const name = h("input", { type: "text", value: d.name, placeholder: "Aoi", "aria-label": "Name", oninput: (e) => { d.name = e.target.value; } });
        const desc = h("textarea", { rows: 3, value: d.description, "aria-label": "Description", placeholder: "teenage girl, short blue hair, amber eyes, red school blazer, white ribbon",
          oninput: (e) => { d.description = e.target.value; } });
        append(body, h("label", { class: "field" }, h("span", {}, "Name"), name),
          h("label", { class: "field" }, h("span", {}, "Look (added to every shot this character is in)"), desc),
          h("div", { class: "field" }, h("span", { class: "label-sm" }, "Reference pictures: the first is the main one. A turnaround sheet works best."),
            h("div", { class: "ref-row" }, d.images.map((im, i) => h("div", { class: "ref-thumb" + (i === 0 ? " main" : "") },
              h("img", { src: media(im.ref), alt: "" }),
              h("input", { type: "text", value: im.label || "", placeholder: i === 0 ? "main" : "label", "aria-label": "Picture label", oninput: (e) => { im.label = e.target.value; } }),
              h("div", { class: "row" }, i ? iconBtn("star", "Make main", () => { d.images.unshift(d.images.splice(i, 1)[0]); render(); }, "small") : null,
                iconBtn("trash-2", "Remove", () => { d.images.splice(i, 1); render(); }, "small")))),
            uploadTile("image/*", "Add picture", async (files) => { for (const f of files) { const r = await upload(f); if (r) d.images.push({ ref: r.ref, label: "" }); } render(); }, true))),
          h("div", { class: "grid2" },
            h("label", { class: "field" }, h("span", {}, "LoRA (Wan anime shots)"),
              h("select", { onchange: (e) => { const l = loras.find((x) => x.name === e.target.value); d.lora = l ? { name: l.name, strength: d.lora?.strength ?? 1, trigger: (l.triggers || []).join(", ") } : null; render(); } },
                h("option", { value: "" }, "None"), loras.map((l) => h("option", { value: l.name, selected: d.lora?.name === l.name }, l.label)))),
            d.lora ? h("label", { class: "field" }, h("span", {}, "Strength"), h("input", { type: "number", step: 0.05, min: -2, max: 3, value: d.lora.strength, oninput: (e) => { d.lora.strength = +e.target.value; } })) : h("span")),
          d.lora ? h("label", { class: "field" }, h("span", {}, "Trigger words"), h("input", { type: "text", value: d.lora.trigger || "", oninput: (e) => { d.lora.trigger = e.target.value; } })) : null,
          h("div", { class: "field" }, h("span", { class: "label-sm" }, "Voice (a recording for lip-sync shots)"),
            slot({ kind: "audio", ref: d.voice, label: "Voice clip", onSet: (r) => { d.voice = r; render(); } })));
      };
      render();
      return { body, actions: [c ? btn("Delete", async () => { if (await confirmDialog(`Delete ${c.name}?`, "Shots that use this character keep their pictures, but lose the character.", { confirm: "Delete", danger: true })) close({ delete: true }); }, { cls: "ghost danger" }) : null,
        btn("Cancel", () => close(null), { cls: "ghost" }), btn("Save", () => close({ save: true }), { cls: "primary" })].filter(Boolean) };
    }, { wide: true });
    if (!saved) return;
    try {
      if (saved.delete) await api.post("/api/studio/characters/delete", { id: c.id });
      else await api.post("/api/studio/characters", { ...d, id: c?.id });
      await this.loadStatus(true);
    } catch (e) { errorToast(e); }
  }

  // =========================================================== episode
  async openEpisode(id) {
    try { this.ep = await api.get(`/api/studio/episodes/${id}`); } catch (e) { errorToast(e); location.hash = "#/studio"; return; }
    if (!this.sel || !this.ep.shots.includes(this.sel)) this.sel = this.ep.shots[0] || null;
    this.renderEpisode();
  }

  saveEp = debounceKey(async (patch) => {
    const id = this.ep?.id;
    if (!id) return;
    try {
      const res = await api.post(`/api/studio/episodes/${id}`, patch);
      if (this.ep?.id === id) this.setEpisode({ ...this.ep, ...res });
    } catch (e) { errorToast(e); }
  }, 400);

  saveShot = debounceKey(async (sid, patch) => {
    try { await api.post(`/api/studio/shots/${sid}`, patch); } catch (e) { errorToast(e); }
  }, 400);

  shot(id = this.sel) { return this.ep?.shots_data.find((s) => s.id === id); }

  renderEpisode() {
    const ep = this.ep; if (!ep) return;
    const keep = window.scrollY;
    const active = document.activeElement;
    const focus = active?.getAttribute?.("aria-label");
    const caret = /^(TEXTAREA|INPUT)$/.test(active?.tagName || "") ? [active.selectionStart, active.selectionEnd] : null;
    clear(this.page);
    const title = h("input", { type: "text", class: "ep-title", value: ep.title, "aria-label": "Episode title", oninput: (e) => { ep.title = e.target.value; this.saveEp({ title: e.target.value }); } });
    append(this.page,
      h("div", { class: "page-head" },
        h("div", { class: "grow", style: { display: "grid", gap: "6px", minWidth: "280px" } },
          h("a", { href: "#/studio", class: "back faint" }, icon("chevron-left"), "Studio"), title),
        h("div", { class: "actions" },
          h("div", { class: "seg", "aria-label": "Shape" }, Object.keys(this.st?.aspects || {}).map((a) => h("button", { type: "button", "aria-pressed": String(ep.aspect === a),
            onclick: async () => { ep.aspect = a; await this.saveEp.now({ aspect: a }); this.renderEpisode(); } }, a))),
          btn("Delete episode", async () => { if (await confirmDialog("Delete this episode?", "Its shots and choices go; the video files stay in ComfyUI's output folder.", { confirm: "Delete", danger: true })) { await api.post(`/api/studio/episodes/${ep.id}/delete`); location.hash = "#/studio"; } }, { cls: "ghost small" }))),
      h("label", { class: "field" }, h("span", {}, "Style (starts every prompt)"),
        h("input", { type: "text", value: ep.style || "", "aria-label": "Style", placeholder: this.st?.default_style, oninput: (e) => this.saveEp({ style: e.target.value }) })),
      ep.error ? h("p", { class: "callout warn" }, ep.error) : null,
      h("div", { class: "studio-grid" }, this.board(), this.editor()),
      this.timeline());
    if (focus) {
      const el = this.page.querySelector(`[aria-label="${CSS.escape(focus)}"]`);
      el?.focus({ preventScroll: true });
      if (el && caret && caret[0] != null) try { el.setSelectionRange(...caret); } catch { /* not a text box */ }
    }
    window.scrollTo(0, keep);
  }

  board() {
    const ep = this.ep;
    let drag = null;
    return h("section", { class: "board panel" },
      h("div", { class: "row", style: { justifyContent: "space-between" } }, h("strong", {}, "Shots"),
        btn("Add shot", () => this.addShot(), { cls: "small", ico: "plus" })),
      h("ol", { class: "shot-list" }, ep.shots_data.map((s, i) => {
        const take = s.takes.find((t) => t.id === s.chosen);
        const li = h("li", { class: "shot-item" + (s.id === this.sel ? " on" : ""), draggable: true,
          onclick: () => { this.sel = s.id; this.renderEpisode(); },
          ondragstart: () => { drag = s.id; }, ondragover: (e) => e.preventDefault(),
          ondrop: async (e) => { e.preventDefault(); if (!drag || drag === s.id) return; const order = ep.shots.filter((x) => x !== drag); order.splice(order.indexOf(s.id), 0, drag); await this.saveEp.now({ order }); this.reloadSoon(); } },
          h("span", { class: "shot-n" }, i + 1),
          h("div", { class: "shot-thumb" }, take ? h("video", { src: media(take.ref) + "#t=0.3", muted: true, preload: "metadata" })
            : s.first ? h("img", { src: media(s.first), alt: "" }) : icon("film")),
          h("div", { class: "shot-meta" }, h("span", { class: "ellipsis" }, s.prompt || s.dialogue || h("em", { class: "faint" }, "Not described yet")),
            h("span", { class: "faint tiny" }, `${ENGINE_TABS.find((x) => x[0] === s.engine)?.[1]} · ${take ? secs(s.length) : s.takes.length ? `${s.takes.length} take(s)` : "no take"}`),
            s.pending.length ? h("span", { class: "tiny gilt" }, icon("loader-circle", "spin"), s.pending[0].label) : null,
            s.error ? h("span", { class: "tiny warn" }, "Failed") : null));
        return li;
      })));
  }

  async addShot(copy = null) {
    const idx = this.ep.shots.indexOf(this.sel);
    try { await this.flushEdits(); this.setEpisode(await api.post(`/api/studio/episodes/${this.ep.id}/shots`, { index: idx >= 0 ? idx + 1 : null, copy })); this.sel = this.ep.shots[idx + 1] || this.ep.shots.at(-1); this.renderEpisode(); } catch (e) { errorToast(e); }
  }

  // ----------------------------------------------------------- shot editor
  editor() {
    const s = this.shot();
    if (!s) return h("section", { class: "panel panel-pad empty" }, h("p", {}, "Add a shot to start."));
    const set = (patch, rerender = false) => { Object.assign(s, patch); this.saveShot(s.id, patch); if (rerender) this.renderEpisode(); };
    const setNow = async (patch) => { Object.assign(s, patch); await this.saveShot.now(s.id, patch); this.reloadSoon(); };
    const idx = this.ep.shots.indexOf(s.id);
    const eng = ENGINE_FOR[s.engine] ? this.st?.engines[ENGINE_FOR[s.engine]] : null;
    const charChips = s.characters.map((cid) => this.chars.find((c) => c.id === cid)).filter(Boolean);
    const panel = h("section", { class: "panel panel-pad shot-editor" },
      h("div", { class: "row", style: { justifyContent: "space-between" } },
        h("strong", {}, `Shot ${idx + 1}`),
        h("div", { class: "row" }, iconBtn("copy", "Duplicate shot", () => this.addShot(s.id), "small"),
          iconBtn("trash-2", "Delete shot", async () => { if (await confirmDialog("Delete this shot?", "Its takes stay in ComfyUI's output folder.", { confirm: "Delete", danger: true })) { await api.post(`/api/studio/shots/${s.id}/delete`); this.sel = null; await this.openEpisode(this.ep.id); } }, "small"))),
      h("div", { class: "seg model-seg", role: "group", "aria-label": "Engine" }, ENGINE_TABS.map(([k, l, tip]) => h("button", { type: "button", title: tip, "aria-pressed": String(s.engine === k),
        onclick: () => setNow({ engine: k }) }, l))),
      h("p", { class: "faint tiny", style: { margin: 0 } }, ENGINE_TABS.find((x) => x[0] === s.engine)?.[2],
        eng && !eng.ready ? h("span", { class: "warn" }, ` · ${eng.label} isn't downloaded yet (Studio → Engines).`) : null,
        s.engine === "wan" && !this.st?.wan?.ready_i2v ? h("span", { class: "warn" }, " · Set up Wan 2.2 14B Anime on the Video page first.") : null,
        s.engine === "cloud" && !this.st?.fal_key ? h("span", { class: "warn" }, " · Add your fal.ai key in Settings first.") : null),
      h("label", { class: "field" }, h("span", {}, s.engine === "animate" ? "What the character looks like and does (optional)" : "What happens in the shot (action, camera, mood)"),
        h("textarea", { rows: 3, value: s.prompt, "aria-label": "Shot prompt", placeholder: "Aoi runs across the rooftop at dusk, the camera tracks beside her, lanterns rise in the background",
          oninput: (e) => set({ prompt: e.target.value }) })),
      ["ltx", "cloud"].includes(s.engine) ? h("div", { class: "grid2 dialogue" },
        h("label", { class: "field" }, h("span", {}, "Line of dialogue (the model voices it)"),
          h("input", { type: "text", value: s.dialogue, "aria-label": "Dialogue", placeholder: "We have to hurry, the festival starts at midnight!", oninput: (e) => set({ dialogue: e.target.value }) })),
        h("label", { class: "field" }, h("span", {}, "Spoken by"), h("select", { "aria-label": "Speaker", onchange: (e) => setNow({ speaker: e.target.value }) },
          h("option", { value: "" }, "First character"), charChips.map((c) => h("option", { value: c.id, selected: s.speaker === c.id }, c.name))))) : null,
      h("div", { class: "field" }, h("span", { class: "label-sm" }, "In this shot"),
        h("div", { class: "chips" }, charChips.map((c) => h("span", { class: "chip on" }, c.images[0] ? h("img", { class: "chip-img", src: media(c.images[0].ref), alt: "" }) : null, h("span", {}, c.name),
          h("button", { type: "button", class: "x", "aria-label": `Remove ${c.name}`, onclick: () => setNow({ characters: s.characters.filter((x) => x !== c.id) }) }, icon("x")))),
          h("button", { type: "button", class: "chip suggest", onclick: (e) => this.pickCharacter(e.currentTarget, s, setNow) }, icon("plus"), "Character"))),
      this.refSlots(s, setNow),
      h("div", { class: "grid3" },
        h("label", { class: "field" }, h("span", {}, "Length", h("b", {}, secs(s.seconds))),
          h("input", { type: "range", min: 1, max: s.engine === "wan" ? 10 : 20, step: 0.5, value: s.seconds, "aria-label": "Length",
            oninput: (e) => { e.target.previousSibling.querySelector("b").textContent = secs(+e.target.value); set({ seconds: +e.target.value }); },
            onchange: () => { if (s.engine === "cloud") this.renderEpisode(); } })),
        h("label", { class: "field" }, h("span", {}, "Seed"), h("input", { type: "number", value: s.seed, min: -1, "aria-label": "Seed", title: "-1 picks a new one each take", oninput: (e) => set({ seed: +e.target.value }) })),
        s.engine === "cloud" ? this.cloudOpts(s, setNow) : h("span")),
      this.filmBar(s),
      s.error ? h("p", { class: "callout warn" }, s.error, " ", h("button", { type: "button", class: "linklike", onclick: () => setNow({ clear_error: true }) }, "Dismiss")) : null,
      this.takes(s));
    return panel;
  }

  pickCharacter(anchor, s, setNow) {
    const items = this.chars.filter((c) => !s.characters.includes(c.id)).map((c) => ({ value: c.id, title: c.name, sub: c.description, thumb: c.images[0] ? media(c.images[0].ref) : null }));
    items.push({ value: "__new", title: "New character…", sub: "Name, look and reference pictures" });
    picker(anchor, items, (it) => { if (it.value === "__new") this.editCharacter(); else setNow({ characters: [...s.characters, it.value] }); }, { placeholder: "Add a character…", width: 360 });
  }

  refSlots(s, setNow) {
    const e = s.engine;
    const slots = [];
    if (e !== "talk") slots.push(slot({ kind: "image", ref: s.first, label: e === "animate" ? "Character picture (else the character's main one)" : "First frame", onSet: (r) => setNow({ first: r }) }));
    else slots.push(slot({ kind: "image", ref: s.first, label: "Face to animate (else the character's main picture)", onSet: (r) => setNow({ first: r }) }));
    if (["ltx", "wan", "cloud"].includes(e)) slots.push(slot({ kind: "image", ref: s.last, label: "Last frame (optional)", onSet: (r) => setNow({ last: r }) }));
    if (e === "animate") slots.push(slot({ kind: "video", ref: s.driving, label: "Video to copy the motion from", onSet: (r) => setNow({ driving: r }) }));
    if (e === "talk") slots.push(slot({ kind: "audio", ref: s.voice, label: "Voice clip (else the speaker's voice)", onSet: (r) => setNow({ voice: r }) }));
    const prev = this.prevTake(s);
    const props = h("div", { class: "field" }, h("span", { class: "label-sm" }, "Props and place (references for composing a frame",
      e === "cloud" ? "; Seedance can use them directly)" : ")"),
      h("div", { class: "ref-row" },
        s.props.map((p, i) => h("div", { class: "ref-thumb" }, h("img", { src: media(p.ref), alt: "" }),
          h("input", { type: "text", value: p.label, placeholder: "what is it?", "aria-label": `Prop ${i + 1} label`, oninput: (ev) => { p.label = ev.target.value; this.saveShot(s.id, { props: s.props }); } }),
          iconBtn("trash-2", "Remove", () => setNow({ props: s.props.filter((_, j) => j !== i) }), "small"))),
        s.props.length < 6 ? uploadTile("image/*", "Prop", async (files) => { const add = []; for (const f of files) { const r = await upload(f); if (r) add.push({ ref: r.ref, label: f.name.replace(/\.[^.]+$/, "") }); } setNow({ props: [...s.props, ...add] }); }, true) : null,
        s.place ? h("div", { class: "ref-thumb" }, h("img", { src: media(s.place), alt: "" }), h("span", { class: "tiny faint" }, "Place"), iconBtn("trash-2", "Remove place", () => setNow({ place: null }), "small"))
          : uploadTile("image/*", "Place", async (files) => { const r = await upload(files[0]); if (r) setNow({ place: r.ref }); })));
    const compose = this.st?.engines.keyframe;
    return h("div", { style: { display: "grid", gap: "10px" } },
      h("div", { class: "slot-row" }, slots), props,
      h("div", { class: "row wrap" },
        btn("Compose first frame from references", (ev) => this.compose(s, ev.currentTarget), { cls: "small", ico: "wand-sparkles",
          title: compose?.ready ? "FLUX.2 Klein puts the characters, props and place into one picture, following the prompt" : "Download FLUX.2 Klein 4B (Studio → Engines) to use this",
          disabled: !compose?.ready }),
        prev ? btn("Start from the end of the previous shot", async (ev) => {
          await withBusy(ev.currentTarget, async () => { try { const r = await api.post(`/api/studio/shots/${prev.shot}/frame`, { take: prev.take, at: "last" }); await setNow({ first: r.ref }); } catch (e2) { errorToast(e2); } });
        }, { cls: "small", ico: "arrow-right-left", title: "Uses the last frame of the previous shot's chosen take as this shot's first frame, for a continuous cut" }) : null,
        (s.frames || []).length ? btn("Composed frames", (ev) => menu(ev.currentTarget, s.frames.slice().reverse().map((f, i) => ({ label: `Frame ${s.frames.length - i}`, run: () => setNow({ first: f }) }))), { cls: "small ghost" }) : null));
  }

  prevTake(s) {
    const i = this.ep.shots.indexOf(s.id);
    if (i <= 0) return null;
    const p = this.ep.shots_data[i - 1];
    return p?.chosen ? { shot: p.id, take: p.chosen } : null;
  }

  cloudOpts(s, setNow) {
    const c = s.cloud || {}; const models = this.st?.cloud || [];
    const m = models.find((x) => x.key === c.model) || models[0];
    if (!m) return h("span");
    const price = (m.price[c.resolution] ?? Object.values(m.price)[0]) * Math.max(m.min, Math.round(s.seconds));
    return h("div", { class: "field" }, h("span", { class: "label-sm" }, "Cloud model ", h("b", { class: "gilt" }, `≈ $${price.toFixed(2)}`)),
      h("div", { class: "row" },
        h("select", { "aria-label": "Cloud model", onchange: (e) => setNow({ cloud: { ...c, model: e.target.value, resolution: models.find((x) => x.key === e.target.value).resolutions[0] } }) },
          models.map((x) => h("option", { value: x.key, selected: x.key === m.key, title: x.blurb }, x.label))),
        h("select", { "aria-label": "Resolution", onchange: (e) => setNow({ cloud: { ...c, resolution: e.target.value } }) },
          m.resolutions.map((r) => h("option", { value: r, selected: r === c.resolution }, `${r} · $${m.price[r]}/s`)))));
  }

  filmBar(s) {
    const pend = s.pending;
    const ltx = s.engine === "ltx";
    const film = async (draft, button) => {
      const body = { draft };
      await this.flushEdits();          // film what's on screen, including the last words typed
      if (s.engine === "cloud") {
        let q; try { q = await api.get(`/api/studio/shots/${s.id}/quote`); } catch (e) { return errorToast(e); }
        const ok = await confirmDialog(`Spend about $${q.cost.toFixed(2)} on fal.ai?`, `${q.label}, ${q.seconds} s at ${q.resolution}. fal.ai bills your account; Atelier can't refund it. A failed or blocked request may still be charged by fal.`, { confirm: `Film for ≈ $${q.cost.toFixed(2)}` });
        if (!ok) return;
        body.confirm_cost = q.cost;
      }
      await withBusy(button, async () => { try { await api.post(`/api/studio/shots/${s.id}/film`, body); this.reloadSoon(); } catch (e) { errorToast(e); } });
    };
    return h("div", { class: "film-bar" },
      pend.length ? h("div", { class: "pending" }, pend.map((p) => h("div", { class: "pend", dataset: { job: p.job || "" } },
        h("div", { class: "row", style: { justifyContent: "space-between" } }, h("span", {}, icon("loader-circle", "spin"), " ", p.label, " ", h("span", { class: "pstage faint" }, p.stage || (p.state === "queued" ? "waiting in the queue" : ""))),
          iconBtn("x", "Cancel", async () => { try { await api.post(`/api/studio/shots/${s.id}/cancel`); this.reloadSoon(); } catch (e) { errorToast(e); } }, "small")),
        h("div", { class: "bar" }, h("i", { style: { width: `${Math.round((p.progress || 0) * 100)}%` } }))))) : null,
      h("div", { class: "row wrap" },
        ltx && !s.last ? btn("Film a draft", (ev) => film(true, ev.currentTarget), { ico: "play", title: "Half size, about a third of the time. Finish the draft you like later: same seed, full size." }) : null,
        btn(s.engine === "cloud" ? "Film in the cloud" : ltx && !s.last ? "Film at full size" : "Film", (ev) => film(false, ev.currentTarget), { cls: "primary", ico: s.engine === "cloud" ? "zap" : "clapperboard" })));
  }

  async compose(s, button) {
    await withBusy(button, async () => { try { await this.flushEdits(); await api.post(`/api/studio/shots/${s.id}/compose`, {}); toast("Composing the first frame…"); this.reloadSoon(); } catch (e) { errorToast(e); } });
  }

  takes(s) {
    if (!s.takes.length) return h("p", { class: "faint tiny" }, "Takes appear here. Film a few, then choose the best one for the timeline.");
    const chosen = s.takes.find((t) => t.id === s.chosen);
    const player = chosen ? h("video", { class: "take-player", src: media(chosen.ref), controls: true, preload: "metadata" }) : null;
    const trim = chosen ? h("div", { class: "trim row wrap" },
      h("span", { class: "label-sm" }, "Trim"),
      h("label", { class: "field inline" }, h("span", {}, "In"), h("input", { type: "number", step: 0.05, min: 0, value: s.trim_in || 0, "aria-label": "Trim in", oninput: (e) => this.saveShot(s.id, { trim_in: +e.target.value }) })),
      btn("Set to playhead", () => { this.saveShot.now(s.id, { trim_in: +player.currentTime.toFixed(2) }).then(() => this.reloadSoon()); }, { cls: "small ghost" }),
      h("label", { class: "field inline" }, h("span", {}, "Out"), h("input", { type: "number", step: 0.05, min: 0, value: s.trim_out ?? "", placeholder: secs(chosen.seconds), "aria-label": "Trim out", oninput: (e) => this.saveShot(s.id, { trim_out: e.target.value === "" ? null : +e.target.value }) })),
      btn("Set to playhead", () => { this.saveShot.now(s.id, { trim_out: +player.currentTime.toFixed(2) }).then(() => this.reloadSoon()); }, { cls: "small ghost" }),
      h("label", { class: "field inline" }, h("span", {}, "Volume"), h("input", { type: "range", min: 0, max: 2, step: 0.05, value: s.volume ?? 1, "aria-label": "Shot volume", oninput: (e) => this.saveShot(s.id, { volume: +e.target.value }) }))) : null;
    return h("div", { class: "takes" },
      player, trim,
      h("div", { class: "take-grid" }, s.takes.slice().reverse().map((t) => h("div", { class: "take" + (t.id === s.chosen ? " on" : "") },
        h("video", { src: media(t.ref) + "#t=0.4", muted: true, preload: "metadata", onmouseenter: (e) => e.target.play().catch(() => {}), onmouseleave: (e) => { e.target.pause(); } ,
          onclick: async () => { await this.saveShot.now(s.id, { chosen: t.id }); this.reloadSoon(); } }),
        h("div", { class: "take-meta" },
          h("span", { class: "tiny" }, t.id === s.chosen ? h("b", { class: "gilt" }, "Chosen · ") : null,
            `${t.model || ENGINE_TABS.find((x) => x[0] === t.engine)?.[1] || t.engine}${t.draft ? " draft" : ""}${t.upscaled ? " upscaled" : ""} · ${secs(t.seconds)} · ${t.width || "?"}×${t.height || "?"}${t.cost ? ` · $${t.cost}` : ""}`),
          h("div", { class: "row" },
            t.id !== s.chosen ? btn("Choose", async () => { await this.saveShot.now(s.id, { chosen: t.id }); this.reloadSoon(); }, { cls: "small" }) : null,
            t.engine === "ltx" && t.draft ? btn("Finish", async (ev) => withBusy(ev.currentTarget, async () => { try { await api.post(`/api/studio/shots/${s.id}/finish`, { take: t.id }); this.reloadSoon(); } catch (e) { errorToast(e); } }), { cls: "small", title: "The same seed at full size" }) : null,
            iconBtn("ellipsis", "More", (ev) => menu(ev.currentTarget, [
              { label: "Upscale 2× (SeedVR2)", icon: "scaling", disabled: !this.st?.engines.upscale.ready, run: async () => { try { await api.post(`/api/studio/shots/${s.id}/upscale`, { take: t.id, scale: 2 }); this.reloadSoon(); } catch (e) { errorToast(e); } } },
              { label: "Use its last frame as this shot's first", icon: "image", run: async () => { try { const r = await api.post(`/api/studio/shots/${s.id}/frame`, { take: t.id, at: "last" }); await this.saveShot.now(s.id, { first: r.ref }); this.reloadSoon(); } catch (e) { errorToast(e); } } },
              { label: "Reuse its seed", icon: "dices", run: async () => { if (t.seed != null) { await this.saveShot.now(s.id, { seed: t.seed }); this.reloadSoon(); } } },
              { label: "Download", icon: "download", run: () => { const a = h("a", { href: media(t.ref, true) }); document.body.append(a); a.click(); a.remove(); } },
              { label: "Remove take", icon: "trash-2", run: async () => { await api.post(`/api/studio/shots/${s.id}/takes/delete`, { take: t.id }); this.reloadSoon(); } },
            ]), "small")))))));
  }

  // ----------------------------------------------------------- timeline
  timeline() {
    const ep = this.ep;
    const total = Math.max(1, ep.seconds);
    const music = ep.music;
    const musicEng = this.st?.engines.music;
    const lane = h("div", { class: "lane" }, ep.shots_data.map((s, i) => {
      const t = s.takes.find((x) => x.id === s.chosen);
      const w = t ? Math.max(3, (s.length / total) * 100) : 3;
      return h("button", { type: "button", class: "clip" + (t ? "" : " missing") + (s.id === this.sel ? " on" : ""), style: { flexBasis: `${w}%` }, title: `Shot ${i + 1}: ${secs(s.length)}`,
        onclick: () => { this.sel = s.id; this.renderEpisode(); } }, h("span", {}, i + 1), t ? h("small", {}, secs(s.length)) : h("small", {}, "—"));
    }));
    const mlane = h("div", { class: "lane music" }, music ? h("div", { class: "clip audio", style: { marginLeft: `${Math.min(95, (music.start / total) * 100)}%`, flexBasis: `${Math.min(100, ((music.duration || total) / total) * 100)}%` } },
      icon("music"), h("small", { class: "ellipsis" }, music.label || "Music")) : h("span", { class: "faint tiny", style: { padding: "6px" } }, "No music"));
    this.player = this.player || new SequencePlayer();
    const pv = this.player.el;
    return h("section", { class: "panel panel-pad timeline" },
      h("div", { class: "row wrap", style: { justifyContent: "space-between" } },
        h("strong", {}, `Timeline · ${secs(ep.seconds)}`),
        h("div", { class: "row wrap" },
          btn("Play episode", () => this.player.play(ep.shots_data.filter((s) => s.chosen).map((s) => { const t = s.takes.find((x) => x.id === s.chosen); return { src: media(t.ref), from: s.trim_in || 0, to: s.trim_out || t.seconds || 0, volume: s.volume ?? 1 }; }), music ? { src: media(music.ref), volume: music.volume, start: music.start, from: music.in || 0 } : null), { ico: "play", cls: "small" }),
          btn("Export", (ev) => this.export(false, ev.currentTarget), { ico: "film", cls: "small primary", title: "Joins the chosen takes (trimmed) with their sound and the music into one MP4" }),
          btn("Export and upscale", (ev) => this.export(true, ev.currentTarget), { ico: "scaling", cls: "small", disabled: !this.st?.engines.upscale.ready, title: this.st?.engines.upscale.ready ? "Export, then SeedVR2 upscales the whole episode 1.5×" : "Download SeedVR2 (Studio → Engines) first" }))),
      pv,
      h("div", { class: "lanes" }, h("span", { class: "lane-label" }, icon("film")), lane, h("span", { class: "lane-label" }, icon("music")), mlane),
      h("div", { class: "music-row" },
        h("div", { class: "row wrap" },
          slot({ kind: "audio", ref: music?.ref, label: "Music track", compact: true, onSet: (r, info) => this.saveEp.now({ music: r ? { ...(music || {}), ref: r, label: info?.name || "Music", duration: info?.duration, volume: music?.volume ?? 0.35 } : null }).then(() => this.reloadSoon()) }),
          music ? h("label", { class: "field inline" }, h("span", {}, "Volume"), h("input", { type: "range", min: 0, max: 1.5, step: 0.05, value: music.volume, "aria-label": "Music volume", oninput: (e) => this.saveEp({ music: { ...music, volume: +e.target.value } }) })) : null,
          music ? h("label", { class: "field inline" }, h("span", {}, "Starts at (s)"), h("input", { type: "number", min: 0, step: 0.5, value: music.start, "aria-label": "Music start", oninput: (e) => this.saveEp({ music: { ...music, start: +e.target.value } }) })) : null,
          music ? h("label", { class: "switch", title: "Lower the music while shots have their own sound" }, h("input", { type: "checkbox", checked: music.duck, onchange: (e) => this.saveEp({ music: { ...music, duck: e.target.checked } }) }), "Duck under voices") : null,
          btn("Compose music…", () => this.composeMusic(), { cls: "small", ico: "sparkles", disabled: !musicEng?.ready, title: musicEng?.ready ? "ACE-Step 1.5 writes music from tags and optional lyrics" : "Download ACE-Step 1.5 (Studio → Engines) first" }),
          (ep.tracks || []).length > 1 ? btn("Other tracks", (ev) => menu(ev.currentTarget, ep.tracks.slice().reverse().map((t) => ({ label: t.label || "Track", run: () => this.saveEp.now({ music: { ...(music || { volume: 0.35, start: 0, duck: true }), ref: t.ref, label: t.label, duration: t.seconds } }).then(() => this.reloadSoon()) }))), { cls: "small ghost" }) : null)),
      (ep.tasks || []).concat(ep.jobs || []).length ? h("div", { class: "pending" }, (ep.tasks || []).concat(ep.jobs || []).map((t) => h("div", { class: "pend", dataset: { job: t.job || "" } },
        h("span", {}, icon("loader-circle", "spin"), " ", t.label, " ", h("span", { class: "pstage faint" }, t.stage || "")), h("div", { class: "bar indet" }, h("i"))))) : null,
      (ep.exports || []).length ? h("div", { class: "exports" }, h("span", { class: "label-sm" }, "Exports"),
        ep.exports.slice(0, 6).map((x) => h("div", { class: "row" }, icon("film"), h("span", { class: "grow ellipsis" }, `${x.upscaled ? "Upscaled · " : ""}${secs(x.seconds)} · ${fmtAgo(x.created)}`),
          btn("Watch", () => this.player.play([{ src: media(x.ref), from: 0, to: 0, volume: 1 }], null), { cls: "small ghost" }),
          h("a", { class: "btn small", href: media(x.ref, true) }, icon("download"), "Download")))) : null);
  }

  async export(upscale, button) {
    if (!this.ep.shots_data.some((s) => s.chosen)) return toast("Film and choose at least one take first", "warn");
    await withBusy(button, async () => { try { await this.flushEdits(); await api.post(`/api/studio/episodes/${this.ep.id}/export`, { upscale }); toast("Exporting…"); this.reloadSoon(); } catch (e) { errorToast(e); } });
  }

  async composeMusic() {
    const r = await dialog("Compose music", (close) => {
      const tags = h("input", { type: "text", "aria-label": "Music style", placeholder: "anime opening, J-rock, energetic, electric guitar, drums, female vocals" });
      const lyrics = h("textarea", { rows: 6, "aria-label": "Lyrics", placeholder: "[Instrumental]\n\nor write lyrics with [verse] and [chorus] lines" });
      const len = h("input", { type: "number", min: 5, max: 300, value: Math.max(30, Math.round(this.ep.seconds || 30)), "aria-label": "Length in seconds" });
      const bpm = h("input", { type: "number", min: 40, max: 220, value: 120, "aria-label": "BPM" });
      return { body: h("div", { style: { display: "grid", gap: "10px" } },
        h("label", { class: "field" }, h("span", {}, "Style tags"), tags), h("label", { class: "field" }, h("span", {}, "Lyrics (leave empty for an instrumental)"), lyrics),
        h("div", { class: "grid2" }, h("label", { class: "field" }, h("span", {}, "Length (seconds)"), len), h("label", { class: "field" }, h("span", {}, "Tempo (BPM)"), bpm))),
        actions: [btn("Cancel", () => close(null), { cls: "ghost" }), btn("Compose", () => close({ tags: tags.value, lyrics: lyrics.value, seconds: +len.value, bpm: +bpm.value }), { cls: "primary" })] };
    });
    if (!r) return;
    try { await api.post(`/api/studio/episodes/${this.ep.id}/music`, r); toast("Composing music…"); this.reloadSoon(); } catch (e) { errorToast(e); }
  }
}

// ================================================================== helpers
async function upload(file) {
  try { return await api.upload("/api/studio/upload?" + qs({ name: file.name }), file); }
  catch (e) { errorToast(e); return null; }
}

function pickFiles(accept, multiple, cb) {
  const input = h("input", { type: "file", accept, multiple, style: { display: "none" }, onchange: () => { if (input.files.length) cb([...input.files]); input.remove(); } });
  document.body.append(input); input.click();
}

function uploadTile(accept, label, cb, multiple = false) {
  const t = h("button", { type: "button", class: "ref-thumb add", onclick: () => pickFiles(accept, multiple, cb) }, icon("plus"), h("span", { class: "tiny" }, label));
  t.addEventListener("dragover", (e) => { e.preventDefault(); t.classList.add("over"); });
  t.addEventListener("dragleave", () => t.classList.remove("over"));
  t.addEventListener("drop", (e) => { e.preventDefault(); t.classList.remove("over"); const f = [...e.dataTransfer.files]; if (f.length) cb(f); });
  return t;
}

// One media slot: shows what's there (picture, video or sound) with a remove button, or a drop target.
function slot({ kind, ref, label, onSet, compact = false }) {
  const accept = kind === "image" ? "image/*" : kind === "video" ? "video/*" : "audio/*,video/*";
  const take = async (files) => { const r = await upload(files[0]); if (r) onSet(r.ref, r); };
  const el = h("div", { class: "slot" + (compact ? " compact" : "") + (ref ? " full" : "") });
  if (ref) {
    const preview = kind === "image" ? h("img", { src: media(ref), alt: "" })
      : kind === "video" ? h("video", { src: media(ref), controls: true, preload: "metadata" })
        : h("audio", { src: media(ref), controls: true, preload: "metadata" });
    append(el, preview, h("div", { class: "row" }, h("span", { class: "tiny faint grow" }, label),
      iconBtn("upload", "Replace", () => pickFiles(accept, false, take), "small"), iconBtn("x", "Remove", () => onSet(null), "small")));
  } else {
    append(el, h("button", { type: "button", class: "slot-empty", onclick: () => pickFiles(accept, false, take) },
      icon(kind === "image" ? "image-plus" : kind === "video" ? "video" : "music"), h("span", {}, label), h("small", { class: "faint" }, "Click or drop a file")));
  }
  el.addEventListener("dragover", (e) => { e.preventDefault(); el.classList.add("over"); });
  el.addEventListener("dragleave", () => el.classList.remove("over"));
  el.addEventListener("drop", (e) => { e.preventDefault(); el.classList.remove("over"); const f = [...e.dataTransfer.files]; if (f.length) take(f); });
  return el;
}

// Debounce per key (episode patch or shot id). .now() saves one at once, .flush() saves everything waiting.
function debounceKey(fn, ms) {
  const pending = new Map();
  const key = (args) => (args.length > 1 ? args[0] : "_");
  const merge = (args) => {
    const k = key(args); const prev = pending.get(k);
    const patch = Object.assign({}, prev?.patch, args.at(-1));
    clearTimeout(prev?.timer);
    return { k, patch };
  };
  const sending = new Set();
  const run = (k) => {
    const p = pending.get(k); pending.delete(k); clearTimeout(p.timer);
    const sent = Promise.resolve(fn(...(k === "_" ? [p.patch] : [k, p.patch]))).finally(() => sending.delete(sent));
    sending.add(sent);
    return sent;
  };
  const f = (...args) => { const { k, patch } = merge(args); pending.set(k, { patch, timer: setTimeout(() => run(k), ms) }); };
  f.now = (...args) => { const { k, patch } = merge(args); pending.set(k, { patch }); return run(k); };
  f.flush = () => { [...pending.keys()].forEach(run); return Promise.all([...sending]); };
  f.waiting = (k = "_") => pending.get(k)?.patch || {};
  return f;
}

// Plays the chosen takes one after another (with their trims) and the music under them: a preview, not the export.
class SequencePlayer {
  constructor() {
    this.video = h("video", { class: "seq-video", playsinline: true });
    this.audio = h("audio");
    this.label = h("span", { class: "tiny faint" });
    this.el = h("div", { class: "seq hidden" }, this.video, h("div", { class: "row" }, this.label, h("span", { class: "grow" }), btn("Stop", () => this.stop(), { cls: "small ghost" })));
    this.video.addEventListener("timeupdate", () => { const c = this.list?.[this.i]; if (c && c.to && this.video.currentTime >= c.to - 0.03) this.next(); });
    this.video.addEventListener("ended", () => this.next());
  }
  play(list, music) {
    if (!list.length) return toast("Nothing to play yet", "warn");
    this.list = list; this.i = -1; this.music = music; this.el.classList.remove("hidden");
    if (music) { this.audio.src = music.src; this.audio.volume = Math.min(1, music.volume); this.audio.currentTime = music.from || 0; this.musicStarted = false; }
    this.t0 = performance.now();
    this.next();
  }
  next() {
    this.i += 1;
    const c = this.list?.[this.i];
    if (!c) { this.audio.pause(); this.label.textContent = "Finished"; return; }
    this.label.textContent = `Shot ${this.i + 1} of ${this.list.length}`;
    this.video.src = c.src; this.video.volume = Math.min(1, c.volume ?? 1);
    this.video.addEventListener("loadedmetadata", () => { this.video.currentTime = c.from || 0; this.video.play().catch(() => {}); }, { once: true });
    if (this.music && !this.musicStarted) {
      const wait = Math.max(0, (this.music.start || 0) * 1000 - (performance.now() - this.t0));
      clearTimeout(this.mt); this.mt = setTimeout(() => this.audio.play().catch(() => {}), wait); this.musicStarted = true;
    }
  }
  stop() { this.video.pause(); this.audio.pause(); clearTimeout(this.mt); this.list = null; this.el.classList.add("hidden"); }
}
