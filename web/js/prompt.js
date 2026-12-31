// Prompt editor: text view with tag/snippet/wildcard autocomplete and
// Ctrl+↑/↓ weighting, plus a chip view where each tag can be toggled off
// (kept as "#tag"), re-weighted, favourited, dragged or removed.
import { h, icon, iconBtn, clear, debounce, append } from "./dom.js";
import { api, qs } from "./api.js";
import { menu, toast, errorToast } from "./ui.js";

export function splitTopLevel(text, sep = ",") {
  const parts = []; let buf = ""; let depth = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === "\\" && i + 1 < text.length) { buf += text.slice(i, i + 2); i++; continue; }
    if ("([{".includes(ch)) depth++;
    else if (")]}".includes(ch)) depth = Math.max(0, depth - 1);
    if (ch === sep && depth === 0) { parts.push(buf); buf = ""; } else buf += ch;
  }
  parts.push(buf);
  return parts;
}

export function entries(text) {
  return text.split("\n").flatMap((line) => splitTopLevel(line)).map((s) => s.trim()).filter(Boolean);
}

const WEIGHT_RE = /^\((.*):(-?\d+(?:\.\d+)?)\)$/s;

export function parseWeight(entry) {
  const m = entry.match(WEIGHT_RE);
  return m ? { text: m[1], weight: parseFloat(m[2]) } : { text: entry, weight: 1 };
}

export function withWeight(text, w) {
  w = Math.round(w * 100) / 100;
  if (Math.abs(w - 1) < 0.001) return text;
  return `(${text}:${w.toFixed(2).replace(/0$/, "")})`;
}

// shared caches for autocomplete
const cache = { snippets: null, wildcards: null };
export function invalidatePromptCaches() { cache.snippets = null; cache.wildcards = null; cache.embeddings = null; }
async function embeddings() { return cache.embeddings ??= (await api.get("/api/models?kind=embeddings")).items; }
async function snippets() { return cache.snippets ??= (await api.get("/api/prompt/snippets")).items; }
async function wildcards() { return cache.wildcards ??= (await api.get("/api/prompt/wildcards")).items; }

function caretCoords(textarea, pos) {
  const style = getComputedStyle(textarea);
  const mirror = h("div");
  for (const p of ["boxSizing", "width", "fontFamily", "fontSize", "fontWeight", "lineHeight", "letterSpacing",
                   "paddingTop", "paddingRight", "paddingBottom", "paddingLeft", "borderTopWidth", "borderLeftWidth", "whiteSpace", "wordWrap"]) {
    mirror.style[p] = style[p];
  }
  Object.assign(mirror.style, { position: "absolute", visibility: "hidden", whiteSpace: "pre-wrap", wordWrap: "break-word", top: "0", left: "-9999px" });
  mirror.textContent = textarea.value.slice(0, pos);
  const marker = h("span", {}, "​");
  append(mirror, marker);
  append(document.body, mirror);
  const top = marker.offsetTop - textarea.scrollTop + parseFloat(style.lineHeight || 20);
  const left = Math.min(marker.offsetLeft, textarea.clientWidth - 260);
  mirror.remove();
  return { top, left: Math.max(0, left) };
}

export class PromptEditor {
  constructor({ value = "", placeholder = "", negative = false, onChange = () => {}, rows = 5 }) {
    this.onChange = onChange;
    this.negative = negative;
    this.mode = "text";
    this.favs = new Set();
    this.textarea = h("textarea", { placeholder, rows, class: negative ? "neg" : "", spellcheck: false,
      "aria-label": negative ? "Negative prompt" : "Prompt" });
    this.textarea.value = value;
    this.ac = h("div", { class: "autocomplete hidden", role: "listbox" });
    this.chipBox = h("div", { class: "chip-editor hidden" });
    this.clearBtn = h("button", { type: "button", class: "icon-btn small prompt-clear", title: negative ? "Clear negative prompt" : "Clear prompt",
      "aria-label": negative ? "Clear negative prompt" : "Clear prompt", onclick: () => this.clear() }, icon("x"));
    this.el = h("div", { class: "prompt-wrap" }, this.textarea, this.chipBox, this.ac, this.clearBtn);
    this.acItems = []; this.acIndex = 0; this.acToken = null;
    const lookup = debounce(() => this.lookup(), 110);
    this.textarea.addEventListener("input", () => { this.onChange(this.value); this.syncClear(); lookup(); });
    this.syncClear();
    this.textarea.addEventListener("keydown", (e) => this.keydown(e));
    this.textarea.addEventListener("blur", () => setTimeout(() => this.hideAc(), 150));
  }

  get value() { return this.textarea.value; }
  set value(v) { this.textarea.value = v || ""; this.syncClear(); if (this.mode === "chips") this.renderChips(); }

  syncClear() { this.clearBtn?.classList.toggle("hidden", !this.textarea.value.trim()); }

  clear() {
    const before = this.textarea.value;
    if (!before) return;
    this.value = "";
    this.onChange("");
    this.hideAc();
    toast(this.negative ? "Negative prompt cleared" : "Prompt cleared", "info", {
      action: { label: "Undo", run: () => { this.value = before; this.onChange(before); } } });
    if (this.mode === "text") this.textarea.focus();
  }

  // ---------------------------------------------------------------- find (and replace) inside the prompt
  /** Open the find bar (Ctrl+F in the box, or the search button). Every match is highlighted; Enter jumps to the next. */
  openFind(initial = "") {
    if (this.findBar) { this.findInput.focus(); this.findInput.select(); return; }
    const ta = this.textarea;
    if (this.mode === "chips") this.setMode("text");
    this.hl = h("div", { class: "prompt-hl", "aria-hidden": "true" });
    this.el.insertBefore(this.hl, ta);
    ta.classList.add("finding");
    this.findInput = h("input", { type: "search", placeholder: "Find in prompt", "aria-label": "Find in prompt", value: initial || ta.value.slice(ta.selectionStart, ta.selectionEnd) });
    this.replaceInput = h("input", { type: "text", placeholder: "Replace with", "aria-label": "Replace with" });
    this.findCount = h("span", { class: "faint num find-count" });
    this.findIndex = 0;
    const go = (d) => { this.findIndex += d; this.renderFind(true); };
    this.findInput.addEventListener("input", () => { this.findIndex = 0; this.renderFind(true); });
    this.findInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); go(e.shiftKey ? -1 : 1); }
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); this.closeFind(); }
    });
    this.replaceInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); this.replaceOne(); }
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); this.closeFind(); }
    });
    this.findBar = h("div", { class: "find-bar", role: "search" },
      icon("search"), this.findInput, this.findCount,
      iconBtn("chevron-up", "Previous match (Shift+Enter)", () => go(-1), "small"),
      iconBtn("chevron-down", "Next match (Enter)", () => go(1), "small"),
      this.replaceInput,
      h("button", { type: "button", class: "btn small ghost", onclick: () => this.replaceOne() }, "Replace"),
      h("button", { type: "button", class: "btn small ghost", onclick: () => this.replaceAll() }, "All"),
      iconBtn("x", "Close (Esc)", () => this.closeFind(), "small"));
    this.el.after(this.findBar);
    this._findSync = () => { this.hl.scrollTop = ta.scrollTop; this.sizeHl(); };
    this._findInput = () => this.renderFind(false);
    ta.addEventListener("scroll", this._findSync);
    ta.addEventListener("input", this._findInput);
    this._findResize = new ResizeObserver(() => this.sizeHl());
    this._findResize.observe(ta);
    this.sizeHl();
    this.renderFind(true);
    this.findInput.focus(); this.findInput.select();
  }

  closeFind() {
    if (!this.findBar) return;
    this.textarea.removeEventListener("scroll", this._findSync);
    this.textarea.removeEventListener("input", this._findInput);
    this._findResize.disconnect();
    this.findBar.remove(); this.hl.remove();
    this.textarea.classList.remove("finding");
    this.findBar = this.hl = null;
    this.textarea.focus();
  }

  sizeHl() {
    const ta = this.textarea, st = getComputedStyle(ta), hl = this.hl;
    if (!hl) return;
    for (const p of ["fontFamily", "fontSize", "fontWeight", "lineHeight", "letterSpacing", "paddingTop", "paddingRight", "paddingBottom",
                     "paddingLeft", "borderTopWidth", "borderRightWidth", "borderBottomWidth", "borderLeftWidth", "borderRadius", "boxSizing"]) hl.style[p] = st[p];
    Object.assign(hl.style, { top: `${ta.offsetTop}px`, left: `${ta.offsetLeft}px`, width: `${ta.offsetWidth}px`, height: `${ta.offsetHeight}px` });
    hl.scrollTop = ta.scrollTop;
  }

  matches() {
    const q = this.findInput?.value || "";
    if (!q) return [];
    const text = this.textarea.value.toLowerCase(), needle = q.toLowerCase(), out = [];
    for (let i = text.indexOf(needle); i !== -1; i = text.indexOf(needle, i + needle.length)) out.push([i, i + needle.length]);
    return out;
  }

  renderFind(scroll) {
    if (!this.hl) return;
    const text = this.textarea.value, list = this.matches();
    if (list.length) this.findIndex = ((this.findIndex % list.length) + list.length) % list.length;
    clear(this.hl);
    let at = 0;
    list.forEach(([a, b], i) => {
      append(this.hl, document.createTextNode(text.slice(at, a)), h("mark", { class: i === this.findIndex ? "cur" : "" }, text.slice(a, b)));
      at = b;
    });
    append(this.hl, document.createTextNode(text.slice(at) + "\n"));
    this.findCount.textContent = !this.findInput.value ? "" : list.length ? `${this.findIndex + 1} of ${list.length}` : "No matches";
    this.findBar.classList.toggle("none", !!this.findInput.value && !list.length);
    if (scroll && list.length) {
      const cur = this.hl.querySelector("mark.cur");
      if (cur) { this.textarea.scrollTop = Math.max(0, cur.offsetTop - this.textarea.clientHeight / 2); this.hl.scrollTop = this.textarea.scrollTop; }
    }
  }

  replaceOne() {
    const list = this.matches();
    if (!list.length) return;
    const [a, b] = list[this.findIndex];
    const v = this.textarea.value;
    this.value = v.slice(0, a) + this.replaceInput.value + v.slice(b);
    this.onChange(this.value);
    this.renderFind(true);
  }

  replaceAll() {
    const list = this.matches();
    if (!list.length) return;
    const before = this.textarea.value;
    let v = before;
    for (const [a, b] of [...list].reverse()) v = v.slice(0, a) + this.replaceInput.value + v.slice(b);
    this.value = v; this.onChange(v); this.findIndex = 0; this.renderFind(true);
    toast(`Replaced ${list.length} ${list.length === 1 ? "match" : "matches"}`, "success", { action: { label: "Undo", run: () => {
      this.value = before; this.onChange(before); this.renderFind(false); } } });
  }

  setFavorites(tags) { this.favs = new Set(tags || []); if (this.mode === "chips") this.renderChips(); }

  setMode(mode) {
    this.mode = mode;
    this.textarea.classList.toggle("hidden", mode === "chips");
    this.chipBox.classList.toggle("hidden", mode !== "chips");
    if (mode === "chips") this.renderChips(); else this.textarea.focus();
  }

  insert(text, { replaceToken = false } = {}) {
    const ta = this.textarea;
    let start = ta.selectionStart ?? ta.value.length, end = ta.selectionEnd ?? ta.value.length;
    if (replaceToken && this.acToken) { start = this.acToken.start; end = this.acToken.end; }
    const before = ta.value.slice(0, start), after = ta.value.slice(end);
    let ins = text;
    if (!replaceToken && before.trim() && !/[,\n(\s]$/.test(before)) ins = ", " + ins;
    else if (!replaceToken && before && !/[\s(\n]$/.test(before)) ins = " " + ins;
    const needsComma = !/^\s*[,)\]}|]/.test(after) && !text.endsWith("|");
    if (needsComma && after.trim()) ins += ", ";
    else if (needsComma) ins += ", ";
    ta.value = before + ins + after.replace(/^\s*,\s*/, needsComma ? "" : ", ");
    const pos = (before + ins).length;
    ta.setSelectionRange(pos, pos);
    this.onChange(this.value);
    this.syncClear();
    if (this.mode === "chips") this.renderChips();
  }

  /** Add or remove a whole entry (used by favourite chips, trigger words). */
  toggleEntry(text) {
    const list = entries(this.value);
    const idx = list.findIndex((e) => e.replace(/^#/, "").toLowerCase() === text.toLowerCase() ||
                                       parseWeight(e.replace(/^#/, "")).text.toLowerCase() === text.toLowerCase());
    if (idx >= 0) list.splice(idx, 1); else list.push(text);
    this.value = list.join(", ");
    this.onChange(this.value);
    return idx < 0;
  }

  has(text) {
    return entries(this.value).some((e) => parseWeight(e).text.toLowerCase() === text.toLowerCase());
  }

  // ---------- autocomplete ----------
  currentToken() {
    const ta = this.textarea;
    const pos = ta.selectionStart;
    if (pos !== ta.selectionEnd) return null;
    const before = ta.value.slice(0, pos);
    const m = before.match(/(?:^|[,\n(\[{|])\s*([^,\n(\[{|]*)$/);
    if (!m) return null;
    let raw = m[1];
    const lead = raw.length - raw.trimStart().length;
    raw = raw.trimStart();
    return { text: raw, start: pos - raw.length - 0, end: pos, lead };
  }

  async lookup() {
    const tok = this.currentToken();
    this.acToken = tok;
    if (!tok || tok.text.length < 2) return this.hideAc();
    const t = tok.text.replace(/^#/, "");
    try {
      if (t.startsWith("@")) {
        const q = t.slice(1).toLowerCase();
        const items = (await snippets()).filter((s) => s.name.toLowerCase().startsWith(q)).slice(0, 12);
        return this.showAc(items.map((s) => ({ label: "@" + s.name, insert: "@" + s.name, meta: s.category, kind: "snippet" })));
      }
      if (t.startsWith("__")) {
        const q = t.replace(/^__/, "").replace(/_+$/, "").toLowerCase();
        const items = (await wildcards()).filter((w) => w.name.toLowerCase().includes(q)).slice(0, 12);
        return this.showAc(items.map((w) => ({ label: `__${w.name}__`, insert: `__${w.name}__`, meta: `${w.count} lines`, kind: "wildcard" })));
      }
      if (/^emb(e(d(d(i(n(g(:.*)?)?)?)?)?)?)?$/i.test(t) && t.length >= 3) {
        const q = t.replace(/^embedding:?|^emb\w*/i, "").toLowerCase();
        const items = (await embeddings()).filter((m) => m.display.toLowerCase().includes(q)).slice(0, 12);
        return this.showAc(items.map((m) => ({ label: m.civitai?.model_name || m.display.replace(/\.\w+$/, ""),
          insert: "embedding:" + m.display.replace(/\.(safetensors|pt|bin|pth|ckpt)$/i, ""), meta: "embedding", kind: "embedding" })));
      }
      if (/^[\d.]+$/.test(t) || t.length < 2) return this.hideAc();
      const res = await api.get("/api/tags?" + qs({ q: t, limit: 12 }));
      if (this.acToken !== tok) return;           // you've typed on since
      this.showAc(res.items.map((it) => ({ label: it.tag.replace(/_/g, " "), insert: it.insert, kind: "tag",
        meta: it.alias ? `→ ${it.alias.replace(/_/g, " ")}` : compact(it.count), category: it.category })));
    } catch { this.hideAc(); }
  }

  showAc(items) {
    this.acItems = items; this.acIndex = 0;
    if (!items.length) return this.hideAc();
    clear(this.ac);
    items.forEach((it, i) => append(this.ac, h("div", {
      class: `ac-item cat-${it.category || ""} kind-${it.kind}`, role: "option", "aria-selected": String(i === 0),
      onmousedown: (e) => { e.preventDefault(); this.acIndex = i; this.pick(); } },
      h("span", { class: "ac-name" }, it.label), h("span", { class: "ac-meta" }, it.meta || ""))));
    const c = caretCoords(this.textarea, this.textarea.selectionStart);
    this.ac.style.top = `${this.textarea.offsetTop + c.top + 4}px`;
    this.ac.style.left = `${c.left}px`;
    this.ac.classList.remove("hidden");
  }

  hideAc() { this.ac.classList.add("hidden"); this.acItems = []; }

  pick() {
    const it = this.acItems[this.acIndex];
    if (!it || !this.acToken) return;
    const prefix = this.acToken.text.startsWith("#") ? "#" : "";
    this.insert(prefix + it.insert, { replaceToken: true });
    this.hideAc();
  }

  keydown(e) {
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "f") { e.preventDefault(); this.openFind(); return; }
    if (!this.ac.classList.contains("hidden") && this.acItems.length) {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        this.acIndex = (this.acIndex + (e.key === "ArrowDown" ? 1 : -1) + this.acItems.length) % this.acItems.length;
        [...this.ac.children].forEach((c, i) => c.setAttribute("aria-selected", String(i === this.acIndex)));
        this.ac.children[this.acIndex]?.scrollIntoView({ block: "nearest" });
        e.preventDefault(); return;
      }
      if (e.key === "Enter" || e.key === "Tab") { this.pick(); e.preventDefault(); return; }
      if (e.key === "Escape") { this.hideAc(); e.preventDefault(); e.stopPropagation(); return; }
    }
    if ((e.ctrlKey || e.metaKey) && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
      this.nudgeWeight(e.key === "ArrowUp" ? 0.05 : -0.05);
      e.preventDefault();
    }
  }

  nudgeWeight(delta) {
    const ta = this.textarea;
    let s = ta.selectionStart, eIdx = ta.selectionEnd;
    const v = ta.value;
    if (s === eIdx) { // expand to the entry under the cursor
      const left = v.slice(0, s).search(/[^,\n]*$/);
      let right = v.slice(s).search(/[,\n]/);
      right = right < 0 ? v.length : s + right;
      s = left; eIdx = right;
      while (v[s] === " ") s++;
      while (eIdx > s && v[eIdx - 1] === " ") eIdx--;
    }
    const sel = v.slice(s, eIdx);
    if (!sel.trim()) return;
    const { text, weight } = parseWeight(sel);
    const next = withWeight(text, weight + delta);
    ta.value = v.slice(0, s) + next + v.slice(eIdx);
    ta.setSelectionRange(s, s + next.length);
    this.onChange(this.value);
  }

  // ---------- chips ----------
  renderChips() {
    clear(this.chipBox);
    const list = entries(this.value);
    const seen = new Map();
    list.forEach((e) => { const k = parseWeight(e.replace(/^#/, "")).text.toLowerCase(); seen.set(k, (seen.get(k) || 0) + 1); });
    const write = (newList) => { this.textarea.value = newList.join(", "); this.onChange(this.value); this.syncClear(); this.renderChips(); };
    const box = h("div", { class: "chips" });
    let dragFrom = null;
    list.forEach((entry, i) => {
      const off = entry.startsWith("#");
      const { text, weight } = parseWeight(entry.replace(/^#/, ""));
      const key = text.toLowerCase();
      const chip = h("span", {
        class: `chip ${off ? "off" : ""} ${weight !== 1 ? "weighted" : ""} ${seen.get(key) > 1 ? "dup" : ""} ${this.favs.has(text) ? "on" : ""}`,
        draggable: "true", tabindex: "0", role: "button",
        title: `${off ? "Disabled — click to switch on" : "Click to switch off"} · scroll or +/− to weight · right-click for more`,
        onclick: () => { const nl = [...list]; nl[i] = off ? entry.slice(1) : "#" + entry; write(nl); },
        onkeydown: (ev) => {
          if (ev.key === "Delete" || ev.key === "Backspace") { const nl = [...list]; nl.splice(i, 1); write(nl); }
          else if (ev.key === "+" || ev.key === "=" || ev.key === "-") {
            const nl = [...list]; nl[i] = (off ? "#" : "") + withWeight(text, weight + (ev.key === "-" ? -0.05 : 0.05)); write(nl);
          } else if (ev.key === " " || ev.key === "Enter") { ev.preventDefault(); chip.click(); }
        },
        onwheel: (ev) => {
          ev.preventDefault();
          const nl = [...list]; nl[i] = (off ? "#" : "") + withWeight(text, weight + (ev.deltaY < 0 ? 0.05 : -0.05)); write(nl);
        },
        oncontextmenu: (ev) => {
          ev.preventDefault();
          menu(chip, [
            { label: this.favs.has(text) ? "Remove from favourites" : "Add to favourites", icon: "star", run: () => this.favToggle(text) },
            { label: "Reset weight", icon: "undo-2", disabled: weight === 1, run: () => { const nl = [...list]; nl[i] = (off ? "#" : "") + text; write(nl); } },
            { label: "Remove", icon: "trash-2", run: () => { const nl = [...list]; nl.splice(i, 1); write(nl); } },
          ]);
        },
        ondragstart: () => { dragFrom = i; chip.classList.add("dragging"); },
        ondragend: () => chip.classList.remove("dragging"),
        ondragover: (ev) => { ev.preventDefault(); chip.classList.add("drop-before"); },
        ondragleave: () => chip.classList.remove("drop-before"),
        ondrop: (ev) => {
          ev.preventDefault();
          if (dragFrom === null || dragFrom === i) return;
          const nl = [...list]; const [moved] = nl.splice(dragFrom, 1); nl.splice(dragFrom < i ? i - 1 : i, 0, moved); write(nl);
        },
      }, h("span", {}, weight !== 1 ? `${text} ×${weight}` : text));
      append(box, chip);
    });
    const add = h("input", { type: "text", class: "chip-add", placeholder: "Add tag…", "aria-label": "Add tag",
      onkeydown: (ev) => {
        if (ev.key === "Enter" && add.value.trim()) { write([...list, add.value.trim()]); ev.preventDefault(); }
      } });
    append(box, add);
    append(this.chipBox, box);
    if (!list.length) this.chipBox.prepend(h("p", { class: "faint", style: { margin: "0 0 6px", fontSize: "12.5px" } }, "No tags yet."));
  }

  async favToggle(tag) {
    try {
      const res = await api.post("/api/prompt/favorites/tag", { tag });
      this.setFavorites(res.tags);
      toast(res.favorite ? `“${tag}” added to favourites` : `“${tag}” removed from favourites`, "success");
      document.dispatchEvent(new CustomEvent("atelier:favorites", { detail: res }));
    } catch (e) { errorToast(e); }
  }
}

function compact(n) {
  if (!n) return "";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return Math.round(n / 1e3) + "k";
  return String(n);
}
