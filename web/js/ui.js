// Toasts, dialogs, popovers and the searchable picker. Never uses
// alert()/confirm()/prompt(): they block the page and look out of place.
import { h, icon, clear, append } from "./dom.js";

const TOAST_ICONS = { success: "circle-check", error: "circle-x", warn: "triangle-alert", info: "info" };

export function toast(message, level = "info", { action = null, timeout = null } = {}) {
  const box = document.getElementById("toasts");
  const el = h("div", { class: `toast ${level}` }, icon(TOAST_ICONS[level] || "info"),
    h("div", { class: "t-body" }, message));
  if (action) {
    append(el, h("button", { class: "t-action", type: "button", onclick: () => { action.run(); el.remove(); } }, action.label));
  }
  append(el, h("button", { class: "icon-btn small", type: "button", "aria-label": "Dismiss", onclick: () => el.remove() }, icon("x")));
  append(box, el);
  const ms = timeout ?? (level === "error" ? 9000 : action ? 8000 : 4500);
  setTimeout(() => el.remove(), ms);
  while (box.children.length > 5) box.firstChild.remove();
  return el;
}

export function errorToast(err, prefix = "") {
  toast((prefix ? prefix + ": " : "") + (err?.message || String(err)), "error");
}

/** Open a modal <dialog>. `build(close)` returns {body, actions}. Resolves with the close value. */
export function dialog(title, build, { wide = false } = {}) {
  return new Promise((resolve) => {
    const dlg = h("dialog", { style: wide ? { maxWidth: "min(820px, 94vw)" } : null });
    let result;
    const close = (value) => { result = value; dlg.close(); };
    const { body, actions = [] } = build(close);
    append(dlg, 
      h("div", { class: "dlg-head" }, h("h2", {}, title),
        h("button", { class: "icon-btn", type: "button", "aria-label": "Close", onclick: () => close(undefined) }, icon("x"))),
      h("div", { class: "dlg-body" }, body),
      actions.length ? h("div", { class: "dlg-foot" }, actions) : null);
    dlg.addEventListener("close", () => { dlg.remove(); resolve(result); });
    append(document.body, dlg);
    dlg.showModal();
    const first = dlg.querySelector("input, textarea, select");
    if (first) first.focus();
  });
}

export function confirmDialog(title, message, { confirm = "Continue", danger = false } = {}) {
  return dialog(title, (close) => ({
    body: h("p", {}, message),
    actions: [
      h("button", { class: "btn ghost", type: "button", onclick: () => close(false) }, "Cancel"),
      h("button", { class: `btn ${danger ? "danger" : "primary"}`, type: "button", onclick: () => close(true) }, confirm),
    ],
  }));
}

export function promptDialog(title, { label = "", value = "", placeholder = "", confirm = "Save", multiline = false, help = "" } = {}) {
  return dialog(title, (close) => {
    const input = multiline
      ? h("textarea", { rows: 8, placeholder, value })
      : h("input", { type: "text", placeholder, value });
    input.value = value;
    input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !multiline) { e.preventDefault(); close(input.value); } });
    return {
      body: h("label", { class: "field" }, label ? h("span", {}, label) : null, input, help ? h("small", { class: "muted" }, help) : null),
      actions: [
        h("button", { class: "btn ghost", type: "button", onclick: () => close(undefined) }, "Cancel"),
        h("button", { class: "btn primary", type: "button", onclick: () => close(input.value) }, confirm),
      ],
    };
  });
}

// ---------- popovers ----------
let openPop = null;

export function closePopover() {
  if (openPop) { const p = openPop; openPop = null; p.el.remove(); p.anchor?.setAttribute("aria-expanded", "false"); p.onClose?.(); }
}

export function popover(anchor, content, { onClose = null, align = "start", width = null } = {}) {
  if (openPop && openPop.anchor === anchor) { closePopover(); return null; }
  closePopover();
  const el = h("div", { class: "popover", role: "dialog" }, content);
  if (width) el.style.width = width + "px";
  append(document.body, el);
  const r = anchor.getBoundingClientRect();
  const pw = el.offsetWidth, ph = el.offsetHeight;
  let left = align === "end" ? r.right - pw : r.left;
  left = Math.max(8, Math.min(left, innerWidth - pw - 8));
  let top = r.bottom + 6;
  if (top + ph > innerHeight - 8) top = Math.max(8, r.top - ph - 6);
  el.style.left = left + "px";
  el.style.top = top + "px";
  anchor.setAttribute("aria-expanded", "true");
  openPop = { el, anchor, onClose };
  return el;
}

document.addEventListener("mousedown", (e) => {
  if (openPop && !openPop.el.contains(e.target) && !openPop.anchor.contains(e.target)) closePopover();
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && openPop) { closePopover(); } });
window.addEventListener("resize", closePopover);

export function menu(anchor, items, opts = {}) {
  const list = h("div", { role: "menu" }, items.map((it) => it === "-" ? h("div", { class: "menu-sep" }) :
    h("button", { class: "menu-item", type: "button", role: "menuitem", disabled: it.disabled,
      onclick: () => { closePopover(); it.run(); } }, it.icon ? icon(it.icon) : null, it.label,
      it.sub ? h("span", { class: "mi-sub" }, it.sub) : null)));
  return popover(anchor, list, opts);
}

/**
 * Searchable list picker. items: [{value, title, sub, group, thumb, badge}]
 */
export function picker(anchor, items, onPick, { placeholder = "Search…", selected = null, width = 400, empty = "Nothing here yet." } = {}) {
  const search = h("input", { type: "search", placeholder, "aria-label": placeholder });
  const listEl = h("div", { role: "listbox" });
  let active = 0;
  let filtered = items;
  const render = () => {
    clear(listEl);
    const q = search.value.trim().toLowerCase();
    filtered = items.filter((it) => !q || `${it.title} ${it.sub || ""} ${it.value}`.toLowerCase().includes(q));
    if (!filtered.length) { append(listEl, h("div", { class: "muted", style: { padding: "10px" } }, empty)); return; }
    let group = null;
    filtered.forEach((it, i) => {
      if (it.group && it.group !== group) { group = it.group; append(listEl, h("div", { class: "pk-group" }, group)); }
      const row = h("button", { class: `pk-item ${i === active ? "active" : ""}`, type: "button", role: "option",
        "aria-selected": String(it.value === selected),
        onclick: () => { closePopover(); onPick(it); } },
        it.thumb ? h("img", { class: "thumb", src: it.thumb, alt: "", loading: "lazy", onerror: (e) => e.target.replaceWith(h("span", { class: "thumb" })) }) : null,
        h("span", { class: "pk-main" }, h("span", { class: "pk-title" }, it.title), it.sub ? h("span", { class: "pk-sub" }, it.sub) : null),
        it.badge ? h("span", { class: `badge ${it.badgeClass || ""}` }, it.badge) : null);
      append(listEl, row);
    });
  };
  search.addEventListener("input", () => { active = 0; render(); });
  search.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { active = Math.min(active + 1, filtered.length - 1); render(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { active = Math.max(active - 1, 0); render(); e.preventDefault(); }
    else if (e.key === "Enter" && filtered[active]) { closePopover(); onPick(filtered[active]); e.preventDefault(); }
  });
  render();
  const el = popover(anchor, h("div", {}, h("div", { class: "pk-search" }, search), listEl), { width });
  if (el) search.focus();
  return el;
}

export function setBusy(button, busy, label = null) {
  if (!button) return;
  if (busy) {
    button.dataset.label = button.dataset.label || button.textContent;
    button.disabled = true;
    if (label) button.lastChild.textContent = label;
  } else {
    button.disabled = false;
    if (button.dataset.label && label !== null) button.lastChild.textContent = button.dataset.label;
  }
}

export async function withBusy(button, fn) {
  button && (button.disabled = true);
  try { return await fn(); } finally { button && (button.disabled = false); }
}
