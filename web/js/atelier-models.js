// "Atelier's downloads": the models Atelier recommended, grouped by feature, to review and delete.
import { h, icon, clear, fmtBytes, append } from "./dom.js";
import { api } from "./api.js";
import { toast, errorToast, dialog, confirmDialog } from "./ui.js";

export async function openAtelierModels(area = null) {
  let groups;
  try { groups = (await api.get("/api/models/atelier")).groups; } catch (e) { return errorToast(e); }
  if (area) groups = groups.filter((g) => g.area === area);
  const picked = new Map();                    // "kind|name" -> {kind, name, size, file}
  const keyOf = (f) => `${f.kind}|${f.name}`;

  await dialog(area === "video" ? "Video models on this PC" : "Atelier's downloads", (close) => {
    const list = h("div", { class: "am-list" });
    const total = h("span", { class: "muted num" });
    const del = h("button", { class: "btn danger", type: "button", disabled: true, onclick: () => remove() }, icon("trash-2"), "Move to Recycle Bin");
    const refresh = () => {
      const size = [...picked.values()].reduce((a, f) => a + f.size, 0);
      total.textContent = picked.size ? `${picked.size} file${picked.size === 1 ? "" : "s"} selected, ${fmtBytes(size)}` : "Nothing selected";
      del.disabled = !picked.size;
      list.querySelectorAll("input[data-key]").forEach((cb) => { cb.checked = picked.has(cb.dataset.key); });
      list.querySelectorAll("input[data-group]").forEach((cb) => {
        const g = groups.find((x) => x.id === cb.dataset.group);
        const inst = g.files.filter((f) => f.installed);
        const n = inst.filter((f) => picked.has(keyOf(f))).length;
        cb.checked = inst.length > 0 && n === inst.length;
        cb.indeterminate = n > 0 && n < inst.length;
      });
    };
    const toggle = (f, on) => { if (on) picked.set(keyOf(f), f); else picked.delete(keyOf(f)); };
    const render = () => {
      clear(list);
      const shown = groups.filter((g) => g.files.some((f) => f.installed));
      if (!shown.length) {
        append(list, h("p", { class: "muted" }, area === "video" ? "No video models are downloaded." : "None of the models Atelier recommends are downloaded."));
        return;
      }
      shown.forEach((g) => {
        const inst = g.files.filter((f) => f.installed);
        append(list, h("div", { class: "am-group" },
          h("label", { class: "am-head" },
            h("input", { type: "checkbox", dataset: { group: g.id }, onchange: (e) => { inst.forEach((f) => toggle(f, e.target.checked)); refresh(); } }),
            h("strong", {}, g.label), h("span", { class: "num faint" }, fmtBytes(g.installed_size))),
          inst.map((f) => h("label", { class: "am-file" },
            h("input", { type: "checkbox", dataset: { key: keyOf(f) }, onchange: (e) => { toggle(f, e.target.checked); refresh(); } }),
            h("span", { class: "am-name" }, f.file,
              f.shared_with.length ? h("small", {}, `Also used by ${f.shared_with.join(", ")}`) : null),
            h("span", { class: "num faint" }, fmtBytes(f.size)))),
          inst.length < g.files.length ? h("p", { class: "faint am-note" },
            `${g.files.length - inst.length} more file${g.files.length - inst.length === 1 ? "" : "s"} for this feature ${g.files.length - inst.length === 1 ? "isn't" : "aren't"} downloaded.`) : null));
      });
      refresh();
    };
    const remove = async () => {
      const files = [...picked.values()];
      const shared = files.filter((f) => f.shared_with.length);
      const msg = `${files.length} file${files.length === 1 ? "" : "s"}, ${fmtBytes(files.reduce((a, f) => a + f.size, 0))}. You can restore them from the Recycle Bin.`
        + (shared.length ? ` ${shared.length} of them ${shared.length === 1 ? "is" : "are"} also used by other features, which will need ${shared.length === 1 ? "it" : "them"} downloaded again.` : "");
      if (!(await confirmDialog("Move these models to the Recycle Bin?", msg, { confirm: "Move to Recycle Bin", danger: true }))) return;
      try {
        const r = await api.post("/api/models/atelier/delete", { items: files.map((f) => ({ kind: f.kind, name: f.name })) });
        toast(`Moved ${files.length} file${files.length === 1 ? "" : "s"} to the Recycle Bin`, "success");
        if (r.errors?.length) toast(r.errors.join("; "), "warn");
        picked.clear();
        groups = (await api.get("/api/models/atelier")).groups;
        if (area) groups = groups.filter((g) => g.area === area);
        render();
      } catch (e) { errorToast(e); }
    };
    render();
    return {
      body: h("div", {}, h("p", { class: "muted", style: { margin: "0 0 12px", fontSize: "13px" } },
        "Models Atelier downloaded for its features, grouped by what uses them. Tick what you no longer need. Files you downloaded yourself are in the Library."), list),
      actions: [h("div", { style: { marginRight: "auto" } }, total), h("button", { class: "btn ghost", type: "button", onclick: () => close() }, "Close"), del],
    };
  }, { wide: true });
}
