// "Atelier's downloads": the models Atelier recommended, grouped by feature, to review and remove.
import { h, icon, btn, clear, fmtBytes, append } from "./dom.js";
import { api } from "./api.js";
import { toast, errorToast, dialog, confirmDialog } from "./ui.js";

const TITLES = { video: "Installed video models", model3d: "Installed Image to 3D models", 
  materials: "Installed Materials models", describe: "Installed Image to prompt models" };
const plural = (n, word = "file") => `${n} ${word}${n === 1 ? "" : "s"}`;
const BIN = "They go to the Recycle Bin, so the disk space comes back once you empty it. Windows may delete a file for good if it's too big for the Recycle Bin.";

function report(r) {
  if (r.files) toast(`Moved ${plural(r.files)} to the Recycle Bin`, "success");
  if (r.errors?.length) toast(r.errors.join(" "), "error");
}

/** Remove one feature's models after asking. Files that another feature still needs stay. True when something was removed. */
export async function removeAtelierGroup(id) {
  let p;
  try { p = await api.post("/api/models/atelier/delete", { groups: [id], dry_run: true }); } catch (e) { errorToast(e); return false; }
  const fileRow = (f) => h("div", { class: "am-row" }, h("span", { class: "am-name" }, f.file,
    f.needed_by ? h("small", {}, `Needed by ${f.needed_by.join(", ")}`) : null), h("span", { class: "num faint" }, fmtBytes(f.size)));
  const kept = p.keep.length ? [h("h3", { class: "am-sub" }, "Kept, because something else needs them"), p.keep.map(fileRow)] : null;
  if (!p.remove.length) {
    await dialog("Nothing to remove", (close) => ({
      body: h("div", {}, h("p", {}, p.keep.length ? "Every file here is still needed by something else." : "None of these files are on this PC."), kept),
      actions: [h("button", { class: "btn primary", type: "button", onclick: () => close() }, "Close")] }));
    return false;
  }
  const ok = await dialog(`Remove ${p.labels.join(", ")}?`, (close) => ({
    body: h("div", {},
      h("p", {}, `${plural(p.remove.length)}, ${fmtBytes(p.size)}. ${BIN}`),
      p.remove.map(fileRow), kept,
      p.notes.map((n) => h("p", { class: "lora-warn", style: { marginTop: "12px" } }, icon("triangle-alert"), h("span", {}, n))),
      h("p", { class: "faint", style: { fontSize: "12.5px", margin: "12px 0 0" } },
        "ComfyUI workflows of your own that use these files will need them downloaded again.")),
    actions: [h("button", { class: "btn ghost", type: "button", onclick: () => close(false) }, "Cancel"),
      h("button", { class: "btn danger", type: "button", onclick: () => close(true) }, icon("trash-2"), `Remove ${fmtBytes(p.size)}`)],
  }));
  if (!ok) return false;
  try { report(await api.post("/api/models/atelier/delete", { groups: [id] })); return true; } catch (e) { errorToast(e); return false; }
}

export async function openAtelierModels(area = null) {
  let groups;
  const load = async () => {
    const all = (await api.get("/api/models/atelier")).groups;
    // A feature that isn't set up is only shown while it has files no other feature on this PC accounts for.
    const used = new Set(all.filter((g) => g.in_use).flatMap((g) => g.files.filter((f) => f.installed).map(keyOf)));
    groups = all.filter((g) => (!area || g.area === area) && g.files.some((f) => f.installed && (g.in_use || !used.has(keyOf(f)))));
  };
  const picked = new Map();                    // "kind|name" -> {kind, name, size, file}
  const keyOf = (f) => `${f.kind}|${f.name}`;
  try { await load(); } catch (e) { return errorToast(e); }

  await dialog(TITLES[area] || "Atelier's downloads", (close) => {
    const list = h("div", { class: "am-list" });
    const total = h("span", { class: "muted num" });
    const del = h("button", { class: "btn danger", type: "button", disabled: true, onclick: () => remove() }, icon("trash-2"), "Remove selected files");
    const refresh = () => {
      const size = [...picked.values()].reduce((a, f) => a + f.size, 0);
      total.textContent = picked.size ? `${plural(picked.size)} selected, ${fmtBytes(size)}` : "Nothing selected";
      del.disabled = !picked.size;
      list.querySelectorAll("input[data-key]").forEach((cb) => { cb.checked = picked.has(cb.dataset.key); });
    };
    const toggle = (f, on) => { if (on) picked.set(keyOf(f), f); else picked.delete(keyOf(f)); };
    const reload = async () => {
      picked.clear();
      try { await load(); } catch (e) { errorToast(e); }
      render();
    };
    const render = () => {
      clear(list);
      if (!groups.length) append(list, h("p", { class: "muted" }, "None of these models are downloaded."));
      groups.forEach((g) => {
        const inst = g.files.filter((f) => f.installed), rest = g.files.length - inst.length;
        append(list, h("div", { class: "am-group" },
          h("div", { class: "am-head" },
            h("strong", {}, g.label), h("span", { class: "num faint" }, fmtBytes(g.installed_size)),
            btn("Remove", async (e) => {
              const el = e.currentTarget; el.disabled = true;
              if (await removeAtelierGroup(g.id)) await reload(); else el.disabled = false;
            }, { cls: "small danger", ico: "trash-2", title: `Remove ${g.label}` })),
          inst.map((f) => h("label", { class: "am-file" },
            h("input", { type: "checkbox", dataset: { key: keyOf(f) }, onchange: (e) => { toggle(f, e.target.checked); refresh(); } }),
            h("span", { class: "am-name" }, f.file,
              f.shared_with.length ? h("small", {}, `Also used by ${f.shared_with.join(", ")}`) : null),
            h("span", { class: "num faint" }, fmtBytes(f.size)))),
          rest ? h("p", { class: "faint am-note" }, `${plural(rest, "more file")} for this feature ${rest === 1 ? "isn't" : "aren't"} downloaded.`) : null));
      });
      refresh();
    };
    const remove = async () => {
      const files = [...picked.values()];
      const shared = files.filter((f) => f.shared_with.length).length;
      const msg = `${plural(files.length)}, ${fmtBytes(files.reduce((a, f) => a + f.size, 0))}. ${BIN}`
        + (shared ? ` ${shared} of them ${shared === 1 ? "is" : "are"} shared with other features, which will need ${shared === 1 ? "it" : "them"} downloaded again.` : "");
      if (!(await confirmDialog("Remove these files?", msg, { confirm: "Remove", danger: true }))) return;
      del.disabled = true;
      try { report(await api.post("/api/models/atelier/delete", { items: files.map((f) => ({ kind: f.kind, name: f.name })) })); }
      catch (e) { errorToast(e); }
      await reload();
    };
    render();
    return {
      body: h("div", {}, h("p", { class: "muted", style: { margin: "0 0 12px", fontSize: "13px" } },
        "Remove takes away everything a feature downloaded, except files another feature still needs. You can also tick single files. Models you added yourself are in the Library."), list),
      actions: [h("div", { style: { marginRight: "auto" } }, total), h("button", { class: "btn ghost", type: "button", onclick: () => close() }, "Close"), del],
    };
  }, { wide: true });
}
