"""Models that Atelier itself recommends and downloads, grouped by the feature that uses them:
video (Wan 2.2), Image to 3D, the Studio's engines, Materials, Image to prompt (Qwen3.5) and the support
models Atelier's Krita setup fetches.
Models people add themselves (checkpoints, LoRAs from Civitai…) stay in the Library.

Shown in "Atelier's downloads" so people can see what a feature put on disk, and delete it
again without having to remember file names. A file shared by several features (Wan's text
encoder, for example) is listed under each, with a note saying who else uses it.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any

from ..comfy.client import ComfyError
from .library import MODEL_EXTS

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App


MODE_LABELS = {"t2v": "text to video", "i2v": "image to video"}
RELEASE_WAIT = 6.0                 # seconds to keep trying while ComfyUI unloads
NOTES = {"materials:zimage": "If you make pictures with Z-Image Turbo in Create, it uses these files too."}


class RemoveError(Exception):
    """Models can't be removed right now."""


def groups(app: "App") -> list[dict[str, Any]]:
    from ..describe import VLM_DOWNLOADS
    from ..video import FILES, MODELS

    raw: list[tuple[str, str, str, list[tuple[str, str, int]]]] = []   # (id, label, area, [(kind, file, size)])
    for key, m in MODELS.items():
        if m.get("custom"):
            continue                       # your own models aren't Atelier's downloads
        seen: dict[tuple[str, ...], list[str]] = {}
        for mode, needs in m["needs"].items():
            files = tuple(needs + m["fast"].get(mode, []))
            seen.setdefault(files, []).append(mode)
        for files, modes in seen.items():
            label = f"{m['label']}: {' and '.join(MODE_LABELS[x] for x in modes)}"
            raw.append((f"video:{key}:{'+'.join(modes)}", label, "video",
                        [(FILES[k].kind, FILES[k].name, FILES[k].size) for k in files]))
    raw.append(("video:interp", "Video: smoother motion (frame interpolation)", "video",
                [(FILES["rife"].kind, FILES["rife"].name, FILES["rife"].size)]))
    raw.append(("describe:vlm", "Image to prompt and Improve prompt (Qwen3.5)", "describe",
                [("text_encoders", v["file"], v["size"]) for v in VLM_DOWNLOADS]))
    from ..model3d import FILES as FILES_3D, MODELS as MODELS_3D
    for key, m in MODELS_3D.items():
        raw.append((f"model3d:{key}", f"Image to 3D: {m['label']}", "model3d",
                    [(FILES_3D[k].kind, FILES_3D[k].name, FILES_3D[k].size) for k in m["needs"]]))
    from ..engines import ENGINES, FILES as FILES_STUDIO
    for key, eng in ENGINES.items():
        raw.append((f"studio:{key}", f"Studio: {eng.label}", "studio",
                    [(FILES_STUDIO[k].kind, FILES_STUDIO[k].name, FILES_STUDIO[k].size) for k in eng.files]))
    from ..materials import FILES as FILES_MAT, GROUPS as GROUPS_MAT
    for key, grp in GROUPS_MAT.items():
        raw.append((f"materials:{key}", f"Materials: {grp['label']}", "materials",
                    [(FILES_MAT[k].kind, FILES_MAT[k].name, FILES_MAT[k].size) for k in grp["files"]]))
    from ..krita import KIND_FOLDERS, REQUIREMENTS
    raw.append(("krita:support", "Krita AI Diffusion: support models for image generation", "krita",
                [(KIND_FOLDERS.get(r["kind"], r["kind"]), f["path"].rsplit("/", 1)[-1], int(f.get("size") or 0))
                 for r in REQUIREMENTS["resources"] for f in r.get("files") or []
                 if os.path.splitext(f.get("path") or "")[1].lower() in MODEL_EXTS]))   # the Library can't see .patch files

    on_disk: dict[tuple[str, str], Any] = {}
    for kind in {k for _, _, _, fs in raw for k, _, _ in fs}:
        for e in app.library.entries(kind):
            on_disk.setdefault((kind, e.path.name.lower()), e)
    users: dict[tuple[str, str], list[str]] = {}
    for _, label, _, fs in raw:
        for kind, name, _ in fs:
            users.setdefault((kind, name.lower()), []).append(label)

    out = []
    for gid, label, area, fs in raw:
        files = []
        for kind, name, size in fs:
            e = on_disk.get((kind, name.lower()))
            files.append({"kind": kind, "file": name, "name": e.name if e else None, "installed": e is not None,
                          "size": e.size if e else size,
                          "shared_with": [x for x in users[(kind, name.lower())] if x != label]})
        # A feature counts as set up while a file only it uses is here; leftovers it shares with others don't count.
        own = [f for f in files if not f["shared_with"]]
        in_use = any(f["installed"] for f in own) if own else all(f["installed"] for f in files)
        out.append({"id": gid, "label": label, "area": area, "files": files, "in_use": in_use, "note": NOTES.get(gid),
                    "installed_size": sum(f["size"] for f in files if f["installed"])})
    return out


def _own_wan_needs(app: "App", every: list[dict[str, Any]]) -> set[str]:
    """Wan's text encoder and VAEs, when the Library has Wan models Atelier didn't recommend: those need them too."""
    from ..video import FILES
    known = {f["file"].lower() for g in every for f in g["files"]}
    if any(m["file"].lower() not in known for m in app.video.custom_choices()["models"]):
        return {FILES[k].name.lower() for k in ("umt5", "vae21", "vae22")}
    return set()


def plan(app: "App", ids: list[str]) -> dict[str, Any]:
    """What removing these features deletes. Files that another feature you have set up still needs are kept."""
    every = groups(app)
    chosen = [g for g in every if g["id"] in ids]
    others = [g for g in every if g["id"] not in ids and g["in_use"]]
    wan = _own_wan_needs(app, every)
    remove: dict[tuple[str, str], dict[str, Any]] = {}
    keep: dict[tuple[str, str], dict[str, Any]] = {}
    for f in (f for g in chosen for f in g["files"] if f["installed"]):
        key = (f["kind"], f["name"])
        needed = [g["label"] for g in others if any((x["kind"], x["file"]) == (f["kind"], f["file"]) for x in g["files"])]
        if f["file"].lower() in wan:
            needed.append("your own Wan models")
        item = {"kind": f["kind"], "name": f["name"], "file": f["file"], "size": f["size"]}
        if needed:
            keep[key] = {**item, "needed_by": needed}
        else:
            remove[key] = item
    return {"labels": [g["label"] for g in chosen], "notes": [g["note"] for g in chosen if g["note"]],
            "remove": list(remove.values()), "keep": list(keep.values()),
            "size": sum(f["size"] for f in remove.values())}


def remove_groups(app: "App", ids: list[str]) -> dict[str, Any]:
    return delete_many(app, plan(app, ids)["remove"])


def _release(app: "App", names: set[str]) -> bool:
    """Make ComfyUI let go of its models, so Windows can move the files. True when it was asked to."""
    q = app.monitor.queue_counts or {}
    if q.get("running") or q.get("pending") or app.jobs.active():
        raise RemoveError("Something is generating. Wait until it's done or stop it, then remove the models.")
    if any(d.get("filename") in names and d.get("state") in ("queued", "downloading", "verifying")
           for d in app.downloads.list()):
        raise RemoveError("One of these files is being downloaded. Cancel the download first.")
    if not app.monitor.online:
        return False
    try:
        app.comfy.free()
    except ComfyError:
        return False
    return True


def delete_many(app: "App", items: list[Any]) -> dict[str, Any]:
    """Move the given Library models to the Recycle Bin. Only files Atelier recommends are accepted."""
    allowed = {(f["kind"], f["name"]) for g in groups(app) for f in g["files"] if f["installed"]}
    removed, errors = [], []
    files = 0
    freed = _release(app, {os.path.basename(str(i.get("name") or "").replace("\\", "/"))
                           for i in items if isinstance(i, dict)} if isinstance(items, list) else set())
    deadline = time.monotonic() + (RELEASE_WAIT if freed else 0)
    trash = app.comfy_paths().models / ".trash"
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        key = (str(item.get("kind") or ""), str(item.get("name") or ""))
        if key not in allowed:
            errors.append(f"{key[1] or '?'}: not one of Atelier's downloads")
            continue
        while True:
            try:
                removed += app.library.delete(key[0], key[1], trash)
                files += 1
            except FileNotFoundError as exc:
                errors.append(f"{key[1]}: {exc}")
            except OSError as exc:
                if time.monotonic() < deadline:      # ComfyUI unloads a moment after it is asked
                    time.sleep(0.5)
                    continue
                errors.append(f"{key[1]}: {exc}. Stop ComfyUI from the status menu, then try again.")
            break
    if removed:
        app.monitor.invalidate_object_info()
    return {"removed": removed, "files": files, "errors": errors}
