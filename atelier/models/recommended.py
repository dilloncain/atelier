"""Models that Atelier itself recommends and downloads, grouped by the feature that uses them:
video (Wan 2.2), Image to prompt (Qwen3.5) and the support models Atelier's Krita setup fetches.
Models people add themselves (checkpoints, LoRAs from Civitai…) stay in the Library.

Shown in "Atelier's downloads" so people can see what a feature put on disk, and delete it
again without having to remember file names. A file shared by several features (Wan's text
encoder, for example) is listed under each, with a note saying who else uses it.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from .library import MODEL_EXTS

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App


MODE_LABELS = {"t2v": "text to video", "i2v": "image to video"}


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
        out.append({"id": gid, "label": label, "area": area, "files": files,
                    "installed_size": sum(f["size"] for f in files if f["installed"])})
    return out


def delete_many(app: "App", items: list[Any]) -> dict[str, Any]:
    """Move the given Library models to the Recycle Bin. Only files Atelier recommends are accepted."""
    allowed = {(f["kind"], f["name"]) for g in groups(app) for f in g["files"] if f["installed"]}
    removed, errors = [], []
    trash = app.comfy_paths().models / ".trash"
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        key = (str(item.get("kind") or ""), str(item.get("name") or ""))
        if key not in allowed:
            errors.append(f"{key[1] or '?'}: not one of Atelier's downloads")
            continue
        try:
            removed += app.library.delete(key[0], key[1], trash)
        except (FileNotFoundError, OSError) as exc:
            errors.append(f"{key[1]}: {exc}")
    if removed:
        app.monitor.invalidate_object_info()
    return {"removed": removed, "errors": errors}
