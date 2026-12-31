"""Find ComfyUI installs and link model folders from other apps."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .. import locate
from ..httpd import ApiError, Request, Router

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App


def register(r: Router, app: "App") -> None:
    @r.post("/api/locate/comfyui")
    def find_comfy(_req: Request):
        current = app.comfy_paths().root
        items = locate.find_comfyui(extra=[current, app.paths.root, app.paths.root.parent])
        for it in items:
            it["current"] = Path(it["path"]) == current.resolve() if current.exists() else False
        return {"items": items}

    @r.post("/api/locate/check")
    def check(req: Request):
        """Accept a pasted folder *or file* path (main.py, run_nvidia_gpu.bat, python.exe, a model file...)."""
        raw = str(req.json_object().get("path") or "").strip().strip('"').strip("'").strip()
        if not raw:
            raise ApiError(400, "Paste a folder or file path")
        found = locate.comfy_from_path(Path(raw))
        if found:
            return {"ok": True, "path": str(found), "version": locate.comfy_version(found),
                    "python": locate.comfy_python(found)}
        if not Path(raw).exists():
            return {"ok": False, "message": "That path doesn't exist. Check it, or use Explorer's “Copy as path”."}
        return {"ok": False,
                "message": "No ComfyUI found at or around that path (looking for main.py, comfy\\ and folder_paths.py)."}

    @r.post("/api/locate/models")
    def find_models(_req: Request):
        root = app.comfy_paths().root
        linked = {str(Path(p)).lower() for paths in locate.extra_dirs(root).values() for p in paths}
        items = locate.find_model_folders(exclude=root if root.exists() else None)
        for it in items:
            it["linked"] = bool(it["folders"]) and all(
                str(Path(p)).lower() in linked for ps in it["folders"].values() for p in ps)
        return {"items": items}

    @r.get("/api/locate/linked")
    def linked(_req: Request):
        root = app.comfy_paths().root
        out = []
        for name, sec in locate.read_extra_paths(root).items():
            folders = {k: (v if isinstance(v, list) else [v]) for k, v in sec.items() if k not in ("is_default",)}
            out.append({"name": name, "folders": folders, "atelier": name.startswith("atelier_")})
        return {"items": out, "file": str(root / "extra_model_paths.yaml")}

    @r.post("/api/locate/link")
    def link(req: Request):
        body = req.json_object()
        folders = body.get("folders") or {}
        if not isinstance(folders, dict) or not folders:
            raise ApiError(400, "Nothing to link")
        clean = {}
        for kind, paths in folders.items():
            if kind not in locate.LAYOUTS["comfyui"]["map"] and kind not in ("hypernetworks",):
                continue
            ok = [str(Path(p)) for p in (paths or []) if Path(str(p)).is_dir()]
            if ok:
                clean[kind] = ok
        if not clean:
            raise ApiError(400, "None of those folders exist any more")
        root = app.comfy_paths().root
        if not root.exists():
            raise ApiError(409, "Set your ComfyUI folder first")
        try:
            path = locate.link_folders(root, str(body.get("name") or "models"), clean)
        except OSError as exc:
            raise ApiError(409, f"Couldn't update extra_model_paths.yaml: {exc}") from exc
        app.library.invalidate()
        app.bus.publish("models_changed", {"kind": "*"})
        return {"ok": True, "file": str(path), "restart_comfy": app.monitor.online,
                "message": "Linked. Atelier sees them now; restart ComfyUI so it (and Krita) can use them too."}

    @r.post("/api/locate/unlink")
    def unlink(req: Request):
        name = str(req.json_object().get("name") or "")
        if not name.startswith("atelier_"):
            raise ApiError(400, "Only folders Atelier linked can be removed here")
        locate.unlink_section(app.comfy_paths().root, name)
        app.library.invalidate()
        app.bus.publish("models_changed", {"kind": "*"})
        return {"ok": True, "message": "Unlinked. The files themselves weren't touched."}
