"""Materials page routes: Comfy Tatami PBR materials, painted textures, seam repair, exports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from ..httpd import ApiError, Request, Response, Router
from ..materials import MaterialError

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App


def _call(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except MaterialError as exc:
        status = {"comfy_offline": 503, "busy": 409, "setup": 409, "missing": 404}.get(exc.code, 400)
        raise ApiError(status, exc.message, code=exc.code) from exc
    except ValueError as exc:
        raise ApiError(400, str(exc)) from exc


def register(r: Router, app: "App") -> None:
    m = lambda: app.materials  # noqa: E731

    @r.get("/api/materials/status")
    def status(_req: Request):
        return m().status()

    @r.post("/api/materials/download")
    def download(req: Request):
        return {"jobs": _call(lambda: m().download(str(req.json_object().get("group") or "")))}

    @r.post("/api/materials/open")
    def open_source(req: Request):
        return _call(lambda: m().open(req.json_object()))

    @r.post("/api/materials/texture")
    def texture(req: Request):
        return _call(lambda: m().start_texture(req.json_object()))

    @r.post("/api/materials/heal")
    def heal(req: Request):
        return _call(lambda: m().start_heal(req.json_object()))

    @r.post("/api/materials/variations")
    def variations(req: Request):
        return _call(lambda: m().start_variations(req.json_object()))

    @r.post("/api/materials/make")
    def make(req: Request):
        return _call(lambda: m().start_material(req.json_object()))

    @r.get("/api/materials/item/{mid}")
    def item(req: Request):
        return _call(lambda: m().get(req.params["mid"]))

    @r.post("/api/materials/export")
    def export(req: Request):
        return _call(lambda: m().export(req.json_object()))

    @r.post("/api/materials/metal")
    def metal(req: Request):
        return _call(lambda: m().metal_mask(req.json_object()))

    @r.post("/api/materials/copy")
    def copy(req: Request):
        return _call(lambda: m().copy_to(req.json_object()))

    @r.post("/api/materials/blender")
    def blender(req: Request):
        return _call(lambda: m().open_blender(req.json_object()))

    @r.post("/api/materials/forget")
    def forget(req: Request):
        return _call(lambda: m().forget(str(req.json_object().get("id") or "")))

    @r.get("/api/materials/file")
    def file(req: Request):
        try:
            path = m().file_for(req.q("t") or "")
        except FileNotFoundError as exc:
            raise ApiError(404, "File not found") from exc
        w = req.q_int("w", 0, 0, 2048)
        if w and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            path = app.thumbs.get(path, w) or path
        mime = {".md": "text/markdown; charset=utf-8", ".py": "text/plain; charset=utf-8",
                ".mat": "text/plain; charset=utf-8"}.get(path.suffix.lower())
        return Response.send_file(path, mime, cache="private, no-cache",
                                  download_name=path.name if req.q_bool("download") else None)

    @r.post("/api/materials/reveal")
    def reveal(req: Request):
        from .. import winutil
        try:
            path = m().file_for(str(req.json_object().get("token") or ""))
        except FileNotFoundError as exc:
            raise ApiError(404, "That file isn't there any more") from exc
        winutil.open_path(path, select=True)
        return {"ok": True}
