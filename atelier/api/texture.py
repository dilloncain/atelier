"""Texture page routes: open an atlas, show its tile grid, run a pass or a seed check, serve the pictures."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..httpd import ApiError, Request, Response, Router
from ..texture import TextureError

if TYPE_CHECKING:
    from ..app import App


def register(r: Router, app: "App") -> None:
    def call(fn, *args):
        try:
            return fn(*args)
        except TextureError as exc:
            raise ApiError(503 if exc.code == "comfy_offline" else 409 if exc.code == "busy" else 400,
                           exc.message, code=exc.code) from exc

    @r.get("/api/texture/status")
    def status(_req: Request):
        return app.texture.status()

    @r.post("/api/texture/open")
    def open_atlas(req: Request):
        return call(app.texture.open, req.json_object())

    @r.post("/api/texture/grid")
    def grid(req: Request):
        b = req.json_object()
        try:
            tile, overlap, cover = int(b.get("tile", 1024)), int(b.get("overlap", 256)), float(b.get("min_cover", 0.02))
        except (TypeError, ValueError) as exc:
            raise ApiError(400, "Tile size, overlap and cover must be numbers") from exc
        tile = max(256, min(tile, 2048)) // 64 * 64
        return call(app.texture.grid, str(b.get("source") or ""), tile, max(0, min(overlap, tile // 2)) // 8 * 8,
                    max(0.0, min(cover, 1.0)))

    @r.post("/api/texture/run")
    def run(req: Request):
        return call(app.texture.start_pass, req.json_object())

    @r.post("/api/texture/seeds")
    def seeds(req: Request):
        return call(app.texture.start_seed_check, req.json_object())

    @r.post("/api/texture/mask/make")
    def mask_make(req: Request):
        return call(app.texture.make_mask, req.json_object())

    @r.post("/api/texture/mask/save")
    def mask_save(req: Request):
        return call(app.texture.save_mask, req.json_object())

    @r.post("/api/texture/maps")
    def maps(req: Request):
        return call(app.texture.maps, req.json_object())

    @r.post("/api/texture/pack")
    def pack(req: Request):
        return call(app.texture.pack, req.json_object())

    @r.post("/api/texture/seam")
    def seam(req: Request):
        return call(app.texture.seam, req.json_object())

    @r.post("/api/texture/cancel")
    def cancel(_req: Request):
        return app.texture.cancel()

    @r.post("/api/texture/reveal")
    def reveal(req: Request):
        from .. import winutil
        try:
            path = app.texture.file_for(str(req.json_object().get("token") or ""))
        except FileNotFoundError as exc:
            raise ApiError(404, "That file isn't there any more") from exc
        winutil.open_path(path, select=True)
        return {"ok": True}

    @r.get("/api/texture/image")
    def image(req: Request):
        try:
            path = app.texture.file_for(req.q("t") or "")
        except FileNotFoundError as exc:
            raise ApiError(404, "Image not found") from exc
        w = req.q_int("w", 0, 0, 2048)
        if w:
            path = app.thumbs.get(path, w) or path
        return Response.send_file(path, cache="private, no-cache")
