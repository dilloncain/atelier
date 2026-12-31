"""Gallery and Krita endpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .. import winutil
from ..gallery import MODEL_EXTS
from ..httpd import ApiError, Request, Response, Router

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App


def register(r: Router, app: "App") -> None:
    @r.get("/api/gallery")
    def gallery(req: Request):
        page = app.gallery.query(offset=req.q_int("offset", 0, 0), limit=req.q_int("limit", 60, 1, 200),
                                 q=req.q("q") or "", favorites=req.q_bool("favorites"),
                                 board=req.q("board") or None, model=req.q("model") or None,
                                 kind=req.q("type") if req.q("type") in ("model", "all") else "image")
        for item in page["items"]:
            if item["kind"] == "model":
                item["thumb"] = app.model3d.thumb(item["id"], app.gallery.root / item["id"]) is not None
        return page

    @r.get("/api/gallery/details")
    def details(req: Request):
        try:
            data = app.gallery.details(req.q("id") or "")
        except (FileNotFoundError, ValueError) as exc:
            raise ApiError(404, "Image not found") from exc
        if data["kind"] == "model":
            data["model3d"] = app.model3d.details(data["id"])
        return data

    @r.get("/api/gallery/file")
    def file(req: Request):
        try:
            path = app.gallery.path_for(req.q("id") or "", "all")
        except (FileNotFoundError, ValueError) as exc:
            raise ApiError(404, "Image not found") from exc
        resp = Response.send_file(path, cache="private, no-cache",
                                  download_name=path.name if req.q_bool("download") else None)
        return resp

    @r.get("/api/gallery/thumb")
    def thumb(req: Request):
        item_id = req.q("id") or ""
        try:
            path = app.gallery.path_for(item_id, "all")
        except (FileNotFoundError, ValueError) as exc:
            raise ApiError(404, "Image not found") from exc
        if path.suffix.lower() in MODEL_EXTS:
            path = app.model3d.thumb(item_id, path)
            if path is None:
                raise ApiError(404, "No preview for this 3D model")
        t = app.thumbs.get(path, req.q_int("w", 384, 64, 1024))
        return Response.send_file(t or path, cache="private, no-cache")

    @r.get("/api/gallery/models")
    def models(_req: Request):
        return {"items": app.gallery.models_used()}

    @r.post("/api/gallery/favorite")
    def favorite(req: Request):
        body = req.json_object()
        ids = [str(i) for i in body.get("ids") or ([body["id"]] if body.get("id") else [])]
        app.gallery.set_favorite(ids, bool(body.get("value", True)))
        return {"ok": True}

    @r.post("/api/gallery/delete")
    def delete(req: Request):
        ids = [str(i) for i in req.json_object().get("ids") or []]
        try:
            removed = app.gallery.delete(ids)
            app.model3d.forget(removed)
        except OSError as exc:
            raise ApiError(400, str(exc)) from exc
        app.bus.publish("gallery_removed", {"ids": removed})
        return {"ok": True, "removed": removed}

    @r.post("/api/gallery/reveal")
    def reveal(req: Request):
        try:
            path = app.gallery.path_for(str(req.json_object().get("id") or ""), "all")
        except (FileNotFoundError, ValueError) as exc:
            raise ApiError(404, "Image not found") from exc
        winutil.open_path(path, select=True)
        return {"ok": True}

    @r.post("/api/gallery/source")
    def as_source(req: Request):
        """Use a gallery image as an img2img / upscale source without copying it."""
        item_id = str(req.json_object().get("id") or "")
        try:
            app.gallery.path_for(item_id)
        except (FileNotFoundError, ValueError) as exc:
            raise ApiError(404, "Image not found") from exc
        details = app.gallery.details(item_id)
        return {"name": f"{item_id} [output]", "width": details.get("width"), "height": details.get("height")}

    @r.get("/api/gallery/boards")
    def boards(_req: Request):
        return {"items": app.gallery.boards()}

    @r.post("/api/gallery/boards")
    def board_create(req: Request):
        try:
            return app.gallery.create_board(str(req.json_object().get("name") or ""))
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc

    @r.post("/api/gallery/boards/{board_id}")
    def board_update(req: Request):
        body = req.json_object()
        bid = req.params["board_id"]
        try:
            if body.get("delete"):
                app.gallery.delete_board(bid)
            elif "name" in body:
                app.gallery.rename_board(bid, str(body["name"]))
            if body.get("add") or body.get("remove"):
                app.gallery.board_add(bid, [str(i) for i in body.get("add") or body.get("remove")],
                                      remove=bool(body.get("remove")))
        except KeyError as exc:
            raise ApiError(404, "No such board") from exc
        return {"ok": True, "items": app.gallery.boards()}

    # -- Krita -------------------------------------------------------------------------
    @r.get("/api/krita")
    def krita(_req: Request):
        return app.krita.status()

    @r.post("/api/krita/fix")
    def krita_fix(req: Request):
        body = req.json_object()
        try:
            return app.krita.fix(str(body.get("action") or ""), body.get("arch"))
        except (RuntimeError, ValueError, OSError) as exc:
            raise ApiError(400, str(exc)) from exc

    @r.post("/api/krita/open")
    def krita_open(req: Request):
        item_id = req.json_object().get("id")
        files = []
        if item_id:
            try:
                files.append(app.gallery.path_for(str(item_id)))
            except (FileNotFoundError, ValueError) as exc:
                raise ApiError(404, "Image not found") from exc
        try:
            return app.krita.launch(files)
        except (FileNotFoundError, OSError) as exc:
            raise ApiError(400, str(exc)) from exc
