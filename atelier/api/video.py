"""Text to video and image to video."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..comfy.client import ComfyError
from ..httpd import ApiError, Request, Response, Router
from ..video import VideoError

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App


def _err(exc: VideoError) -> ApiError:
    return ApiError({"setup": 409, "comfy_offline": 503}.get(exc.code, 400), exc.message, code=exc.code)


def register(r: Router, app: "App") -> None:
    @r.get("/api/video/status")
    def status(_req: Request):
        return app.video.status()

    @r.get("/api/addons/gguf")
    def gguf_status(_req: Request):
        return app.addons.gguf_status()

    @r.post("/api/addons/gguf/install")
    def gguf_install(_req: Request):
        from ..addons import AddonError
        try:
            return app.addons.install_gguf()
        except AddonError as exc:
            raise ApiError(400, str(exc)) from exc

    @r.post("/api/video/download")
    def download(req: Request):
        body = req.json_object()
        try:
            return {"jobs": app.video.download(str(body.get("model") or ""), str(body.get("mode") or ""),
                                               bool(body.get("fast", True)), str(body.get("extra") or ""))}
        except VideoError as exc:
            raise _err(exc) from exc
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc

    @r.post("/api/video/generate")
    def generate(req: Request):
        try:
            return app.video.generate(req.json_object())
        except VideoError as exc:
            raise _err(exc) from exc
        except ComfyError as exc:
            raise ApiError(503 if exc.offline else 400, exc.message, code="comfy_error") from exc

    @r.get("/api/video/list")
    def listing(req: Request):
        return {"items": app.video.list(req.q_int("limit", 80, 1, 500))}

    @r.get("/api/video/file")
    def file(req: Request):
        try:
            path = app.video.path_for(req.q("id") or "")
        except (FileNotFoundError, ValueError) as exc:
            raise ApiError(404, "Video not found") from exc
        return Response.send_file(path, cache="private, no-cache",
                                  download_name=path.name if req.q_bool("download") else None)

    @r.post("/api/video/delete")
    def delete(req: Request):
        try:
            app.video.delete(str(req.json_object().get("id") or ""))
        except (FileNotFoundError, ValueError) as exc:
            raise ApiError(404, "Video not found") from exc
        return {"ok": True}
