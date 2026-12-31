"""Image to 3D."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..comfy.client import ComfyError
from ..httpd import ApiError, Request, Router
from ..model3d import Model3DError

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App


def _err(exc: Model3DError) -> ApiError:
    return ApiError({"setup": 409, "comfy_offline": 503}.get(exc.code, 400), exc.message, code=exc.code)


def register(r: Router, app: "App") -> None:
    @r.get("/api/model3d/status")
    def status(_req: Request):
        return app.model3d.status()

    @r.post("/api/model3d/download")
    def download(req: Request):
        try:
            return {"jobs": app.model3d.download(str(req.json_object().get("model") or ""))}
        except Model3DError as exc:
            raise _err(exc) from exc
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc

    @r.post("/api/model3d/generate")
    def generate(req: Request):
        try:
            return app.model3d.generate(req.json_object())
        except Model3DError as exc:
            raise _err(exc) from exc
        except ComfyError as exc:
            raise ApiError(503 if exc.offline else 400, exc.message, code="comfy_error") from exc

    @r.post("/api/model3d/blender")
    def blender(req: Request):
        """Open a 3D model from the output folder in Blender."""
        try:
            path = app.gallery.path_for(str(req.json_object().get("id") or ""), "model")
        except (FileNotFoundError, ValueError) as exc:
            raise ApiError(404, "3D model not found") from exc
        try:
            return app.model3d.open_blender(path)
        except Model3DError as exc:
            raise _err(exc) from exc
        except OSError as exc:
            raise ApiError(400, f"Blender didn't start: {exc}") from exc
