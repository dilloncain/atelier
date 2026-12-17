"""The Studio: characters, episodes, shots, takes, music and export."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from ..comfy.client import ComfyError
from ..httpd import ApiError, Request, Response, Router
from ..studio import StudioError

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App

MAX_MEDIA_BODY = 512 * 1024 * 1024
MEDIA_TYPES = {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime", ".mkv": "video/x-matroska",
               ".mp3": "audio/mpeg", ".wav": "audio/wav", ".flac": "audio/flac", ".ogg": "audio/ogg",
               ".m4a": "audio/mp4", ".opus": "audio/ogg", ".png": "image/png", ".jpg": "image/jpeg",
               ".jpeg": "image/jpeg", ".webp": "image/webp"}


def _call(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except StudioError as exc:
        status = {"setup": 409, "comfy_offline": 503, "missing": 404, "confirm": 409, "key": 400}.get(exc.code, 400)
        raise ApiError(status, exc.message, code=exc.code) from exc
    except ComfyError as exc:
        raise ApiError(503 if exc.offline else 400, exc.message, code="comfy_error") from exc
    except FileNotFoundError as exc:
        raise ApiError(404, f"File not found: {exc}") from exc


def register(r: Router, app: "App") -> None:
    st = lambda: app.studio  # noqa: E731

    @r.get("/api/studio/status")
    def status(_req: Request):
        return st().status()

    @r.post("/api/studio/download")
    def download(req: Request):
        return {"jobs": _call(lambda: st().download(str(req.json_object().get("engine") or "")))}

    @r.post("/api/studio/upload", max_body=MAX_MEDIA_BODY)
    def upload(req: Request):
        return _call(lambda: st().save_upload(req.q("name") or "file", req.body or b""))

    @r.get("/api/studio/media")
    def media(req: Request):
        path = _call(lambda: st().resolve(req.q("ref") or ""))
        return Response.send_file(path, MEDIA_TYPES.get(path.suffix.lower()), cache="private, max-age=3600",
                                  download_name=path.name if req.q_bool("download") else None)

    # ---- characters
    @r.get("/api/studio/characters")
    def characters(_req: Request):
        return {"items": st().characters()}

    @r.post("/api/studio/characters")
    def character_save(req: Request):
        return _call(lambda: st().save_character(req.json_object()))

    @r.post("/api/studio/characters/delete")
    def character_delete(req: Request):
        _call(lambda: st().delete_character(str(req.json_object().get("id") or "")))
        return {"ok": True}

    # ---- episodes
    @r.get("/api/studio/episodes")
    def episodes(_req: Request):
        return {"items": st().episodes()}

    @r.post("/api/studio/episodes")
    def episode_create(req: Request):
        return _call(lambda: st().create_episode(req.json_object()))

    @r.get("/api/studio/episodes/{eid}")
    def episode_get(req: Request):
        return _call(lambda: st().episode(req.params["eid"]))

    @r.post("/api/studio/episodes/{eid}")
    def episode_update(req: Request):
        return _call(lambda: st().update_episode(req.params["eid"], req.json_object()))

    @r.post("/api/studio/episodes/{eid}/delete")
    def episode_delete(req: Request):
        _call(lambda: st().delete_episode(req.params["eid"]))
        return {"ok": True}

    @r.post("/api/studio/episodes/{eid}/shots")
    def shot_add(req: Request):
        return _call(lambda: st().add_shot(req.params["eid"], req.json_object()))

    @r.post("/api/studio/episodes/{eid}/music")
    def music(req: Request):
        return _call(lambda: st().music(req.params["eid"], req.json_object()))

    @r.post("/api/studio/episodes/{eid}/export")
    def export(req: Request):
        return _call(lambda: st().export(req.params["eid"], req.json_object()))

    # ---- shots
    @r.post("/api/studio/shots/{sid}")
    def shot_update(req: Request):
        return _call(lambda: st().update_shot(req.params["sid"], req.json_object()))

    @r.post("/api/studio/shots/{sid}/delete")
    def shot_delete(req: Request):
        _call(lambda: st().delete_shot(req.params["sid"]))
        return {"ok": True}

    @r.post("/api/studio/shots/{sid}/film")
    def shot_film(req: Request):
        return _call(lambda: st().film(req.params["sid"], req.json_object()))

    @r.get("/api/studio/shots/{sid}/quote")
    def shot_quote(req: Request):
        return _call(lambda: st().cloud_quote(req.params["sid"]))

    @r.post("/api/studio/shots/{sid}/finish")
    def shot_finish(req: Request):
        return _call(lambda: st().finish(req.params["sid"], str(req.json_object().get("take") or "")))

    @r.post("/api/studio/shots/{sid}/upscale")
    def shot_upscale(req: Request):
        body = req.json_object()
        return _call(lambda: st().upscale(req.params["sid"], str(body.get("take") or ""), body.get("scale", 2.0)))

    @r.post("/api/studio/shots/{sid}/compose")
    def shot_compose(req: Request):
        return _call(lambda: st().compose(req.params["sid"], req.json_object()))

    @r.post("/api/studio/shots/{sid}/frame")
    def shot_frame(req: Request):
        body = req.json_object()
        return _call(lambda: st().grab_frame(req.params["sid"], str(body.get("take") or ""), str(body.get("at") or "last")))

    @r.post("/api/studio/shots/{sid}/cancel")
    def shot_cancel(req: Request):
        return _call(lambda: st().cancel(req.params["sid"]))

    @r.post("/api/studio/shots/{sid}/takes/delete")
    def take_delete(req: Request):
        _call(lambda: st().delete_take(req.params["sid"], str(req.json_object().get("take") or "")))
        return {"ok": True}
