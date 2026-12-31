"""Health, live events, settings, ComfyUI control, Doctor and system actions."""

from __future__ import annotations

import queue
import sys
import threading
from typing import TYPE_CHECKING

from .. import __version__, winutil
from ..comfy.client import ComfyError
from ..comfy.process import SupervisorError
from ..config import RESTART_REQUIRED, public_settings
from ..events import sse_encode
from ..httpd import ApiError, Request, Response, Router
from ..models.netutil import NetError, get_json

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App

SECRET_NAMES = {"civitai": "Civitai", "huggingface": "Hugging Face", "fal": "fal.ai (cloud video)"}


def register(r: Router, app: "App") -> None:
    @r.get("/api/health")
    def health(_req: Request):
        return {"app": "atelier", "version": __version__, "pid": __import__("os").getpid()}

    @r.get("/api/state")
    def state(_req: Request):
        return snapshot(app)

    @r.get("/api/events")
    def events(_req: Request):
        def run(write):
            q = app.bus.subscribe()
            try:
                write(b"retry: 2000\n\n")
                write(sse_encode("hello", snapshot(app)))
                while not app.stopping.is_set():
                    try:
                        kind, data = q.get(timeout=15)
                    except queue.Empty:
                        write(b": keep-alive\n\n")
                        continue
                    write(sse_encode(kind, data))
            finally:
                app.bus.unsubscribe(q)
        return Response.event_stream(run)

    # -- settings ---------------------------------------------------------------
    @r.get("/api/settings")
    def get_settings(_req: Request):
        return settings_payload(app)

    @r.post("/api/settings")
    def post_settings(req: Request):
        changes = req.json_object()
        _, changed, errors = app.settings.update(changes)
        payload = settings_payload(app)
        payload.update(changed=sorted(changed), errors=errors,
                       restart_required=bool(changed & RESTART_REQUIRED))
        return payload

    @r.post("/api/settings/secret")
    def post_secret(req: Request):
        body = req.json_object()
        name = str(body.get("name") or "")
        if name not in SECRET_NAMES:
            raise ApiError(400, "Unknown key")
        value = str(body.get("value") or "").strip()
        app.secrets.set(name, value or None)
        note = "Removed." if not value else "Saved."
        if value and name == "civitai":
            try:
                get_json("https://civitai.com/api/v1/models?limit=1", token=value, timeout=20)
                note = "Saved and verified with Civitai."
            except NetError as exc:
                note = f"Saved, but Civitai said: {exc.message}"
        return {"ok": True, "note": note, "secrets": secrets_payload(app)}

    @r.get("/api/ui-state")
    def get_ui_state(_req: Request):
        return app.ui_state()

    @r.post("/api/ui-state")
    def post_ui_state(req: Request):
        body = req.json_object()
        key = str(body.get("key") or "")
        if not key or len(key) > 64:
            raise ApiError(400, "Invalid key")
        app.set_ui_state(key, body.get("value"))
        return {"ok": True}

    # -- ComfyUI control --------------------------------------------------------------
    @r.post("/api/comfy/start")
    def comfy_start(_req: Request):
        try:
            return app.supervisor.start()
        except SupervisorError as exc:
            raise ApiError(400, str(exc)) from exc

    @r.post("/api/comfy/stop")
    def comfy_stop(req: Request):
        force = bool(req.json_object().get("force"))
        try:
            return app.supervisor.stop(force_external=force)
        except SupervisorError as exc:
            raise ApiError(409 if "confirm" in str(exc) else 400, str(exc), code="confirm_external") from exc

    @r.post("/api/comfy/restart")
    def comfy_restart(req: Request):
        force = bool(req.json_object().get("force"))

        def work():
            try:
                app.supervisor.restart(force_external=force)
            except SupervisorError as exc:
                app.bus.toast(str(exc), "error")
        if app.supervisor.state == "external" and not force:
            raise ApiError(409, "ComfyUI was started outside Atelier. Confirm to restart it under Atelier.",
                           code="confirm_external")
        threading.Thread(target=work, name="comfy-restart", daemon=True).start()
        return {"ok": True}

    @r.post("/api/comfy/free")
    def comfy_free(_req: Request):
        try:
            app.comfy.free()
        except ComfyError as exc:
            raise ApiError(503, exc.message) from exc
        return {"ok": True, "message": "Models unloaded and VRAM released."}

    @r.get("/api/comfy/log")
    def comfy_log(req: Request):
        return app.supervisor.log_tail(req.q_int("lines", 300, 10, 5000))

    @r.get("/api/comfy/info")
    def comfy_info(_req: Request):
        return {"status": app.monitor.status(), "supervisor": app.supervisor.info(),
                "revision": app.doctor.comfy_revision(), "command": app.supervisor.build_command(),
                "paths": {"root": str(app.comfy_paths().root), "python": str(app.comfy_paths().python)}}

    # -- doctor ---------------------------------------------------------------------
    @r.get("/api/doctor")
    def doctor(_req: Request):
        return {"checks": app.doctor.run()}

    @r.post("/api/doctor/fix")
    def doctor_fix(req: Request):
        action = str(req.json_object().get("action") or "")
        try:
            return app.doctor.fix(action)
        except (ValueError, OSError) as exc:
            raise ApiError(400, str(exc)) from exc

    # -- system ---------------------------------------------------------------------
    @r.post("/api/system/open")
    def system_open(req: Request):
        target = str(req.json_object().get("target") or "")
        cp = app.comfy_paths()
        places = {"output": cp.output, "models": cp.models, "input": cp.input, "comfy": cp.root,
                  "logs": app.paths.logs, "atelier": app.paths.root, "data": app.paths.data,
                  "wildcards": app.wildcards_dir}
        path = places.get(target)
        if path is None:
            raise ApiError(400, "Unknown folder")
        path.mkdir(parents=True, exist_ok=True)
        winutil.open_path(path)
        return {"ok": True}

    @r.post("/api/system/shortcut")
    def system_shortcut(_req: Request):
        root = app.paths.root
        try:
            lnk = winutil.create_shortcut(root / "Atelier.bat", "", root, root / "web" / "img" / "atelier.ico")
        except OSError as exc:
            raise ApiError(400, str(exc)) from exc
        return {"ok": True, "message": f"Created {lnk.name} on your desktop."}

    @r.post("/api/system/quit")
    def system_quit(_req: Request):
        app.request_shutdown()
        return {"ok": True, "message": "Atelier is closing."}


def secrets_payload(app: "App") -> dict:
    return {name: {"label": label, "set": app.secrets.has(name), "masked": app.secrets.masked(name)}
            for name, label in SECRET_NAMES.items()}


def settings_payload(app: "App") -> dict:
    cp = app.comfy_paths()
    return {
        "settings": public_settings(app.settings.current),
        "secrets": secrets_payload(app),
        "resolved": {"comfy_dir": str(cp.root), "comfy_python": str(cp.python),
                     "comfy_found": cp.exists, "krita_exe": str(app.krita.exe() or "")},
        "port": app.port,
    }


def _recent_jobs(app: "App") -> list[dict]:
    """The latest jobs plus every waiting one: a page that reconnects must not lose track of a long queue."""
    recent = app.jobs.list(30)
    seen = {j.id for j in recent}
    return [j.public() for j in recent + [j for j in app.jobs.active()[::-1] if j.id not in seen]]


def snapshot(app: "App") -> dict:
    return {
        "app": {"version": __version__, "port": app.port, "started": app.started_at,
                "python": sys.version.split()[0], "platform": sys.platform},
        "comfy": app.monitor.status(),
        "supervisor": app.supervisor.info(),
        "queue": app.monitor.queue_counts,
        "jobs": _recent_jobs(app),
        "downloads": app.downloads.list()[:30],
        "counts": app.library.counts(),
        "secrets": {k: v["set"] for k, v in secrets_payload(app).items()},
        "settings": {"blur_nsfw": app.settings.current.blur_nsfw,
                     "preview_method": app.settings.current.preview_method,
                     "allow_pickle_downloads": app.settings.current.allow_pickle_downloads},
    }
