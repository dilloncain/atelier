"""Check for and install Atelier updates from GitHub Releases."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from ..httpd import ApiError, Request, Router
from ..updater import UpdateError

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App


def register(r: Router, app: "App") -> None:
    @r.get("/api/update")
    def status(_req: Request):
        return app.updater.public()

    @r.post("/api/update/check")
    def check(_req: Request):
        try:
            return app.updater.check()
        except UpdateError as exc:
            raise ApiError(502, str(exc), code="update") from exc

    @r.post("/api/update/install")
    def install(_req: Request):
        if app.updater.installing:
            raise ApiError(409, "An update is already being installed")
        result: dict = {}

        def run() -> None:
            try:
                result.update(app.updater.install(restart=True))
            except UpdateError as exc:
                app.bus.publish("update", {**app.updater.public(), "error": str(exc)})
                app.bus.publish("toast", {"message": str(exc), "level": "error"})
            except Exception as exc:  # pragma: no cover - unexpected
                app.bus.publish("toast", {"message": f"Update failed: {exc}", "level": "error"})

        threading.Thread(target=run, name="update-install", daemon=True).start()
        return {"ok": True, "message": "Installing the update…"}
