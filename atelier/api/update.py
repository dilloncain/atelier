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
        return _run(app.updater.install, "Update failed", "Installing the update…")

    @r.post("/api/update/restore")
    def restore(_req: Request):
        return _run(app.updater.restore, "Going back failed", "Restoring the previous version…")

    def _run(action, failed: str, message: str) -> dict:
        if app.updater.installing:
            raise ApiError(409, "An update is already being installed")

        def run() -> None:
            try:
                action(restart=True)
            except UpdateError as exc:
                app.bus.publish("update", {**app.updater.public(), "error": str(exc)})
                app.bus.publish("toast", {"message": str(exc), "level": "error"})
            except Exception as exc:  # pragma: no cover - unexpected
                app.bus.publish("toast", {"message": f"{failed}: {exc}", "level": "error"})

        threading.Thread(target=run, name="update-install", daemon=True).start()
        return {"ok": True, "message": message}
