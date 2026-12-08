"""HTTP API. Handlers stay thin and delegate to the services on ``App``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..httpd import Router

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App


def build_router(app: "App") -> Router:
    from . import core, describe, gallery, generate, locate, models, update, video

    router = Router()
    for module in (core, generate, models, gallery, describe, locate, update, video):
        module.register(router, app)
    return router
