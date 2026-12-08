"""One-time imports from the previous Comfy Companion setup."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .util import read_json, write_json_atomic

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

log = logging.getLogger(__name__)


def run_migrations(app: "App") -> None:
    state_file = app.paths.data / "migrations.json"
    done = set(read_json(state_file, []) or [])

    if "civitai_token" not in done:
        old = app.paths.root.parent / "ComfyCompanion" / "civitai_token.txt"
        if not app.secrets.has("civitai") and old.is_file():
            try:
                token = old.read_text(encoding="utf-8").strip()
                if token:
                    app.secrets.set("civitai", token)
                    log.info("Imported the Civitai API key from Comfy Companion")
            except OSError:
                log.warning("Could not import the old Civitai key", exc_info=True)
        done.add("civitai_token")

    write_json_atomic(state_file, sorted(done))
