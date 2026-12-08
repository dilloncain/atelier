"""Optionally quit Atelier (and the ComfyUI it started) once every Atelier window is closed.

Each open Atelier window or tab holds a live-events connection. When the
"Quit when the window is closed" setting is on and the last connection has
been gone for a short grace period (long enough to survive a page reload),
Atelier shuts down. It waits instead while something still needs it: a
generation or download in progress, or Krita running (Krita talks to
ComfyUI directly).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .app import App

log = logging.getLogger("atelier.closewatch")

GRACE = 20.0   # seconds with no window open before quitting
POLL = 2.0


class CloseWatcher:
    def __init__(self, app: "App", clock: Callable[[], float] = time.monotonic) -> None:
        self.app = app
        self.clock = clock
        self.seen_window = False
        self.empty_since: float | None = None
        self.waiting_reason = ""
        self.triggered = False
        self._stop = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._loop, name="close-watch", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(POLL):
            try:
                if self.tick():
                    return
            except Exception:
                log.exception("Close watcher failed")

    def busy_reason(self) -> str:
        app = self.app
        try:
            if app.jobs.active():
                return "a generation is running"
            if any(d.get("state") in ("queued", "downloading", "verifying") for d in app.downloads.list()):
                return "a download is running"
            if app.krita.running():
                return "Krita is open"
        except Exception:
            log.exception("Couldn't check whether Atelier is busy")
            return "couldn't check"
        return ""

    def tick(self) -> bool:
        """One check. Returns True once it has asked Atelier to quit."""
        if self.triggered:
            return True
        if not self.app.settings.current.quit_when_closed:
            self.empty_since = None
            return False
        if self.app.bus.subscriber_count > 0:
            self.seen_window = True
            self.empty_since = None
            self.waiting_reason = ""
            return False
        if not self.seen_window:
            return False  # never opened a window (e.g. "Do nothing" on start): keep running
        now = self.clock()
        if self.empty_since is None:
            self.empty_since = now
            return False
        if now - self.empty_since < GRACE:
            return False
        reason = self.busy_reason()
        if reason:
            if reason != self.waiting_reason:
                log.info("All windows closed; waiting to quit because %s", reason)
                self.waiting_reason = reason
            return False
        log.info("All Atelier windows closed; quitting")
        self.triggered = True
        self.app.stop_comfy_on_exit = True
        self.app.request_shutdown()
        return True
