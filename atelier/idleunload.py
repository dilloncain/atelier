"""Unload ComfyUI's models from VRAM after a while with nothing to do.

ComfyUI keeps the last models in VRAM so the next generation starts at once, but that
memory stays taken while you game, edit or browse. With "Free VRAM when idle" set, Atelier
asks ComfyUI to unload them (POST /free) once its queue, which includes Krita's work, has
been empty for that many minutes. ComfyUI keeps running; the next job reloads what it needs,
which takes a few seconds more. Nothing is unloaded twice in a row.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .app import App

log = logging.getLogger("atelier.idleunload")
POLL = 15.0


class IdleUnloader:
    def __init__(self, app: "App", clock: Callable[[], float] = time.monotonic) -> None:
        self.app = app
        self.clock = clock
        self.last_busy = clock()
        self.freed = True          # nothing loaded yet when Atelier starts
        self._stop = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._loop, name="idle-unload", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(POLL):
            try:
                self.tick()
            except Exception:
                log.exception("Idle unload check failed")

    def busy(self) -> bool:
        q = self.app.monitor.queue_counts or {}
        return bool(q.get("running") or q.get("pending") or self.app.jobs.active())

    def tick(self) -> bool:
        """One check. Returns True when it unloaded the models."""
        minutes = self.app.settings.current.free_vram_after
        now = self.clock()
        if not self.app.monitor.online:
            self.last_busy, self.freed = now, True     # a fresh ComfyUI has nothing loaded
            return False
        if self.busy():
            self.last_busy, self.freed = now, False
            return False
        if minutes <= 0 or self.freed or now - self.last_busy < minutes * 60:
            return False
        try:
            self.app.comfy.free()
        except Exception as exc:  # ComfyUI went away mid-call; try again next time
            log.info("Couldn't unload models: %s", exc)
            return False
        self.freed = True
        log.info("Unloaded ComfyUI's models after %s idle minutes", minutes)
        msg = f"Freed VRAM: nothing ran for {minutes} minutes, so ComfyUI's models were unloaded."
        self.app.bus.publish("toast", {"message": msg, "level": "info"})
        return True
