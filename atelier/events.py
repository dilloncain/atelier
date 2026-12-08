"""In-process publish/subscribe used to push live updates to browsers (SSE)."""

from __future__ import annotations

import json
import queue
import threading
from typing import Any

Event = tuple[str, Any]


class EventBus:
    """Fan-out of ``(type, data)`` events to any number of subscribers.

    *Sticky* events (e.g. ComfyUI status) are remembered and replayed to new
    subscribers so a freshly opened tab immediately shows the current state.
    Slow subscribers never block publishers: their oldest event is dropped.
    """

    def __init__(self, max_queue: int = 1000) -> None:
        self._lock = threading.Lock()
        self._subs: list[queue.Queue[Event]] = []
        self._sticky: dict[str, Any] = {}
        self._max_queue = max_queue

    def subscribe(self) -> queue.Queue[Event]:
        q: queue.Queue[Event] = queue.Queue(maxsize=self._max_queue)
        with self._lock:
            self._subs.append(q)
            sticky = list(self._sticky.items())
        for item in sticky:
            q.put_nowait(item)
        return q

    def unsubscribe(self, q: queue.Queue[Event]) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def publish(self, kind: str, data: Any = None, *, sticky: bool = False) -> None:
        with self._lock:
            if sticky:
                self._sticky[kind] = data
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait((kind, data))
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait((kind, data))
                except (queue.Empty, queue.Full):
                    pass

    def sticky(self, kind: str, default: Any = None) -> Any:
        with self._lock:
            return self._sticky.get(kind, default)

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subs)

    def toast(self, message: str, level: str = "info", **extra: Any) -> None:
        self.publish("toast", {"message": message, "level": level, **extra})


def sse_encode(kind: str, data: Any) -> bytes:
    payload = json.dumps(data, separators=(",", ":"), default=str)
    return f"event: {kind}\ndata: {payload}\n\n".encode("utf-8")
