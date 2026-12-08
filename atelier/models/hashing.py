"""SHA-256 index of model files.

Hashes are what make duplicate detection exact (Civitai publishes the SHA-256
of every file) and let Atelier identify an unknown model on Civitai. Results
are cached by path + size + mtime so each file is only ever read once.
"""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from ..events import EventBus
from ..util import Debouncer, read_json, write_json_atomic

log = logging.getLogger(__name__)
CHUNK = 8 * 1024 * 1024


def file_sha256(path: Path, progress: Callable[[int, int], None] | None = None,
                should_pause: Callable[[], bool] | None = None, cancel: threading.Event | None = None) -> str:
    size = path.stat().st_size
    h = hashlib.sha256()
    done = 0
    last = 0.0
    with open(path, "rb") as fh:
        while True:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("hashing cancelled")
            while should_pause is not None and should_pause():
                time.sleep(0.5)
            chunk = fh.read(CHUNK)
            if not chunk:
                break
            h.update(chunk)
            done += len(chunk)
            now = time.monotonic()
            if progress and now - last > 0.25:
                last = now
                progress(done, size)
    if progress:
        progress(size, size)
    return h.hexdigest()


class HashIndex:
    def __init__(self, cache_file: Path, bus: EventBus | None = None,
                 busy: Callable[[], bool] | None = None) -> None:
        self.cache_file = cache_file
        self.bus = bus
        self._busy = busy or (lambda: False)
        self._lock = threading.Lock()
        raw = read_json(cache_file, {}) or {}
        self._entries: dict[str, dict] = raw if isinstance(raw, dict) else {}
        self._save = Debouncer(self._flush, 2.0)
        self._queue: "queue.PriorityQueue[tuple[int, float, str]]" = queue.PriorityQueue()
        self._queued: set[str] = set()
        self._worker: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.current: dict | None = None
        self._waiters: dict[str, list[threading.Event]] = {}

    @staticmethod
    def _key(path: Path) -> str:
        return os.path.normcase(str(Path(path).resolve()))

    # -- cache ------------------------------------------------------------------
    def get(self, path: Path) -> str | None:
        try:
            st = Path(path).stat()
        except OSError:
            return None
        with self._lock:
            e = self._entries.get(self._key(path))
        if e and e.get("size") == st.st_size and e.get("mtime_ns") == st.st_mtime_ns:
            return e.get("sha256")
        return None

    def put(self, path: Path, sha256: str) -> None:
        st = Path(path).stat()
        with self._lock:
            self._entries[self._key(path)] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                              "sha256": sha256.lower()}
        self._save.trigger()

    def forget(self, path: Path) -> None:
        with self._lock:
            self._entries.pop(self._key(path), None)
        self._save.trigger()

    def move(self, old: Path, new: Path) -> None:
        with self._lock:
            entry = self._entries.pop(self._key(old), None)
        if entry:
            try:
                st = Path(new).stat()
                entry.update(size=st.st_size, mtime_ns=st.st_mtime_ns)
            except OSError:
                return
            with self._lock:
                self._entries[self._key(new)] = entry
            self._save.trigger()

    def find(self, sha256: str) -> list[Path]:
        sha = sha256.lower()
        with self._lock:
            items = [(k, e) for k, e in self._entries.items() if e.get("sha256") == sha]
        out = []
        for key, entry in items:
            p = Path(key)
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size == entry.get("size") and st.st_mtime_ns == entry.get("mtime_ns"):
                out.append(p)
        return out

    def _flush(self) -> None:
        with self._lock:
            data = dict(self._entries)
        # drop entries for files that no longer exist
        data = {k: v for k, v in data.items() if os.path.exists(k)}
        write_json_atomic(self.cache_file, data, indent=None)

    def flush(self) -> None:
        self._save.flush()

    # -- background hashing ----------------------------------------------------------
    def start(self) -> None:
        self._worker = threading.Thread(target=self._run, name="hasher", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        self._queue.put((-1, 0.0, ""))

    def enqueue(self, path: Path, priority: int = 5) -> threading.Event:
        """Hash ``path`` in the background; the returned event is set when done."""
        done = threading.Event()
        key = self._key(path)
        if self.get(path):
            done.set()
            return done
        with self._lock:
            self._waiters.setdefault(key, []).append(done)
            if key in self._queued:
                return done
            self._queued.add(key)
        self._queue.put((priority, time.time(), str(path)))
        return done

    def hash_now(self, path: Path, timeout: float | None = None) -> str | None:
        existing = self.get(path)
        if existing:
            return existing
        event = self.enqueue(path, priority=0)
        event.wait(timeout)
        return self.get(path)

    def pending(self) -> int:
        return self._queue.qsize()

    def _run(self) -> None:
        while not self._stop.is_set():
            priority, _, raw = self._queue.get()
            if priority < 0 or not raw:
                continue
            path = Path(raw)
            key = self._key(path)
            try:
                if not self.get(path) and path.is_file():
                    size = path.stat().st_size
                    self.current = {"path": str(path), "done": 0, "total": size}

                    def progress(done: int, total: int, path: Path = path) -> None:
                        self.current = {"path": str(path), "done": done, "total": total}
                        if self.bus:
                            self.bus.publish("hash", {"path": str(path), "name": path.name,
                                                      "done": done, "total": total,
                                                      "queued": self._queue.qsize()})

                    sha = file_sha256(path, progress, should_pause=self._busy if priority > 0 else None,
                                      cancel=self._stop)
                    self.put(path, sha)
                    if self.bus:
                        self.bus.publish("hash_done", {"path": str(path), "name": path.name, "sha256": sha})
            except InterruptedError:
                return
            except OSError as exc:
                log.warning("Could not hash %s: %s", path, exc)
            finally:
                self.current = None
                with self._lock:
                    self._queued.discard(key)
                    waiters = self._waiters.pop(key, [])
                for w in waiters:
                    w.set()
