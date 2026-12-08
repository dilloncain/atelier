"""Cached WebP thumbnails for the gallery.

Atelier itself has no imaging library, but ComfyUI's environment always has
Pillow. A small long-lived helper process (``tools/thumbworker.py``) runs with
ComfyUI's interpreter and resizes images on request. If neither Pillow nor
that interpreter is available the gallery simply serves the original files.
"""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional

from . import winutil

log = logging.getLogger(__name__)
BUCKETS = (256, 384, 512, 768)


def bucket(width: int) -> int:
    for b in BUCKETS:
        if width <= b:
            return b
    return BUCKETS[-1]


class Thumbnailer:
    def __init__(self, cache_dir: Path, python: Callable[[], Optional[Path]], worker_script: Path) -> None:
        self.cache_dir = cache_dir
        self._python = python
        self._script = worker_script
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._responses: "queue.Queue[str]" = queue.Queue()
        self._failures = 0
        self._pil = None
        try:  # Pillow in Atelier's own interpreter (rare, but free if present)
            from PIL import Image  # type: ignore

            self._pil = Image
        except Exception:
            self._pil = None

    def _key(self, src: Path, width: int) -> Path:
        st = src.stat()
        digest = hashlib.sha1(f"{src.resolve()}|{st.st_size}|{st.st_mtime_ns}|{width}".encode()).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.webp"

    def get(self, src: Path, width: int) -> Optional[Path]:
        width = bucket(width)
        try:
            target = self._key(src, width)
        except OSError:
            return None
        if target.is_file():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        if self._pil is not None:
            try:
                self._make_inprocess(src, target, width)
                return target
            except Exception as exc:
                log.debug("In-process thumbnail failed: %s", exc)
        if self._failures >= 3:
            return None
        ok = self._via_worker(src, target, width)
        return target if ok and target.is_file() else None

    def _make_inprocess(self, src: Path, target: Path, width: int) -> None:
        Image = self._pil
        with Image.open(src) as im:
            im.thumbnail((width, width * 4))
            if im.mode not in ("RGB", "RGBA"):
                im = im.convert("RGBA" if "A" in im.mode else "RGB")
            tmp = target.with_suffix(".tmp")
            im.save(tmp, "WEBP", quality=82, method=4)
        tmp.replace(target)

    def _ensure_worker(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return True
        python = self._python()
        if not python or not Path(python).exists():
            self._failures = 99
            return False
        try:
            self._proc = subprocess.Popen(
                [str(python), "-I", "-u", str(self._script)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", bufsize=1, env=winutil.clean_env(),
                creationflags=winutil.creationflags(hidden=True))
        except OSError as exc:
            log.warning("Thumbnail helper could not start: %s", exc)
            self._failures += 1
            return False
        self._responses = queue.Queue()
        proc = self._proc

        def reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                self._responses.put(line)

        threading.Thread(target=reader, name="thumb-reader", daemon=True).start()
        return True

    def _via_worker(self, src: Path, target: Path, width: int) -> bool:
        with self._lock:
            if not self._ensure_worker():
                return False
            assert self._proc is not None and self._proc.stdin is not None
            try:
                self._proc.stdin.write(json.dumps({"src": str(src), "dst": str(target), "w": width}) + "\n")
                self._proc.stdin.flush()
                line = self._responses.get(timeout=15)
                result = json.loads(line)
            except (OSError, queue.Empty, ValueError) as exc:
                log.warning("Thumbnail helper failed: %s", exc)
                self._failures += 1
                self.close()
                return False
            if result.get("fatal"):
                self._failures = 99
                self.close()
                return False
            return bool(result.get("ok"))

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass
