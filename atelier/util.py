"""Small, dependency-free helpers shared across Atelier."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def now_ms() -> int:
    return int(time.time() * 1000)


def read_json(path: Path | str, default: Any = None) -> Any:
    """Read a JSON file, returning ``default`` if it is missing or unreadable.

    A corrupt file is kept next to the original (``*.corrupt``) so it can be
    inspected instead of being silently overwritten later.
    """
    path = Path(path)
    for attempt in range(6):
        try:
            with open(path, "r", encoding="utf-8-sig") as fh:
                return json.load(fh)
        except FileNotFoundError:
            return default
        except (OSError, ValueError) as exc:
            if isinstance(exc, OSError) and attempt < 5:   # locked for a moment by antivirus or a sync tool
                time.sleep(0.05 * (attempt + 1))
                continue
            log.warning("Could not read %s: %s", path, exc)
            with contextlib.suppress(OSError):
                path.replace(path.with_name(path.name + ".corrupt"))
            return default
    return default


def write_json_atomic(path: Path | str, data: Any, *, indent: int | None = 2) -> None:
    """Write JSON atomically (temp file + rename) so a crash never truncates it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=indent, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        replace_with_retry(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def replace_with_retry(src: Path | str, dst: Path | str, attempts: int = 8) -> None:
    """``os.replace`` that tolerates Windows' transient sharing violations.

    Antivirus scanners and indexers briefly lock freshly written files, which
    makes a rename fail with ``PermissionError`` for a few milliseconds.
    """
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.05 * (i + 1))


def safe_join(root: Path | str, relative: str) -> Path:
    """Join ``relative`` onto ``root`` and refuse anything that escapes it."""
    root_path = Path(root).resolve()
    candidate = (root_path / relative).resolve()
    if candidate != root_path and root_path not in candidate.parents:
        raise ValueError(f"path escapes {root_path}: {relative!r}")
    return candidate


def is_within(path: Path | str, root: Path | str) -> bool:
    try:
        safe_join(root, os.path.relpath(Path(path).resolve(), Path(root).resolve()))
        return True
    except ValueError:
        return False


def sanitize_filename(name: str, default: str = "file") -> str:
    """Make ``name`` safe to use as a single Windows filename."""
    name = _INVALID_CHARS.sub("_", str(name)).strip().rstrip(".")
    name = name.lstrip(".") or name
    if name.split(".")[0].upper() in _RESERVED_NAMES:
        name = "_" + name
    if len(name) > 180:
        stem, dot, ext = name.rpartition(".")
        name = (stem[: 180 - len(ext) - 1] + dot + ext) if dot and len(ext) <= 12 else name[:180]
    return name or default


def human_bytes(num: float) -> str:
    num = float(num or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024 or unit == "TB":
            return f"{num:.0f} {unit}" if unit == "B" else f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} TB"


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def clamp(value: Any, lo: float, hi: float, default: float, cast: Callable[[Any], Any] = float):
    """Cast ``value`` and clamp it into ``[lo, hi]``; fall back to ``default``."""
    try:
        v = cast(value)
    except (TypeError, ValueError):
        return default
    if isinstance(v, float) and v != v:  # NaN
        return default
    return max(lo, min(hi, v))


class Debouncer:
    """Run ``fn`` once, ``delay`` seconds after the last ``trigger()`` call."""

    def __init__(self, fn: Callable[[], None], delay: float = 1.0) -> None:
        self._fn = fn
        self._delay = delay
        self._lock = threading.Lock()
        self._running = threading.Lock()      # one run at a time, so an older save can't finish last
        self._timer: threading.Timer | None = None

    def trigger(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self._delay, self._run)
            self._timer.daemon = True
            self._timer.start()

    def flush(self) -> None:
        with self._lock:
            timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()
            self._run()

    def _run(self) -> None:
        try:
            with self._running:
                self._fn()
        except Exception:  # pragma: no cover - logged, never raised into timer threads
            log.exception("Debounced task failed")


def first_existing(*candidates: Path | str | None) -> Path | None:
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    return None


#: Opener for talking to ComfyUI / Atelier on this PC. It ignores any system or
#: environment proxy, which would otherwise swallow requests to 127.0.0.1.
LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
