"""Settings and filesystem layout.

Settings live in ``<atelier>/data/settings.json``. Every field has a default,
so a missing or partial file is always valid; unknown keys are ignored and
bad values fall back to the default rather than crashing the app.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import re
import threading
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

from .util import parse_bool, read_json, write_json_atomic

log = logging.getLogger(__name__)


@dataclass
class Settings:
    # --- ComfyUI -----------------------------------------------------------
    comfy_dir: str = ""                 # auto-detected when empty
    comfy_python: str = ""              # auto: <comfy_dir>/venv/Scripts/python.exe
    comfy_host: str = "127.0.0.1"
    comfy_port: int = 8188
    comfy_extra_args: str = ""          # extra CLI flags for main.py
    comfy_autostart: bool = True        # start ComfyUI when Atelier starts
    comfy_autorestart: bool = True      # restart a crashed (Atelier-launched) ComfyUI
    comfy_stop_on_exit: bool = False    # stop ComfyUI when Atelier quits
    auto_repair: bool = True            # re-apply known ComfyUI fixes before launch
    # --- Atelier ---------------------------------------------------------
    port: int = 8190
    open_on_launch: str = "app"         # app | tab | none
    quit_when_closed: bool = False      # quit Atelier (and the ComfyUI it started) when its last window closes
    notify_done: bool = False           # desktop notification + chime when work finishes while Atelier isn't in front
    # --- Generation ------------------------------------------------------
    preview_method: str = "auto"        # auto | taesd | latent2rgb | none
    output_prefix: str = "atelier/%date:yyyy-MM-dd%/atelier"
    texture_folder: str = ""            # Texture page versions; empty = next to the source atlas
    materials_folder: str = ""          # Materials page; empty = ComfyUI output\atelier\materials
    # --- Models & downloads ---------------------------------------------
    download_previews: bool = True
    blur_nsfw: bool = True
    allow_pickle_downloads: bool = False
    max_parallel_downloads: int = 2
    free_vram_after: int = 15           # minutes with ComfyUI's queue empty before unloading models; 0 = never
    hash_new_models: bool = True
    # --- Krita -----------------------------------------------------------
    krita_exe: str = ""                 # auto-detected when empty
    # --- Prompt tools ----------------------------------------------------
    tag_source: str = "danbooru"        # danbooru | danbooru_nsfw | off
    # --- Updates ---------------------------------------------------------
    update_mode: str = "notify"         # notify | auto | off
    update_repo: str = "dilloncain/atelier"   # GitHub owner/repo whose Releases carry updates


CHOICES: dict[str, tuple[str, ...]] = {
    "open_on_launch": ("app", "tab", "none"),
    "preview_method": ("auto", "taesd", "latent2rgb", "none"),
    "tag_source": ("danbooru", "danbooru_nsfw", "off"),
    "update_mode": ("notify", "auto", "off"),
}
RANGES: dict[str, tuple[int, int]] = {
    "comfy_port": (1, 65535),
    "port": (1024, 65535),
    "max_parallel_downloads": (1, 4),
    "free_vram_after": (0, 240),
}
#: Settings whose change only takes effect after Atelier restarts.
RESTART_REQUIRED = {"port"}
#: Settings whose change requires ComfyUI to reconnect / restart.
COMFY_CONNECTION = {"comfy_host", "comfy_port", "comfy_dir", "comfy_python"}


def coerce_settings(raw: dict[str, Any], base: Settings | None = None) -> tuple[Settings, list[str]]:
    """Merge ``raw`` into ``base`` (or defaults). Returns the result and errors."""
    out = dataclasses.replace(base) if base else Settings()
    errors: list[str] = []
    types = {f.name: f.type for f in fields(Settings)}
    defaults = Settings()
    for key, value in (raw or {}).items():
        if key not in types:
            continue
        default = getattr(defaults, key)
        try:
            if isinstance(default, bool):
                value = parse_bool(value)
            elif isinstance(default, int):
                value = int(value)
                lo, hi = RANGES.get(key, (-(2**31), 2**31))
                if not lo <= value <= hi:
                    raise ValueError(f"must be between {lo} and {hi}")
            else:
                value = "" if value is None else str(value).strip()
                if key in CHOICES and value not in CHOICES[key]:
                    raise ValueError(f"must be one of {', '.join(CHOICES[key])}")
                if key == "update_repo" and value and not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9._-]+", value):
                    raise ValueError("must look like owner/repository")
        except (TypeError, ValueError) as exc:
            errors.append(f"{key}: {exc}")
            continue
        setattr(out, key, value)
    return out, errors


class SettingsStore:
    """Thread-safe owner of the current :class:`Settings`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._listeners: list[Callable[[Settings, set[str]], None]] = []
        raw = read_json(path, {}) or {}
        self._settings, errors = coerce_settings(raw if isinstance(raw, dict) else {})
        for e in errors:
            log.warning("Ignoring invalid setting %s", e)

    @property
    def current(self) -> Settings:
        with self._lock:
            return dataclasses.replace(self._settings)

    def update(self, changes: dict[str, Any]) -> tuple[Settings, set[str], list[str]]:
        with self._lock:
            new, errors = coerce_settings(changes, self._settings)
            changed = {
                f.name for f in fields(Settings)
                if getattr(new, f.name) != getattr(self._settings, f.name)
            }
            if changed:
                self._settings = new
                write_json_atomic(self.path, dataclasses.asdict(new))
            listeners = list(self._listeners)
            snapshot = dataclasses.replace(new)
        if changed:
            for cb in listeners:
                try:
                    cb(snapshot, changed)
                except Exception:
                    log.exception("Settings listener failed")
        return snapshot, changed, errors

    def save(self) -> None:
        with self._lock:
            write_json_atomic(self.path, dataclasses.asdict(self._settings))

    def on_change(self, cb: Callable[[Settings, set[str]], None]) -> None:
        self._listeners.append(cb)


@dataclass(frozen=True)
class AppPaths:
    """Atelier's own folders."""

    root: Path

    @property
    def package(self) -> Path:
        return self.root / "atelier"

    @property
    def web(self) -> Path:
        return self.root / "web"

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    def ensure(self) -> None:
        for p in (self.data, self.logs, self.data / "thumbs"):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ComfyPaths:
    """Locations inside a ComfyUI checkout."""

    root: Path
    python_override: str = ""

    @property
    def main_py(self) -> Path:
        return self.root / "main.py"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def output(self) -> Path:
        return self.root / "output"

    @property
    def input(self) -> Path:
        return self.root / "input"

    @property
    def user(self) -> Path:
        return self.root / "user"

    @property
    def custom_nodes(self) -> Path:
        return self.root / "custom_nodes"

    @property
    def python(self) -> Path:
        if self.python_override:
            return Path(self.python_override)
        for rel in ("venv/Scripts/python.exe", ".venv/Scripts/python.exe",
                    "venv/bin/python", ".venv/bin/python",
                    "../python_embeded/python.exe"):
            p = self.root / rel
            if p.exists():
                return p.resolve()
        return self.root / "venv" / "Scripts" / "python.exe"

    @property
    def exists(self) -> bool:
        return self.main_py.is_file()


def detect_comfy_dir(app_root: Path) -> Path:
    """Best guess for the ComfyUI folder: a sibling of Atelier, then common spots."""
    inside = app_root / "ComfyUI_windows_portable" / "ComfyUI"   # where the setup script installs it
    candidates = [
        app_root.parent / "ComfyUI",
        app_root.parent / "ComfyUI_windows_portable" / "ComfyUI",
        inside,
        app_root / "ComfyUI",
        Path(os.environ.get("USERPROFILE", "~")).expanduser() / "ComfyUI",
        Path("C:/AI/ComfyUI"),
    ]
    for c in candidates:
        if (c / "main.py").is_file():
            return c.resolve()
    return inside


def comfy_paths(settings: Settings, app_root: Path) -> ComfyPaths:
    root = Path(settings.comfy_dir) if settings.comfy_dir else detect_comfy_dir(app_root)
    return ComfyPaths(root=root, python_override=settings.comfy_python)


def public_settings(settings: Settings) -> dict[str, Any]:
    data = dataclasses.asdict(settings)
    data["_choices"] = {k: list(v) for k, v in CHOICES.items()}
    return data


__all__ = [
    "AppPaths", "ComfyPaths", "Settings", "SettingsStore", "coerce_settings",
    "comfy_paths", "detect_comfy_dir", "public_settings", "RESTART_REQUIRED",
    "COMFY_CONNECTION", "field",
]
