"""Optional ComfyUI add-ons Atelier can install for you. Today: ComfyUI-GGUF.

GGUF models are compressed copies of a model (4-bit, 5-bit, 8-bit…), smaller on disk and in VRAM, for
graphics cards with less memory. ComfyUI can't read them by itself; city96's ComfyUI-GGUF (Apache-2.0)
adds the loaders. Atelier installs it only when you press Install:

1. downloads the add-on's source from GitHub into ComfyUI\\custom_nodes\\ComfyUI-GGUF,
2. adds its one Python package (``gguf``) to ComfyUI's Python, and
3. restarts ComfyUI if Atelier started it (otherwise it asks you to).
"""

from __future__ import annotations

import io
import logging
import shutil
import threading
import zipfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from . import winutil
from .models.netutil import NetError, open_url

if TYPE_CHECKING:
    from .app import App

log = logging.getLogger("atelier.addons")

GGUF = {
    "id": "gguf",
    "name": "ComfyUI-GGUF",
    "folder": "ComfyUI-GGUF",
    "zip": "https://codeload.github.com/city96/ComfyUI-GGUF/zip/refs/heads/main",
    "page": "https://github.com/city96/ComfyUI-GGUF",
    "license": "Apache-2.0",
    "nodes": ["UnetLoaderGGUF", "CLIPLoaderGGUF"],
    "pip": ["gguf>=0.13.0"],
    "about": "Lets ComfyUI load GGUF models: compressed copies that need less disk space and graphics memory.",
}
MAX_ZIP = 20 * 1024 * 1024


class AddonError(Exception):
    pass


class Addons:
    def __init__(self, app: "App") -> None:
        self.app = app
        self.installing = False
        self.last_error = ""

    def folder(self) -> Path:
        return self.app.comfy_paths().custom_nodes / GGUF["folder"]

    def gguf_status(self) -> dict[str, Any]:
        installed = (self.folder() / "__init__.py").is_file()
        loaded = None
        if self.app.monitor.online:
            try:
                loaded = all(self.app.monitor.has_nodes(GGUF["nodes"]).values())
            except Exception:
                loaded = None
        return {**{k: GGUF[k] for k in ("id", "name", "page", "license", "about")},
                "installed": installed, "loaded": loaded, "installing": self.installing,
                "needs_restart": installed and loaded is False, "error": self.last_error,
                "can_restart": bool(self.app.supervisor.managed)}

    def gguf_ready(self) -> bool:
        return bool(self.gguf_status()["loaded"])

    def install_gguf(self) -> dict[str, Any]:
        if self.installing:
            return {"ok": True, "message": "Already installing."}
        if not self.app.comfy_paths().exists:
            raise AddonError("Atelier can't find ComfyUI. Locate it in Settings first.")
        self.installing, self.last_error = True, ""
        threading.Thread(target=self._install, name="addon-gguf", daemon=True).start()
        return {"ok": True, "message": "Installing GGUF support…"}

    def _install(self) -> None:
        self.app.bus.publish("addons", self.gguf_status())
        try:
            self._fetch_source()
            self._pip()
            restarted = False
            if self.app.supervisor.managed:
                self.app.supervisor.restart()
                restarted = True
            msg = ("GGUF support installed. ComfyUI is restarting to load it." if restarted else
                   "GGUF support installed. Restart ComfyUI to load it.")
            self.app.bus.publish("toast", {"message": msg, "level": "success"})
        except Exception as exc:  # noqa: BLE001 - reported to the person, details in the log
            log.warning("Installing ComfyUI-GGUF failed: %s", exc)
            self.last_error = str(exc)
            self.app.bus.publish("toast", {"message": f"Couldn't install GGUF support: {exc}", "level": "error"})
        finally:
            self.installing = False
            self.app.bus.publish("addons", self.gguf_status())

    def _fetch_source(self) -> None:
        try:
            with open_url(GGUF["zip"], timeout=60) as resp:
                data = resp.read(MAX_ZIP + 1)
        except NetError as exc:
            raise AddonError(f"the download from GitHub failed ({exc.message})") from exc
        if len(data) > MAX_ZIP:
            raise AddonError("the download from GitHub was unexpectedly large")
        target = self.folder()
        staging = target.with_name(target.name + ".atelier-new")
        shutil.rmtree(staging, ignore_errors=True)
        extract_top_folder(data, staging, required="nodes.py")
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)

    def _pip(self) -> None:
        py = self.app.comfy_paths().python
        if not py.exists():
            raise AddonError("ComfyUI's Python wasn't found")
        r = winutil.run_quiet([str(py), "-s", "-m", "pip", "install", "--disable-pip-version-check", *GGUF["pip"]],
                              timeout=900, env=winutil.clean_env())
        if r.returncode != 0:
            log.warning("pip install gguf failed: %s", (r.stderr or r.stdout)[-800:])
            raise AddonError("its Python package didn't install (details in logs\\atelier.log)")


def extract_top_folder(data: bytes, dest: Path, *, required: str) -> None:
    """Extract a GitHub source zip (one top folder) into dest, refusing anything that escapes it."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        tops = {PurePosixPath(n).parts[0] for n in names}
        if len(tops) != 1:
            raise AddonError("the download didn't look like the add-on")
        top = tops.pop()
        if f"{top}/{required}" not in names:
            raise AddonError("the download didn't look like the add-on")
        dest.mkdir(parents=True)
        for n in names:
            rel = PurePosixPath(n).relative_to(top)
            if rel.is_absolute() or ".." in rel.parts or not rel.parts:
                raise AddonError("the download contained an unsafe path")
            out = dest.joinpath(*rel.parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(n) as src, open(out, "wb") as fh:
                shutil.copyfileobj(src, fh)
