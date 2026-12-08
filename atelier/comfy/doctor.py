"""Health checks with one-click fixes ("Doctor" on the System page)."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import winutil
from ..util import human_bytes
from .patching import Patch, load_builtin_patches

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App

log = logging.getLogger(__name__)

TAESD_BASE = "https://raw.githubusercontent.com/madebyollin/taesd/main/"
TAESD_FILES = {
    "taesd_decoder.pth": "SD 1.5",
    "taesdxl_decoder.pth": "SDXL / Illustrious / NoobAI",
    "taef1_decoder.pth": "Flux-VAE models (Z-Image)",
}
_IMPORT_FAILED = re.compile(r"\(IMPORT FAILED\):\s*(.+)$")


@dataclass
class Check:
    id: str
    title: str
    status: str            # ok | warn | error | info
    detail: str
    action: dict[str, str] | None = None

    def public(self) -> dict[str, Any]:
        return asdict(self)


class Doctor:
    def __init__(self, app: "App") -> None:
        self.app = app
        self.patches: list[Patch] = load_builtin_patches(Path(__file__).parent / "patches")

    # -- checks ---------------------------------------------------------------
    def run(self) -> list[dict[str, Any]]:
        checks: list[Check] = []
        for fn in (self._install, self._patches, self._previews, self._custom_nodes,
                   self._disk, self._civitai, self._git, self._version, self._krita):
            try:
                result = fn()
            except Exception as exc:  # a broken check must not hide the others
                log.exception("Doctor check %s failed", fn.__name__)
                result = Check(fn.__name__.strip("_"), fn.__name__.strip("_").title(), "warn",
                               f"Check failed: {exc}")
            if isinstance(result, list):
                checks.extend(result)
            elif result:
                checks.append(result)
        order = {"error": 0, "warn": 1, "info": 2, "ok": 3}
        checks.sort(key=lambda c: order.get(c.status, 9))
        return [c.public() for c in checks]

    def _install(self) -> list[Check]:
        paths = self.app.comfy_paths()
        out = []
        if paths.exists:
            out.append(Check("comfy_install", "ComfyUI folder", "ok", str(paths.root)))
        else:
            out.append(Check("comfy_install", "ComfyUI folder", "error",
                             f"main.py not found in {paths.root}. Set the ComfyUI folder in Settings.",
                             {"id": "open_settings", "label": "Open Settings"}))
            return out
        py = paths.python
        if py.exists():
            out.append(Check("comfy_python", "ComfyUI Python", "ok", str(py)))
        else:
            out.append(Check("comfy_python", "ComfyUI Python", "error",
                             f"No interpreter at {py}. Atelier can't start ComfyUI without it.",
                             {"id": "open_settings", "label": "Open Settings"}))
        return out

    def _patches(self) -> list[Check]:
        root = self.app.comfy_paths().root
        out = []
        for patch in self.patches:
            status = patch.status(root)
            if status == "applied":
                out.append(Check(f"patch:{patch.id}", patch.title, "ok", "Fix is in place."))
            elif status == "applicable":
                out.append(Check(f"patch:{patch.id}", patch.title, "error",
                                 patch.description + " This ComfyUI version needs it.",
                                 {"id": f"apply_patch:{patch.id}", "label": "Apply fix"}))
            elif status == "diverged":
                out.append(Check(f"patch:{patch.id}", patch.title, "info",
                                 "ComfyUI's code has changed since this fix was written — the bug is "
                                 "probably fixed upstream, so nothing needs doing."))
        return out

    def taesd_missing(self) -> list[str]:
        vae_approx = self.app.comfy_paths().models / "vae_approx"
        present = {p.name.lower() for p in vae_approx.glob("*")} if vae_approx.is_dir() else set()
        return [name for name in TAESD_FILES
                if not any(p.startswith(name.split(".")[0]) for p in present)]

    def _previews(self) -> Check:
        missing = self.taesd_missing()
        if not missing:
            return Check("previews", "Live preview decoders", "ok",
                         "High-quality TAESD previews are available while images generate.")
        return Check("previews", "Live preview decoders", "warn",
                     "Live previews fall back to blurry colour blobs without the small TAESD decoders "
                     f"({', '.join(TAESD_FILES[m] for m in missing)}). About {len(missing) * 5} MB.",
                     {"id": "install_taesd", "label": "Download decoders"})

    def _custom_nodes(self) -> Check | None:
        tail = self.app.supervisor.log_tail(4000).get("lines") or []
        failed = []
        for line in tail:
            m = _IMPORT_FAILED.search(line)
            if m:
                name = Path(m.group(1).strip()).name
                if name not in failed:
                    failed.append(name)
        if not failed:
            return Check("custom_nodes", "Custom nodes", "ok", "All custom node packs imported cleanly.")
        return Check("custom_nodes", "Custom nodes", "warn",
                     "These packs failed to import (see the ComfyUI log): " + ", ".join(failed))

    def _disk(self) -> Check:
        models = self.app.comfy_paths().models
        free = winutil.disk_free(models if models.exists() else self.app.paths.root)
        if free is None:
            return Check("disk", "Disk space", "info", "Unknown")
        status = "error" if free < 5 * 1024**3 else "warn" if free < 25 * 1024**3 else "ok"
        return Check("disk", "Disk space", status, f"{human_bytes(free)} free on the models drive")

    def _civitai(self) -> Check:
        if self.app.secrets.has("civitai"):
            return Check("civitai", "Civitai API key", "ok", "Saved (encrypted for your Windows account).")
        return Check("civitai", "Civitai API key", "info",
                     "Optional. Needed for downloads that require sign-in and for mature content in search.",
                     {"id": "open_settings", "label": "Add key"})

    def _git(self) -> Check:
        git = shutil.which("git")
        if git:
            return Check("git", "Git", "ok", git)
        return Check("git", "Git", "info", "Not found on PATH. ComfyUI-Manager needs it to install node packs.")

    def comfy_revision(self) -> str | None:
        root = self.app.comfy_paths().root
        if not (root / ".git").exists():
            return None
        git = shutil.which("git")
        if git:
            try:
                r = winutil.run_quiet([git, "-C", str(root), "--no-optional-locks", "describe", "--tags", "--always"],
                                      timeout=10)
                if r.returncode == 0 and r.stdout.strip():
                    return r.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                pass
        head = (root / ".git" / "HEAD")
        try:
            ref = head.read_text().strip()
            if ref.startswith("ref:"):
                ref_path = root / ".git" / ref.split(":", 1)[1].strip()
                if ref_path.exists():
                    return ref_path.read_text().strip()[:9]
            return ref[:9]
        except OSError:
            return None

    def _version(self) -> Check:
        status = self.app.monitor.status()
        rev = self.comfy_revision()
        bits = [f"ComfyUI {status.get('version')}" if status.get("version") else "ComfyUI (offline)"]
        if rev:
            bits.append(f"revision {rev}")
        if status.get("torch"):
            bits.append(f"PyTorch {status['torch']}")
        if status.get("python"):
            bits.append(f"Python {status['python']}")
        return Check("version", "Versions", "info", " · ".join(bits))

    def _krita(self) -> Check | None:
        summary = self.app.krita.summary()
        if summary["status"] == "ok":
            return Check("krita", "Krita AI Diffusion", "ok", summary["detail"])
        return Check("krita", "Krita AI Diffusion", summary["status"], summary["detail"],
                     {"id": "open_krita", "label": "Open Krita page"})

    # -- fixes ------------------------------------------------------------------
    def fix(self, action: str) -> dict[str, Any]:
        if action.startswith("apply_patch:"):
            pid = action.split(":", 1)[1]
            patch = next((p for p in self.patches if p.id == pid), None)
            if patch is None:
                raise ValueError(f"Unknown fix {pid}")
            backup = patch.apply(self.app.comfy_paths().root)
            msg = f"Applied “{patch.title}”. A backup was saved as {backup.name}."
            if self.app.monitor.online:
                msg += " Restart ComfyUI to load it."
            return {"ok": True, "message": msg, "restart_comfy": self.app.monitor.online}
        if action == "install_taesd":
            jobs = []
            for name in self.taesd_missing():
                job = self.app.downloads.enqueue_url(
                    TAESD_BASE + name, kind="vae_approx", filename=name, trusted=True,
                    label=f"Preview decoder ({TAESD_FILES[name]})")
                jobs.append(job.id)
            return {"ok": True, "message": "Downloading preview decoders…", "downloads": jobs}
        raise ValueError(f"Unknown action {action}")

    def pre_launch(self) -> list[str]:
        """Called right before Atelier launches ComfyUI."""
        notes = []
        if not self.app.settings.current.auto_repair:
            return notes
        root = self.app.comfy_paths().root
        for patch in self.patches:
            if patch.status(root) == "applicable":
                backup = patch.apply(root)
                log.warning("Re-applied %s (backup %s)", patch.id, backup)
                notes.append(f"Re-applied “{patch.title}” — ComfyUI had been updated and lost it.")
        return notes
