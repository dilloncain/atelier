"""Krita integration: find/launch Krita and get the AI Diffusion plugin ready.

Krita's plugin (krita-ai-diffusion by Acly) connects straight to the same
ComfyUI server Atelier manages, so every model Atelier downloads is available
in Krita too. This module checks — and can fix — everything that plugin
needs: the plugin files in the right folder, the plugin switched on, its
server settings, ComfyUI custom nodes and the models it requires.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import winutil
from .util import read_json, write_json_atomic

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

log = logging.getLogger(__name__)

REQUIREMENTS = json.loads((Path(__file__).parent / "data" / "krita_requirements.json").read_text("utf-8"))
#: krita-ai-diffusion resource kind -> ComfyUI model folder
KIND_FOLDERS = {"clip_vision": "clip_vision", "inpaint": "inpaint", "ip_adapter": "ipadapter",
                "lora": "loras", "text_encoder": "text_encoders", "upscaler": "upscale_models",
                "vae": "vae"}
#: Which plugin "architectures" correspond to the user's models
ARCH_GROUPS = {"sdxl": ("sdxl", "all"), "illu": ("illu", "illu_v", "all"), "zimage": ("zimage", "all")}
ARCH_NAMES = {"sdxl": "SDXL", "illu": "Illustrious / NoobAI", "zimage": "Z-Image"}
LEGACY_BRIDGE = "comfy_companion"


def appdata() -> Path:
    return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")


def localappdata() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")


def pykrita_dirs() -> list[Path]:
    """Where Krita 5 loads Python plugins from (the first one is canonical)."""
    return [appdata() / "krita" / "pykrita"]


def misplaced_pykrita_dirs() -> list[Path]:
    """Folders a plugin is sometimes copied to by mistake — Krita never looks here."""
    return [appdata() / "krita" / "5" / "pykrita", appdata() / "pykrita"]


def plugin_settings_file() -> Path:
    # krita-ai-diffusion stores settings in QStandardPaths.AppDataLocation/ai_diffusion
    return appdata() / "krita" / "ai_diffusion" / "settings.json"


def kritarc_file() -> Path:
    return localappdata() / "kritarc"


def find_krita(configured: str = "") -> Path | None:
    if configured and Path(configured).is_file():
        return Path(configured)
    candidates = []
    for root in (os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"), r"C:\Program Files"):
        if root:
            candidates += [Path(root) / "Krita (x64)" / "bin" / "krita.exe", Path(root) / "Krita" / "bin" / "krita.exe"]
    if winutil.IS_WINDOWS:
        try:
            import winreg

            for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                try:
                    with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\krita.exe") as k:
                        candidates.insert(0, Path(winreg.QueryValue(k, None)))
                except OSError:
                    continue
        except ImportError:
            pass
    which = shutil.which("krita")
    if which:
        candidates.append(Path(which))
    for c in candidates:
        if c.is_file():
            return c
    return None


# -- kritarc (an INI file Krita rewrites when it exits) -----------------------------------
def read_ini_value(text: str, section: str, key: str) -> str | None:
    current = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            current = s[1:-1]
            continue
        if current == section and "=" in s:
            k, _, v = s.partition("=")
            if k.strip() == key:
                return v.strip()
    return None


def set_ini_value(text: str, section: str, key: str, value: str) -> str:
    """Set ``key=value`` in ``[section]`` while leaving every other line untouched."""
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(newline) if text else []
    out: list[str] = []
    current = None
    section_found = False
    done = False
    for line in lines:
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            if current == section and not done:
                # insert at the end of our section, before the next header
                while out and out[-1].strip() == "":
                    out.pop()
                out.append(f"{key}={value}")
                out.append("")
                done = True
            current = s[1:-1]
            section_found = section_found or current == section
            out.append(line)
            continue
        if current == section and "=" in s and s.partition("=")[0].strip() == key:
            if not done:
                out.append(f"{key}={value}")
                done = True
            continue
        out.append(line)
    if not done:
        if not section_found:
            while out and out[-1].strip() == "":
                out.pop()
            if out:
                out.append("")
            out.append(f"[{section}]")
        out.append(f"{key}={value}")
        out.append("")
    return newline.join(out)


def find_model(model_list: list[str], patterns: list[str]) -> str | None:
    """The plugin's own matching rule: every ``*``-separated part must appear."""
    names = [(m, m.replace("\\", "/").lower()) for m in model_list]
    for pattern in patterns:
        parts = pattern.lower().split("*")
        for original, name in names:
            if all(p in name for p in parts):
                return original
    return None


class KritaService:
    def __init__(self, app: "App") -> None:
        self.app = app

    # -- discovery ---------------------------------------------------------------------
    def exe(self) -> Path | None:
        return find_krita(self.app.settings.current.krita_exe)

    def running(self) -> bool:
        return winutil.process_running("krita.exe")

    def plugin_location(self) -> dict[str, Any]:
        for d in pykrita_dirs():
            if (d / "ai_diffusion" / "__init__.py").is_file() and (d / "ai_diffusion.desktop").is_file():
                return {"path": str(d / "ai_diffusion"), "ok": True, "version": self._plugin_version(d)}
        for d in misplaced_pykrita_dirs():
            if (d / "ai_diffusion" / "__init__.py").is_file():
                return {"path": str(d / "ai_diffusion"), "ok": False, "misplaced": True,
                        "version": self._plugin_version(d)}
        return {"path": None, "ok": False}

    @staticmethod
    def _plugin_version(pykrita: Path) -> str | None:
        res = pykrita / "ai_diffusion" / "backend" / "resources.py"
        try:
            m = re.search(r'^version\s*=\s*"([^"]+)"', res.read_text("utf-8", errors="replace"), re.M)
            return m.group(1) if m else None
        except OSError:
            return None

    def plugin_zip(self) -> Path | None:
        """A verified copy of the official plugin release on disk, if any."""
        root = self.app.paths.root.parent
        expected = REQUIREMENTS.get("zip_sha256")
        # only look one level deep — never crawl ComfyUI's venv or model folders
        candidates = [root / "KritaAI" / f"krita_ai_diffusion-{REQUIREMENTS['plugin_version']}.zip"]
        candidates += sorted(root.glob("krita_ai_diffusion*.zip")) + sorted(root.glob("*/krita_ai_diffusion*.zip"))
        seen: set[str] = set()
        for candidate in candidates[:8]:
            if str(candidate) in seen:
                continue
            seen.add(str(candidate))
            if candidate.is_file():
                if expected and self.app.hashes.hash_now(candidate, timeout=60) != expected:
                    continue
                return candidate
        return None

    def kritarc_state(self) -> dict[str, Any]:
        path = kritarc_file()
        if not path.is_file():
            return {"exists": False}
        text = path.read_text("utf-8", errors="replace")
        return {
            "exists": True,
            "ai_diffusion": read_ini_value(text, "python", "enable_ai_diffusion"),
            "legacy_bridge": read_ini_value(text, "python", f"enable_{LEGACY_BRIDGE}"),
        }

    def plugin_settings(self) -> dict[str, Any]:
        data = read_json(plugin_settings_file(), None)
        return data if isinstance(data, dict) else {}

    def expected_server(self) -> str:
        s = self.app.settings.current
        host = "127.0.0.1" if s.comfy_host in ("0.0.0.0", "") else s.comfy_host
        return f"{host}:{s.comfy_port}"

    # -- readiness ------------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []
        exe = self.exe()
        running = self.running() if exe else False
        checks.append({"id": "krita", "title": "Krita installed", "ok": bool(exe),
                       "detail": str(exe) if exe else
                       "Krita wasn't found. Install it from krita.org or set its path in Settings."})

        loc = self.plugin_location()
        if loc.get("ok"):
            checks.append({"id": "plugin", "title": "AI Diffusion plugin installed", "ok": True,
                           "detail": f"Version {loc.get('version') or '?'} in {loc['path']}"})
        else:
            detail = ("Found in a folder Krita doesn't load plugins from: " + loc["path"]) if loc.get("misplaced") \
                else "Not installed."
            checks.append({"id": "plugin", "title": "AI Diffusion plugin installed", "ok": False, "detail": detail,
                           "action": {"id": "install_plugin", "label": "Install plugin"} if self.plugin_zip() else None})

        rc = self.kritarc_state()
        enabled = (rc.get("ai_diffusion") or "").lower() == "true"
        checks.append({"id": "enabled", "title": "Plugin switched on in Krita", "ok": enabled,
                       "detail": "Enabled." if enabled else
                       "Krita keeps new plugins switched off until you enable them.",
                       "action": None if enabled else {"id": "enable_plugin", "label": "Switch on"}})

        settings = self.plugin_settings()
        expected = self.expected_server()
        mode, url = settings.get("server_mode"), (settings.get("server_url") or "").replace("http://", "").strip("/")
        configured = mode == "external" and url == expected
        checks.append({"id": "server", "title": "Plugin uses Atelier's ComfyUI", "ok": configured,
                       "detail": f"Connects to {expected}." if configured else
                       (f"Currently: {mode or 'not set up'}{' → ' + url if url else ''}. It should use the "
                        f"custom server at {expected}."),
                       "action": None if configured else {"id": "configure_plugin", "label": "Point it at ComfyUI"}})

        nodes = self._node_checks()
        checks.append(nodes)
        model_groups = self._model_checks()
        if (rc.get("legacy_bridge") or "").lower() == "true":
            checks.append({"id": "legacy", "title": "Old Comfy Companion bridge plugin", "ok": False,
                           "detail": "It talks to the retired Comfy Companion server, so it only shows errors now.",
                           "action": {"id": "disable_legacy", "label": "Switch it off"}})
        return {
            "exe": str(exe) if exe else None,
            "running": running,
            "plugin": loc,
            "plugin_version_expected": REQUIREMENTS.get("plugin_version"),
            "checks": checks,
            "models": model_groups,
            "server": expected,
            "comfy_online": self.app.monitor.online,
        }

    def _node_checks(self) -> dict[str, Any]:
        if not self.app.monitor.online:
            return {"id": "nodes", "title": "ComfyUI custom nodes", "ok": None,
                    "detail": "Start ComfyUI to check its custom nodes."}
        missing = []
        for pkg in REQUIREMENTS["custom_nodes"]:
            have = self.app.monitor.has_nodes(pkg["nodes"])
            if not all(have.values()):
                missing.append(pkg["name"])
        if not missing:
            return {"id": "nodes", "title": "ComfyUI custom nodes", "ok": True,
                    "detail": "All four node packs the plugin needs are loaded."}
        return {"id": "nodes", "title": "ComfyUI custom nodes", "ok": False,
                "detail": "Missing or failed to load: " + ", ".join(missing) +
                          ". Install them with ComfyUI-Manager, then restart ComfyUI."}

    def _model_checks(self) -> list[dict[str, Any]]:
        lists: dict[str, list[str]] = {}
        for e in self.app.library.entries():
            lists.setdefault(e.kind, []).append(e.name)
        groups = []
        for group, archs in ARCH_GROUPS.items():
            items = []
            for res in REQUIREMENTS["resources"]:
                if res["arch"] not in archs:
                    continue
                folder = KIND_FOLDERS.get(res["kind"], res["kind"])
                found = find_model(lists.get(folder, []), res["search"]) if res["search"] else None
                files = res.get("files") or []
                size = None
                items.append({"id": res["id"], "name": res["name"], "folder": folder, "found": found,
                              "downloadable": bool(files and files[0].get("url")), "size": size,
                              "file": files[0]["path"].rsplit("/", 1)[-1] if files else None})
            missing = [i for i in items if not i["found"]]
            groups.append({"id": group, "name": ARCH_NAMES[group], "items": items,
                           "ready": not missing, "missing": len(missing)})
        return groups

    def summary(self) -> dict[str, Any]:
        try:
            st = self.status()
        except Exception as exc:  # pragma: no cover - defensive
            return {"status": "warn", "detail": f"Couldn't check Krita: {exc}"}
        if not st["exe"]:
            return {"status": "info", "detail": "Krita isn't installed."}
        failing = [c["title"] for c in st["checks"] if c.get("ok") is False]
        not_ready = [g["name"] for g in st["models"] if not g["ready"]]
        if not failing and not not_ready:
            return {"status": "ok", "detail": "Ready — the plugin can use every model architecture you have."}
        bits = failing + ([f"models missing for {', '.join(not_ready)}"] if not_ready else [])
        return {"status": "warn", "detail": "Needs attention: " + "; ".join(bits)}

    # -- actions ---------------------------------------------------------------------------
    def _require_closed(self) -> None:
        if self.running():
            raise RuntimeError("Close Krita first — it overwrites these settings when it exits.")

    def fix(self, action: str, arch: str | None = None) -> dict[str, Any]:
        if action == "enable_plugin":
            self._require_closed()
            self._set_kritarc("enable_ai_diffusion", "true")
            return {"ok": True, "message": "Switched on. It will load the next time Krita starts."}
        if action == "disable_legacy":
            self._require_closed()
            self._set_kritarc(f"enable_{LEGACY_BRIDGE}", "false")
            return {"ok": True, "message": "The old bridge plugin is switched off."}
        if action == "configure_plugin":
            self._require_closed()
            path = plugin_settings_file()
            data = self.plugin_settings()
            data.update({"server_mode": "external", "server_url": self.expected_server()})
            write_json_atomic(path, data, indent=4)
            return {"ok": True, "message": f"The plugin will connect to {self.expected_server()}."}
        if action == "install_plugin":
            self._require_closed()
            return self._install_plugin()
        if action == "download_models":
            return self._download_models(arch or "sdxl")
        raise ValueError(f"Unknown action {action}")

    def _set_kritarc(self, key: str, value: str) -> None:
        path = kritarc_file()
        text = path.read_text("utf-8", errors="replace") if path.exists() else ""
        if path.exists():
            shutil.copy2(path, path.with_name("kritarc.atelier-backup"))
        path.write_text(set_ini_value(text, "python", key, value), encoding="utf-8")

    def _install_plugin(self) -> dict[str, Any]:
        archive = self.plugin_zip()
        if archive is None:
            raise FileNotFoundError("The verified plugin zip wasn't found next to Atelier")
        target = pykrita_dirs()[0]
        target.mkdir(parents=True, exist_ok=True)
        existing = target / "ai_diffusion"
        if existing.exists():
            backup = target.parent / "ai_diffusion.atelier-old"
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            existing.rename(backup)
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                name = member.filename
                if name.startswith("/") or ".." in Path(name).parts:
                    raise ValueError(f"Unsafe path in plugin archive: {name}")
            zf.extractall(target)
        return {"ok": True, "message": f"Installed plugin {REQUIREMENTS['plugin_version']} into {target}."}

    def _download_models(self, arch: str) -> dict[str, Any]:
        archs = ARCH_GROUPS.get(arch)
        if not archs:
            raise ValueError(f"Unknown group {arch}")
        lists: dict[str, list[str]] = {}
        for e in self.app.library.entries():
            lists.setdefault(e.kind, []).append(e.name)
        started = []
        for res in REQUIREMENTS["resources"]:
            if res["arch"] not in archs:
                continue
            folder = KIND_FOLDERS.get(res["kind"], res["kind"])
            if res["search"] and find_model(lists.get(folder, []), res["search"]):
                continue
            for f in res.get("files") or []:
                if not f.get("url"):
                    continue
                job = self.app.downloads.enqueue_url(
                    f["url"], kind=folder, filename=f["path"].rsplit("/", 1)[-1],
                    expected_sha256=f.get("sha256"), trusted=True, label=f"{res['name']} (for Krita)")
                started.append(job.id)
        return {"ok": True, "downloads": started,
                "message": f"Started {len(started)} download(s)." if started else "Nothing to download."}

    def launch(self, files: list[Path] | None = None) -> dict[str, Any]:
        exe = self.exe()
        if not exe:
            raise FileNotFoundError("Krita wasn't found — set its path in Settings")
        args = [str(exe)] + [str(f) for f in files or []]
        subprocess.Popen(args, cwd=str(exe.parent), env=winutil.clean_env(),
                         creationflags=winutil.creationflags(detached=True, new_group=True), close_fds=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"ok": True, "message": "Opening Krita…" if not files else f"Opening {files[0].name} in Krita…"}
