"""Updates from GitHub Releases.

A release is a tag ``vX.Y.Z`` with one asset ``Atelier-X.Y.Z.zip`` (made by
``tools/make_release.py``) and, ideally, ``SHA256SUMS.txt``. Atelier only ever
downloads from ``https://api.github.com/repos/<update_repo>`` and the asset URLs
GitHub returns, verifies the SHA-256 before touching anything, keeps a backup of
every file it replaces (the two newest, for ``Updater.restore``), and never touches ``data/``, ``logs/`` or a ComfyUI
installed inside the Atelier folder.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from . import __version__, winutil
from .models.netutil import NetError, get_json, open_url
from .util import read_json, replace_with_retry, write_json_atomic

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

log = logging.getLogger(__name__)

PROTECTED = ("data/", "logs/", "ComfyUI_windows_portable/", "_deploy/")
CHECK_EVERY = 12 * 3600
MAX_ZIP = 200 * 1024 * 1024
KEEP = 2    # downloaded zips, and backups, kept after an update
ZIP_NAME = re.compile(r"Atelier-\d+(?:\.\d+)*\.zip")
BACKUP_NAME = re.compile(r"backup-[\d.]+-(\d{8}-\d{6})")


def parse_version(text: str) -> tuple[int, ...]:
    m = re.search(r"(\d+(?:\.\d+)*)", text or "")
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def is_newer(remote: str, local: str = __version__) -> bool:
    r, l = parse_version(remote), parse_version(local)
    width = max(len(r), len(l))
    return bool(r) and r + (0,) * (width - len(r)) > l + (0,) * (width - len(l))


class UpdateError(Exception):
    pass


def _replace(src: Path, dst: Path) -> None:
    """Rename over ``dst``, clearing a read-only flag and waiting out brief locks (antivirus, indexer)."""
    for i in range(30):
        try:
            replace_with_retry(src, dst, attempts=3)
            return
        except PermissionError:
            if dst.exists():
                try:
                    os.chmod(dst, stat.S_IREAD | stat.S_IWRITE)
                except OSError:
                    pass
            if i == 29:
                raise
            time.sleep(0.2)


def _replace_copy(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".atelier-restore")
    shutil.copy2(src, tmp)
    _replace(tmp, dst)


def _remove(path: Path) -> None:
    """Delete one file, clearing a read-only flag first."""
    try:
        path.unlink()
    except PermissionError:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
        path.unlink()


class Updater:
    def __init__(self, app: "App") -> None:
        self.app = app
        self.dir = app.paths.data / "updates"
        self.state_file = self.dir / "state.json"
        self._lock = threading.Lock()
        self.state: dict[str, Any] = read_json(self.state_file, {}) or {}
        self.installing = False
        self._stop = threading.Event()

    # ------------------------------------------------------------------ status
    def public(self) -> dict[str, Any]:
        s = self.app.settings.current
        latest = self.state.get("latest") or {}
        previous = self._restorable()
        return {"current": __version__, "mode": s.update_mode, "repo": s.update_repo,
                "latest": latest or None, "available": bool(latest) and is_newer(latest.get("version", "")),
                "checked_at": self.state.get("checked_at"), "error": self.state.get("error"),
                "installing": self.installing, "last_installed": self.state.get("last_installed"),
                "previous": previous[1] if previous else None}

    def _save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.state_file, self.state)

    # ------------------------------------------------------------------ check
    def check(self) -> dict[str, Any]:
        repo = self.app.settings.current.update_repo.strip()
        if not repo:
            raise UpdateError("No update source set (Settings → Updates).")
        try:
            rel = get_json(f"https://api.github.com/repos/{repo}/releases/latest", timeout=20)
        except NetError as exc:
            msg = exc.message
            if "Not found" in msg:
                msg = f"No releases published yet at github.com/{repo}."
            self.state.update(checked_at=time.time(), error=msg)
            self._save()
            raise UpdateError(msg) from exc
        version = str(rel.get("tag_name") or rel.get("name") or "").lstrip("vV")
        assets = rel.get("assets") or []
        zip_asset = next((a for a in assets if re.fullmatch(r"Atelier-[\d.]+\.zip", a.get("name", ""), re.I)), None)
        if not zip_asset:
            zip_asset = next((a for a in assets if str(a.get("name", "")).lower().endswith(".zip")), None)
        sums = next((a for a in assets if str(a.get("name", "")).upper().startswith("SHA256SUMS")), None)
        digest = str((zip_asset or {}).get("digest") or "")
        latest = {
            "version": version, "tag": rel.get("tag_name"), "name": rel.get("name") or version,
            "notes": (rel.get("body") or "")[:6000], "published": rel.get("published_at"),
            "url": rel.get("html_url"), "prerelease": bool(rel.get("prerelease")),
            "zip": {"name": zip_asset.get("name"), "url": zip_asset.get("browser_download_url"),
                    "size": zip_asset.get("size"),
                    "sha256": digest.split(":", 1)[1] if digest.startswith("sha256:") else None} if zip_asset else None,
            "sums_url": sums.get("browser_download_url") if sums else None,
        }
        self.state.update(latest=latest, checked_at=time.time(), error=None)
        self._save()
        pub = self.public()
        if pub["available"]:
            self.app.bus.publish("update", pub)
        return pub

    # ------------------------------------------------------------------ install
    def _expected_sha(self, latest: dict) -> str:
        z = latest.get("zip") or {}
        if z.get("sha256"):
            return z["sha256"].lower()
        if latest.get("sums_url"):
            with open_url(latest["sums_url"], timeout=30) as resp:
                text = resp.read(65536).decode("utf-8", "replace")
            for line in text.splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[-1].lstrip("*") == z.get("name"):
                    return parts[0].lower()
        raise UpdateError("The release has no checksum, so Atelier won't install it. "
                          "Publish it with tools/make_release.py, which adds SHA256SUMS.txt.")

    def install(self, restart: bool = True) -> dict[str, Any]:
        with self._lock:
            if self.installing:
                raise UpdateError("An update is already being installed.")
            self.installing = True
        try:
            latest = (self.state.get("latest") or {})
            if not latest or not is_newer(latest.get("version", "")):
                self.check()
                latest = self.state.get("latest") or {}
            if not is_newer(latest.get("version", "")):
                raise UpdateError("You already have the latest version.")
            z = latest.get("zip") or {}
            url = str(z.get("url") or "")
            if not url.startswith("https://github.com/") and not url.startswith("https://objects.githubusercontent.com/"):
                raise UpdateError("The update's download link isn't a GitHub link, so it was refused.")
            expected = self._expected_sha(latest)
            self.app.bus.publish("update", {**self.public(), "installing": True, "message": "Downloading the update…"})
            self.dir.mkdir(parents=True, exist_ok=True)
            archive = self.dir / f"Atelier-{latest['version']}.zip"
            h = hashlib.sha256()
            size = 0
            with open_url(url, timeout=120) as resp, open(archive, "wb") as out:
                while chunk := resp.read(1 << 16):
                    size += len(chunk)
                    if size > MAX_ZIP:
                        raise UpdateError("The update is unexpectedly large; refused.")
                    h.update(chunk)
                    out.write(chunk)
            if h.hexdigest() != expected:
                archive.unlink(missing_ok=True)
                raise UpdateError("The download didn't match its checksum, so nothing was changed.")
            backup = self._apply(archive, latest["version"])
            self.state.update(last_installed={"version": latest["version"], "at": time.time(),
                                              "from": __version__, "backup": str(backup)})
            self._save()
            self._prune()
            log.info("Installed Atelier %s (backup of replaced files in %s)", latest["version"], backup)
            self.app.bus.publish("update", {**self.public(), "installing": False, "restarting": restart, "target": latest["version"],
                                            "message": f"Atelier {latest['version']} installed. Restarting…"})
            if restart:
                threading.Timer(1.0, self._restart).start()
            return {"ok": True, "version": latest["version"], "restarting": restart}
        finally:
            self.installing = False

    def _apply(self, archive: Path, version: str) -> Path:
        root = self.app.paths.root
        with zipfile.ZipFile(archive) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            if not any(PurePosixPath(n).name == "run_atelier.py" for n in names):
                raise UpdateError("That zip doesn't look like an Atelier release.")
            prefix = "Atelier/" if all(n.startswith("Atelier/") for n in names) else ""
            plan: list[tuple[str, str]] = []
            for n in names:
                rel = n[len(prefix):]
                p = PurePosixPath(rel)
                if not rel or p.is_absolute() or ".." in p.parts or ":" in rel:
                    raise UpdateError(f"Unsafe path in the update: {n}")
                if rel.startswith(PROTECTED):
                    continue
                plan.append((n, rel))
            # only files that actually change
            changes: list[tuple[str, bytes | None]] = []
            for n, rel in plan:
                data = zf.read(n)
                dst = root / rel
                if dst.is_file() and dst.stat().st_size == len(data) and dst.read_bytes() == data:
                    continue
                changes.append((rel, data))
        return self._change_files(changes, version)

    def _change_files(self, changes: list[tuple[str, bytes | None]], version: str) -> Path:
        """Back up, then write (or, for ``None``, remove) each file; all or nothing. Returns the backup folder."""
        root = self.app.paths.root
        backup = self.dir / f"backup-{__version__}-{time.strftime('%Y%m%d-%H%M%S')}"
        added = []
        for rel, _data in changes:
            dst = root / rel
            if dst.is_file():
                (backup / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, backup / rel)
            else:
                added.append(rel)
        done: list[str] = []
        try:
            for rel, data in changes:
                dst = root / rel
                if data is None:
                    _remove(dst)
                    done.append(rel)
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".atelier-new")
                tmp.write_bytes(data)
                try:
                    _replace(tmp, dst)
                except OSError:
                    tmp.unlink(missing_ok=True)
                    raise
                done.append(rel)
        except OSError as exc:
            for rel in done:  # put back what was already replaced, so the install stays consistent
                try:
                    if (backup / rel).is_file():
                        _replace_copy(backup / rel, root / rel)
                    else:
                        (root / rel).unlink(missing_ok=True)
                except OSError:
                    log.exception("Could not restore %s", rel)
            raise UpdateError(f"Couldn't replace {Path(getattr(exc, 'filename', '') or '?').name}: {exc.strerror or exc}. "
                              "Nothing was changed; close anything using Atelier's files and try again.") from exc
        # Written last: a backup without VERSION is from an update that didn't finish.
        backup.mkdir(parents=True, exist_ok=True)
        (backup / "VERSION").write_text(
            "".join([f"{__version__} -> {version}\n", *(f"+ {rel}\n" for rel in added)]), "utf-8")
        return backup

    # ------------------------------------------------------------------ restore
    def _backups(self) -> list[Path]:
        """Backup folders, newest first by the date in their name."""
        found = [(m.group(1), p) for p in self.dir.glob("backup-*")
                 if (m := BACKUP_NAME.fullmatch(p.name)) and p.is_dir() and not p.is_symlink()]
        return [p for _stamp, p in sorted(found, reverse=True)]

    def _restorable(self) -> tuple[Path, str, list[str]] | None:
        """The backup that turns this exact version back into the one before it: (folder, version, files to remove).

        A backup holds only the files its update replaced, so it fits no other version.
        """
        for backup in self._backups():
            try:
                lines = (backup / "VERSION").read_text("utf-8").splitlines()
            except (OSError, UnicodeDecodeError):
                continue
            old, _, new = (lines[0] if lines else "").partition(" -> ")
            if new.strip() == __version__ and is_newer(__version__, old):
                return backup, old.strip(), [x[2:] for x in lines[1:] if x.startswith("+ ")]
        return None

    def restore(self, restart: bool = True) -> dict[str, Any]:
        """Go back to the version before the last update. Settings and other data stay as they are."""
        with self._lock:
            if self.installing:
                raise UpdateError("An update is already being installed.")
            self.installing = True
        try:
            found = self._restorable()
            if not found:
                raise UpdateError("There's no backup of the version before this one.")
            source, version, added = found
            root = self.app.paths.root
            try:
                changes: list[tuple[str, bytes | None]] = [
                    (p.relative_to(source).as_posix(), p.read_bytes()) for p in sorted(source.rglob("*"))
                    if p.is_file() and p != source / "VERSION"]
            except OSError as exc:
                raise UpdateError(f"Couldn't read the backup, so nothing was changed: {exc.strerror or exc}") from exc
            if not changes:
                raise UpdateError("The backup of the previous version is empty, so nothing was changed.")
            changes += [(rel, None) for rel in added if (root / rel).is_file()]
            for rel, _data in changes:
                p = PurePosixPath(rel)
                if p.is_absolute() or ".." in p.parts or ":" in rel or "\\" in rel or rel.startswith(PROTECTED):
                    raise UpdateError(f"Unsafe path in the backup: {rel}")
            backup = self._change_files(changes, version)
            self.state.update(last_installed={"version": version, "at": time.time(), "from": __version__,
                                              "backup": str(backup), "restored": True})
            self._save()
            # Automatic updates would put the version just left straight back.
            if self.app.settings.current.update_mode == "auto":
                self.app.settings.update({"update_mode": "notify"})
            log.info("Went back to Atelier %s from %s", version, __version__)
            self.app.bus.publish("update", {**self.public(), "installing": False, "restarting": restart, "target": version,
                                            "message": f"Atelier {version} restored. Restarting…"})
            if restart:
                threading.Timer(1.0, self._restart).start()
            return {"ok": True, "version": version, "restarting": restart}
        finally:
            self.installing = False

    # ------------------------------------------------------------------ clean up
    def _prune(self) -> None:
        """Remove all but the newest downloads and backups. Never raises: a locked file is left for next time."""
        last = self.state.get("last_installed") or {}
        if not last:
            return
        try:
            zips = sorted((p for p in self.dir.glob("Atelier-*.zip") if ZIP_NAME.fullmatch(p.name) and p.is_file()),
                          key=lambda p: parse_version(p.stem), reverse=True)
            old = [p for p in zips[KEEP:] if parse_version(p.stem) != parse_version(str(last.get("version") or ""))]
            backups = self._backups()
            complete = [p for p in backups if (p / "VERSION").is_file()]
            keep = {p.name for p in complete[:KEEP]} | {Path(str(last.get("backup") or "")).name}
            if found := self._restorable():
                keep.add(found[0].name)
            # Leftovers of a failed update go too, once a later update has worked.
            newest = backups.index(complete[0]) if complete else len(backups)
            old += [p for p in backups[newest:] if p.name not in keep]
        except OSError:
            log.warning("Couldn't look for old updates to remove", exc_info=True)
            return
        for p in old:
            try:
                if p.is_dir():
                    # VERSION first: if a later file is locked, what's left can't be taken for a whole backup
                    if (p / "VERSION").exists():
                        _remove(p / "VERSION")
                    for f in p.rglob("*"):
                        if f.is_file():
                            _remove(f)
                    shutil.rmtree(p)
                else:
                    _remove(p)
                log.info("Removed old update %s", p.name)
            except OSError as exc:
                log.warning("Couldn't remove old update %s: %s", p.name, exc)

    def _restart(self) -> None:
        """Start a fresh Atelier that waits for this one to exit, then shut down."""
        root = self.app.paths.root
        exe = winutil.pythonw_for(Path(sys.executable)) if winutil.IS_WINDOWS else Path(sys.executable)
        cmd = [str(exe), str(root / "run_atelier.py"), "serve", "--quiet", "--wait-for-port",
               "--port", str(self.app.port)]
        try:
            subprocess.Popen(cmd, cwd=str(root), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, close_fds=True, env=winutil.clean_env(),
                             creationflags=winutil.creationflags(detached=True, new_group=True))
        except OSError:
            log.exception("Couldn't start the updated Atelier; start it again from its shortcut")
        self.app.request_shutdown()

    # ------------------------------------------------------------------ background
    def start(self) -> None:
        threading.Thread(target=self._loop, name="updater", daemon=True).start()

    def _busy(self) -> bool:
        try:
            if self.app.jobs.active():
                return True
            return any(d.get("state") in ("queued", "downloading", "verifying") for d in self.app.downloads.list())
        except Exception:
            return True

    def _loop(self) -> None:
        if self._stop.wait(60):   # let startup settle first
            return
        if not self.installing:
            self._prune()         # this version started fine; also clears what versions before 1.12 left behind
        while not self._stop.is_set():
            mode = self.app.settings.current.update_mode
            last = float(self.state.get("checked_at") or 0)
            if mode != "off" and time.time() - last > CHECK_EVERY:
                try:
                    pub = self.check()
                    if pub["available"] and mode == "auto":
                        while self._busy() and not self._stop.wait(60):
                            pass
                        if not self._stop.is_set():
                            self.install(restart=True)
                except UpdateError as exc:
                    log.info("Update check: %s", exc)
                except Exception:
                    log.exception("Update check failed")
            if self._stop.wait(1800):
                return

    def stop(self) -> None:
        self._stop.set()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


__all__ = ["Updater", "UpdateError", "is_newer", "parse_version", "sha256_file"]
