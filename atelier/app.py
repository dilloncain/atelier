"""Composition root: builds every service and runs the web server."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from . import __version__, winutil
from .addons import Addons
from .closewatch import CloseWatcher
from .comfy.client import ComfyClient
from .comfy.doctor import Doctor
from .comfy.jobs import Job, JobTracker
from .comfy.monitor import ComfyMonitor
from .comfy.process import ComfySupervisor, SupervisorError
from .config import AppPaths, ComfyPaths, SettingsStore, comfy_paths
from .describe import Describer
from .events import EventBus
from .gallery import Gallery
from .httpd import AtelierServer, SecurityPolicy, StaticFiles
from .idleunload import IdleUnloader
from .krita import KritaService, pykrita_dirs
from .locate import extra_dirs
from .models.civitai import CivitaiClient
from .models.downloads import DownloadManager
from .models.hashing import HashIndex
from .models.huggingface import HuggingFaceClient
from .models.library import ModelLibrary
from .models.profiles import ProfileStore
from .secrets import SecretStore
from .stores import CollectionStore, FavoritesStore, builtin_snippets, builtin_styles
from .tags import TagIndex
from .studio import Studio
from .texture import TextureStudio
from .materials import MaterialStudio
from .model3d import Model3DStudio
from .thumbs import Thumbnailer
from .updater import Updater
from .util import read_json, write_json_atomic
from .video import VideoStudio

log = logging.getLogger(__name__)


class App:
    def __init__(self, root: Path, *, port: int | None = None, host: str = "127.0.0.1") -> None:
        self.paths = AppPaths(root.resolve())
        self.paths.ensure()
        data = self.paths.data
        self.settings = SettingsStore(data / "settings.json")
        self.port = self.settings.current.port if port is None else port
        self.host = host
        self.started_at = time.time()
        self.stopping = threading.Event()
        self.bus = EventBus()
        self.secrets = SecretStore(data / "secrets.json")

        self.comfy = ComfyClient(self._comfy_address)
        self.jobs = JobTracker(self.bus, on_finished=self._job_finished)
        self.supervisor = ComfySupervisor(
            settings=lambda: self.settings.current, paths=self.comfy_paths, client=self.comfy, bus=self.bus,
            log_dir=self.paths.logs, data_dir=data, pre_launch=lambda: self.doctor.pre_launch())
        self.monitor = ComfyMonitor(self.comfy, self.bus, self.jobs,
                                    status_extra=lambda: {"supervisor": self.supervisor.info()})
        self.hashes = HashIndex(data / "hashes.json", self.bus, busy=lambda: bool(self.jobs.running_id))
        self.library = ModelLibrary(lambda: self.comfy_paths().models, self.hashes, self.bus,
                                    data / "model_info.json", extra_dirs=lambda: extra_dirs(self.comfy_paths().root))
        self.civitai = CivitaiClient(lambda: self.secrets.get("civitai"))
        self.hf = HuggingFaceClient(lambda: self.secrets.get("huggingface"))
        self.downloads = DownloadManager(library=self.library, hashes=self.hashes, bus=self.bus,
                                         token_for=self._token_for, history_file=data / "downloads.json",
                                         settings=lambda: self.settings.current)
        self.profiles = ProfileStore(data / "profiles.json")
        self.gallery = Gallery(lambda: self.comfy_paths().output, data / "gallery.json",
                               data / "gallery_index.json", self.bus)
        self.thumbs = Thumbnailer(data / "thumbs", lambda: self.comfy_paths().python,
                                  self.paths.package / "tools" / "thumbworker.py")
        self.describer = Describer(self)
        self.updater = Updater(self)
        self.video = VideoStudio(self)
        self.studio = Studio(self)
        self.addons = Addons(self)
        self.texture = TextureStudio(self)
        self.materials = MaterialStudio(self)
        self.model3d = Model3DStudio(self)
        self.krita = KritaService(self)
        self.stop_comfy_on_exit = False
        self.prompt_inbox: dict | None = None    # a prompt sent by another program while no window was open
        self.closewatch = CloseWatcher(self)
        self.idleunload = IdleUnloader(self)
        self.doctor = Doctor(self)
        self.styles = CollectionStore(data / "styles.json", seed=builtin_styles)
        self.snippets = CollectionStore(data / "snippets.json", seed=builtin_snippets)
        self.recipes = CollectionStore(data / "recipes.json")   # profiles (called recipes before 1.5)
        self.history = CollectionStore(data / "history.json", cap=400)
        self.favorites = FavoritesStore(data / "favorites.json")
        self.tags = TagIndex(self._tag_sources)
        self.wildcards_dir = data / "wildcards"
        self.wildcards_dir.mkdir(parents=True, exist_ok=True)
        self.ui_state_file = data / "ui_state.json"
        self._ui_lock = threading.Lock()
        self.server: AtelierServer | None = None
        self.settings.on_change(self._settings_changed)

    # -- helpers ----------------------------------------------------------------
    def comfy_paths(self) -> ComfyPaths:
        return comfy_paths(self.settings.current, self.paths.root)

    def _comfy_address(self) -> tuple[str, int]:
        s = self.settings.current
        host = "127.0.0.1" if s.comfy_host in ("", "0.0.0.0", "::") else s.comfy_host
        return host, s.comfy_port

    def _token_for(self, source: str) -> str | None:
        if source == "civitai":
            return self.secrets.get("civitai")
        if source == "huggingface":
            return self.secrets.get("huggingface")
        return None

    def _tag_sources(self) -> list[Path]:
        choice = self.settings.current.tag_source
        if choice == "off":
            return []
        own = sorted((self.paths.data / "tags").glob("*.csv"))
        if own:
            return own
        names = ["Danbooru.csv"] + (["Danbooru NSFW.csv"] if choice == "danbooru_nsfw" else [])
        for base in [*pykrita_dirs(), self.paths.root.parent / "tmp_plugin"]:
            folder = base / "ai_diffusion" / "tags"
            if folder.is_dir():
                return [folder / n for n in names if (folder / n).is_file()]
        return []

    def _settings_changed(self, _settings, changed: set[str]) -> None:
        from .config import COMFY_CONNECTION
        if changed & COMFY_CONNECTION:
            self.monitor.reconnect()
        self.bus.publish("settings", {"changed": sorted(changed)})

    def ui_state(self) -> dict[str, Any]:
        return read_json(self.ui_state_file, {}) or {}

    def set_ui_state(self, key: str, value: Any) -> None:
        with self._ui_lock:
            data = self.ui_state()
            data[key] = value
            write_json_atomic(self.ui_state_file, data)

    # -- job completion -------------------------------------------------------------
    def _job_finished(self, job: Job) -> None:
        if (job.summary or {}).get("studio"):    # takes, frames, music and upscales belong to a Studio shot
            def studio_done() -> None:           # off the monitor thread: it reads the new clip with a helper
                try:
                    self.studio.on_finished(job)
                except Exception:
                    log.exception("Studio job %s", job.id)
                if (job.summary or {}).get("video") and job.state == "done":
                    try:
                        self.video.on_finished(job)   # a Wan take also shows on the Video page
                    except Exception:
                        log.exception("Could not register video for %s", job.id)
            threading.Thread(target=studio_done, name=f"studio-{job.id[:8]}", daemon=True).start()
            return
        if (job.summary or {}).get("material"):  # Tatami maps, painted textures, seam repairs: the Materials page
            threading.Thread(target=self.materials.on_job, args=(job,), name=f"material-{job.id[:8]}",
                             daemon=True).start()
            return
        if (job.summary or {}).get("texture"):   # tiles and seed checks: the Texture page blends them, not the Gallery
            try:
                self.texture.on_job(job)
            except Exception:
                log.exception("Texture job %s", job.id)
            return
        if job.state != "done" or not job.outputs:
            return
        if (job.summary or {}).get("model3d"):
            try:
                self.model3d.on_finished(job)
            except Exception:
                log.exception("Could not register the 3D model of %s", job.id)
            return
        if (job.summary or {}).get("video"):
            try:
                self.video.on_finished(job)
            except Exception:
                log.exception("Could not register video for %s", job.id)
            return
        try:
            items = self.gallery.add_outputs(job.outputs)
        except Exception:
            log.exception("Could not register outputs for %s", job.id)
            return
        self.bus.publish("job_outputs", {"job": job.id, "batch": job.batch_id, "items": items,
                                         "variant": job.variant})
        history_id = (job.summary or {}).get("history_id")
        if history_id and items:
            entry = self.history.get(history_id)
            if entry and not entry.get("thumb"):
                self.history.upsert({"id": history_id, "thumb": items[0]["id"]})

    # -- lifecycle ------------------------------------------------------------------
    def start(self) -> None:
        from .migrations import run_migrations

        run_migrations(self)
        self.hashes.start()
        self.downloads.start()
        self.gallery.start_indexer()
        self.gallery.start_watcher()
        self.supervisor.detect()
        self.supervisor.start_watchdog()
        self.monitor.start()
        self.updater.start()
        self.closewatch.start()
        self.idleunload.start()
        threading.Thread(target=self._warm_up, name="warm-up", daemon=True).start()
        if self.settings.current.comfy_autostart and self.supervisor.state == "stopped":
            threading.Thread(target=self._autostart, name="comfy-autostart", daemon=True).start()
        self.server = AtelierServer(self.host, self.port, self._router(), StaticFiles(self.paths.web),
                                    SecurityPolicy(self.port))
        actual = self.server.server_address[1]
        if actual != self.port:
            self.port = actual
            self.server.security = SecurityPolicy(actual)
        log.info("Atelier %s listening on http://%s:%s", __version__, self.host, self.port)

    def _router(self):
        from .api import build_router
        return build_router(self)

    def _autostart(self) -> None:
        try:
            self.supervisor.start()
        except SupervisorError as exc:
            self.bus.toast(str(exc), "error")
        except Exception:
            log.exception("Auto-start of ComfyUI failed")

    def _warm_up(self) -> None:
        try:
            self.library.scan(force=True)
        except Exception:
            log.exception("Initial model scan failed")

    def serve_forever(self) -> None:
        assert self.server is not None
        try:
            self.server.serve_forever(poll_interval=0.5)
        finally:
            self.shutdown()

    def request_shutdown(self) -> None:
        threading.Thread(target=self._shutdown_server, name="shutdown", daemon=True).start()

    def _shutdown_server(self) -> None:
        time.sleep(0.3)  # let the HTTP response go out first
        if self.server:
            self.server.shutdown()

    def shutdown(self) -> None:
        if self.stopping.is_set():
            return
        self.stopping.set()
        log.info("Shutting down")
        for step in (self.monitor.stop, self.downloads.stop, self.hashes.stop, self.hashes.flush,
                     self.gallery.stop, self.gallery.flush, self.thumbs.close, self.describer.close, self.updater.stop,
                     self.closewatch.stop, self.idleunload.stop, self.supervisor.shutdown):
            try:
                step()
            except Exception:
                log.exception("Shutdown step failed")
        if (self.settings.current.comfy_stop_on_exit or self.stop_comfy_on_exit) and self.supervisor.managed:
            try:
                self.supervisor.stop()
            except Exception:
                log.exception("Could not stop ComfyUI")
        if self.server:
            try:
                self.server.server_close()
            except OSError:
                pass

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def open_ui(self) -> str:
        return winutil.open_app_window(self.url, self.settings.current.open_on_launch)
