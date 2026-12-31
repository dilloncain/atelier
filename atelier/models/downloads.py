"""Download manager: resumable, hash-verified, duplicate-aware."""

from __future__ import annotations

import email.message
import hashlib
import logging
import os
import posixpath
import queue
import threading
import time
import urllib.parse
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .. import winutil
from ..events import EventBus
from ..util import human_bytes, read_json, sanitize_filename, write_json_atomic
from .hashing import HashIndex, file_sha256
from .inspect import PICKLE_EXTS, inspect_file
from .library import KINDS, MODEL_EXTS, ModelLibrary
from .netutil import NetError, open_url

log = logging.getLogger(__name__)
CHUNK = 1024 * 1024
FINAL_STATES = {"done", "duplicate", "error", "cancelled"}


class Cancelled(Exception):
    pass


class DownloadError(Exception):
    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class DownloadJob:
    id: str
    url: str
    kind: str
    filename: str = ""
    label: str = ""
    source: str = "url"                  # civitai | huggingface | url
    expected_sha256: str | None = None
    expected_size: int | None = None
    trusted: bool = False                # built-in download (allowed to be a pickle)
    force: bool = False                  # skip duplicate checks
    meta: dict[str, Any] | None = None   # Civitai version record for the sidecar
    preview_url: str | None = None
    state: str = "queued"                # queued | downloading | verifying | done | duplicate | error | cancelled
    done: int = 0
    total: int = 0
    speed: float = 0.0
    eta: float | None = None
    error: str | None = None
    message: str | None = None
    final_path: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    attempts: int = 0
    _cancel: bool = False
    _discard: bool = False

    def public(self) -> dict[str, Any]:
        data = {k: v for k, v in asdict(self).items() if not k.startswith("_") and k != "meta"}
        data["kind_label"] = KINDS.get(self.kind, {}).get("label", self.kind)
        data["has_meta"] = bool(self.meta)
        return data


def filename_from_headers(headers: Any) -> str | None:
    cd = headers.get("Content-Disposition") if headers else None
    if not cd:
        return None
    msg = email.message.Message()
    msg["content-disposition"] = cd
    name = msg.get_filename()
    return os.path.basename(name) if name else None


class DownloadManager:
    def __init__(self, *, library: ModelLibrary, hashes: HashIndex, bus: EventBus,
                 token_for: Callable[[str], Optional[str]], history_file: Path,
                 settings: Callable[[], Any]) -> None:
        self.library = library
        self.hashes = hashes
        self.bus = bus
        self._token_for = token_for
        self._settings = settings
        self.history_file = history_file
        self._lock = threading.RLock()
        self._jobs: dict[str, DownloadJob] = {}
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._workers: list[threading.Thread] = []
        self._stop = threading.Event()
        self._last_emit: dict[str, float] = {}
        self.allow_insecure_localhost = False  # tests only
        for raw in (read_json(history_file, []) or [])[-50:]:
            try:
                job = DownloadJob(**{k: v for k, v in raw.items() if k in DownloadJob.__dataclass_fields__})
            except TypeError:
                continue
            if job.state not in FINAL_STATES:
                job.state, job.error = "error", "Interrupted when Atelier closed — retry to resume"
            self._jobs[job.id] = job

    # -- lifecycle --------------------------------------------------------------
    def start(self) -> None:
        count = max(1, min(4, int(getattr(self._settings(), "max_parallel_downloads", 2))))
        for i in range(count):
            t = threading.Thread(target=self._worker, name=f"download-{i}", daemon=True)
            t.start()
            self._workers.append(t)

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            for job in self._jobs.values():
                job._cancel = True
        for _ in self._workers:
            self._queue.put("")
        self._save()

    # -- queueing ------------------------------------------------------------------
    def enqueue_url(self, url: str, *, kind: str, filename: str | None = None, label: str | None = None,
                    expected_sha256: str | None = None, expected_size: int | None = None,
                    trusted: bool = False, force: bool = False, meta: dict[str, Any] | None = None,
                    preview_url: str | None = None, source: str | None = None) -> DownloadJob:
        if kind not in KINDS:
            raise ValueError(f"Unknown model folder: {kind}")
        parsed = urllib.parse.urlsplit(url)
        local_test = (self.allow_insecure_localhost and parsed.scheme == "http"
                      and parsed.hostname in ("127.0.0.1", "localhost"))
        if parsed.scheme != "https" and not local_test:
            raise ValueError("Only https:// download links are supported")
        host = (parsed.hostname or "").lower()
        src = source or ("civitai" if "civitai." in host else "huggingface" if host.endswith("huggingface.co") else "url")
        name = sanitize_filename(filename) if filename else ""
        if name:
            self._check_extension(name, trusted)
        with self._lock:
            for job in self._jobs.values():  # one job per target: repeat clicks reuse it
                if job.state in ("queued", "downloading", "verifying") and job.url == url and job.kind == kind:
                    return job
            name = self._free_name(kind, name)
            job = DownloadJob(id=uuid.uuid4().hex[:12], url=url, kind=kind, filename=name,
                              label=label or name or posixpath.basename(parsed.path), source=src,
                              expected_sha256=(expected_sha256 or "").lower() or None,
                              expected_size=expected_size, trusted=trusted, force=force, meta=meta,
                              preview_url=preview_url)
            self._jobs[job.id] = job
        self._emit(job, force=True)
        self._queue.put(job.id)
        return job

    def _free_name(self, kind: str, name: str) -> str:
        """Two different files with the same name must not write to the same .part file at once."""
        busy = {j.filename.lower() for j in self._jobs.values()
                if j.state in ("queued", "downloading", "verifying") and j.kind == kind and j.filename}
        candidate, n = name, 2
        while name and candidate.lower() in busy:
            candidate = f"{Path(name).stem}_{n}{Path(name).suffix}"
            n += 1
        return candidate

    def _check_extension(self, name: str, trusted: bool) -> None:
        ext = Path(name).suffix.lower()
        if ext not in MODEL_EXTS:
            raise ValueError(f"“{name}” doesn't look like a model file")
        if ext in PICKLE_EXTS and not trusted and not self._settings().allow_pickle_downloads:
            raise ValueError(f"“{name}” is a pickle file ({ext}), which can run code when loaded. "
                             "Pick a .safetensors file, or allow pickle downloads in Settings.")

    def duplicate_of(self, sha256: str | None) -> list[str]:
        if not sha256:
            return []
        return [str(p) for p in self.hashes.find(sha256)]

    def cancel(self, job_id: str, discard: bool = False) -> DownloadJob:
        with self._lock:
            job = self._require(job_id)
            job._cancel = True
            job._discard = discard
            if job.state == "queued":
                job.state = "cancelled"
                job.finished = time.time()
                if discard:
                    self._discard_part(job)
        self._emit(job, force=True)
        return job

    def retry(self, job_id: str, force: bool = False) -> DownloadJob:
        with self._lock:
            job = self._require(job_id)
            if job.state not in ("error", "cancelled", "duplicate"):
                return job
            job.state, job.error, job.message = "queued", None, None
            job._cancel = job._discard = False
            job.attempts = 0
            job.force = force or job.force
            job.finished = None
        self._emit(job, force=True)
        self._queue.put(job.id)
        return job

    def dismiss(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job and job.state in FINAL_STATES:
                self._jobs.pop(job_id, None)
        self._save()
        self.bus.publish("download_removed", {"id": job_id})

    def clear_finished(self) -> None:
        with self._lock:
            for jid in [j.id for j in self._jobs.values() if j.state in FINAL_STATES]:
                self._jobs.pop(jid, None)
        self._save()
        self.bus.publish("downloads_cleared", {})

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)
        return [j.public() for j in jobs]

    def _require(self, job_id: str) -> DownloadJob:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"No download {job_id}")
        return job

    def _emit(self, job: DownloadJob, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_emit.get(job.id, 0) < 0.25:
            return
        self._last_emit[job.id] = now
        self.bus.publish("download", job.public())

    def _save(self) -> None:
        with self._lock:
            data = [asdict(j) for j in sorted(self._jobs.values(), key=lambda j: j.created)][-50:]
        for d in data:
            d.pop("_cancel", None)
            d.pop("_discard", None)
        try:
            write_json_atomic(self.history_file, data)
        except OSError:
            log.warning("Could not save download history", exc_info=True)

    # -- worker -------------------------------------------------------------------
    def _worker(self) -> None:
        while not self._stop.is_set():
            job_id = self._queue.get()
            if not job_id:
                continue
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job.state != "queued" or job._cancel:
                    continue
                job.state = "downloading"     # claimed: cancel + retry can leave the same job in the queue twice
            self._run_with_retries(job)
            self._save()

    def _run_with_retries(self, job: DownloadJob) -> None:
        delay = 2.0
        while True:
            job.attempts += 1
            try:
                if job._cancel or self._stop.is_set():
                    raise Cancelled()
                self._download(job)
                return
            except Cancelled:
                self._set_cancelled(job)
                return
            except DownloadError as exc:
                if exc.retryable and job.attempts < 4 and not job._cancel:
                    job.message = f"{exc} — retrying in {int(delay)} s"
                    self._emit(job, force=True)
                    self._pause(job, delay)
                    delay *= 2
                    continue
                job.state, job.error = "error", str(exc)
            except NetError as exc:
                retry = exc.status is None or exc.status >= 500 or exc.status == 429
                if retry and job.attempts < 4 and not job._cancel:
                    job.message = f"{exc.message} — retrying in {int(delay)} s"
                    self._emit(job, force=True)
                    self._pause(job, delay)
                    delay *= 2
                    continue
                job.state, job.error = "error", exc.message
            except ValueError as exc:
                job.state, job.error = "error", str(exc)
            except OSError as exc:
                job.state, job.error = "error", f"File error: {exc}"
            except Exception as exc:  # noqa: BLE001 - one bad download must not end the worker for all the others
                log.exception("Download %s failed", job.label)
                job.state, job.error = "error", f"Unexpected problem: {exc}"
            if job._cancel:
                self._set_cancelled(job)
                return
            job.finished = time.time()
            self._emit(job, force=True)
            self.bus.toast(f"Download failed: {job.label} — {job.error}", "error")
            return

    def _pause(self, job: DownloadJob, seconds: float) -> None:
        """Wait before a retry, but stop waiting as soon as the download is cancelled or Atelier closes."""
        end = time.monotonic() + seconds
        while time.monotonic() < end and not job._cancel and not self._stop.wait(0.2):
            pass

    def _set_cancelled(self, job: DownloadJob) -> None:
        job.state, job.message, job.error = "cancelled", "Cancelled", None
        job.finished = time.time()
        if job._discard:
            self._discard_part(job)
        self._emit(job, force=True)

    def _part_path(self, job: DownloadJob) -> Path:
        return self.library.kind_dir(job.kind) / (job.filename + ".part")

    def _discard_part(self, job: DownloadJob) -> None:
        if job.filename:
            try:
                self._part_path(job).unlink(missing_ok=True)
            except OSError:
                pass

    def _download(self, job: DownloadJob) -> None:
        dest_dir = self.library.kind_dir(job.kind)
        if job.expected_sha256 and not job.force:
            existing = self.duplicate_of(job.expected_sha256)
            if existing:
                self._finish_duplicate(job, existing[0], "Already in your library")
                return

        resume_from = 0
        if job.filename:
            part = self._part_path(job)
            # without a checksum, only continue a .part this same download wrote: it could be another file's
            if part.exists() and (job.expected_sha256 or job.done):
                resume_from = part.stat().st_size
        headers = {"Range": f"bytes={resume_from}-"} if resume_from else {}
        job.state, job.error, job.message = "downloading", None, "Connecting…"
        self._emit(job, force=True)
        try:
            resp = open_url(job.url, token=self._token_for(job.source), headers=headers, timeout=60)
        except NetError as exc:
            if exc.status != 416 or not resume_from:
                raise
            # Nothing left to send: the .part is complete (Atelier closed while checking it) or not this file.
            job.state, job.message = "verifying", "Verifying checksum…"
            self._emit(job, force=True)
            if job.expected_sha256 and file_sha256(part) == job.expected_sha256:
                job.done = job.total = resume_from
                self._store(job, dest_dir, part, job.expected_sha256)
                return
            part.unlink(missing_ok=True)
            job.done = 0
            raise DownloadError("The partial download couldn't be continued", retryable=True) from exc
        try:
            status = getattr(resp, "status", 200)
            if resume_from and status != 206:
                resume_from = 0
            if not job.filename:
                name = filename_from_headers(resp.headers) or posixpath.basename(
                    urllib.parse.urlsplit(resp.geturl()).path)
                job.filename = sanitize_filename(urllib.parse.unquote(name or "")) or f"model-{job.id}.safetensors"
                self._check_extension(job.filename, job.trusted)
                job.label = job.label or job.filename
                part = self._part_path(job)
                if part.exists() and status != 206:
                    part.unlink()
            part = self._part_path(job)
            length = int(resp.headers.get("Content-Length") or 0)
            total = 0
            content_range = resp.headers.get("Content-Range") or ""
            if content_range and "/" in content_range:
                tail = content_range.rsplit("/", 1)[1]
                total = int(tail) if tail.isdigit() else 0
            if not total:
                total = (resume_from + length) if length else (job.expected_size or 0)
            job.total = total
            free = winutil.disk_free(dest_dir)
            if free is not None and total and total - resume_from > free - 512 * 1024 * 1024:
                raise DownloadError(f"Not enough disk space: {human_bytes(total - resume_from)} needed, "
                                    f"{human_bytes(free)} free")
            digest = hashlib.sha256()
            if resume_from:
                with open(part, "rb") as fh:
                    while True:
                        block = fh.read(CHUNK * 8)
                        if not block:
                            break
                        digest.update(block)
            job.done = resume_from
            job.message = None
            started = time.monotonic()
            window: list[tuple[float, int]] = [(started, job.done)]
            with open(part, "ab" if resume_from else "wb") as out:
                while True:
                    if job._cancel or self._stop.is_set():
                        raise Cancelled()
                    try:
                        chunk = resp.read(CHUNK)
                    except (OSError, ValueError) as exc:
                        raise DownloadError(f"Connection dropped ({exc})", retryable=True) from exc
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    job.done += len(chunk)
                    now = time.monotonic()
                    window.append((now, job.done))
                    while len(window) > 2 and now - window[0][0] > 4:
                        window.pop(0)
                    span = now - window[0][0]
                    if span > 0.2:
                        job.speed = (job.done - window[0][1]) / span
                        job.eta = (total - job.done) / job.speed if (total and job.speed) else None
                    self._emit(job)
        finally:
            resp.close()

        if total and job.done < total:
            raise DownloadError(f"Download incomplete ({human_bytes(job.done)} of {human_bytes(total)})",
                                retryable=True)
        job.state, job.message = "verifying", "Verifying checksum…"
        self._emit(job, force=True)
        sha = digest.hexdigest()
        if job.expected_sha256 and sha != job.expected_sha256:
            part.unlink(missing_ok=True)
            raise DownloadError("Checksum mismatch — the file was corrupted in transit. Retry the download.",
                                retryable=False)
        self._store(job, dest_dir, part, sha)

    def _store(self, job: DownloadJob, dest_dir: Path, part: Path, sha: str) -> None:
        """Put a complete, checked .part in place."""
        if not job.force:
            dupes = self.duplicate_of(sha)
            if dupes:
                part.unlink(missing_ok=True)
                self._finish_duplicate(job, dupes[0], "Identical file already in your library — not saved twice")
                return
        final = dest_dir / job.filename
        if final.exists():
            existing_sha = self.hashes.get(final) or self.hashes.hash_now(final, timeout=600)
            if existing_sha == sha:
                part.unlink(missing_ok=True)
                self._finish_duplicate(job, str(final), "Already downloaded")
                return
            stem, ext = final.stem, final.suffix
            n = 2
            while final.exists():
                final = dest_dir / f"{stem}_{n}{ext}"
                n += 1
        part.replace(final)
        self.hashes.put(final, sha)
        note = None
        if job.kind == "checkpoints" and final.suffix.lower() == ".gguf" and "wan" in final.name.lower():
            final = self.library.move_kind(final, "diffusion_models")       # Wan GGUF models from Civitai
            note = "Moved to diffusion_models — it's a Wan video model for the Video page"
        elif job.kind == "checkpoints" and final.suffix.lower() in (".safetensors", ".sft"):
            info = inspect_file(final, "checkpoints")
            if info.arch == "wan":
                final = self.library.move_kind(final, "diffusion_models")
                note = "Moved to diffusion_models — it's a Wan video model for the Video page"
            elif info.role == "diffusion" or (info.arch in ("zimage", "flux", "lumina2", "qwen_image")
                                            and info.role != "checkpoint"):
                final = self.library.move_kind(final, "diffusion_models")
                note = "Moved to diffusion_models — it's a diffusion-model-only file, not a full checkpoint"
        self._write_sidecars(job, final)
        job.final_path = str(final)
        job.state = "done"
        job.message = note or f"Saved to {KINDS[job.kind]['label'] if not note else 'Diffusion models'}"
        job.finished = time.time()
        job.eta = None
        self.library.invalidate()
        self._emit(job, force=True)
        self.bus.publish("models_changed", {"kind": job.kind})
        self.bus.toast(f"Downloaded {final.name}", "success")

    def _finish_duplicate(self, job: DownloadJob, existing: str, why: str) -> None:
        job.state = "duplicate"
        job.final_path = existing
        job.message = f"{why}: {Path(existing).name}"
        job.finished = time.time()
        self._emit(job, force=True)

    def _write_sidecars(self, job: DownloadJob, final: Path) -> None:
        if job.meta:
            try:
                self.library.write_civitai(final, job.meta)
            except OSError:
                log.warning("Could not write Civitai metadata for %s", final, exc_info=True)
        if job.preview_url and self._settings().download_previews:
            try:
                with open_url(job.preview_url, timeout=30) as resp:
                    data = resp.read(20 * 1024 * 1024)
                ext = Path(urllib.parse.urlsplit(job.preview_url).path).suffix or ".jpg"
                self.library.save_preview(final, data, ext)
            except (NetError, OSError) as exc:
                log.info("No preview for %s: %s", final.name, exc)
