"""Background connection to ComfyUI: status, live progress and previews."""

from __future__ import annotations

import json
import logging
import socket
import struct
import threading
import time
import uuid
from typing import Any, Callable, Optional

from ..events import EventBus
from .client import ComfyClient, ComfyError
from .jobs import ACTIVE_STATES, OUTPUT_KEYS, Job, JobTracker
from .ws import OP_BINARY, OP_TEXT, WebSocketClient, WebSocketClosed, WebSocketError

log = logging.getLogger(__name__)

PREVIEW_IMAGE = 1
PREVIEW_IMAGE_WITH_METADATA = 4
_IMAGE_TYPES = {1: "image/jpeg", 2: "image/png"}


class ComfyMonitor:
    """Keeps one WebSocket open to ComfyUI and republishes what happens.

    * ``comfy`` (sticky) — online/offline + version + GPU summary
    * ``stats`` — VRAM / RAM every few seconds while online
    * ``queue`` — number of running / pending prompts
    * ``job`` — progress of prompts Atelier submitted (via :class:`JobTracker`)
    * ``preview`` — a new live preview frame is available at ``/api/preview``
    """

    def __init__(self, client: ComfyClient, bus: EventBus, jobs: JobTracker,
                 status_extra: Callable[[], dict[str, Any]] | None = None) -> None:
        self.client = client
        self.bus = bus
        self.jobs = jobs
        self.client_id = uuid.uuid4().hex
        self._status_extra = status_extra or (lambda: {})
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._stats_thread: Optional[threading.Thread] = None
        self._ws: Optional[WebSocketClient] = None
        self._lock = threading.Lock()
        self.online = False
        self.system: dict[str, Any] = {}
        self.queue_counts = {"running": 0, "pending": 0}
        self._preview: tuple[int, str | None, bytes, str] = (0, None, b"", "image/jpeg")
        self._object_info_cache: dict[str, tuple[float, dict]] = {}

    # -- lifecycle ------------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="comfy-monitor", daemon=True)
        self._thread.start()
        self._stats_thread = threading.Thread(target=self._stats_loop, name="comfy-stats", daemon=True)
        self._stats_thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        ws = self._ws
        if ws:
            ws.close()

    def reconnect(self) -> None:
        """Drop the current socket (e.g. after host/port settings changed)."""
        self.client_id = uuid.uuid4().hex     # see _run: an id is only reused once ComfyUI has let go of it
        ws = self._ws
        if ws:
            ws.close()
        self._wake.set()

    def poke(self) -> None:
        """Check connectivity now instead of waiting for the next poll."""
        self._wake.set()

    # -- status ---------------------------------------------------------------
    def _set_online(self, online: bool) -> None:
        changed = online != self.online
        self.online = online
        if online:
            try:
                self.system = self.client.system_stats()
            except ComfyError:
                pass
        if changed:
            log.info("ComfyUI is %s", "online" if online else "offline")
            if not online:
                self.jobs.mark_lost()
                self.queue_counts = {"running": 0, "pending": 0}
                self.bus.publish("queue", self.queue_counts, sticky=True)
            self._object_info_cache.clear()
        self.publish_status()

    def status(self) -> dict[str, Any]:
        system = self.system.get("system", {}) if self.online else {}
        devices = self.system.get("devices", []) if self.online else []
        gpu = devices[0] if devices else {}
        data = {
            "online": self.online,
            "url": self.client.base_url,
            "version": system.get("comfyui_version"),
            "python": (system.get("python_version") or "").split(" ")[0] or None,
            "torch": system.get("pytorch_version"),
            "argv": system.get("argv"),
            "gpu": _gpu_name(gpu.get("name") or ""),
            "vram_total": gpu.get("vram_total"),
            "vram_free": gpu.get("vram_free"),
            "ram_total": system.get("ram_total"),
            "ram_free": system.get("ram_free"),
        }
        data.update(self._status_extra())
        return data

    def publish_status(self) -> None:
        self.bus.publish("comfy", self.status(), sticky=True)

    # -- previews -------------------------------------------------------------
    def latest_preview(self) -> tuple[int, str | None, bytes, str]:
        with self._lock:
            return self._preview

    def _store_preview(self, data: bytes, mime: str, job_id: str | None) -> None:
        with self._lock:
            seq = self._preview[0] + 1
            self._preview = (seq, job_id, data, mime)
        self.bus.publish("preview", {"seq": seq, "job": job_id})

    # -- cached object_info -------------------------------------------------------
    def node_info(self, node_class: str, max_age: float = 300) -> dict:
        now = time.monotonic()
        cached = self._object_info_cache.get(node_class)
        if cached and now - cached[0] < max_age:
            return cached[1]
        data = self.client.object_info(node_class).get(node_class, {})
        self._object_info_cache[node_class] = (now, data)
        return data

    def combo_options(self, node_class: str, input_name: str) -> list[str]:
        try:
            info = self.node_info(node_class)
        except (ComfyError, ValueError):
            return []
        for section in ("required", "optional"):
            spec = (info.get("input", {}).get(section, {}) or {}).get(input_name)
            if not spec:
                continue
            first = spec[0]
            if isinstance(first, list):
                return [str(x) for x in first]
            if first == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
                return [str(x) for x in spec[1].get("options", [])]
        return []

    def has_nodes(self, names: list[str]) -> dict[str, bool]:
        result = {}
        for name in names:
            try:
                result[name] = bool(self.node_info(name, max_age=600))
            except ComfyError:
                result[name] = False
        return result

    def invalidate_object_info(self) -> None:
        self._object_info_cache.clear()

    # -- loops ------------------------------------------------------------------
    def _stats_loop(self) -> None:
        last: dict[str, Any] = {}
        while not self._stop.wait(3.0):
            if not self.online:
                continue
            if self.jobs.active():
                try:
                    self.reconcile()
                except Exception:
                    log.exception("Checking ComfyUI's queue failed")
            try:
                self.system = self.client.system_stats()
            except ComfyError:
                continue
            status = self.status()
            stats = {k: status[k] for k in ("vram_total", "vram_free", "ram_total", "ram_free")}
            if stats != last:
                last = stats
                self.bus.publish("stats", stats, sticky=True)

    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            if not self.client.ping(timeout=2.0):
                if self.online:
                    self._set_online(False)
                self._wake.wait(min(backoff, 5.0))
                self._wake.clear()
                backoff = min(backoff * 1.5, 5.0)
                continue
            backoff = 1.0
            try:
                self._session()
            except WebSocketClosed as exc:
                log.debug("ComfyUI websocket ended: %s", exc)
            except Exception as exc:  # noqa: BLE001 - this thread must survive, or nothing updates until a restart
                log.warning("ComfyUI connection problem, reconnecting: %s", exc)
                # ComfyUI may still hold the old socket. When it lets go of it, it forgets whichever client uses
                # that id, so coming back with the same one could leave us connected but never told anything.
                self.client_id = uuid.uuid4().hex
            finally:
                ws, self._ws = self._ws, None
                if ws:
                    ws.close()
            if self._stop.is_set():
                break
            if not self.client.ping(timeout=2.0):
                self._set_online(False)
            self._wake.wait(1.0)
            self._wake.clear()

    def _session(self) -> None:
        ws = WebSocketClient(self.client.host, self.client.port, f"/ws?clientId={self.client_id}", timeout=10)
        ws.connect()
        self._ws = ws
        self._set_online(True)
        self._refresh_queue()
        ws.settimeout(30)
        while not self._stop.is_set():
            try:
                opcode, payload = ws.recv()
            except socket.timeout:
                ws.ping()
                continue
            if opcode == OP_TEXT:
                try:
                    msg = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                try:
                    self._on_message(msg)
                except Exception:
                    log.exception("Could not handle a ComfyUI message")
            elif opcode == OP_BINARY:
                self._on_binary(payload)

    def reconcile(self) -> None:
        """Compare Atelier's jobs with ComfyUI's queue, so a missed event can't leave one waiting forever."""
        self._refresh_queue()

    def cancel(self, job_ids: list[str]) -> int:
        """Stop these jobs, whether they are waiting or running. Raises ComfyError if ComfyUI can't be reached.

        A waiting job can start in the moment between the click and the request. ComfyUI ignores the removal then,
        so ask what is running afterwards and interrupt that, instead of trusting the state we had.
        """
        ids = [i for i in job_ids if (j := self.jobs.get(i)) and j.state in ACTIVE_STATES]
        if not ids:
            return 0
        for i in ids:
            self.jobs.mark_stopping(i)
        self.client.queue_delete(ids)
        self._refresh_queue(strict=True)
        return len(ids)

    def _refresh_queue(self, strict: bool = False) -> None:
        before = self.jobs.active()           # listed first: a job added after the reply is not a missing one
        try:
            q = self.client.queue()
        except ComfyError:
            if strict:
                raise
            return
        running = q.get("queue_running") or []
        pending = q.get("queue_pending") or []
        counts = {"running": len(running), "pending": len(pending)}
        if counts != self.queue_counts:
            self.queue_counts = counts
            self.bus.publish("queue", counts, sticky=True)
        pending_ids = [item[1] for item in sorted(pending, key=lambda it: it[0]) if len(item) > 1]
        self.jobs.set_queue_positions(pending_ids)
        running_ids = {item[1] for item in running if len(item) > 1}
        live = running_ids | set(pending_ids)
        if not running:
            self.jobs.running_id = None
        for job in before:
            if job.id in running_ids and job.state == "queued":
                self.jobs.on_execution_start(job.id)      # its start message was missed
            if job.id not in live:
                self._resolve_finished(job)
            elif job.stopping and job.id in running_ids:
                try:                          # repeated until it stops: one sent as a job starts can be missed
                    self.client.interrupt(job.id)
                except ComfyError:
                    if strict:
                        raise

    def _resolve_finished(self, job: Job) -> None:
        """A job vanished from the queue without a completion event — ask /history."""
        prompt_id = job.id
        try:
            entry = self.client.history(prompt_id)
        except ComfyError:
            return
        if not entry:                         # never ran: removed by us, or cleared in ComfyUI or Krita
            if job.stopping:
                self.jobs.finish(prompt_id, "interrupted", error="Removed from the queue")
            else:
                self.jobs.finish(prompt_id, "lost", error="ComfyUI no longer has this job in its queue")
            return
        status = entry.get("status") or {}
        outputs = []
        for node_out in (entry.get("outputs") or {}).values():
            for img in [x for k in OUTPUT_KEYS for x in (node_out.get(k) or [])]:
                if img.get("type", "output") == "output":
                    outputs.append({"filename": img.get("filename"), "subfolder": img.get("subfolder", ""),
                                    "type": "output"})
        if any(isinstance(m, (list, tuple)) and m and m[0] == "execution_interrupted" for m in status.get("messages") or []):
            self.jobs.finish(prompt_id, "interrupted", error="Stopped")
        elif status.get("status_str") == "error":
            self.jobs.finish(prompt_id, "error", error=_error_from_messages(status.get("messages")))
        elif status.get("completed") or status.get("status_str") == "success":
            self.jobs.finish(prompt_id, "done", outputs=outputs)
        else:                                 # finished, but this ComfyUI doesn't say how
            self.jobs.finish(prompt_id, "done" if outputs else "lost", outputs=outputs,
                             error=None if outputs else "ComfyUI finished this job without a result")

    def _on_message(self, msg: dict) -> None:
        kind = msg.get("type")
        data = msg.get("data") or {}
        pid = data.get("prompt_id")
        if kind == "status":
            remaining = (((data.get("status") or {}).get("exec_info") or {}).get("queue_remaining"))
            if remaining is not None:
                self._refresh_queue()
        elif kind == "execution_start":
            self.jobs.on_execution_start(pid)
        elif kind == "execution_cached":
            self.jobs.on_cached(pid, data.get("nodes") or [])
        elif kind == "executing":
            node = data.get("node")
            self.jobs.on_executing(pid, node)
            if node is None and pid:
                job = self.jobs.get(pid)
                if job and job.state == "running":
                    self._finish_success(pid)
        elif kind == "progress":
            self.jobs.on_progress(pid, data.get("node"), int(data.get("value") or 0), int(data.get("max") or 0))
        elif kind == "executed":
            self.jobs.on_executed(pid, data.get("node"), data.get("output"))
        elif kind == "execution_success":
            self._finish_success(pid)
        elif kind == "execution_error":
            msg_text = data.get("exception_message") or "Generation failed"
            node_type = data.get("node_type")
            text = f"{node_type}: {msg_text}" if node_type else msg_text
            self.jobs.finish(pid, "error", error=text.strip())
            self.bus.toast(f"Generation failed — {text.strip()[:200]}", "error")
        elif kind == "execution_interrupted":
            self.jobs.finish(pid, "interrupted", error="Stopped")

    def _finish_success(self, pid: str | None) -> None:
        if not pid:
            return
        job = self.jobs.get(pid)
        if job is None or job.state not in ("queued", "running"):
            return
        outputs = list(job.outputs)
        if not outputs:
            try:
                entry = self.client.history(pid) or {}
                for node_out in (entry.get("outputs") or {}).values():
                    for img in [x for k in OUTPUT_KEYS for x in (node_out.get(k) or [])]:
                        if img.get("type", "output") == "output":
                            outputs.append({"filename": img.get("filename"),
                                            "subfolder": img.get("subfolder", ""), "type": "output"})
            except ComfyError:
                pass
        self.jobs.finish(pid, "done", outputs=outputs)

    def _on_binary(self, payload: bytes) -> None:
        if len(payload) < 8:
            return
        (event,) = struct.unpack(">I", payload[:4])
        if event == PREVIEW_IMAGE:
            (image_type,) = struct.unpack(">I", payload[4:8])
            self._store_preview(payload[8:], _IMAGE_TYPES.get(image_type, "image/jpeg"), self.jobs.running_id)
        elif event == PREVIEW_IMAGE_WITH_METADATA:
            (meta_len,) = struct.unpack(">I", payload[4:8])
            try:
                meta = json.loads(payload[8:8 + meta_len].decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                meta = {}
            mime = meta.get("image_type") or "image/jpeg"
            self._store_preview(payload[8 + meta_len:], mime, meta.get("prompt_id") or self.jobs.running_id)


def _gpu_name(raw: str) -> str | None:
    """'cuda:0 NVIDIA GeForce RTX 5090 : cudaMallocAsync' -> 'NVIDIA GeForce RTX 5090'."""
    import re
    name = re.sub(r"^\w+:\d+\s+", "", raw).split(" : ")[0].strip()
    return name or None


def _error_from_messages(messages: Any) -> str:
    for m in messages or []:
        if isinstance(m, list) and len(m) == 2 and m[0] == "execution_error" and isinstance(m[1], dict):
            d = m[1]
            text = d.get("exception_message") or "Generation failed"
            return f"{d.get('node_type')}: {text}".strip() if d.get("node_type") else text
    return "Generation failed (see the ComfyUI log)"
