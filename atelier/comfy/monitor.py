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
from .jobs import OUTPUT_KEYS, JobTracker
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
            except (WebSocketClosed, WebSocketError, OSError) as exc:
                log.debug("ComfyUI websocket ended: %s", exc)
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
                self._on_message(msg)
            elif opcode == OP_BINARY:
                self._on_binary(payload)

    def _refresh_queue(self) -> None:
        try:
            q = self.client.queue()
        except ComfyError:
            return
        running = q.get("queue_running") or []
        pending = q.get("queue_pending") or []
        self.queue_counts = {"running": len(running), "pending": len(pending)}
        self.bus.publish("queue", self.queue_counts, sticky=True)
        pending_ids = [item[1] for item in sorted(pending, key=lambda it: it[0]) if len(item) > 1]
        self.jobs.set_queue_positions(pending_ids)
        live = {item[1] for item in running + pending if len(item) > 1}
        for job in self.jobs.active():
            if job.id not in live:
                self._resolve_finished(job.id)

    def _resolve_finished(self, prompt_id: str) -> None:
        """A job vanished from the queue without a completion event — ask /history."""
        try:
            entry = self.client.history(prompt_id)
        except ComfyError:
            return
        if not entry:
            return
        status = entry.get("status") or {}
        outputs = []
        for node_out in (entry.get("outputs") or {}).values():
            for img in [x for k in OUTPUT_KEYS for x in (node_out.get(k) or [])]:
                if img.get("type", "output") == "output":
                    outputs.append({"filename": img.get("filename"), "subfolder": img.get("subfolder", ""),
                                    "type": "output"})
        if status.get("status_str") == "error":
            self.jobs.finish(prompt_id, "error", error=_error_from_messages(status.get("messages")))
        elif status.get("completed") or status.get("status_str") == "success":
            self.jobs.finish(prompt_id, "done", outputs=outputs)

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
