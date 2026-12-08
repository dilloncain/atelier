"""Starts, stops and watches the ComfyUI process."""

from __future__ import annotations

import logging
import os
import shlex
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

from .. import winutil
from ..config import ComfyPaths, Settings
from ..events import EventBus
from ..util import read_json, write_json_atomic
from .client import ComfyClient

log = logging.getLogger(__name__)

STATES = ("stopped", "starting", "running", "stopping", "crashed", "external")


class SupervisorError(RuntimeError):
    pass


class ComfySupervisor:
    """Owns the ComfyUI process when Atelier launched it.

    If ComfyUI is already running (started some other way) it is shown as
    ``external``: Atelier uses it but won't stop it without an explicit,
    confirmed request. A ComfyUI that Atelier started in a previous session is
    re-adopted via its PID file, so it can still be stopped and its log tailed.
    """

    def __init__(self, *, settings: Callable[[], Settings], paths: Callable[[], ComfyPaths],
                 client: ComfyClient, bus: EventBus, log_dir: Path, data_dir: Path,
                 pre_launch: Callable[[], list[str]] | None = None) -> None:
        self._settings = settings
        self._paths = paths
        self.client = client
        self.bus = bus
        self.log_dir = log_dir
        self.pid_file = data_dir / "comfyui.pid.json"
        self._pre_launch = pre_launch or (lambda: [])
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen] = None
        self._adopted_pid: Optional[int] = None
        # On Windows a venv's python.exe is a small launcher that spawns the real
        # interpreter as a child, so the PID that listens on the port differs.
        self._server_pid: Optional[int] = None
        self._log_handle = None
        self.state = "stopped"
        self.message = ""
        self.started_at: Optional[float] = None
        self._intentional_stop = False
        self._restarts: deque[float] = deque(maxlen=5)
        self._watch_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    # -- info -----------------------------------------------------------------
    @property
    def log_file(self) -> Path:
        return self.log_dir / "comfyui.log"

    @property
    def managed(self) -> bool:
        return self._proc is not None or self._adopted_pid is not None

    @property
    def pid(self) -> Optional[int]:
        if self._proc is not None:
            return self._proc.pid
        return self._adopted_pid

    def info(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "managed": self.managed,
            "pid": self.pid,
            "message": self.message,
            "started_at": self.started_at,
            "log": str(self.log_file),
        }

    def _set_state(self, state: str, message: str = "") -> None:
        self.state = state
        self.message = message
        log.info("ComfyUI supervisor: %s %s", state, message)
        self.bus.publish("supervisor", self.info(), sticky=True)

    # -- lifecycle ---------------------------------------------------------------
    def start_watchdog(self) -> None:
        self._watch_thread = threading.Thread(target=self._watch, name="comfy-supervisor", daemon=True)
        self._watch_thread.start()

    def shutdown(self) -> None:
        self._stop_event.set()

    def detect(self) -> None:
        """Figure out the initial state: re-adopt our old process or mark external."""
        online = self.client.ping(timeout=2.0)
        record = read_json(self.pid_file, {}) or {}
        pid = int(record.get("pid") or 0)
        server_pid = int(record.get("server_pid") or 0)
        if online:
            listening = winutil.pid_listening_on(self.client.port)
            ours = listening is not None and listening in {pid, server_pid}
            if pid and (ours or (listening is None and winutil.pid_alive(pid))):
                self._adopted_pid = pid
                self._server_pid = server_pid or None
                self.started_at = record.get("started_at")
                self._set_state("running", "Re-attached to the ComfyUI started by Atelier earlier")
            else:
                self._set_state("external", "ComfyUI was started outside Atelier")
        else:
            if pid:
                self.pid_file.unlink(missing_ok=True)
            self._set_state("stopped")

    def build_command(self) -> list[str]:
        s = self._settings()
        paths = self._paths()
        python = paths.python
        cmd = [str(python), "-u", "main.py", "--listen", s.comfy_host, "--port", str(s.comfy_port)]
        extra = s.comfy_extra_args.strip()
        if extra:
            cmd += shlex.split(extra, posix=not winutil.IS_WINDOWS)
        return cmd

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self.state in ("starting", "running", "stopping"):
                return self.info()
            if self.client.ping(timeout=1.5):
                self._set_state("external", "ComfyUI is already running")
                return self.info()
            paths = self._paths()
            if not paths.exists:
                raise SupervisorError(f"ComfyUI not found at {paths.root} — set the folder in Settings")
            if not paths.python.exists():
                raise SupervisorError(f"ComfyUI's Python was not found at {paths.python}")
            notes = []
            try:
                notes = self._pre_launch() or []
            except Exception as exc:  # repairs must never block a launch
                log.exception("Pre-launch checks failed")
                notes = [f"Pre-launch checks failed: {exc}"]
            for note in notes:
                self.bus.toast(note, "info")
            cmd = self.build_command()
            self.log_dir.mkdir(parents=True, exist_ok=True)
            if self.log_file.exists():
                try:
                    self.log_file.replace(self.log_dir / "comfyui.prev.log")
                except OSError:
                    pass
            self._log_handle = open(self.log_file, "ab", buffering=0)
            header = f"=== Atelier started ComfyUI at {time.strftime('%Y-%m-%d %H:%M:%S')}\n$ {' '.join(cmd)}\n"
            self._log_handle.write(header.encode("utf-8"))
            env = winutil.clean_env()
            env.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
            show_console = False
            try:
                self._proc = subprocess.Popen(
                    cmd, cwd=str(paths.root), env=env,
                    stdin=subprocess.DEVNULL, stdout=self._log_handle, stderr=subprocess.STDOUT,
                    creationflags=winutil.creationflags(hidden=not show_console, new_group=True),
                    close_fds=True,
                )
            except OSError as exc:
                self._close_log()
                raise SupervisorError(f"Could not start ComfyUI: {exc}") from exc
            self._adopted_pid = None
            self._intentional_stop = False
            self.started_at = time.time()
            write_json_atomic(self.pid_file, {"pid": self._proc.pid, "started_at": self.started_at,
                                              "cmd": cmd})
            self._set_state("starting", "Loading ComfyUI…")
            threading.Thread(target=self._wait_ready, name="comfy-wait-ready", daemon=True).start()
            return self.info()

    def _wait_ready(self, timeout: float = 300) -> None:
        deadline = time.monotonic() + timeout
        proc = self._proc
        while time.monotonic() < deadline and not self._stop_event.is_set():
            if proc is None or proc.poll() is not None:
                return  # the watchdog reports the crash
            if self.client.ping(timeout=2.0):
                with self._lock:
                    if self.state == "starting":
                        self._server_pid = winutil.pid_listening_on(self.client.port)
                        if self._proc is not None:
                            write_json_atomic(self.pid_file, {
                                "pid": self._proc.pid, "server_pid": self._server_pid,
                                "started_at": self.started_at, "cmd": self.build_command()})
                        self._set_state("running", "")
                return
            time.sleep(1.0)
        if self.state == "starting":
            self._set_state("starting", "ComfyUI is taking unusually long — check the log")

    def stop(self, *, force_external: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._proc is None and self._adopted_pid is None:
                if self.state == "external" and force_external:
                    pid = winutil.pid_listening_on(self.client.port)
                    if not pid:
                        raise SupervisorError("Could not find the process that runs ComfyUI")
                    self._set_state("stopping", f"Stopping external ComfyUI (PID {pid})…")
                    if not winutil.kill_tree(pid):
                        self._set_state("external", "Could not stop ComfyUI")
                        raise SupervisorError("Could not stop the external ComfyUI process")
                    self._wait_offline()
                    self._set_state("stopped", "")
                    return self.info()
                if self.state == "external":
                    raise SupervisorError("ComfyUI was started outside Atelier; confirm to stop it anyway")
                self._set_state("stopped")
                return self.info()
            self._intentional_stop = True
            self._set_state("stopping", "Stopping ComfyUI…")
            pid = self.pid
            server_pid = self._server_pid
            # Kill the whole tree while the parent is still alive: on Windows the
            # venv launcher's child (the real server) is only reachable through it.
            if pid:
                winutil.kill_tree(pid)
            if server_pid and server_pid != pid:
                winutil.kill_tree(server_pid)
            if self._proc is not None:
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    try:
                        self._proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
            self._proc = None
            self._adopted_pid = None
            self._server_pid = None
            self._close_log()
            self.pid_file.unlink(missing_ok=True)
            self._wait_offline()
            self.started_at = None
            self._set_state("stopped", "")
            return self.info()

    def restart(self, *, force_external: bool = False) -> dict[str, Any]:
        if self.state in ("running", "starting", "external", "crashed"):
            if self.state != "crashed":
                self.stop(force_external=force_external)
        return self.start()

    def _wait_offline(self, timeout: float = 20) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.client.ping(timeout=1.0):
                return
            time.sleep(0.5)

    def _close_log(self) -> None:
        handle, self._log_handle = self._log_handle, None
        if handle:
            try:
                handle.close()
            except OSError:
                pass

    def _watch(self) -> None:
        while not self._stop_event.wait(2.0):
            with self._lock:
                proc = self._proc
                adopted = self._adopted_pid
            if proc is not None:
                code = proc.poll()
                if code is None:
                    continue
                with self._lock:
                    if self._proc is not proc:
                        continue
                    self._proc = None
                    self._close_log()
                    self.pid_file.unlink(missing_ok=True)
                    if self._intentional_stop:
                        continue
                    self._set_state("crashed", f"ComfyUI exited with code {code}")
                    self.bus.toast(f"ComfyUI stopped unexpectedly (exit code {code}). "
                                   "The log is on the System page.", "error")
                self._maybe_autorestart()
            elif adopted is not None:
                if not winutil.pid_alive(adopted) and not self.client.ping(timeout=1.0):
                    with self._lock:
                        self._adopted_pid = None
                        self._server_pid = None
                        self.pid_file.unlink(missing_ok=True)
                        self._set_state("crashed", "ComfyUI is no longer running")
            elif self.state == "external" and not self.client.ping(timeout=1.0):
                self._set_state("stopped", "External ComfyUI stopped")
            elif self.state in ("stopped", "crashed") and self.client.ping(timeout=1.0):
                self._set_state("external", "ComfyUI was started outside Atelier")

    def _maybe_autorestart(self) -> None:
        if not self._settings().comfy_autorestart:
            return
        now = time.time()
        recent = [t for t in self._restarts if now - t < 300]
        if len(recent) >= 3:
            self.bus.toast("ComfyUI keeps crashing — automatic restart paused. Check the log.", "error")
            return
        self._restarts.append(now)
        time.sleep(3)
        try:
            self.start()
            self.bus.toast("Restarted ComfyUI after a crash.", "info")
        except SupervisorError as exc:
            self.bus.toast(str(exc), "error")

    # -- logs ---------------------------------------------------------------------
    def log_tail(self, lines: int = 200) -> dict[str, Any]:
        """Tail Atelier's capture, or ComfyUI's own log when it runs externally."""
        candidates: list[Path] = []
        if self.managed and self.log_file.exists():
            candidates.append(self.log_file)
        user_dir = self._paths().user
        if user_dir.is_dir():
            own = sorted(user_dir.glob("comfyui*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
            candidates += [p for p in own if not p.name.endswith(".prev.log") and ".prev" not in p.name]
        if self.log_file.exists() and self.log_file not in candidates:
            candidates.append(self.log_file)
        for path in candidates:
            try:
                return {"path": str(path), "lines": _tail(path, lines)}
            except OSError:
                continue
        return {"path": None, "lines": []}


def _tail(path: Path, lines: int) -> list[str]:
    size = path.stat().st_size
    block = 64 * 1024
    data = b""
    with open(path, "rb") as fh:
        pos = size
        while pos > 0 and data.count(b"\n") <= lines:
            step = min(block, pos)
            pos -= step
            fh.seek(pos)
            data = fh.read(step) + data
    text = data.decode("utf-8", "replace").replace("\r\n", "\n")
    out = []
    for line in text.split("\n")[-lines:]:
        # tqdm progress bars rewrite the same line with \r; keep the final state
        out.append(line.split("\r")[-1])
    return out


def is_frozen_python() -> bool:  # pragma: no cover - informational
    return getattr(sys, "frozen", False) or os.path.basename(sys.executable).lower().startswith("pythonw")
