"""Tracks Atelier-submitted prompts and turns ComfyUI events into job state."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

from ..events import EventBus

ACTIVE_STATES = {"queued", "running"}
# ComfyUI lists saved files under these keys of a node's output (SaveVideo uses "images"; SaveAudio "audio"; SaveGLB "3d")
OUTPUT_KEYS = ("images", "videos", "gifs", "audio", "3d")


@dataclass
class Stage:
    node: str
    label: str
    weight: float = 1.0


@dataclass
class Job:
    id: str                                  # ComfyUI prompt_id
    created: float
    title: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    stages: list[Stage] = field(default_factory=list)
    batch_id: str | None = None              # groups jobs queued together (count > 1, compare grids)
    variant: dict[str, Any] = field(default_factory=dict)  # e.g. {"x": "cfg 6", "y": "seed 2"}
    state: str = "queued"                    # queued | running | done | error | interrupted | lost
    number: int | None = None
    node: str | None = None
    stage_label: str = ""
    value: int = 0
    max: int = 0
    progress: float = 0.0
    started: float | None = None
    finished: float | None = None
    eta: float | None = None
    outputs: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    stopping: bool = False                   # the person pressed Stop; ComfyUI is still finishing the current step
    done_nodes: set[str] = field(default_factory=set)
    _rate: float | None = None               # seconds per step (smoothed)
    _last_tick: tuple[float, int] | None = None

    def public(self) -> dict[str, Any]:
        data = {k: v for k, v in asdict(self).items() if not k.startswith("_") and k not in ("done_nodes", "stages")}
        data["stages"] = [s.label for s in self.stages]
        if self.started and not self.finished:
            data["elapsed"] = round(time.time() - self.started, 1)
        elif self.started and self.finished:
            data["elapsed"] = round(self.finished - self.started, 1)
        return data


class JobTracker:
    def __init__(self, bus: EventBus, on_finished: Callable[[Job], None] | None = None,
                 keep: int = 300) -> None:
        self._bus = bus
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._lock = threading.RLock()
        self._keep = keep
        self._on_finished = on_finished
        self.running_id: Optional[str] = None

    # -- registry -------------------------------------------------------------
    def add(self, job: Job) -> Job:
        with self._lock:
            self._jobs[job.id] = job
            while len(self._jobs) > self._keep:
                oldest_id = next(iter(self._jobs))
                if self._jobs[oldest_id].state in ACTIVE_STATES:
                    break
                self._jobs.pop(oldest_id)
        self._emit(job)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self, limit: int = 100) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())[-limit:][::-1]

    def active(self) -> list[Job]:
        with self._lock:
            return [j for j in self._jobs.values() if j.state in ACTIVE_STATES]

    def _emit(self, job: Job) -> None:
        self._bus.publish("job", job.public())

    def _update(self, job_id: str | None, **fields: Any) -> Job | None:
        if not job_id:
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            for k, v in fields.items():
                setattr(job, k, v)
        self._emit(job)
        return job

    # -- progress math --------------------------------------------------------
    def _recompute(self, job: Job) -> None:
        total = sum(s.weight for s in job.stages) or 1.0
        done = sum(s.weight for s in job.stages if s.node in job.done_nodes)
        current = next((s for s in job.stages if s.node == job.node), None)
        frac = (job.value / job.max) if (current and job.max) else 0.0
        if current and current.node not in job.done_nodes:
            done += current.weight * frac
        job.progress = max(job.progress, min(0.999, done / total)) if job.state == "running" else job.progress
        if current and job._rate and job.max:
            remaining_steps = (job.max - job.value) + sum(
                s.weight for s in job.stages if s.node not in job.done_nodes and s.node != job.node and s.weight > 1)
            job.eta = round(remaining_steps * job._rate, 1)

    # -- ComfyUI event handlers ----------------------------------------------
    def on_execution_start(self, prompt_id: str) -> None:
        with self._lock:
            job = self._jobs.get(prompt_id)
            self.running_id = prompt_id
            if job is None or job.state not in ACTIVE_STATES:   # a finished job never comes back to life
                return
            job.state = "running"
            job.started = job.started or time.time()
            job.progress = max(job.progress, 0.01)
        self._emit(job)

    def on_cached(self, prompt_id: str, nodes: list[str]) -> None:
        with self._lock:
            job = self._jobs.get(prompt_id)
            if job is None or job.state not in ACTIVE_STATES:
                return
            job.done_nodes.update(str(n) for n in nodes or [])
            self._recompute(job)
        self._emit(job)

    def on_executing(self, prompt_id: str | None, node: str | None) -> None:
        with self._lock:
            job = self._jobs.get(prompt_id or self.running_id or "")
            if job is None or job.state not in ACTIVE_STATES:
                return
            if job.node and job.node != node:
                job.done_nodes.add(job.node)
            if node is None:
                return  # completion is handled by on_success / on_finished
            job.state = "running"
            job.started = job.started or time.time()
            job.node = str(node)
            job.value, job.max = 0, 0
            stage = next((s for s in job.stages if s.node == job.node), None)
            job.stage_label = stage.label if stage else job.stage_label or "Working"
            job._last_tick = None
            self._recompute(job)
        self._emit(job)

    def on_progress(self, prompt_id: str | None, node: str | None, value: int, maximum: int) -> None:
        now = time.monotonic()
        with self._lock:
            job = self._jobs.get(prompt_id or self.running_id or "")
            if job is None or job.state not in ACTIVE_STATES:
                return
            if node is not None:
                job.node = str(node)
                stage = next((s for s in job.stages if s.node == job.node), None)
                if stage:
                    job.stage_label = stage.label
            if job._last_tick and value > job._last_tick[1]:
                dt = (now - job._last_tick[0]) / (value - job._last_tick[1])
                job._rate = dt if job._rate is None else job._rate * 0.7 + dt * 0.3
            job._last_tick = (now, value)
            job.value, job.max = int(value), int(maximum)
            job.state = "running"
            self._recompute(job)
        self._emit(job)

    def on_executed(self, prompt_id: str | None, node: str | None, output: dict | None) -> None:
        out = output or {}
        images = [x for key in OUTPUT_KEYS for x in (out.get(key) or [])]
        with self._lock:
            job = self._jobs.get(prompt_id or "")
            if job is None:
                return
            for img in images:
                if isinstance(img, dict) and img.get("type", "output") == "output":
                    entry = {"filename": img.get("filename"), "subfolder": img.get("subfolder", ""),
                             "type": img.get("type", "output")}
                    if entry not in job.outputs:
                        job.outputs.append(entry)
            if node:
                job.done_nodes.add(str(node))
        self._emit(job)

    def finish(self, prompt_id: str, state: str, *, error: str | None = None,
               outputs: list[dict] | None = None) -> Job | None:
        with self._lock:
            job = self._jobs.get(prompt_id)
            if job is None or job.state not in ACTIVE_STATES:
                return None
            job.state = state
            job.finished = time.time()
            job.error = error
            job.eta = None
            job.stopping = False
            if outputs:
                for o in outputs:
                    if o not in job.outputs:
                        job.outputs.append(o)
            if state == "done":
                job.progress = 1.0
            if self.running_id == prompt_id:
                self.running_id = None
        self._emit(job)
        if self._on_finished:
            self._on_finished(job)
        return job

    def mark_stopping(self, prompt_id: str) -> None:
        with self._lock:
            job = self._jobs.get(prompt_id)
            if job is None or job.state not in ACTIVE_STATES or job.stopping:
                return
            job.stopping = True
        self._emit(job)

    def mark_lost(self, reason: str = "ComfyUI restarted before this job finished") -> None:
        for job in self.active():
            self.finish(job.id, "lost", error=reason)

    def set_queue_positions(self, pending_ids: list[str]) -> None:
        changed = []
        with self._lock:
            for idx, pid in enumerate(pending_ids):
                job = self._jobs.get(pid)
                if job and job.state == "queued" and job.number != idx + 1:
                    job.number = idx + 1
                    changed.append(job)
        for job in changed:
            self._emit(job)
