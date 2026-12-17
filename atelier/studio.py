"""The Studio: characters, episodes made of shots, takes of each shot, and a timeline that exports the episode.

A *character* is a name, a description that goes into every prompt it appears in, reference pictures (a sheet)
and, optionally, a Wan LoRA and a voice clip. An *episode* is an ordered list of *shots* with a shared style,
size and music. Each shot has reference slots (characters, props, a place, a first and a last frame, a driving
video, a voice clip) and is filmed by one engine; every run is a *take*. One take per shot is chosen, trimmed and
put on the timeline; the export joins them with their sound and the music, and can upscale the result.

Fain's workflow is built in: film drafts (LTX-2.5 stops at half size; Wan uses its 4-step mode), pick the best
take, *finish* it (the same seed at full size) or upscale it with SeedVR2, then trim and export.

Files are ComfyUI file names: ``atelier/studio/x.png`` is in ComfyUI's input folder and
``atelier/studio/ep/x.mp4 [output]`` in its output folder; ComfyUI's loaders read both forms directly.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import cloud, engines, winutil
from .comfy.jobs import Job
from .comfy.workflows import expand_prefix
from .util import read_json, sanitize_filename, write_json_atomic

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

log = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov"}
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus"}
OUT = " [output]"

ASPECTS = {
    #           LTX-2.5 (x64)   Wan / Animate / Talk   key frame     export
    "16:9": {"ltx": (1280, 704), "wan": (832, 480), "key": (1280, 720), "export": (1280, 720)},
    "9:16": {"ltx": (704, 1280), "wan": (480, 832), "key": (720, 1280), "export": (720, 1280)},
    "1:1": {"ltx": (1024, 1024), "wan": (640, 640), "key": (1024, 1024), "export": (1024, 1024)},
    "4:3": {"ltx": (1024, 768), "wan": (640, 480), "key": (1024, 768), "export": (960, 720)},
}
SHOT_ENGINES = ("ltx", "wan", "animate", "talk", "cloud")
DEFAULT_STYLE = engines.ANIME_STYLE


class StudioError(Exception):
    def __init__(self, message: str, code: str = "studio") -> None:
        super().__init__(message)
        self.message, self.code = message, code


def _id() -> str:
    return uuid.uuid4().hex[:10]


def _text(v: Any, limit: int = 4000) -> str:
    return str(v or "").strip()[:limit]


def _num(v: Any, default: float, lo: float, hi: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return default if x != x else max(lo, min(hi, x))


class Studio:
    def __init__(self, app: "App") -> None:
        self.app = app
        self.file = app.paths.data / "studio.json"
        self.script = app.paths.package / "tools" / "mediaworker.py"
        self._lock = threading.RLock()
        self.tasks: dict[str, dict[str, Any]] = {}     # helper / cloud work that isn't a ComfyUI job
        raw = read_json(self.file, {}) or {}
        self.db: dict[str, Any] = {"characters": raw.get("characters") or {}, "episodes": raw.get("episodes") or {},
                                   "shots": raw.get("shots") or {}}

    # ================================================================ storage
    def _save(self) -> None:
        with self._lock:
            write_json_atomic(self.file, self.db)

    def _changed(self, episode: str | None = None) -> None:
        self._save()
        self.app.bus.publish("studio", {"episode": episode})

    def input_dir(self) -> Path:
        return self.app.comfy_paths().input / "atelier" / "studio"

    def resolve(self, ref: str) -> Path:
        """The file behind a ComfyUI file name, only inside Atelier's own folders."""
        ref = (ref or "").replace("\\", "/").strip()
        root = self.app.comfy_paths().input
        if ref.endswith(OUT):
            ref, root = ref[:-len(OUT)], self.app.comfy_paths().output
        parts = ref.split("/")
        if not ref.startswith("atelier/") or ".." in parts or ":" in ref:
            raise FileNotFoundError(ref)
        p = root / ref
        if not p.is_file():
            raise FileNotFoundError(ref)
        return p

    def output_ref(self, rel: str) -> str:
        return rel + OUT

    # ================================================================ helper process
    def worker(self, cmd: str, payload: dict[str, Any], timeout: float = 3600) -> dict[str, Any]:
        try:
            r = winutil.run_quiet([str(self.app.comfy_paths().python), "-I", str(self.script), cmd], timeout=timeout,
                                  input=json.dumps(payload), env=winutil.clean_env())
        except OSError as exc:
            raise StudioError(f"The media helper couldn't start ({exc}).", "setup") from exc
        except Exception as exc:  # subprocess.TimeoutExpired
            raise StudioError(f"The media helper took too long ({cmd}).") from exc
        lines = [line for line in (r.stdout or "").splitlines() if line.strip()]
        try:
            out = json.loads(lines[-1]) if lines else {}
        except ValueError:
            out = {}
        if not out:
            log.warning("media helper %s failed: %s", cmd, (r.stderr or r.stdout or "")[-1500:])
            raise StudioError("The media helper stopped unexpectedly (details in logs\\atelier.log).")
        if not out.get("ok"):
            raise StudioError(out.get("error") or "The media helper failed.")
        return out

    def probe(self, ref: str) -> dict[str, Any]:
        return self.worker("probe", {"path": str(self.resolve(ref))}, timeout=120)

    # ================================================================ status and models
    def _have(self) -> dict[str, set[str]]:
        kinds = {f.kind for f in engines.FILES.values()}
        return {k: {e.path.name for e in self.app.library.entries(k)} for k in kinds}

    def status(self) -> dict[str, Any]:
        have = self._have()
        active = {d.get("filename"): d for d in self.app.downloads.list()
                  if d.get("state") in ("queued", "downloading", "verifying")}
        online = self.app.monitor.online
        node_names = sorted({n for e in engines.ENGINES.values() for n in e.nodes})
        nodes: dict[str, bool | None] = {n: None for n in node_names}
        if online:
            try:
                nodes = self.app.monitor.has_nodes(node_names)
            except Exception:
                pass
        out = {}
        for key, e in engines.ENGINES.items():
            missing = [k for k in e.files if engines.FILES[k].name not in have.get(engines.FILES[k].kind, set())]
            out[key] = {
                "label": e.label, "blurb": e.blurb, "licence": e.licence, "source": e.source, "gated": e.gated,
                "ready": not missing,
                "size": sum(engines.FILES[k].size for k in missing),
                "missing": [{"file": engines.FILES[k].name, "size": engines.FILES[k].size} for k in missing],
                "downloading": [engines.FILES[k].name for k in e.files if engines.FILES[k].name in active],
                "nodes": None if not online else all(nodes.get(n) for n in e.nodes),
            }
        video = self.app.video.status()
        wan = video["models"].get("wan22_14b_anime", {}).get("modes", {})
        return {
            "engines": out, "comfy_online": online,
            "wan": {"ready_i2v": bool(wan.get("i2v", {}).get("ready")), "ready_t2v": bool(wan.get("t2v", {}).get("ready")),
                    "loras": video["loras"]},
            "hf_token": self.app.secrets.has("huggingface"), "fal_key": self.app.secrets.has("fal"),
            "cloud": [{"key": m.key, "label": m.label, "blurb": m.blurb, "resolutions": list(m.resolutions),
                       "price": m.price, "min": m.min_s, "max": m.max_s, "audio": m.audio,
                       "references": bool(m.endpoint_ref)} for m in cloud.MODELS.values()],
            "aspects": {k: v for k, v in ASPECTS.items()}, "default_style": DEFAULT_STYLE,
            "ltx_negative": engines.LTX_NEGATIVE,
        }

    def download(self, engine: str) -> list[dict[str, Any]]:
        e = engines.ENGINES.get(engine)
        if not e:
            raise StudioError("Unknown engine")
        if e.gated and not self.app.secrets.has("huggingface"):
            raise StudioError("LTX-2.5 is gated: accept its licence on Hugging Face, then add a Hugging Face token "
                              "in Settings.", "token")
        have = self._have()
        jobs = []
        for k in e.files:
            f = engines.FILES[k]
            if f.name in have.get(f.kind, set()):
                continue
            job = self.app.downloads.enqueue_url(f.url, kind=f.kind, filename=f.name, label=f.name,
                                                 expected_size=f.size, trusted=True, source="huggingface")
            jobs.append(job.public())
        return jobs

    def _need(self, engine: str) -> None:
        st = self.status()["engines"][engine]
        if not st["ready"]:
            raise StudioError(f"Download {st['label']} first (Studio → Engines).", "setup")
        if st["nodes"] is False:
            raise StudioError(f"Your ComfyUI is too old for {st['label']}. Update ComfyUI.", "setup")
        self._online()

    def _online(self) -> None:
        if not self.app.monitor.online and not self.app.comfy.ping():
            raise StudioError("ComfyUI isn't running yet. Start it from the status menu.", "comfy_offline")

    # ================================================================ uploads
    def save_upload(self, name: str, data: bytes) -> dict[str, Any]:
        name = sanitize_filename(name or "file")
        ext = Path(name).suffix.lower()
        if ext not in IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS:
            raise StudioError("Upload a picture (PNG, JPEG, WebP), a video (MP4, WebM, MOV) or a sound (MP3, WAV, FLAC, "
                              "OGG, M4A).")
        if not data:
            raise StudioError("The file is empty.")
        digest = hashlib.sha1(data).hexdigest()[:12]
        folder = self.input_dir()
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{re.sub(r'[^A-Za-z0-9_-]+', '_', Path(name).stem)[:40]}-{digest}{ext}"
        if not target.exists():
            tmp = target.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(target)
        ref = f"atelier/studio/{target.name}"
        kind = "image" if ext in IMAGE_EXTS else "video" if ext in VIDEO_EXTS else "audio"
        out: dict[str, Any] = {"ref": ref, "kind": kind, "name": name}
        if kind == "image":
            from .pnginfo import image_size
            size = image_size(target)
            out.update(width=size[0] if size else None, height=size[1] if size else None)
        else:
            try:
                info = self.probe(ref)
            except StudioError as exc:
                target.unlink(missing_ok=True)
                raise StudioError(f"Couldn't read that file: {exc.message}") from exc
            if kind == "video" and not info.get("video"):
                kind = out["kind"] = "audio"
            out.update(duration=info.get("duration"), width=info.get("width"), height=info.get("height"),
                       fps=info.get("fps"), audio=info.get("audio"))
        return out

    # ================================================================ characters
    def characters(self) -> list[dict[str, Any]]:
        items = list(self.db["characters"].values())
        items.sort(key=lambda c: c.get("name", "").lower())
        return items

    def save_character(self, body: dict[str, Any]) -> dict[str, Any]:
        cid = _text(body.get("id"), 20) or _id()
        name = _text(body.get("name"), 80)
        if not name:
            raise StudioError("Give the character a name.")
        images = [i for i in (body.get("images") or []) if isinstance(i, dict) and i.get("ref")][:12]
        lora = body.get("lora") if isinstance(body.get("lora"), dict) and body["lora"].get("name") else None
        c = {"id": cid, "name": name, "description": _text(body.get("description"), 1500),
             "images": [{"ref": _text(i["ref"], 400), "label": _text(i.get("label"), 60)} for i in images],
             "lora": ({"name": _text(lora["name"], 300), "strength": _num(lora.get("strength"), 1.0, -2, 3),
                       "trigger": _text(lora.get("trigger"), 200)} if lora else None),
             "voice": _text(body.get("voice"), 400) or None,
             "color": _text(body.get("color"), 16) or None,
             "created": (self.db["characters"].get(cid) or {}).get("created") or time.time(), "updated": time.time()}
        with self._lock:
            self.db["characters"][cid] = c
        self._changed()
        return c

    def delete_character(self, cid: str) -> None:
        with self._lock:
            self.db["characters"].pop(cid, None)
            for s in self.db["shots"].values():
                if cid in (s.get("characters") or []):
                    s["characters"] = [x for x in s["characters"] if x != cid]
        self._changed()

    # ================================================================ episodes and shots
    def episodes(self) -> list[dict[str, Any]]:
        out = []
        for e in self.db["episodes"].values():
            shots = [self.db["shots"][s] for s in e.get("shots", []) if s in self.db["shots"]]
            chosen = [self._chosen(s) for s in shots]
            first = next((t for t in chosen if t), None)
            out.append({**{k: e.get(k) for k in ("id", "title", "aspect", "created", "updated")},
                        "shots": len(shots), "ready": sum(1 for t in chosen if t),
                        "seconds": round(sum(self._shot_length(s) for s in shots), 1),
                        "cover": first["ref"] if first else None})
        out.sort(key=lambda x: x.get("updated") or 0, reverse=True)
        return out

    def create_episode(self, body: dict[str, Any]) -> dict[str, Any]:
        eid = _id()
        aspect = body.get("aspect") if body.get("aspect") in ASPECTS else "16:9"
        e = {"id": eid, "title": _text(body.get("title"), 120) or "Untitled episode", "aspect": aspect,
             "style": _text(body.get("style"), 600) if body.get("style") is not None else DEFAULT_STYLE,
             "negative": "", "shots": [], "music": None, "exports": [], "fps": 24,
             "created": time.time(), "updated": time.time()}
        with self._lock:
            self.db["episodes"][eid] = e
        for _ in range(int(_num(body.get("shots"), 3, 0, 40))):
            self._new_shot(e)
        self._changed(eid)
        return self.episode(eid)

    def _ep(self, eid: str) -> dict[str, Any]:
        e = self.db["episodes"].get(eid or "")
        if not e:
            raise StudioError("That episode doesn't exist any more.", "missing")
        return e

    def _shot(self, sid: str) -> dict[str, Any]:
        s = self.db["shots"].get(sid or "")
        if not s:
            raise StudioError("That shot doesn't exist any more.", "missing")
        return s

    def update_episode(self, eid: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            e = self._ep(eid)
            if "title" in body:
                e["title"] = _text(body["title"], 120) or "Untitled episode"
            if body.get("aspect") in ASPECTS:
                e["aspect"] = body["aspect"]
            for k, n in (("style", 600), ("negative", 2000)):
                if k in body:
                    e[k] = _text(body[k], n)
            if "music" in body:
                m = body["music"]
                e["music"] = None if not isinstance(m, dict) or not m.get("ref") else {
                    "ref": _text(m["ref"], 400), "volume": _num(m.get("volume"), 0.35, 0, 1.5),
                    "start": _num(m.get("start"), 0, 0, 3600), "in": _num(m.get("in"), 0, 0, 3600),
                    "duck": bool(m.get("duck", True)), "fade_in": _num(m.get("fade_in"), 1.0, 0, 20),
                    "fade_out": _num(m.get("fade_out"), 2.0, 0, 20), "label": _text(m.get("label"), 120),
                    "duration": m.get("duration")}
            if isinstance(body.get("order"), list):
                order = [s for s in body["order"] if s in e["shots"]]
                e["shots"] = order + [s for s in e["shots"] if s not in order]
            e["updated"] = time.time()
        self._changed(eid)
        return self.episode(eid)

    def delete_episode(self, eid: str) -> None:
        with self._lock:
            e = self._ep(eid)
            for s in e.get("shots", []):
                self.db["shots"].pop(s, None)
            self.db["episodes"].pop(eid, None)
        self._changed(eid)

    def _new_shot(self, e: dict[str, Any], index: int | None = None, copy: dict[str, Any] | None = None) -> dict[str, Any]:
        sid = _id()
        base = {"engine": "ltx", "prompt": "", "dialogue": "", "speaker": None, "characters": [], "props": [],
                "place": None, "first": None, "last": None, "driving": None, "voice": None, "seconds": 5.0,
                "seed": -1, "cloud": {"model": "seedance25", "resolution": "480p", "audio": True}, "notes": ""}
        if copy:
            base.update({k: json.loads(json.dumps(copy.get(k))) for k in base if k in copy})
        s = {**base, "id": sid, "episode": e["id"], "takes": [], "chosen": None, "trim_in": 0.0, "trim_out": None,
             "volume": 1.0, "pending": [], "error": None, "created": time.time()}
        self.db["shots"][sid] = s
        if index is None or index >= len(e["shots"]):
            e["shots"].append(sid)
        else:
            e["shots"].insert(max(0, index), sid)
        return s

    def add_shot(self, eid: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            e = self._ep(eid)
            copy = self.db["shots"].get(body.get("copy") or "")
            idx = body.get("index")
            self._new_shot(e, int(idx) if isinstance(idx, (int, float)) else None, copy)
            e["updated"] = time.time()
        self._changed(eid)
        return self.episode(eid)

    SHOT_FIELDS = {"prompt": 4000, "dialogue": 1000, "notes": 2000}

    def update_shot(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            s = self._shot(sid)
            for k, n in self.SHOT_FIELDS.items():
                if k in body:
                    s[k] = _text(body[k], n)
            if body.get("engine") in SHOT_ENGINES:
                s["engine"] = body["engine"]
            for k in ("place", "first", "last", "driving", "voice", "speaker"):
                if k in body:
                    s[k] = _text(body[k], 400) or None
            if isinstance(body.get("characters"), list):
                s["characters"] = [c for c in body["characters"] if c in self.db["characters"]][:6]
            if isinstance(body.get("props"), list):
                s["props"] = [{"ref": _text(p.get("ref"), 400), "label": _text(p.get("label"), 60)}
                              for p in body["props"] if isinstance(p, dict) and p.get("ref")][:6]
            if "seconds" in body:
                s["seconds"] = round(_num(body["seconds"], 5, 1, 20), 2)
            if "seed" in body:
                s["seed"] = int(_num(body["seed"], -1, -1, 2**50))
            if isinstance(body.get("cloud"), dict):
                c = body["cloud"]
                model = c.get("model") if c.get("model") in cloud.MODELS else "seedance25"
                res = c.get("resolution") if c.get("resolution") in cloud.MODELS[model].resolutions else \
                    cloud.MODELS[model].resolutions[0]
                s["cloud"] = {"model": model, "resolution": res, "audio": bool(c.get("audio", True))}
            if "chosen" in body:
                s["chosen"] = body["chosen"] if any(t["id"] == body["chosen"] for t in s["takes"]) else None
            if "trim_in" in body:
                s["trim_in"] = round(_num(body["trim_in"], 0, 0, 3600), 3)
            if "trim_out" in body:
                s["trim_out"] = None if body["trim_out"] in (None, "") else round(_num(body["trim_out"], 0, 0, 3600), 3)
            if "volume" in body:
                s["volume"] = round(_num(body["volume"], 1, 0, 2), 2)
            if body.get("clear_error"):
                s["error"] = None
            self.db["episodes"][s["episode"]]["updated"] = time.time()
        self._changed(s["episode"])
        return self.public_shot(s)

    def delete_shot(self, sid: str) -> None:
        with self._lock:
            s = self._shot(sid)
            e = self.db["episodes"].get(s["episode"])
            if e:
                e["shots"] = [x for x in e["shots"] if x != sid]
            self.db["shots"].pop(sid, None)
        self._changed(s["episode"])

    def delete_take(self, sid: str, tid: str) -> None:
        with self._lock:
            s = self._shot(sid)
            s["takes"] = [t for t in s["takes"] if t["id"] != tid]
            if s["chosen"] == tid:
                s["chosen"] = s["takes"][-1]["id"] if s["takes"] else None
        self._changed(s["episode"])

    def _chosen(self, s: dict[str, Any]) -> dict[str, Any] | None:
        return next((t for t in s.get("takes", []) if t["id"] == s.get("chosen")), None)

    def _shot_length(self, s: dict[str, Any]) -> float:
        t = self._chosen(s)
        if not t:
            return 0.0
        end = s.get("trim_out") or t.get("seconds") or 0
        return max(0.0, min(end, t.get("seconds") or end) - (s.get("trim_in") or 0))

    def public_shot(self, s: dict[str, Any]) -> dict[str, Any]:
        pending = []
        for p in s.get("pending", []):
            if p.get("job"):
                job = self.app.jobs.get(p["job"])
                if job is None or job.state not in ("queued", "running"):
                    continue
                pending.append({**p, "progress": job.progress, "state": job.state, "stage": job.stage_label,
                                "eta": job.eta})
            elif p.get("task") in self.tasks:
                t = self.tasks[p["task"]]
                pending.append({**p, "progress": t.get("progress", 0), "state": "running", "stage": t.get("stage", "")})
        return {**s, "pending": pending, "length": round(self._shot_length(s), 2)}

    def episode(self, eid: str) -> dict[str, Any]:
        e = self._ep(eid)
        shots = [self.public_shot(self.db["shots"][s]) for s in e["shots"] if s in self.db["shots"]]
        tasks = [t for t in self.tasks.values() if t.get("episode") == eid and t.get("kind") in ("export", "music")]
        return {**e, "shots_data": shots, "seconds": round(sum(s["length"] for s in shots), 2),
                "tasks": [{k: t.get(k) for k in ("id", "kind", "label", "progress", "stage")} for t in tasks],
                "jobs": [p for p in e.get("pending", []) if (j := self.app.jobs.get(p.get("job") or "")) and
                         j.state in ("queued", "running")]}

    # ================================================================ prompt
    def compose_prompt(self, e: dict[str, Any], s: dict[str, Any], engine: str) -> str:
        parts = []
        if e.get("style"):
            parts.append(e["style"].rstrip(". ") + ".")
        chars = [self.db["characters"][c] for c in s.get("characters", []) if c in self.db["characters"]]
        for c in chars:
            if c.get("lora") and c["lora"].get("trigger") and engine == "wan":
                parts.append(c["lora"]["trigger"].rstrip(", ") + ",")
            if c.get("description"):
                parts.append(f"{c['name']}: {c['description'].rstrip('. ')}.")
        if s.get("prompt"):
            parts.append(s["prompt"])
        line = s.get("dialogue")
        if line and engine in ("ltx", "cloud"):
            speaker = self.db["characters"].get(s.get("speaker") or "") or (chars[0] if chars else None)
            who = speaker["name"] if speaker else "The character"
            parts.append(f'{who} says: "{line}"')
        return " ".join(p for p in parts if p).strip()

    def _references(self, s: dict[str, Any]) -> list[str]:
        refs = []
        for c in s.get("characters", []):
            ch = self.db["characters"].get(c)
            if ch and ch.get("images"):
                refs.append(ch["images"][0]["ref"])
        refs += [p["ref"] for p in s.get("props", [])]
        if s.get("place"):
            refs.append(s["place"])
        return refs

    # ================================================================ filming
    def _track(self, s: dict[str, Any], job_id: str | None = None, task: str | None = None, *, kind: str,
               label: str) -> None:
        with self._lock:
            s.setdefault("pending", []).append({"id": _id(), "job": job_id, "task": task, "kind": kind, "label": label,
                                                "started": time.time()})
            s["error"] = None
        self._changed(s["episode"])

    def _submit(self, graph: dict[str, Any], stages: list, *, title: str, summary: dict[str, Any]) -> Job:
        result = self.app.comfy.submit(graph, client_id=self.app.monitor.client_id)
        job = Job(id=result["prompt_id"], created=time.time(), title=title, summary=summary, stages=stages)
        self.app.jobs.add(job)
        return job

    def _seed(self, s: dict[str, Any], body: dict[str, Any]) -> int:
        seed = body.get("seed", s.get("seed", -1))
        seed = int(_num(seed, -1, -1, 2**50))
        return seed if seed >= 0 else random.SystemRandom().randrange(0, 2**50)

    def film(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        """One take of a shot with its engine. ``draft`` films quickly (LTX: half size)."""
        s = self._shot(sid)
        e = self._ep(s["episode"])
        engine = body.get("engine") if body.get("engine") in SHOT_ENGINES else s["engine"]
        draft = bool(body.get("draft", False))
        prompt = self.compose_prompt(e, s, engine)
        seed = self._seed(s, body)
        prefix = expand_prefix(f"atelier/studio/{e['id']}/{s['id']}-%date:HHmmss%")
        take = {"engine": engine, "seed": seed, "draft": draft, "prompt": prompt[:600]}
        if engine == "cloud":
            return self._film_cloud(s, e, prompt, body)
        if not prompt and engine != "animate":
            raise StudioError("Describe the shot first.")
        if engine == "ltx":
            self._need("ltx")
            w, h = ASPECTS[e["aspect"]]["ltx"]
            first = s.get("first")
            if not first and s.get("last"):
                first = None
            graph, stages = engines.build_ltx(prompt=prompt, negative=e.get("negative") or "", width=w, height=h,
                                              seconds=s["seconds"], seed=seed, prefix=prefix, first=first,
                                              last=s.get("last"), draft=draft and not s.get("last"))
            take.update(width=w // 2 if draft and not s.get("last") else w,
                        height=h // 2 if draft and not s.get("last") else h, fps=engines.LTX_FPS)
            title = "LTX-2.5 draft" if take["draft"] and not s.get("last") else "LTX-2.5 shot"
            job = self._submit(graph, stages, title=title, summary={"studio": {"kind": "take", "shot": sid, "take": take}})
        elif engine == "wan":
            job = self._film_wan(s, e, prompt, seed, draft, take)
        elif engine == "animate":
            job = self._film_animate(s, e, prompt, seed, prefix, take)
        elif engine == "talk":
            job = self._film_talk(s, e, prompt, seed, prefix, take)
        else:
            raise StudioError("Unknown engine")
        self._track(s, job.id, kind="take", label=job.title)
        return {"job": job.public(), "seed": seed}

    def _film_wan(self, s, e, prompt, seed, draft, take) -> Job:
        w, h = ASPECTS[e["aspect"]]["wan"]
        loras = []
        for c in s.get("characters", []):
            ch = self.db["characters"].get(c)
            if ch and ch.get("lora"):
                loras.append({"name": ch["lora"]["name"], "strength": ch["lora"]["strength"], "expert": "both"})
        body = {"mode": "i2v" if s.get("first") else "t2v", "model": "wan22_14b_anime", "positive": prompt,
                "negative": e.get("negative") or "", "image": s.get("first"), "end_image": s.get("last"),
                "width": w, "height": h, "seconds": min(10, s["seconds"]), "seed": seed, "fast": True, "loras": loras}
        if body["mode"] == "t2v":
            body.pop("end_image")
        from .video import VideoError
        try:
            res = self.app.video.generate(body)
        except VideoError as exc:
            raise StudioError(exc.message, exc.code) from exc
        job = self.app.jobs.get(res["job"]["id"])
        assert job is not None
        take.update(width=w, height=h, fps=16, draft=False)
        job.summary["studio"] = {"kind": "take", "shot": s["id"], "take": take}
        job.title = "Wan anime shot"
        return job

    def _film_animate(self, s, e, prompt, seed, prefix, take) -> Job:
        self._need("animate")
        if not s.get("driving"):
            raise StudioError("Add the video whose motion your character should copy.")
        ref = s.get("first")
        if not ref:
            for c in s.get("characters", []):
                ch = self.db["characters"].get(c)
                if ch and ch.get("images"):
                    ref = ch["images"][0]["ref"]
                    break
        if not ref:
            raise StudioError("Add a character with a picture, or a first frame, to act out the video.")
        w, h = ASPECTS[e["aspect"]]["wan"]
        src = self.resolve(s["driving"])
        out = self.input_dir() / f"drive-{s['id']}-{hashlib.sha1(str(src).encode()).hexdigest()[:8]}-16.mp4"
        info = self.worker("prepare", {"path": str(src), "out": str(out), "fps": engines.ANIM_FPS,
                                       "max_seconds": min(20.0, s["seconds"] if s["seconds"] > 1 else 20.0),
                                       "start": s.get("trim_in") or 0, "longest": 1024}, timeout=900)
        frames = engines.wan_frames(info["seconds"], engines.ANIM_FPS)
        graph, stages = engines.build_animate(prompt=prompt or "a person", motion="", negative=e.get("negative") or "",
                                              reference=ref, driving=f"atelier/studio/{out.name}", width=w, height=h,
                                              frames=frames, seed=seed, prefix=prefix)
        take.update(width=w, height=h, fps=engines.ANIM_FPS)
        return self._submit(graph, stages, title="Wan-Animate-2 shot",
                            summary={"studio": {"kind": "take", "shot": s["id"], "take": take}})

    def _film_talk(self, s, e, prompt, seed, prefix, take) -> Job:
        self._need("talk")
        voice = s.get("voice")
        if not voice:
            sp = self.db["characters"].get(s.get("speaker") or "")
            voice = sp.get("voice") if sp else None
        if not voice:
            raise StudioError("Add the voice clip this shot should lip-sync to.")
        image = s.get("first")
        if not image:
            for c in s.get("characters", []):
                ch = self.db["characters"].get(c)
                if ch and ch.get("images"):
                    image = ch["images"][0]["ref"]
                    break
        if not image:
            raise StudioError("Add a first frame or a character picture to make speak.")
        info = self.probe(voice)
        secs = float(info.get("audio_duration") or info.get("duration") or 0)
        if secs <= 0:
            raise StudioError("That voice clip has no sound.")
        w, h = ASPECTS[e["aspect"]]["wan"]
        graph, stages = engines.build_talk(prompt=prompt or "a person talking", image=image, audio=voice,
                                           audio_seconds=secs, width=w, height=h, seed=seed, prefix=prefix)
        take.update(width=w, height=h, fps=engines.TALK_FPS)
        return self._submit(graph, stages, title="Lip sync shot",
                            summary={"studio": {"kind": "take", "shot": s["id"], "take": take}})

    def finish(self, sid: str, tid: str) -> dict[str, Any]:
        """Film an LTX draft again at full size with the same seed."""
        s = self._shot(sid)
        t = next((x for x in s["takes"] if x["id"] == tid), None)
        if not t or t.get("engine") != "ltx" or not t.get("draft"):
            raise StudioError("Only LTX-2.5 drafts can be finished this way; upscale other takes instead.")
        return self.film(sid, {"engine": "ltx", "draft": False, "seed": t["seed"]})

    def upscale(self, sid: str, tid: str, scale: float = 2.0) -> dict[str, Any]:
        s = self._shot(sid)
        t = next((x for x in s["takes"] if x["id"] == tid), None)
        if not t:
            raise StudioError("That take doesn't exist any more.")
        self._need("upscale")
        e = self._ep(s["episode"])
        scale = _num(scale, 2.0, 1.0, 4.0)
        seed = random.SystemRandom().randrange(0, 2**50)
        graph, stages = engines.build_upscale(video=t["ref"], scale=scale, seed=seed,
                                              prefix=expand_prefix(f"atelier/studio/{e['id']}/{sid}-up-%date:HHmmss%"))
        take = {k: t.get(k) for k in ("engine", "seed", "prompt", "fps")} | {
            "draft": False, "upscaled": True, "from": tid,
            "width": int((t.get("width") or 0) * scale) or None, "height": int((t.get("height") or 0) * scale) or None}
        job = self._submit(graph, stages, title="Upscaling a take", summary={"studio": {"kind": "take", "shot": sid,
                                                                                         "take": take}})
        self._track(s, job.id, kind="upscale", label="Upscaling")
        return {"job": job.public()}

    def compose(self, sid: str, body: dict[str, Any]) -> dict[str, Any]:
        """A first (or last) frame from the shot's references with FLUX.2 Klein."""
        s = self._shot(sid)
        e = self._ep(s["episode"])
        self._need("keyframe")
        refs = self._references(s)
        if not refs:
            raise StudioError("Add characters, props or a place to compose the frame from.")
        target = "last" if body.get("target") == "last" else "first"
        names = []
        for c in s.get("characters", []):
            ch = self.db["characters"].get(c)
            if ch and ch.get("images"):
                names.append(ch["name"])
        names += [p.get("label") or "the prop" for p in s.get("props", [])]
        if s.get("place"):
            names.append("the place")
        figures = ", ".join(f"Figure {i + 1} is {n}" for i, n in enumerate(names))
        base = _text(body.get("instruction")) or s.get("prompt") or ""
        instruction = (f"{e.get('style') or ''} A single frame from an anime episode. {figures}. "
                       f"{base}").strip()
        w, h = ASPECTS[e["aspect"]]["key"]
        seed = self._seed(s, body)
        graph, stages = engines.build_keyframe(instruction=instruction, references=refs, width=w, height=h, seed=seed,
                                               prefix=expand_prefix(f"atelier/studio/{e['id']}/{sid}-frame-%date:HHmmss%"))
        job = self._submit(graph, stages, title="Composing a frame",
                           summary={"studio": {"kind": "frame", "shot": sid, "target": target}})
        self._track(s, job.id, kind="frame", label="Composing the " + target + " frame")
        return {"job": job.public()}

    def grab_frame(self, sid: str, tid: str, at: str = "last") -> dict[str, Any]:
        """A frame of a take saved as a picture, e.g. to start the next shot where this one ends."""
        s = self._shot(sid)
        t = next((x for x in s["takes"] if x["id"] == tid), None)
        if not t:
            raise StudioError("That take doesn't exist any more.")
        if at not in ("first", "last"):
            at = str(_num(at, 0, 0, 3600))
        out = self.input_dir() / f"frame-{tid}-{at.replace('.', '_')}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        info = self.worker("frame", {"path": str(self.resolve(t["ref"])), "at": at, "out": str(out)}, timeout=120)
        return {"ref": f"atelier/studio/{out.name}", "width": info["width"], "height": info["height"]}

    # ================================================================ cloud
    def cloud_quote(self, sid: str) -> dict[str, Any]:
        s = self._shot(sid)
        c = s.get("cloud") or {}
        m = cloud.MODELS[c.get("model", "seedance25")]
        res = c.get("resolution") or m.resolutions[0]
        secs = int(max(m.min_s, min(m.max_s, round(s["seconds"]))))
        return {"model": m.key, "label": m.label, "resolution": res, "seconds": secs,
                "cost": cloud.estimate(m.key, res, secs), "currency": "USD"}

    def _film_cloud(self, s, e, prompt, body) -> dict[str, Any]:
        key = self.app.secrets.get("fal")
        if not key:
            raise StudioError("Add your fal.ai key in Settings to use cloud video.", "key")
        quote = self.cloud_quote(s["id"])
        agreed = body.get("confirm_cost")
        if agreed is None or abs(float(agreed) - quote["cost"]) > 0.005:
            raise StudioError(f"Confirm the price first: about ${quote['cost']:.2f}.", "confirm")
        if not prompt:
            raise StudioError("Describe the shot first.")
        c = s["cloud"]
        first = self.resolve(s["first"]) if s.get("first") else None
        last = self.resolve(s["last"]) if s.get("last") else None
        refs = [self.resolve(r) for r in self._references(s)]
        seed = None if s.get("seed", -1) < 0 else s["seed"]
        aspect = e["aspect"] if e["aspect"] in ("16:9", "9:16", "1:1", "4:3") else "16:9"
        endpoint, payload = cloud.build_input(c["model"], prompt=prompt, seconds=s["seconds"], resolution=c["resolution"],
                                              first=first, last=last, references=refs, audio=c.get("audio", True),
                                              seed=seed, aspect=aspect)
        tid = _id()
        task = {"id": tid, "kind": "cloud", "episode": e["id"], "shot": s["id"], "progress": 0.05,
                "stage": "Sending to fal.ai", "cancel": False}
        self.tasks[tid] = task
        self._track(s, task=tid, kind="cloud", label=f"{quote['label']} (about ${quote['cost']:.2f})")

        def go() -> None:
            try:
                def prog(stage: str) -> None:
                    task["stage"] = stage
                    task["progress"] = min(0.9, task["progress"] + 0.03)
                result = cloud.run(endpoint, payload, key, progress=prog, cancelled=lambda: task["cancel"])
                url = ((result.get("video") or {}).get("url")) if isinstance(result.get("video"), dict) else None
                if not url:
                    raise cloud.CloudError("fal.ai finished without a video.")
                task["stage"] = "Downloading"
                rel = expand_prefix(f"atelier/studio/{e['id']}/{s['id']}-cloud-%date:HHmmss%") + ".mp4"
                target = cloud.download(url, self.app.comfy_paths().output / rel)
                info = self.worker("probe", {"path": str(target)}, timeout=120)
                self._add_take(s["id"], {"ref": self.output_ref(rel), "engine": "cloud", "model": quote["label"],
                                         "draft": False, "seed": result.get("seed"), "prompt": prompt[:600],
                                         "cost": quote["cost"], "width": info.get("width"), "height": info.get("height"),
                                         "fps": info.get("fps"), "seconds": info.get("duration")})
            except (cloud.CloudError, StudioError) as exc:
                self._fail(s["id"], exc.message)
            except Exception as exc:  # pragma: no cover
                log.exception("cloud take")
                self._fail(s["id"], f"Cloud video failed ({exc}).")
            finally:
                self.tasks.pop(tid, None)
                self._drop_pending(s["id"], task=tid)

        threading.Thread(target=go, name=f"cloud-{tid}", daemon=True).start()
        return {"task": tid, "quote": quote}

    def cancel(self, sid: str) -> dict[str, Any]:
        s = self._shot(sid)
        n = 0
        for p in list(s.get("pending", [])):
            if p.get("task") in self.tasks:
                self.tasks[p["task"]]["cancel"] = True
                n += 1
            elif p.get("job"):
                job = self.app.jobs.get(p["job"])
                if not job:
                    continue
                try:
                    if job.state == "running":
                        self.app.comfy.interrupt(job.id)
                    elif job.state == "queued":
                        self.app.comfy.queue_delete([job.id])
                        self.app.jobs.finish(job.id, "interrupted", error="Removed from the queue")
                    n += 1
                except Exception:
                    log.exception("cancel %s", p["job"])
        return {"cancelled": n}

    # ================================================================ results
    def _drop_pending(self, sid: str, *, job: str | None = None, task: str | None = None) -> None:
        with self._lock:
            s = self.db["shots"].get(sid)
            if s:
                s["pending"] = [p for p in s.get("pending", [])
                                if not ((job and p.get("job") == job) or (task and p.get("task") == task))]
        self._changed(s["episode"] if s else None)

    def _fail(self, sid: str, message: str) -> None:
        with self._lock:
            s = self.db["shots"].get(sid)
            if s:
                s["error"] = message
        self._changed(s["episode"] if s else None)

    def _add_take(self, sid: str, take: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock:
            s = self.db["shots"].get(sid)
            if not s:
                return None
            take = {"id": _id(), "created": time.time(), **take}
            s["takes"].append(take)
            # a new take becomes the chosen one unless a finished take is already chosen and this is a draft
            cur = self._chosen(s)
            if cur is None or not take.get("draft") or cur.get("draft"):
                s["chosen"] = take["id"]
                s["trim_in"], s["trim_out"] = 0.0, None
            s["error"] = None
            ep = self.db["episodes"].get(s["episode"])
            if ep:
                ep["updated"] = time.time()
        self._changed(s["episode"])
        return take

    def on_finished(self, job: Job) -> None:
        info = (job.summary or {}).get("studio") or {}
        kind = info.get("kind")
        if kind == "music":
            return self._music_finished(job, info)
        if kind == "export_upscale":
            return self._export_upscaled(job, info)
        sid = info.get("shot")
        if not sid:
            return
        try:
            if job.state != "done":
                if job.state in ("error", "lost"):
                    self._fail(sid, job.error or "The take failed.")
                return
            root = self.app.comfy_paths().output
            files = ["/".join(p for p in (o.get("subfolder") or "", o.get("filename") or "") if p) for o in job.outputs]
            files = [f for f in files if (root / f).is_file()]
            if kind == "frame":
                pic = next((f for f in files if Path(f).suffix.lower() in IMAGE_EXTS), None)
                if pic:
                    with self._lock:
                        s = self.db["shots"].get(sid)
                        if s:
                            s[info.get("target") or "first"] = self.output_ref(pic)
                            s.setdefault("frames", []).append(self.output_ref(pic))
                            s["frames"] = s["frames"][-12:]
                return
            vid = next((f for f in files if Path(f).suffix.lower() in VIDEO_EXTS), None)
            if not vid:
                self._fail(sid, "The take finished without a video.")
                return
            take = dict(info.get("take") or {})
            try:
                probe = self.worker("probe", {"path": str(root / vid)}, timeout=120)
                take.update(seconds=probe.get("duration"), width=probe.get("width") or take.get("width"),
                            height=probe.get("height") or take.get("height"), fps=probe.get("fps") or take.get("fps"),
                            audio=probe.get("audio"))
            except StudioError:
                pass
            take.update(ref=self.output_ref(vid), elapsed=job.public().get("elapsed"))
            self._add_take(sid, take)
        finally:
            self._drop_pending(sid, job=job.id)

    # ================================================================ music
    def music(self, eid: str, body: dict[str, Any]) -> dict[str, Any]:
        e = self._ep(eid)
        self._need("music")
        tags = _text(body.get("tags"), 600)
        if not tags:
            raise StudioError("Describe the music (genre, instruments, mood).")
        seconds = _num(body.get("seconds"), max(30, self.episode(eid)["seconds"] or 30), 5, 300)
        seed = int(_num(body.get("seed"), -1, -1, 2**50))
        seed = seed if seed >= 0 else random.SystemRandom().randrange(0, 2**50)
        graph, stages = engines.build_music(tags=tags, lyrics=_text(body.get("lyrics"), 4000), seconds=seconds, seed=seed,
                                            prefix=expand_prefix(f"atelier/studio/{eid}/music-%date:HHmmss%"),
                                            bpm=int(_num(body.get("bpm"), 120, 40, 220)),
                                            keyscale=_text(body.get("key"), 20) or "C major",
                                            language=_text(body.get("language"), 8) or "en")
        job = self._submit(graph, stages, title="Composing music",
                           summary={"studio": {"kind": "music", "episode": eid, "tags": tags[:200], "seconds": seconds}})
        with self._lock:
            e.setdefault("pending", []).append({"job": job.id, "kind": "music", "label": "Composing music"})
        self._changed(eid)
        return {"job": job.public()}

    def _music_finished(self, job: Job, info: dict[str, Any]) -> None:
        eid = info.get("episode")
        with self._lock:
            e = self.db["episodes"].get(eid or "")
            if not e:
                return
            e["pending"] = [p for p in e.get("pending", []) if p.get("job") != job.id]
            if job.state == "done":
                for o in job.outputs:
                    rel = "/".join(p for p in (o.get("subfolder") or "", o.get("filename") or "") if p)
                    if Path(rel).suffix.lower() in AUDIO_EXTS:
                        track = {"ref": self.output_ref(rel), "label": info.get("tags"), "seconds": info.get("seconds"),
                                 "created": time.time()}
                        e.setdefault("tracks", []).append(track)
                        if not e.get("music"):
                            e["music"] = {"ref": track["ref"], "volume": 0.35, "start": 0, "in": 0, "duck": True,
                                          "fade_in": 1.0, "fade_out": 2.0, "label": track["label"],
                                          "duration": info.get("seconds")}
            else:
                e["error"] = job.error or "The music failed."
        self._changed(eid)

    # ================================================================ export
    def export(self, eid: str, body: dict[str, Any]) -> dict[str, Any]:
        e = self._ep(eid)
        clips = []
        for sid in e["shots"]:
            s = self.db["shots"].get(sid)
            t = self._chosen(s) if s else None
            if not t:
                continue
            clips.append({"path": str(self.resolve(t["ref"])), "in": s.get("trim_in") or 0, "out": s.get("trim_out"),
                          "volume": s.get("volume", 1.0)})
        if not clips:
            raise StudioError("Film and choose at least one take first.")
        if any(t.get("kind") == "export" for t in self.tasks.values() if t.get("episode") == eid):
            raise StudioError("This episode is already being exported.")
        w, h = ASPECTS[e["aspect"]]["export"]
        upscale = bool(body.get("upscale"))
        if upscale:
            self._need("upscale")
        music = None
        if e.get("music"):
            try:
                music = {**e["music"], "path": str(self.resolve(e["music"]["ref"]))}
            except FileNotFoundError:
                music = None
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", e["title"]).strip("_")[:40] or "episode"
        rel = expand_prefix(f"atelier/studio/{eid}/export/{safe}-%date:yyyy-MM-dd_HHmmss%") + ".mp4"
        target = self.app.comfy_paths().output / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        tid = _id()
        task = {"id": tid, "kind": "export", "episode": eid, "label": "Exporting the episode", "progress": 0.1,
                "stage": "Joining shots"}
        self.tasks[tid] = task
        self._changed(eid)

        def go() -> None:
            try:
                out = self.worker("export", {"clips": clips, "width": w, "height": h, "fps": e.get("fps") or 24,
                                             "music": music, "out": str(target)}, timeout=7200)
                item = {"ref": self.output_ref(rel), "seconds": out.get("seconds"), "width": w, "height": h,
                        "created": time.time(), "upscaled": False}
                with self._lock:
                    e.setdefault("exports", []).insert(0, item)
                    e["error"] = None
                if upscale:
                    task["stage"] = "Upscaling"
                    graph, stages = engines.build_upscale(
                        video=self.output_ref(rel), scale=_num(body.get("scale"), 1.5, 1, 3),
                        seed=random.SystemRandom().randrange(0, 2**50),
                        prefix=expand_prefix(f"atelier/studio/{eid}/export/{safe}-upscaled-%date:HHmmss%"))
                    job = self._submit(graph, stages, title="Upscaling the episode",
                                       summary={"studio": {"kind": "export_upscale", "episode": eid}})
                    with self._lock:
                        e.setdefault("pending", []).append({"job": job.id, "kind": "upscale",
                                                            "label": "Upscaling the episode"})
            except StudioError as exc:
                with self._lock:
                    e["error"] = exc.message
            except Exception as exc:  # pragma: no cover
                log.exception("export")
                with self._lock:
                    e["error"] = f"Export failed ({exc})."
            finally:
                self.tasks.pop(tid, None)
                self._changed(eid)

        threading.Thread(target=go, name=f"export-{tid}", daemon=True).start()
        return {"task": tid}

    def _export_upscaled(self, job: Job, info: dict[str, Any]) -> None:
        eid = info.get("episode")
        with self._lock:
            e = self.db["episodes"].get(eid or "")
            if not e:
                return
            e["pending"] = [p for p in e.get("pending", []) if p.get("job") != job.id]
            if job.state == "done":
                for o in job.outputs:
                    rel = "/".join(p for p in (o.get("subfolder") or "", o.get("filename") or "") if p)
                    if Path(rel).suffix.lower() in VIDEO_EXTS:
                        e.setdefault("exports", []).insert(0, {"ref": self.output_ref(rel), "created": time.time(),
                                                               "upscaled": True})
            else:
                e["error"] = job.error or "Upscaling failed."
        self._changed(eid)
