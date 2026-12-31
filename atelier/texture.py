"""The Texture page: an AI detail pass over a UV albedo atlas, tile by tile, only inside the UV islands.

A port of Sildar's island_pass.py (tested 2026-12-05) onto Atelier's queue:

1. ``open`` reads the RGBA atlas once (islands = alpha > 0) with the helper in ComfyUI's Python.
2. ``grid`` numbers the tiles that islands cover by at least 2 %, exactly as the script does.
3. ``start_pass`` cuts the chosen tiles (background filled with the nearest island colour), queues one
   ComfyUI job per tile (Image to image + Tile ControlNet, same seed for every tile) and, when the last
   tile is back, feathers them in, inside the islands only. Alpha and every other pixel stay as they were.
4. The result is saved as a new version, ``<source>_v01.png``, ``_v02.png``… (never overwriting anything),
   with a ``.json`` of every setting, a ``_check.md`` colour-shift sheet and a ``_before_after.png``.

``start_seed_check`` runs a few seeds on one square crop only, so seeds can be compared cheaply first.
Pixel work happens in ``tools/textureworker.py``; this module is standard library only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import __version__, winutil
from .comfy import workflows
from .comfy.client import ComfyError
from .comfy.jobs import Job
from .util import clamp, read_json, write_json_atomic

if TYPE_CHECKING:
    from .app import App

log = logging.getLogger("atelier.texture")

SOURCE_EXTS = {".png", ".tga", ".webp", ".tif", ".tiff"}
DEFAULT_MODEL = "prefect_illustrious_v8.fp16.safetensors"
DEFAULT_CONTROLNET = "noob-sdxl-controlnet-tile.fp16.safetensors"
DEFAULT_PROMPT = ("smooth skin texture, soft subtle color variation, flat lighting, albedo, "
                  "masterpiece, best quality, amazing quality, absurdres")
DEFAULT_NEGATIVE = ("bad quality, worst quality, worst detail, sketch, censored, watermark, signature, artist name, "
                    "text, character, face, shadow, baked lighting, gradient shading, perspective, freckles, veins, "
                    "shiny skin, specular highlights, glossy, embedding:lazywet")
# Tested defaults from Sildar's pipeline. Change them only with a note in the CHANGELOG.
DEFAULTS: dict[str, Any] = {
    "model": DEFAULT_MODEL, "controlnet": DEFAULT_CONTROLNET, "cn_strength": 0.7, "cn_start": 0.0, "cn_end": 0.8,
    "denoise": 0.25, "steps": 25, "cfg": 5.5, "sampler": "euler_ancestral", "scheduler": "normal", "seed": 12345,
    "positive": DEFAULT_PROMPT, "negative": DEFAULT_NEGATIVE, "tile": 1024, "overlap": 256, "min_cover": 0.02,
    "detail_sigma": 0.0, "min_island": 0, "clean_specks": True, "loras": [],
}
STRENGTH_WARN = 0.40
KEEP_WORK = 3          # prepared atlases kept on disk (an 8192² atlas needs ~270 MB of cache)
_VERSION = re.compile(r"_v(\d{2,})$")


class TextureError(Exception):
    def __init__(self, message: str, code: str = "texture") -> None:
        super().__init__(message)
        self.message, self.code = message, code


@dataclass
class TextureRun:
    id: str
    kind: str                         # pass | seeds
    source: str
    params: dict[str, Any]
    tile: int
    overlap: int
    tiles: list[list[int]] = field(default_factory=list)        # [n, y, x] to run
    tiles_total: int = 0
    seeds: list[int] = field(default_factory=list)
    box: list[int] | None = None                                  # seed check crop [x, y, size]
    jobs: dict[str, int] = field(default_factory=dict)           # prompt_id -> tile number or seed index
    results: dict[int, str] = field(default_factory=dict)        # tile number / seed index -> output path
    failed: dict[int, str] = field(default_factory=dict)
    state: str = "preparing"          # preparing | running | blending | done | error | cancelled
    message: str = ""
    started: float = field(default_factory=time.time)
    finished: float | None = None
    version: str | None = None
    stats: dict[str, Any] | None = None
    images: dict[str, str] = field(default_factory=dict)          # name -> file token

    def public(self) -> dict[str, Any]:
        data = asdict(self)
        data["jobs"] = list(self.jobs)
        data["results"] = sorted(self.results)
        data["failed"] = {str(k): v for k, v in self.failed.items()}
        data["done"] = len(self.results) + len(self.failed)
        data["total"] = len(self.tiles) if self.kind == "pass" else len(self.seeds)
        return data


def next_version(folder: Path, stem: str) -> Path:
    """Reserve ``<stem>_vNN.png`` that doesn't exist yet (nor its .json) by creating it exclusively."""
    base = _VERSION.sub("", stem)
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        candidate = folder / f"{base}_v{n:02d}.png"
        if not candidate.exists() and not candidate.with_suffix(".json").exists():
            try:
                fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                n += 1
                continue
            os.close(fd)
            return candidate
        n += 1


def next_free(folder: Path, base: str, suffix: str = ".png") -> Path:
    """Reserve ``<base>_vNN<suffix>`` exclusively (never overwrites)."""
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        candidate = folder / f"{base}_v{n:02d}{suffix}"
        try:
            fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            n += 1
            continue
        os.close(fd)
        return candidate


def next_free_dir(folder: Path, base: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        candidate = folder / f"{base}_v{n:02d}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            n += 1


# Unity presets for the Maps tab: albedo size, size of the derived maps, which maps, normal strength.
MAP_PRESETS: dict[str, dict[str, Any]] = {
    "poiyomi-face-2k": {"label": "Poiyomi · Face · 2K", "shader": "poiyomi", "part": "face", "albedo_size": 2048,
                        "maps_size": 2048, "albedo": True, "normal": False, "height": False, "strength": 0.1},
    "poiyomi-face-4k": {"label": "Poiyomi · Face · 4K", "shader": "poiyomi", "part": "face", "albedo_size": 4096,
                        "maps_size": 2048, "albedo": True, "normal": False, "height": False, "strength": 0.1},
    "poiyomi-body-2k": {"label": "Poiyomi · Body · 2K", "shader": "poiyomi", "part": "body", "albedo_size": 2048,
                        "maps_size": 2048, "albedo": True, "normal": True, "height": True, "strength": 0.4},
    "poiyomi-body-4k": {"label": "Poiyomi · Body · 4K", "shader": "poiyomi", "part": "body", "albedo_size": 4096,
                        "maps_size": 2048, "albedo": True, "normal": True, "height": True, "strength": 0.4},
    "liltoon-face-2k": {"label": "lilToon · Face · 2K", "shader": "liltoon", "part": "face", "albedo_size": 2048,
                        "maps_size": 2048, "albedo": True, "normal": False, "height": False, "strength": 0.1},
    "liltoon-body-2k": {"label": "lilToon · Body · 2K", "shader": "liltoon", "part": "body", "albedo_size": 2048,
                        "maps_size": 2048, "albedo": True, "normal": True, "height": True, "strength": 0.4},
    "light-1k": {"label": "Light · 1K (Quest, small download)", "shader": "poiyomi", "part": "body", "albedo_size": 1024,
                 "maps_size": 1024, "albedo": True, "normal": False, "height": False, "strength": 0.3},
}
MAP_DEFAULTS: dict[str, Any] = {"preset": "poiyomi-body-2k", "radius": 6.0, "invert": False, "use_mask": True,
                                "seam_mask": "", "seam_fade": 64, **{k: v for k, v in MAP_PRESETS["poiyomi-body-2k"].items()
                                                                     if k not in ("label", "shader", "part")}}


def unity_note(name: str, preset: dict[str, Any], files: dict[str, str], strength: float) -> str:
    """Import settings and shader slots for the files the Maps tab made."""
    poi = preset.get("shader") != "liltoon"
    lines = [f"# Unity import: {name}", "", f"Preset: {preset.get('label', 'custom')}. Made by Atelier {__version__}.", ""]
    if "albedo" in files:
        lines += [f"## {Path(files['albedo']).name}", "- Texture Type: Default. **sRGB (Color Texture): on.**",
                  f"- Max Size: {preset.get('albedo_size') or 'the picture size'}. Compression: High Quality (BC7). "
                  "Use Crunch Compression: off.",
                  "- Slot: " + ("Poiyomi → Color & Normals → Main Texture." if poi else "lilToon → Main Color → Texture."), ""]
    if "normal" in files:
        lines += [f"## {Path(files['normal']).name}", "- **Texture Type: Normal map** (sRGB turns off by itself).",
                  f"- Max Size: {preset.get('maps_size') or 'the picture size'}. Compression: High Quality (BC5). "
                  "Use Crunch Compression: **off** (crunch makes blocky normals).",
                  "- OpenGL convention (green = up), which is what Unity expects.",
                  ("- Slot: Poiyomi → Color & Normals → Details → Detail Normal (or Normal Map if the slot is free). "
                   if poi else "- Slot: lilToon → Normal Map 2nd. ") + f"Start the strength around {strength:.1f}.",
                  "- Faces: keep it weak or off; anime face shading gets dirty with normal maps.", ""]
    if "height" in files:
        lines += [f"## {Path(files['height']).name}", "- 16-bit height (grey 50 % = flat). Source for other tools "
                  "(Blender, Substance). It doesn't need to be in Unity; if it is, set sRGB off.", ""]
    if "packed" in files:
        lines += [f"## {Path(files['packed']).name}", "- Texture Type: Default. **sRGB (Color Texture): off** (it holds data, "
                  "not colour). Compression: High Quality (BC7). Crunch: off. Max Size: 1024 is usually plenty.",
                  "- Poiyomi reads each channel of its mask slots separately (pick R, G, B or A in the slot). "
                  "lilToon's masks read the red channel only.", ""]
    lines += ["Mipmaps stay on. Keep every mask and normal map at sRGB off; a mask with sRGB on shifts its values."]
    return "\n".join(lines) + "\n"


def normalize_params(data: dict[str, Any]) -> dict[str, Any]:
    """Validate the Texture page's settings; unknown keys are dropped, missing ones use the tested defaults."""
    p = dict(DEFAULTS)
    p["model"] = str(data.get("model") or "").strip()
    p["controlnet"] = str(data.get("controlnet") or "").strip()
    if not p["model"]:
        raise TextureError("Choose a model first.", "invalid")
    if not p["controlnet"]:
        raise TextureError("Choose a Tile ControlNet first.", "invalid")
    p["cn_strength"] = round(clamp(data.get("cn_strength", 0.7), 0.0, 2.0, 0.7), 3)
    p["cn_start"] = round(clamp(data.get("cn_start", 0.0), 0.0, 1.0, 0.0), 3)
    p["cn_end"] = round(clamp(data.get("cn_end", 0.8), 0.0, 1.0, 0.8), 3)
    if p["cn_end"] <= p["cn_start"]:
        raise TextureError("The ControlNet must end after it starts.", "invalid")
    p["denoise"] = round(clamp(data.get("denoise", 0.25), 0.05, 0.75, 0.25), 3)
    p["steps"] = int(clamp(data.get("steps", 25), 1, 100, 25, int))
    p["cfg"] = round(clamp(data.get("cfg", 5.5), 0.0, 15.0, 5.5), 2)
    p["sampler"] = str(data.get("sampler") or "euler_ancestral")
    p["scheduler"] = str(data.get("scheduler") or "normal")
    try:
        p["seed"] = int(data.get("seed", 12345))
    except (TypeError, ValueError):
        p["seed"] = 12345
    p["seed"] = min(max(p["seed"], 0), workflows.MAX_SEED)
    p["positive"] = str(data.get("positive") if data.get("positive") is not None else DEFAULT_PROMPT)
    p["negative"] = str(data.get("negative") if data.get("negative") is not None else DEFAULT_NEGATIVE)
    p["tile"] = int(clamp(data.get("tile", 1024), 256, 2048, 1024, int)) // 64 * 64
    p["overlap"] = int(clamp(data.get("overlap", 256), 0, p["tile"] // 2, 256, int)) // 8 * 8
    p["min_cover"] = round(clamp(data.get("min_cover", 0.02), 0.0, 1.0, 0.02), 4)
    p["detail_sigma"] = round(clamp(data.get("detail_sigma", 0.0), 0.0, 20.0, 0.0), 2)
    p["min_island"] = int(clamp(data.get("min_island", 0), 0, 1 << 30, 0, int))
    p["clean_specks"] = data.get("clean_specks", True) is not False
    p["loras"] = [{"name": str(l["name"]).strip(), "strength": round(clamp(l.get("strength", 1.0), -4.0, 4.0, 1.0), 3)}
                  for l in (data.get("loras") or []) if isinstance(l, dict) and str(l.get("name") or "").strip()
                  and l.get("enabled") is not False]
    return p


def gen_request(p: dict[str, Any], arch: str, image: str, size: int, prefix: str, seed: int) -> dict[str, Any]:
    """The raw Atelier request for one tile: Image to image + Tile ControlNet, prompts used exactly as written."""
    return {
        "mode": "texture_tile", "model": p["model"], "arch": arch, "model_kind": "checkpoint", "clip_skip": 1,
        "loras": p["loras"], "positive": p["positive"], "negative": p["negative"],
        "quality": False, "negative_preset": False,          # the prompts above already carry the quality tags
        "width": size, "height": size, "steps": p["steps"], "cfg": p["cfg"], "sampler": p["sampler"],
        "scheduler": p["scheduler"], "seed": seed, "denoise": p["denoise"], "source_image": image,
        "controlnets": [{"name": p["controlnet"], "strength": p["cn_strength"], "start": p["cn_start"],
                         "end": p["cn_end"]}],
        "prefix": prefix,
    }


def check_sheet(name: str, source: str, p: dict[str, Any], run: TextureRun, stats: dict[str, Any]) -> str:
    """The colour-shift sheet, in the same shape as island_pass.py's _check.md."""
    lines = [f"# Texture pass check: {name}", "",
             f"Source `{Path(source).name}`, model {Path(p['model']).stem}, strength {p['denoise']}, "
             f"Tile {p['cn_strength']}, seed {p['seed']}, detail-sigma {p['detail_sigma']}, min-island {p['min_island']}, "
             f"tiles {len(run.results)}/{run.tiles_total}.",
             f"Prompt: `{p['positive']}`", "",
             f"Changed area mean dE {stats.get('mean_de', 0):.2f}, p95 {stats.get('p95_de', 0):.2f} (under 3 = hard to see).", ""]
    if stats.get("changed_islands"):
        changed, total = stats["changed_islands"]
        lines += [f"Islands changed: {changed} of {total} (min {p['min_island']} px).", ""]
    if stats.get("skipped_islands"):
        lines += ["Skipped because they are smaller than min-island (kept exactly as they were):", "",
                  "| Island | Size px (1/4) | Centre (x, y) |", "|---|---|---|"]
        lines += [f"| {i['island']} | {i['px']} | {i['x']}, {i['y']} |" for i in stats["skipped_islands"]]
        lines.append("")
    sp = stats.get("specks")
    if sp is not None:
        lines += [f"Specks cleaned: {sp['count']} small spots ({sp['px']} px) put back to the source." if sp["count"]
                  else "Specks cleaned: none found.", ""]
    if run.failed:
        lines += [f"Tiles that failed and stayed original: {', '.join(str(n) for n in sorted(run.failed))}.", ""]
    lines += ["| Island | Size px (1/4) | mean dE | dL | db (yellow) |", "|---|---|---|---|---|"]
    for i in stats.get("islands") or []:
        lines.append(f"| {i['island']} | {i['px']} | {i['de']:.2f} | {i['dl']:+.2f} | {i['db']:+.2f} |")
    lines += ["", "| Tile | mean dE |", "|---|---|"]
    for t in stats.get("tiles") or []:
        flag = "  ⚠ high: check this tile" if t["de"] > 3 else ""
        lines.append(f"| {t['tile']} | {t['de']:.2f}{flag} |")
    return "\n".join(lines) + "\n"


class TextureStudio:
    def __init__(self, app: "App") -> None:
        self.app = app
        self.script = app.paths.package / "tools" / "textureworker.py"
        self.python_override: str | None = None        # tests run the helper with their own Python
        self.root = app.paths.data / "texture"
        self.versions_file = app.paths.data / "texture_versions.json"
        self._lock = threading.RLock()
        self.sources: dict[str, dict[str, Any]] = {}
        self.run: TextureRun | None = None
        self._files: dict[str, Path] = {}
        self._tool_lock = threading.Lock()

    # -- helper process ------------------------------------------------------------------------------
    def _python(self) -> str:
        if self.python_override:
            return self.python_override
        py = self.app.comfy_paths().python
        if not py or not Path(py).exists():
            raise TextureError("Atelier can't find ComfyUI's Python, which the Texture page uses for the image work. "
                               "Check the ComfyUI folder in Settings.", "setup")
        return str(py)

    def worker(self, cmd: str, payload: dict[str, Any], timeout: float = 900) -> dict[str, Any]:
        try:
            r = winutil.run_quiet([self._python(), "-I", str(self.script), cmd], timeout=timeout,
                                  input=json.dumps(payload), env=winutil.clean_env())
        except OSError as exc:
            raise TextureError(f"The texture helper couldn't start ({exc}).", "setup") from exc
        except Exception as exc:  # subprocess.TimeoutExpired
            raise TextureError(f"The texture helper took too long ({cmd}).") from exc
        lines = [line for line in (r.stdout or "").splitlines() if line.strip()]
        try:
            out = json.loads(lines[-1]) if lines else {}
        except ValueError:
            out = {}
        if not out:
            log.warning("texture helper %s failed: %s", cmd, (r.stderr or r.stdout or "")[-1500:])
            raise TextureError("The texture helper stopped unexpectedly (details in logs\\atelier.log).")
        if not out.get("ok"):
            raise TextureError(out.get("error") or "The texture helper failed.", "setup" if out.get("fatal") else "texture")
        return out

    # -- files ----------------------------------------------------------------------------------------
    def token(self, path: Path) -> str:
        t = hashlib.sha1(str(path).encode()).hexdigest()[:20]
        self._files[t] = path
        return t

    def file_for(self, token: str) -> Path:
        path = self._files.get(token)
        if path is None:
            self.versions()                      # registers every saved version's token
            path = self._files.get(token)
        if path is None or not path.is_file():
            raise FileNotFoundError(token)
        return path

    def _key(self, path: Path) -> str:
        st = path.stat()
        return hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]

    def _resolve_source(self, body: dict[str, Any]) -> Path:
        raw = str(body.get("path") or "").strip().strip('"')
        if body.get("upload"):
            rel = str(body["upload"]).replace("\\", "/").lstrip("/")
            if ".." in rel.split("/"):
                raise TextureError("That upload name isn't valid.", "invalid")
            path = self.app.comfy_paths().input / rel
        elif raw:
            path = Path(os.path.expandvars(os.path.expanduser(raw)))
        else:
            raise TextureError("Choose an albedo atlas (a PNG with a transparent background).", "invalid")
        if path.suffix.lower() not in SOURCE_EXTS:
            raise TextureError("Use a PNG (or TGA, WebP, TIFF) with a transparent background.", "invalid")
        if not path.is_file():
            raise TextureError(f"Atelier can't find {path}.", "invalid")
        return path

    # -- open and tile grid ------------------------------------------------------------------------
    def _mask_path(self, raw: Any) -> Path | None:
        raw = str(raw or "").strip().strip('"')
        if not raw:
            return None
        path = Path(os.path.expandvars(os.path.expanduser(raw)))
        if path.suffix.lower() not in SOURCE_EXTS | {".jpg", ".jpeg", ".bmp"}:
            raise TextureError("Use a PNG (or another picture) for the mask: white = skin, black = keep as it is.", "invalid")
        if not path.is_file():
            raise TextureError(f"Atelier can't find the mask {path}.", "invalid")
        return path

    def open(self, body: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve_source(body)
        mask = self._mask_path(body.get("mask"))
        src_key = self._key(path)
        mask_key = self._key(mask) if mask else ""
        key = hashlib.sha1(f"{src_key}|{mask_key}".encode()).hexdigest()[:16] if mask else src_key
        work = self.root / key
        info = self.worker("prepare", {"src": str(path), "work": str(work), "stamp": key,
                                       **({"mask": str(mask)} if mask else {})}, timeout=900)
        if not info.get("alpha") and not mask:
            info["note"] = ("This picture has no transparency, so the whole picture counts as one island. "
                            "Make a skin mask so the eyes, mouth and other parts stay as they are.")
        src = {"key": key, "src_key": src_key, "mask_key": mask_key, "path": str(path), "name": path.name,
               "work": str(work), "mask": str(mask) if mask else "", "mask_name": mask.name if mask else "",
               **{k: info.get(k) for k in ("width", "height", "cover", "islands", "alpha", "masked", "note")}}
        with self._lock:
            self.sources[key] = src
        self._prune_work(keep=key)
        src["preview"] = self.token(work / "preview.png")
        if mask:
            src["mask_preview"] = self.token(work / "mask_preview.png")
        src["versions"] = self.versions(str(path))
        src["save_folder"] = str(self.save_folder(path))
        return src

    def source(self, key: str) -> dict[str, Any]:
        with self._lock:
            src = self.sources.get(key)
        if not src:
            raise TextureError("Open the atlas again (Atelier restarted since).", "reopen")
        if not Path(src["path"]).is_file() or self._key(Path(src["path"])) != src.get("src_key", key):
            raise TextureError("The atlas changed on disk since it was opened. Open it again.", "reopen")
        if src.get("mask") and (not Path(src["mask"]).is_file() or self._key(Path(src["mask"])) != src["mask_key"]):
            raise TextureError("The skin mask changed on disk since it was opened. Open the atlas again.", "reopen")
        return src

    def grid(self, key: str, tile: int, overlap: int, min_cover: float) -> dict[str, Any]:
        src = self.source(key)
        out = self.worker("tiles", {"work": src["work"], "tile": tile, "overlap": overlap, "min_cover": min_cover},
                          timeout=120)
        return {"tile": out["tile"], "overlap": out["overlap"], "tiles": out["tiles"]}

    def _prune_work(self, keep: str) -> None:
        try:
            dirs = sorted((d for d in self.root.iterdir() if d.is_dir() and d.name != keep),
                          key=lambda d: d.stat().st_mtime, reverse=True)
        except OSError:
            return
        live = {s["key"] for s in self.sources.values()}
        for d in dirs[KEEP_WORK - 1:]:
            if d.name not in live or len(live) > KEEP_WORK:
                shutil.rmtree(d, ignore_errors=True)

    # -- running ----------------------------------------------------------------------------------
    def _arch(self, model: str) -> str:
        entry = self.app.library.get("checkpoints", model)
        return entry.info.arch if entry and entry.info else "sdxl"

    def _check(self, p: dict[str, Any]) -> str:
        if not self.app.monitor.online and not self.app.comfy.ping():
            raise TextureError("ComfyUI isn't running yet. Start it from the status menu.", "comfy_offline")
        with self._lock:
            if self.run and self.run.state in ("preparing", "running", "blending"):
                raise TextureError("A texture pass is still running. Wait for it or cancel it first.", "busy")
        arch = self._arch(p["model"])
        if arch not in workflows.CHECKPOINT_ARCHS:
            raise TextureError("The Texture page works with SDXL and SD 1.5 checkpoints.", "invalid")
        return arch

    def _submit(self, run: TextureRun, p: dict[str, Any], arch: str, image: str, size: int, prefix: str,
                seed: int, label: str, index: int) -> None:
        raw = gen_request(p, arch, image, size, prefix, seed)
        try:
            gen = workflows.normalize(raw)
        except workflows.ValidationError as exc:
            raise TextureError(exc.message, "invalid") from exc
        problems = workflows.check_against_comfy(gen, self.app.monitor.combo_options)
        if problems:
            raise TextureError(problems[0], "unavailable")
        built = workflows.build(gen, p["positive"], p["negative"], seed=seed,
                                extra_meta={"texture": {"run": run.id, "kind": run.kind, "index": index}})
        try:
            result = self.app.comfy.submit(built.graph, client_id=self.app.monitor.client_id,
                                           extra_data={"extra_pnginfo": {"atelier": built.meta}})
        except ComfyError as exc:
            raise TextureError(exc.message, "comfy_error") from exc
        job = Job(id=result["prompt_id"], created=time.time(), title=label,
                  summary={"texture": run.id, "index": index, "mode": "texture_tile", "seed": seed,
                           "model": p["model"], "width": size, "height": size, "batch": 1},
                  stages=built.stages, batch_id=run.id)
        with self._lock:
            run.jobs[job.id] = index
        self.app.jobs.add(job)
        if run.state == "cancelled":          # Cancel was pressed while this tile was on its way to ComfyUI
            try:
                self.app.monitor.cancel([job.id])
            except ComfyError as exc:
                log.warning("Cancelling a texture job: %s", exc.message)

    def _dirs(self, run_id: str) -> tuple[Path, Path, str]:
        paths = self.app.comfy_paths()
        return (paths.input / "atelier" / "texture" / run_id, paths.output / "atelier" / "texture_tmp" / run_id,
                f"atelier/texture/{run_id}")

    def defaults_for(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Fill an empty model or ControlNet with the tested default (scripts may leave them out)."""
        settings = dict(settings or {})
        model, cn = self._default_names()
        if not str(settings.get("model") or "").strip() and model:
            settings["model"] = model
        if not str(settings.get("controlnet") or "").strip() and cn:
            settings["controlnet"] = cn
        return settings

    def _default_names(self) -> tuple[str | None, str | None]:
        """The tested model and Tile ControlNet as named in the Library, found by file name (subfolders are fine)."""
        opts = self.app.library.options()

        def find(names: list[str], want: str) -> str | None:
            want = want.lower()
            return next((n for n in names if Path(n.replace("\\", "/")).name.lower() == want), None)
        models = [m["name"] for m in opts["models"] if m.get("kind") == "checkpoint"]
        cns = [c["name"] for c in opts.get("controlnets", [])]
        cn = find(cns, DEFAULT_CONTROLNET) or next((c for c in cns if "tile" in c.lower()), None)
        return find(models, DEFAULT_MODEL), cn

    def start_pass(self, body: dict[str, Any]) -> dict[str, Any]:
        src = self.source(str(body.get("source") or ""))
        p = normalize_params(self.defaults_for(body.get("settings") or {}))
        arch = self._check(p)
        g = self.grid(src["key"], p["tile"], p["overlap"], p["min_cover"])
        want = body.get("tiles")
        chosen = {int(t) for t in want} if isinstance(want, list) and want else None
        tiles = [[n, y, x] for n, y, x, _ in g["tiles"] if chosen is None or n in chosen]
        if not tiles:
            raise TextureError("No tiles to run: pick at least one tile on the grid.", "invalid")
        run = TextureRun(id=uuid.uuid4().hex[:10], kind="pass", source=src["key"], params=p, tile=g["tile"],
                         overlap=g["overlap"], tiles=tiles, tiles_total=len(g["tiles"]))
        with self._lock:
            self.run = run
        self._publish()
        threading.Thread(target=self._queue_pass, args=(run, src, arch), name="texture-pass", daemon=True).start()
        return run.public()

    def _queue_pass(self, run: TextureRun, src: dict[str, Any], arch: str) -> None:
        in_dir, _out_dir, rel = self._dirs(run.id)
        try:
            self._cleanup_temp(keep=run.id)
            self.worker("cut", {"work": src["work"], "tile": run.tile, "out_dir": str(in_dir), "tiles": run.tiles},
                        timeout=600)
            p = run.params
            with self._lock:
                if run.state != "preparing":      # Cancel was pressed while the tiles were being cut
                    return
                run.state = "running"
            for i, (n, _y, _x) in enumerate(run.tiles, 1):
                if run.state == "cancelled":
                    return
                self._submit(run, p, arch, f"{rel}/t{n:02d}.png", run.tile, f"atelier/texture_tmp/{run.id}/t{n:02d}",
                             p["seed"], f"Texture tile {n} ({i}/{len(run.tiles)})", n)
            self._publish()
        except TextureError as exc:
            self._fail(run, exc.message)
        except Exception as exc:  # noqa: BLE001 - reported on the page, details in the log
            log.exception("Texture pass failed to start")
            self._fail(run, str(exc))

    def start_seed_check(self, body: dict[str, Any]) -> dict[str, Any]:
        src = self.source(str(body.get("source") or ""))
        p = normalize_params(self.defaults_for(body.get("settings") or {}))
        arch = self._check(p)
        box = body.get("box") or []
        try:
            x, y, size = (int(v) for v in box)
        except (TypeError, ValueError) as exc:
            raise TextureError("Drag a box on the atlas first.", "invalid") from exc
        size = max(256, min(size, 1536, src["width"], src["height"])) // 8 * 8
        x, y = max(0, min(x, src["width"] - size)), max(0, min(y, src["height"] - size))
        count = int(clamp(body.get("count", 4), 1, 12, 4, int))
        seeds = [int(s) for s in body.get("seeds") or []][:12] or [p["seed"] + i * 7919 for i in range(count)]
        run = TextureRun(id=uuid.uuid4().hex[:10], kind="seeds", source=src["key"], params=p, tile=size, overlap=0,
                         seeds=seeds, box=[x, y, size])
        with self._lock:
            self.run = run
        self._publish()
        threading.Thread(target=self._queue_seeds, args=(run, src, arch), name="texture-seeds", daemon=True).start()
        return run.public()

    def _queue_seeds(self, run: TextureRun, src: dict[str, Any], arch: str) -> None:
        in_dir, _out_dir, rel = self._dirs(run.id)
        try:
            self._cleanup_temp(keep=run.id)
            self.worker("crop", {"work": src["work"], "box": run.box, "out": str(in_dir / "crop.png")}, timeout=120)
            run.images["crop"] = self.token(in_dir / "crop.png")
            with self._lock:
                if run.state != "preparing":      # Cancel was pressed while the tiles were being cut
                    return
                run.state = "running"
            for i, seed in enumerate(run.seeds):
                if run.state == "cancelled":
                    return
                self._submit(run, run.params, arch, f"{rel}/crop.png", run.tile,
                             f"atelier/texture_tmp/{run.id}/seed_{seed}", seed,
                             f"Texture seed {seed} ({i + 1}/{len(run.seeds)})", i)
            self._publish()
        except TextureError as exc:
            self._fail(run, exc.message)
        except Exception as exc:  # noqa: BLE001
            log.exception("Seed check failed to start")
            self._fail(run, str(exc))

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            run = self.run
            if not run or run.state not in ("preparing", "running"):
                return {"ok": True}
            run.state, run.message, run.finished = "cancelled", "Cancelled.", time.time()
            ids = list(run.jobs)
        try:
            self.app.monitor.cancel(ids)
        except ComfyError as exc:
            log.warning("Cancelling texture jobs: %s", exc.message)
        self._cleanup_temp(keep=None if run.kind == "pass" else run.id)
        self._publish()
        return {"ok": True}

    # -- job events (called from App._job_finished for every texture job) ----------------------------
    def on_job(self, job: Job) -> None:
        with self._lock:
            run = self.run
            if not run or run.id != (job.summary or {}).get("texture") or job.id not in run.jobs:
                return
            index = run.jobs[job.id]
            if job.state == "done" and job.outputs:
                o = job.outputs[0]
                path = self.app.comfy_paths().output / (o.get("subfolder") or "") / (o.get("filename") or "")
                run.results[index] = str(path)
                if run.kind == "seeds":
                    run.images[f"seed{index}"] = self.token(path)
            else:
                run.failed[index] = job.error or ("Cancelled" if job.state == "interrupted" else "Failed")
            total = len(run.tiles) if run.kind == "pass" else len(run.seeds)
            complete = len(run.results) + len(run.failed) >= total and len(run.jobs) >= total
            if run.state in ("cancelled", "error"):
                return
            if complete:
                if run.kind == "seeds":
                    run.state, run.finished = ("done" if run.results else "error"), time.time()
                    run.message = "" if run.results else "Every seed failed: " + next(iter(run.failed.values()), "")
                elif run.results:
                    run.state = "blending"
                    threading.Thread(target=self._blend, args=(run,), name="texture-blend", daemon=True).start()
                else:
                    run.state, run.finished = "error", time.time()
                    run.message = "Every tile failed: " + next(iter(run.failed.values()), "")
        self._publish()

    def _blend(self, run: TextureRun) -> None:
        try:
            src = self.source(run.source)
            p = run.params
            path = Path(src["path"])
            out = next_version(self.save_folder(path), path.stem)
            stem = out.with_suffix("")
            positions = {n: (y, x) for n, y, x in run.tiles}
            results = [{"n": n, "y": positions[n][0], "x": positions[n][1], "path": rp}
                       for n, rp in sorted(run.results.items())]
            before_after = Path(f"{stem}_before_after.png")
            res = self.worker("blend", {
                "src": str(path), "work": src["work"], "tile": run.tile, "overlap": run.overlap, "results": results,
                "detail_sigma": p["detail_sigma"], "min_island": p["min_island"], "clean_specks": p["clean_specks"],
                "masked": bool(src.get("masked")), "out": str(out),
                "before_after": str(before_after), "preview": str(Path(src["work"]) / "result.png")}, timeout=1800)
            stats = res.get("stats") or {}
            check = Path(f"{stem}_check.md")
            check.write_text(check_sheet(out.name, str(path), p, run, stats), encoding="utf-8")
            sidecar = {
                "app": f"Atelier {__version__}", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "source": str(path), "source_name": path.name, "size": [src["width"], src["height"]],
                "skin_mask": src.get("mask") or None,
                "model": p["model"], "loras": p["loras"], "sampler": p["sampler"], "scheduler": p["scheduler"],
                "steps": p["steps"], "cfg": p["cfg"], "denoise": p["denoise"], "seed": p["seed"], "clip_skip": 1,
                "controlnet": {"name": p["controlnet"], "strength": p["cn_strength"], "start": p["cn_start"],
                               "end": p["cn_end"]},
                "positive": p["positive"], "negative": p["negative"],
                "tile": run.tile, "overlap": run.overlap, "min_cover": p["min_cover"],
                "tiles_run": sorted(run.results), "tiles_failed": sorted(run.failed), "tiles_total": run.tiles_total,
                "detail_sigma": p["detail_sigma"], "min_island": p["min_island"], "clean_specks": p["clean_specks"],
                "check": {"mean_de": stats.get("mean_de"), "p95_de": stats.get("p95_de"),
                          "changed_islands": stats.get("changed_islands"), "skipped_islands": stats.get("skipped_islands"),
                          "specks": stats.get("specks")},
                "files": {"check_sheet": check.name, "before_after": before_after.name},
            }
            write_json_atomic(out.with_suffix(".json"), sidecar)
            self._remember_version(out, path, stats)
            with self._lock:
                run.version, run.stats, run.state, run.finished = str(out), stats, "done", time.time()
                run.images.update({"result": self.token(Path(src["work"]) / "result.png"),
                                   "before_after": self.token(before_after), "version": self.token(out)})
                if run.failed:
                    run.message = (f"Tiles {', '.join(str(n) for n in sorted(run.failed))} failed and stayed as "
                                   "they were.")
            self._cleanup_temp(keep=None)
            if self._in_gallery(out):
                self.app.gallery.invalidate()
            self.app.bus.publish("toast", {"message": f"Saved {out.name}", "level": "success"})
        except TextureError as exc:
            self._fail(run, exc.message)
        except Exception as exc:  # noqa: BLE001
            log.exception("Texture blend failed")
            self._fail(run, str(exc))
        finally:
            self._publish()

    def _fail(self, run: TextureRun, message: str) -> None:
        with self._lock:
            if run.state == "cancelled":
                return
            run.state, run.message, run.finished = "error", message, time.time()
            ids = list(run.jobs)
        try:                                      # don't leave the tiles that were already queued running
            self.app.monitor.cancel(ids)
        except ComfyError as exc:
            log.warning("Cancelling texture jobs: %s", exc.message)
        self._publish()

    def _cleanup_temp(self, keep: str | None) -> None:
        """Remove Atelier's own temporary tiles (inputs and ComfyUI results) except those of ``keep``."""
        paths = self.app.comfy_paths()
        for parent in (paths.input / "atelier" / "texture", paths.output / "atelier" / "texture_tmp"):
            try:
                for d in parent.iterdir():
                    if d.is_dir() and d.name != keep:
                        shutil.rmtree(d, ignore_errors=True)
            except OSError:
                continue

    # -- skin mask, maps, packing, seam --------------------------------------------------------------
    def _num(self, body: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
        try:
            return clamp(float(body.get(key, default)), lo, hi)
        except (TypeError, ValueError):
            return default

    def _tool(self, cmd: str, payload: dict[str, Any], timeout: float = 900) -> dict[str, Any]:
        if not self._tool_lock.acquire(blocking=False):
            raise TextureError("Another map job is still running. Wait for it to finish.", "busy")
        try:
            return self.worker(cmd, payload, timeout=timeout)
        finally:
            self._tool_lock.release()

    def make_mask(self, body: dict[str, Any]) -> dict[str, Any]:
        src = self.source(str(body.get("source") or ""))
        pts = body.get("points") or []
        try:
            points = [[int(round(float(x))), int(round(float(y)))] for x, y in pts][:32]
        except (TypeError, ValueError) as exc:
            raise TextureError("The clicked points aren't valid.", "invalid") from exc
        if not points:
            raise TextureError("Click the skin at least once.", "invalid")
        work = Path(src["work"])
        draft, preview = work / "mask_draft.png", work / "mask_draft_preview.png"
        out = self._tool("mask_color", {
            "src": src["path"], "points": points, "out": str(draft), "preview": str(preview),
            "tolerance": self._num(body, "tolerance", 12, 1, 60), "connected": bool(body.get("connected", True)),
            "grow": int(self._num(body, "grow", 0, -64, 64)), "holes": int(self._num(body, "holes", 0, 0, 10_000_000))})
        return {"cover": out["cover"], "preview": self.token(preview), "seconds": out.get("seconds")}

    def save_mask(self, body: dict[str, Any]) -> dict[str, Any]:
        src = self.source(str(body.get("source") or ""))
        draft = Path(src["work"]) / "mask_draft.png"
        if not draft.is_file():
            raise TextureError("Make the mask first.", "invalid")
        path = Path(src["path"])
        out = next_free(self.save_folder(path), f"{_VERSION.sub('', path.stem)}_skinmask")
        shutil.copyfile(draft, out)
        opened = self.open({"path": str(path), "mask": str(out)})
        opened["saved_mask"] = str(out)
        return opened

    def _image_path(self, raw: Any, what: str) -> Path:
        path = self._mask_path(raw)
        if path is None:
            raise TextureError(f"Choose {what}.", "invalid")
        return path

    def _from(self, src: dict[str, Any], body: dict[str, Any]) -> Path:
        """The albedo to work from: the open atlas, or one of its saved versions."""
        raw = str(body.get("from") or "").strip()
        if not raw or raw == src["path"]:
            return Path(src["path"])
        allowed = {v["path"] for v in self.versions(src["path"])}
        if raw not in allowed:
            raise TextureError("Pick the atlas or one of its saved versions.", "invalid")
        return Path(raw)

    def maps(self, body: dict[str, Any]) -> dict[str, Any]:
        src = self.source(str(body.get("source") or ""))
        base_path = self._from(src, body)
        preset = MAP_PRESETS.get(str(body.get("preset") or ""), {})
        cfg = {**MAP_DEFAULTS, **{k: v for k, v in preset.items()}, **body}
        sizes = {0, 512, 1024, 2048, 4096, 8192}
        albedo_size = int(cfg.get("albedo_size") or 0)
        maps_size = int(cfg.get("maps_size") or 0)
        if albedo_size not in sizes or maps_size not in sizes:
            raise TextureError("Sizes are 512, 1024, 2048, 4096 or 8192 (or 0 for the picture's own size).", "invalid")
        want_albedo, want_normal, want_height = bool(cfg.get("albedo")), bool(cfg.get("normal")), bool(cfg.get("height"))
        if not (want_albedo or want_normal or want_height):
            raise TextureError("Tick at least one map to make.", "invalid")
        strength = self._num(cfg, "strength", 0.4, 0, 3)
        mask = src.get("mask") if cfg.get("use_mask", True) else ""
        seam = str(self._image_path(cfg["seam_mask"], "the seam mask")) if str(cfg.get("seam_mask") or "").strip() else ""
        stem = _VERSION.sub("", base_path.stem)
        folder = next_free_dir(self.save_folder(Path(src["path"])), f"{stem}_maps")
        common = {"src": str(base_path), "out_dir": str(folder), "stem": stem, "mask": mask or None}
        files: dict[str, str] = {}
        info: dict[str, Any] = {}
        try:
            if want_albedo:
                r = self._tool("maps", {**common, "size": albedo_size, "albedo": True, "normal": False, "height": False})
                files.update(r["files"])
                info["padded"] = r.get("padded")
            if want_normal or want_height:
                r = self._tool("maps", {**common, "size": maps_size, "albedo": False, "normal": want_normal,
                                        "height": want_height, "strength": strength,
                                        "radius": self._num(cfg, "radius", 6, 0.5, 64), "invert": bool(cfg.get("invert")),
                                        "seam_mask": seam or None, "seam_fade": self._num(cfg, "seam_fade", 64, 0, 1024)})
                files.update(r["files"])
                info["cover"] = r.get("cover")
        except TextureError:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        label = preset or {"label": "custom", "shader": "poiyomi", "albedo_size": albedo_size, "maps_size": maps_size}
        note = unity_note(stem, label, files, strength)
        (folder / "unity_import.md").write_text(note, encoding="utf-8")
        write_json_atomic(folder / "maps.json", {"app": f"Atelier {__version__}", "source": str(base_path),
                                                 "skin_mask": mask or None, "seam_mask": seam or None,
                                                 "settings": {k: cfg.get(k) for k in MAP_DEFAULTS}, "files": files})
        return {"folder": str(folder), "folder_token": self.token(folder / "unity_import.md"), "note": note,
                "files": {k: {"path": v, "name": Path(v).name, "token": self.token(Path(v))} for k, v in files.items()},
                **info}

    def pack(self, body: dict[str, Any]) -> dict[str, Any]:
        src = self.source(str(body.get("source") or ""))
        chans = []
        for c in (body.get("channels") or [])[:4]:
            c = c if isinstance(c, dict) else {}
            path = str(c.get("path") or "").strip()
            chans.append({"path": str(self._image_path(path, "a picture")) if path else None,
                          "fill": 0 if str(c.get("fill")) == "0" else 255, "invert": bool(c.get("invert"))})
        while len(chans) < 4:
            chans.append({"path": None, "fill": 255, "invert": False})
        if not any(c["path"] for c in chans):
            raise TextureError("Choose at least one picture to pack.", "invalid")
        size = int(self._num(body, "size", 0, 0, 8192))
        path = Path(src["path"])
        out = next_free(self.save_folder(path), f"{_VERSION.sub('', path.stem)}_masks")
        try:
            r = self._tool("pack", {"channels": chans, "out": str(out), **({"size": [size, size]} if size else {})})
        except TextureError:
            out.unlink(missing_ok=True)
            raise
        note = unity_note(out.stem, {"label": "packed masks"}, {"packed": str(out)}, 0)
        out.with_suffix(".md").write_text(note, encoding="utf-8")
        return {"path": str(out), "name": out.name, "token": self.token(out), "width": r["width"], "height": r["height"],
                "note": note}

    def seam(self, body: dict[str, Any]) -> dict[str, Any]:
        src = self.source(str(body.get("source") or ""))
        base_path = self._from(src, body)
        ref = self._image_path(body.get("ref"), "the other atlas (the one to match)")
        band = self._image_path(body.get("band"), "this atlas's seam band")
        ref_band = self._image_path(body.get("ref_band"), "the other atlas's seam band")
        path = Path(src["path"])
        out = next_version(self.save_folder(path), path.stem)
        stem = out.with_suffix("")
        before_after = Path(f"{stem}_before_after.png")
        params = {"reach": self._num(body, "reach", 256, 0, 8192), "strength": self._num(body, "strength", 1, 0, 1),
                  "contrast": bool(body.get("contrast"))}
        try:
            r = self._tool("seam", {"src": str(base_path), "ref": str(ref), "band": str(band), "ref_band": str(ref_band),
                                    "mask": src.get("mask") if body.get("use_mask", True) else None,
                                    "out": str(out), "before_after": str(before_after), **params})
        except TextureError:
            out.unlink(missing_ok=True)
            raise
        stats = r["stats"]
        write_json_atomic(out.with_suffix(".json"), {
            "app": f"Atelier {__version__}", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kind": "seam_match",
            "source": str(path), "from": str(base_path), "reference": str(ref), "band": str(band), "ref_band": str(ref_band),
            "skin_mask": src.get("mask") or None, **params, "check": stats})
        self._remember_version(out, path, {"mean_de": stats.get("band_de_after")})
        if self._in_gallery(out):
            self.app.gallery.invalidate()
        return {"path": str(out), "name": out.name, "token": self.token(out), "before_after": self.token(before_after),
                "stats": stats, "versions": self.versions(str(path))}

    # -- versions ---------------------------------------------------------------------------------
    def save_folder(self, source: Path) -> Path:
        custom = (getattr(self.app.settings.current, "texture_folder", "") or "").strip()
        if custom:
            return Path(os.path.expandvars(os.path.expanduser(custom)))
        paths = self.app.comfy_paths()
        try:
            source.resolve().relative_to(paths.input.resolve())
            return paths.output / "atelier" / "textures"    # an uploaded copy: keep versions where the Gallery sees them
        except ValueError:
            return source.parent

    def _in_gallery(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self.app.gallery.root.resolve())
            return True
        except (ValueError, OSError):
            return False

    def _remember_version(self, out: Path, source: Path, stats: dict[str, Any]) -> None:
        with self._lock:
            items = [v for v in (read_json(self.versions_file, []) or []) if isinstance(v, dict)]
            items.insert(0, {"path": str(out), "source": str(source), "created": time.time(),
                             "mean_de": stats.get("mean_de")})
            write_json_atomic(self.versions_file, items[:300])

    def versions(self, source: str | None = None) -> list[dict[str, Any]]:
        out = []
        for v in read_json(self.versions_file, []) or []:
            if not isinstance(v, dict) or (source and v.get("source") != source):
                continue
            p = Path(v.get("path") or "")
            if not p.is_file():
                continue
            out.append({"path": str(p), "name": p.name, "created": v.get("created"), "mean_de": v.get("mean_de"),
                        "token": self.token(p), "in_gallery": self._in_gallery(p)})
        return out[:40]

    # -- status -----------------------------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        opts = self.app.library.options()
        models = [{"name": m["name"], "label": m["label"], "arch": m["arch"]} for m in opts["models"]
                  if m.get("kind") == "checkpoint"]
        cns = [{"name": c["name"], "label": c["label"], "arch": c["arch"]} for c in opts.get("controlnets", [])]
        online = self.app.monitor.online
        with self._lock:
            run = self.run.public() if self.run else None
        default_model, default_cn = self._default_names()
        return {
            "defaults": DEFAULTS, "strength_warn": STRENGTH_WARN,
            "map_presets": MAP_PRESETS, "map_defaults": MAP_DEFAULTS,
            "default_model": default_model, "default_controlnet": default_cn,
            "models": models, "controlnets": cns, "loras": [{"name": l["name"], "label": l["label"], "arch": l["arch"]}
                                                           for l in opts["loras"]],
            "samplers": self.app.monitor.combo_options("KSampler", "sampler_name") if online else [],
            "schedulers": self.app.monitor.combo_options("KSampler", "scheduler") if online else [],
            "run": run, "texture_folder": getattr(self.app.settings.current, "texture_folder", ""),
        }

    def _publish(self) -> None:
        with self._lock:
            data = self.run.public() if self.run else None
        self.app.bus.publish("texture", data)
