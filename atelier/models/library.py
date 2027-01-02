"""Scans ComfyUI's model folders and keeps per-model metadata.

Sidecar files sit next to each model so they travel with it and other tools
understand them too:

* ``<name>.civitai.info`` — Civitai's record for the file (JSON)
* ``<name>.preview.<ext>`` — a preview image (ComfyUI's model browser shows it)
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from .. import winutil
from ..events import EventBus
from ..util import read_json, sanitize_filename, write_json_atomic
from .hashing import HashIndex
from .inspect import ARCH_LABELS, INSPECT_VERSION, ModelInfo, compatible, inspect_file

log = logging.getLogger(__name__)

KINDS: dict[str, dict[str, Any]] = {
    "checkpoints": {"label": "Checkpoints", "dirs": ["checkpoints"]},
    "diffusion_models": {"label": "Diffusion models", "dirs": ["diffusion_models", "unet"]},
    "loras": {"label": "LoRAs", "dirs": ["loras"]},
    "vae": {"label": "VAE", "dirs": ["vae"]},
    "text_encoders": {"label": "Text encoders", "dirs": ["text_encoders", "clip"]},
    "upscale_models": {"label": "Upscalers", "dirs": ["upscale_models"]},
    "embeddings": {"label": "Embeddings", "dirs": ["embeddings"]},
    "controlnet": {"label": "ControlNet", "dirs": ["controlnet", "t2i_adapter"]},
    "clip_vision": {"label": "CLIP vision", "dirs": ["clip_vision"]},
    "ipadapter": {"label": "IP-Adapter", "dirs": ["ipadapter"]},
    "inpaint": {"label": "Inpaint", "dirs": ["inpaint"]},
    "model_patches": {"label": "Model patches", "dirs": ["model_patches"]},
    "vae_approx": {"label": "Preview decoders", "dirs": ["vae_approx"]},
    "hypernetworks": {"label": "Hypernetworks", "dirs": ["hypernetworks"]},
    "taggers": {"label": "Image taggers", "dirs": ["taggers"]},
    "frame_interpolation": {"label": "Frame interpolation", "dirs": ["frame_interpolation"]},
    "latent_upscale_models": {"label": "Latent upscalers", "dirs": ["latent_upscale_models"]},
    "audio_encoders": {"label": "Audio encoders", "dirs": ["audio_encoders"]},
    "geometry_estimation": {"label": "Geometry estimation", "dirs": ["geometry_estimation"]},
    "background_removal": {"label": "Background removal", "dirs": ["background_removal"]},
}
MODEL_EXTS = {".safetensors", ".sft", ".ckpt", ".pt", ".pt2", ".pth", ".bin", ".pkl", ".gguf"}
PREVIEW_EXTS = (".preview.png", ".preview.jpg", ".preview.jpeg", ".preview.webp", ".png", ".jpg", ".jpeg", ".webp")
SIDECAR_SUFFIXES = (".civitai.info", ".preview.png", ".preview.jpg", ".preview.jpeg", ".preview.webp",
                    ".atelier.json")


@dataclass
class ModelEntry:
    kind: str
    name: str                 # exactly as ComfyUI lists it (relative path, OS separators)
    path: Path
    size: int
    mtime: float
    info: ModelInfo | None = None
    sha256: str | None = None
    civitai: dict[str, Any] | None = None
    preview: Path | None = None
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def stem_path(self) -> Path:
        return self.path.with_suffix("")

    def public(self) -> dict[str, Any]:
        info = self.info.public() if self.info else None
        return {
            "kind": self.kind,
            "name": self.name,
            "display": self.name.replace("\\", "/"),
            "file": self.path.name,
            "size": self.size,
            "mtime": self.mtime,
            "info": info,
            "arch": info["arch"] if info else "unknown",
            "arch_label": info["arch_label"] if info else "Unknown",
            "sha256": self.sha256,
            "civitai": self.civitai,
            "has_preview": self.preview is not None,
            "triggers": self.triggers(),
        }

    def triggers(self) -> list[str]:
        if self.civitai and self.civitai.get("trained_words"):
            return list(self.civitai["trained_words"])
        if self.info and self.info.trigger_phrase:
            return [self.info.trigger_phrase]
        return []


def civitai_summary(record: dict[str, Any]) -> dict[str, Any]:
    model = record.get("model") or {}
    images = [i for i in (record.get("images") or []) if (i.get("type") or "image") == "image"]
    return {
        "model_id": record.get("modelId") or model.get("id"),
        "version_id": record.get("id"),
        "model_name": model.get("name") or record.get("model_name"),
        "version_name": record.get("name"),
        "type": model.get("type"),
        "base_model": record.get("baseModel"),
        "trained_words": [w.strip() for w in (record.get("trainedWords") or []) if isinstance(w, str) and w.strip()][:30],
        "nsfw": bool(model.get("nsfw")),
        "url": record.get("_page_url")
        or f"https://civitai.com/models/{record.get('modelId') or model.get('id')}?modelVersionId={record.get('id')}",
        "source_label": ("CivArchive" if record.get("_deleted") else record.get("_platform_label") or "CivArchive")
        if record.get("_source") == "civarchive" else "Civitai",
        "deleted": bool(record.get("_deleted")),
        "image_count": len(images),
        "fetched": record.get("_atelier_fetched"),
    }


def controlnet_arch(filename: str) -> str:
    """ControlNet files carry no reliable architecture marker; their names nearly always say it."""
    n = filename.lower()
    if any(k in n for k in ("sdxl", "-xl", "_xl", "xl-", "xl_", "illustrious", "noob", "pony", "union")):
        return "sdxl"
    if any(k in n for k in ("sd15", "sd1.5", "v11", "control_v1", "sd-1-5")):
        return "sd15"
    return "unknown"


def controlnet_labels(items: list[dict]) -> list[dict]:
    """ControlNets from one Civitai page share its title ("ControlNetXL (CNXL)" for Tile, Depth, Lineart…).
    When a label isn't unique, show the file name, which says what each one does."""
    counts: dict[str, int] = {}
    for it in items:
        counts[it["label"]] = counts.get(it["label"], 0) + 1
    for it in items:
        if counts[it["label"]] > 1:
            it["label"] = Path(it["name"].replace("\\", "/")).stem
    return items


def civitai_arch(base_model: Any) -> str | None:
    """Civitai's "baseModel" (e.g. "Illustrious", "SDXL 1.0", "SD 1.5") as one of Atelier's architectures."""
    b = str(base_model or "").lower()
    if not b:
        return None
    if any(t in b for t in ("sdxl", "pony", "illustrious", "noobai", "noob ai")):
        return "sdxl"
    if b.startswith("sd 1") or b.startswith("sd1"):
        return "sd15"
    if b.startswith("sd 2") or b.startswith("sd2"):
        return "sd2"
    if "flux" in b:
        return "flux"
    if "z-image" in b or "zimage" in b:
        return "zimage"
    return None


class ModelLibrary:
    def __init__(self, models_root: Callable[[], Path], hashes: HashIndex, bus: EventBus,
                 cache_file: Path, extra_dirs: Callable[[], dict[str, list[Path]]] | None = None) -> None:
        self._root = models_root
        self._extra = extra_dirs or (lambda: {})
        self.hashes = hashes
        self.bus = bus
        self._lock = threading.RLock()
        self._entries: dict[str, list[ModelEntry]] = {}
        self._scanned_at = 0.0
        self._info_cache_file = cache_file
        raw = read_json(cache_file, {}) or {}
        self._info_cache: dict[str, dict] = raw if isinstance(raw, dict) else {}
        self._info_dirty = False

    @property
    def root(self) -> Path:
        return self._root()

    def kind_dir(self, kind: str, create: bool = True) -> Path:
        if kind not in KINDS:
            raise ValueError(f"Unknown model kind: {kind}")
        d = self.root / KINDS[kind]["dirs"][0]
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    # -- scanning ----------------------------------------------------------------
    def invalidate(self) -> None:
        with self._lock:
            self._scanned_at = 0.0

    def scan(self, force: bool = False) -> dict[str, list[ModelEntry]]:
        with self._lock:
            if not force and self._entries and time.monotonic() - self._scanned_at < 3.0:
                return self._entries
            result: dict[str, list[ModelEntry]] = {}
            try:
                extra = self._extra() or {}
            except Exception:
                log.warning("Could not read extra model folders", exc_info=True)
                extra = {}
            for kind in KINDS:
                entries: list[ModelEntry] = []
                seen: set[str] = set()
                for base in self.bases(kind, extra):
                    if not base.is_dir():
                        continue
                    for dirpath, dirnames, filenames in os.walk(base, followlinks=True):
                        dirnames[:] = [n for n in dirnames if not n.startswith(".")]
                        for fn in filenames:
                            ext = os.path.splitext(fn)[1].lower()
                            if ext not in MODEL_EXTS or fn.startswith("."):
                                continue
                            full = Path(dirpath) / fn
                            name = os.path.relpath(full, base)
                            if name in seen:
                                continue
                            seen.add(name)
                            try:
                                st = full.stat()
                            except OSError:
                                continue
                            entries.append(self._entry(kind, name, full, st))
                entries.sort(key=lambda e: e.name.lower())
                result[kind] = entries
            self._entries = result
            self._scanned_at = time.monotonic()
            if self._info_dirty:
                self._info_dirty = False
                try:
                    write_json_atomic(self._info_cache_file, self._info_cache, indent=None)
                except OSError:
                    log.warning("Could not save model info cache", exc_info=True)
            return result

    def _entry(self, kind: str, name: str, path: Path, st: os.stat_result) -> ModelEntry:
        entry = ModelEntry(kind, name, path, st.st_size, st.st_mtime)
        entry.info = self._info_for(kind, path, st)
        entry.sha256 = self.hashes.get(path)
        entry.civitai = self._civitai_for(path)
        entry.preview = self._preview_for(path)
        return entry

    def _info_for(self, kind: str, path: Path, st: os.stat_result) -> ModelInfo:
        key = os.path.normcase(str(path))
        cached = self._info_cache.get(key)
        stamp = [st.st_size, st.st_mtime_ns, kind, INSPECT_VERSION]
        if cached and cached.get("stamp") == stamp:
            data = dict(cached["info"])
            data.pop("arch_label", None)
            try:
                return ModelInfo(**data)
            except TypeError:
                pass
        info = inspect_file(path, kind)
        self._info_cache[key] = {"stamp": stamp, "info": info.public()}
        self._info_dirty = True
        return info

    @staticmethod
    def _civitai_for(path: Path) -> dict[str, Any] | None:
        sidecar = path.with_suffix(".civitai.info")
        if not sidecar.is_file():
            return None
        record = read_json(sidecar, None)
        return civitai_summary(record) if isinstance(record, dict) else None

    @staticmethod
    def _preview_for(path: Path) -> Path | None:
        stem = path.with_suffix("")
        for ext in PREVIEW_EXTS:
            candidate = Path(str(stem) + ext)
            if candidate.is_file():
                return candidate
        return None

    # -- lookups -----------------------------------------------------------------
    def entries(self, kind: str | None = None) -> list[ModelEntry]:
        data = self.scan()
        if kind:
            return list(data.get(kind, []))
        return [e for items in data.values() for e in items]

    def get(self, kind: str, name: str) -> ModelEntry | None:
        for e in self.scan().get(kind, []):
            if e.name == name or e.name.replace("\\", "/") == name.replace("\\", "/"):
                return e
        return None

    def require(self, kind: str, name: str) -> ModelEntry:
        entry = self.get(kind, name)
        if entry is None:
            raise FileNotFoundError(f"{KINDS.get(kind, {}).get('label', kind)}: “{name}” not found")
        return entry

    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.scan().items()}

    @staticmethod
    def arch_of(e: "ModelEntry") -> str:
        """The file's own architecture; Civitai's base model fills in when the file doesn't say."""
        arch = e.info.arch if e.info else "unknown"
        if arch in ("unknown", ""):
            arch = civitai_arch((e.civitai or {}).get("base_model")) or arch
        return arch

    def options(self) -> dict[str, list[dict[str, Any]]]:
        """Compact lists for the Create page dropdowns."""
        data = self.scan()

        def pack(e: ModelEntry) -> dict[str, Any]:
            info = e.info
            arch = self.arch_of(e)
            return {
                "name": e.name,
                "label": (e.civitai or {}).get("model_name") or e.path.stem,
                "file": e.path.name,
                "arch": arch,
                "arch_label": ARCH_LABELS.get(arch, arch) if arch != "unknown" else "Unknown",
                "vpred": bool(info and info.vpred),
                "latent_channels": info.latent_channels if info else None,
                "triggers": e.triggers(),
                "training_tags": (info.training_tags[:8] if info else []),
                "trained_on": info.trained_on if info else None,
                "base_model": (e.civitai or {}).get("base_model"),
                "has_preview": e.preview is not None,
                "size": e.size,
            }

        from ..video import FILES as VIDEO_FILES
        video_names = {f.name.lower() for f in VIDEO_FILES.values() if f.kind == "diffusion_models"}

        def for_images(e: ModelEntry) -> bool:   # Wan video models live in the same folder but only work on the Video page
            return not ((e.info and e.info.arch == "wan") or e.path.name.lower() in video_names)

        models = [pack(e) | {"kind": "checkpoint"} for e in data.get("checkpoints", [])]
        models += [pack(e) | {"kind": "diffusion"} for e in data.get("diffusion_models", []) if for_images(e)]
        return {
            "models": models,
            "loras": [pack(e) for e in data.get("loras", [])],
            "vae": [pack(e) for e in data.get("vae", [])],
            "text_encoders": [pack(e) for e in data.get("text_encoders", [])],
            "upscale_models": [pack(e) for e in data.get("upscale_models", [])],
            "controlnets": controlnet_labels([pack(e) | {"arch": controlnet_arch(e.path.name)}
                                              for e in data.get("controlnet", [])]),
        }

    def lora_warnings(self, model_arch: str, lora_names: Iterable[str]) -> list[str]:
        warnings = []
        for name in lora_names:
            e = self.get("loras", name)
            if not e:
                continue
            arch = self.arch_of(e)
            ok = compatible(arch, model_arch)
            if ok is False:
                warnings.append(f"LoRA “{e.path.stem}” is for {ARCH_LABELS.get(arch, arch)} "
                                f"and won't work with this {ARCH_LABELS.get(model_arch, model_arch)} model")
        return warnings

    # -- duplicates -----------------------------------------------------------------
    def duplicates(self) -> dict[str, Any]:
        """Exact duplicates (same SHA-256) plus same-size files that still need hashing."""
        exact: dict[str, list[ModelEntry]] = {}
        by_size: dict[int, list[ModelEntry]] = {}
        for e in self.entries():
            if e.sha256:
                exact.setdefault(e.sha256, []).append(e)
            by_size.setdefault(e.size, []).append(e)
        groups = []
        for sha, items in exact.items():
            if len(items) > 1:
                groups.append({"sha256": sha, "size": items[0].size,
                               "wasted": items[0].size * (len(items) - 1),
                               "files": [{"kind": i.kind, "name": i.name} for i in items]})
        unverified = []
        for size, items in by_size.items():
            if len(items) > 1 and any(not i.sha256 for i in items) and size > 1024 * 1024:
                unverified.append({"size": size, "files": [{"kind": i.kind, "name": i.name} for i in items]})
        groups.sort(key=lambda g: -g["wasted"])
        return {"groups": groups, "unverified": unverified}

    # -- metadata -----------------------------------------------------------------
    def write_civitai(self, path: Path, record: dict[str, Any]) -> None:
        record = dict(record)
        record["_atelier_fetched"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        write_json_atomic(path.with_suffix(".civitai.info"), record)
        self.invalidate()

    def save_preview(self, path: Path, data: bytes, ext: str) -> Path:
        ext = ext.lower() if ext.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".jpg"
        for old in PREVIEW_EXTS[:4]:
            Path(str(path.with_suffix("")) + old).unlink(missing_ok=True)
        target = Path(str(path.with_suffix("")) + ".preview" + ext)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(target)
        self.invalidate()
        return target

    def sidecars(self, path: Path) -> list[Path]:
        stem = str(path.with_suffix(""))
        return [Path(stem + s) for s in SIDECAR_SUFFIXES if Path(stem + s).exists()]

    # -- file operations ---------------------------------------------------------------
    def rename(self, kind: str, name: str, new_name: str) -> ModelEntry:
        entry = self.require(kind, name)
        new_file = sanitize_filename(new_name.strip())
        if not new_file:
            raise ValueError("Enter a new name")
        if Path(new_file).suffix.lower() not in MODEL_EXTS:
            new_file += entry.path.suffix
        if Path(new_file).suffix.lower() != entry.path.suffix.lower():
            raise ValueError("Keep the file extension the same")
        target = entry.path.with_name(new_file)
        same = os.path.normcase(str(target)) == os.path.normcase(str(entry.path))   # only the capitals change
        if target.exists() and not same:
            raise FileExistsError(f"“{new_file}” already exists")
        old_sidecars = self.sidecars(entry.path)
        entry.path.rename(target)
        self.hashes.move(entry.path, target)
        for sc in old_sidecars:
            suffix = str(sc)[len(str(entry.path.with_suffix(""))):]
            try:
                sc.rename(Path(str(target.with_suffix("")) + suffix))
            except OSError:
                log.warning("Could not rename sidecar %s", sc)
        self.invalidate()
        self.bus.publish("models_changed", {"kind": kind})
        new_rel = os.path.relpath(target, self._kind_base(kind, target))
        return self.require(kind, new_rel)

    def bases(self, kind: str, extra: dict[str, list[Path]] | None = None) -> list[Path]:
        """Folders for a kind: ComfyUI's own first, then any from extra_model_paths.yaml."""
        if extra is None:
            try:
                extra = self._extra() or {}
            except Exception:
                extra = {}
        return [self.root / d for d in KINDS[kind]["dirs"]] + list(extra.get(kind, []))

    def _kind_base(self, kind: str, path: Path) -> Path:
        for base in self.bases(kind):
            try:
                path.relative_to(base)
                return base
            except ValueError:
                continue
        return path.parent

    def move_kind(self, path: Path, kind: str) -> Path:
        target_dir = self.kind_dir(kind)
        target = target_dir / path.name
        if target.exists():
            raise FileExistsError(f"{target} already exists")
        sidecars = self.sidecars(path)
        shutil.move(str(path), str(target))
        self.hashes.move(path, target)
        for sc in sidecars:
            shutil.move(str(sc), str(target_dir / sc.name))
        self.invalidate()
        return target

    def delete(self, kind: str, name: str, trash_dir: Path) -> list[str]:
        entry = self.require(kind, name)
        files = [entry.path, *self.sidecars(entry.path)]
        removed = winutil.recycle(files, fallback_dir=trash_dir)
        if entry.path.exists():
            raise OSError(f"{entry.path.name} couldn't be removed. It may be in use.")
        self.hashes.forget(entry.path)
        self.invalidate()
        self.bus.publish("models_changed", {"kind": kind})
        return [str(p) for p in removed]

    def find_by_hash(self, sha256: str) -> list[ModelEntry]:
        paths = {os.path.normcase(str(p)) for p in self.hashes.find(sha256)}
        return [e for e in self.entries() if os.path.normcase(str(e.path)) in paths]

    def to_json(self, kind: str | None = None) -> list[dict[str, Any]]:
        return [e.public() for e in self.entries(kind)]


def dumps_compact(data: Any) -> str:
    return json.dumps(data, separators=(",", ":"))
