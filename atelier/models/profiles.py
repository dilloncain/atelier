"""Recommended generation settings per architecture, overridable per model."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ..util import read_json, write_json_atomic

ARCH_DEFAULTS: dict[str, dict[str, Any]] = {
    "sdxl_vpred": {
        "label": "SDXL v-prediction (NoobAI)",
        "sampler": "euler", "scheduler": "normal", "steps": 28, "cfg": 5.5,
        "width": 832, "height": 1216, "clip_skip": 1,
        "quality": "masterpiece, best quality, newest, absurdres, highres",
        "negative": ("lowres, worst quality, low quality, bad anatomy, bad hands, jpeg artifacts, "
                     "signature, watermark, username, text, error, displeasing, oldest, early, "
                     "chromatic aberration, scan artifacts"),
        "hint": "v-prediction model: keep euler with the normal/simple scheduler — karras makes colours burn.",
        "avoid_schedulers": ["karras", "exponential"],
        "hires_denoise": 0.4,
    },
    "sdxl": {
        "label": "SDXL (Illustrious / Pony / base)",
        "sampler": "dpmpp_2m", "scheduler": "karras", "steps": 28, "cfg": 6.0,
        "width": 832, "height": 1216, "clip_skip": 1,
        "quality": "masterpiece, best quality, amazing quality, absurdres",
        "negative": "lowres, worst quality, bad quality, bad anatomy, bad hands, jpeg artifacts, signature, watermark",
        "hint": "",
        "hires_denoise": 0.4,
    },
    "sd15": {
        "label": "SD 1.5",
        "sampler": "dpmpp_2m", "scheduler": "karras", "steps": 25, "cfg": 7.0,
        "width": 512, "height": 768, "clip_skip": 2,
        "quality": "masterpiece, best quality",
        "negative": "lowres, worst quality, low quality, bad anatomy, bad hands, jpeg artifacts, watermark",
        "hint": "SD 1.5 works best around 512 px; use Hi-res for bigger images. SDXL LoRAs don't work here.",
        "hires_denoise": 0.45,
    },
    "sd2": {
        "label": "SD 2.x",
        "sampler": "dpmpp_2m", "scheduler": "karras", "steps": 25, "cfg": 7.0,
        "width": 768, "height": 768, "clip_skip": 1, "quality": "", "negative": "lowres, worst quality",
        "hint": "",
        "hires_denoise": 0.45,
    },
    "zimage": {
        "label": "Z-Image Turbo",
        "sampler": "res_multistep", "scheduler": "simple", "steps": 8, "cfg": 1.0,
        "width": 1024, "height": 1024, "shift": 3.0, "clip_type": "lumina2",
        "quality": "", "negative": "",
        "hint": "Turbo model: 8 steps at CFG 1. Write natural sentences; the negative prompt has no effect at CFG 1.",
        "hires_denoise": 0.35,
        "components": {"clip_hint": "qwen", "vae_hint": "ae"},
    },
}

SIZE_PRESETS: dict[str, list[tuple[int, int]]] = {
    "sdxl": [(1024, 1024), (832, 1216), (1216, 832), (896, 1152), (1152, 896), (768, 1344), (1344, 768)],
    "sd15": [(512, 512), (512, 768), (768, 512), (640, 896), (896, 640)],
    "zimage": [(1024, 1024), (832, 1216), (1216, 832), (896, 1152), (1152, 896), (720, 1280), (1280, 720)],
}

#: Settings verified in the previous setup (HANDOFF.md, Dec 2026), keyed by file name.
SEEDED_PROFILES: dict[str, dict[str, Any]] = {
    "noobAI-XL-vpred-1.0.safetensors": {
        "sampler": "euler", "scheduler": "normal", "steps": 28, "cfg": 6.0, "width": 832, "height": 1216,
        "negative": ("lowres, {any}, text, {bad}, error, fewer, extra, missing, worst quality, jpeg artifacts, "
                     "low quality, watermark, unfinished, displeasing, oldest, early, chromatic aberrations, "
                     "scan marks"),
    },
    "wai-illustrious-SDXL.safetensors": {
        "sampler": "dpmpp_2m", "scheduler": "karras", "steps": 28, "cfg": 6.0, "width": 832, "height": 1216,
        "quality": "masterpiece, best quality, amazing quality, absurdres",
    },
    "z_image_turbo_bf16.safetensors": {
        "sampler": "res_multistep", "scheduler": "simple", "steps": 8, "cfg": 1.0, "shift": 3.0,
        "width": 1024, "height": 1024,
    },
}

PROFILE_FIELDS = {"sampler", "scheduler", "steps", "cfg", "width", "height", "clip_skip", "shift",
                  "quality", "negative", "clip", "vae", "clip_type", "hires_denoise", "notes"}


def arch_family(arch: str) -> str:
    return "sdxl" if arch in ("sdxl", "sdxl_vpred", "sdxl_refiner") else arch


class ProfileStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        data = read_json(path, None)
        if not isinstance(data, dict):
            data = {name: dict(values, _seeded=True) for name, values in SEEDED_PROFILES.items()}
            write_json_atomic(path, data)
        self._data: dict[str, dict[str, Any]] = data

    def resolved(self, model_name: str, arch: str) -> dict[str, Any]:
        base = dict(ARCH_DEFAULTS.get(arch) or ARCH_DEFAULTS.get(arch_family(arch)) or ARCH_DEFAULTS["sdxl"])
        key = model_name.replace("\\", "/").rsplit("/", 1)[-1]
        with self._lock:
            override = dict(self._data.get(model_name) or self._data.get(key) or {})
        is_custom = bool(override) and not override.pop("_seeded", False)
        base.update({k: v for k, v in override.items() if k in PROFILE_FIELDS})
        base["arch"] = arch
        base["custom"] = is_custom
        base["sizes"] = SIZE_PRESETS.get(arch_family(arch), SIZE_PRESETS["sdxl"])
        return base

    def save(self, model_name: str, values: dict[str, Any]) -> dict[str, Any]:
        clean = {k: v for k, v in values.items() if k in PROFILE_FIELDS}
        key = model_name.replace("\\", "/").rsplit("/", 1)[-1]
        with self._lock:
            self._data.pop(model_name, None)
            self._data[key] = clean
            write_json_atomic(self.path, self._data)
        return clean

    def reset(self, model_name: str) -> None:
        key = model_name.replace("\\", "/").rsplit("/", 1)[-1]
        with self._lock:
            self._data.pop(model_name, None)
            self._data.pop(key, None)
            write_json_atomic(self.path, self._data)
