"""Text to video and image to video with Wan 2.2, run by ComfyUI's built-in nodes.

Two model families, both from Comfy-Org's official repacks on Hugging Face:

* **Wan 2.2 5B** (TI2V): one ~10 GB model for both text and image to video, 1280x704 at 24 fps.
* **Wan 2.2 14B** (A14B): separate text and image models, each a high-noise and a low-noise
  expert (fp8, ~14 GB each), plus optional LightX2V 4-step LoRAs that make a clip take about a
  minute instead of ten. 832x480 at 16 fps by default.
* **Wan 2.2 14B Anime**: AIdeaLab's AnimeGen T2V and I2V (Apache-2.0), Wan 2.2 finetunes for Japanese
  anime motion and line art. Same graph as the 14B, loaded as fp8 to fit in VRAM.

Any Wan LoRA from the Library can be added on top, on the high-noise expert, the low-noise expert or both.

The graphs mirror ComfyUI's own workflow templates (video_wan2_2_5B_ti2v, video_wan2_2_14B_t2v/i2v).
"""

from __future__ import annotations

import logging
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .comfy.jobs import Job, Stage
from .comfy.workflows import expand_prefix
from .util import read_json, write_json_atomic

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

log = logging.getLogger(__name__)

HF22 = "https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files"
HF21 = "https://huggingface.co/Comfy-Org/Wan-2.1/resolve/main/split_files"
ANIMEGEN = "https://huggingface.co/aidealab/AnimeGen-I2V/resolve/main"
ANIMEGEN_T2V = "https://huggingface.co/aidealab/AnimeGen-T2V/resolve/main"
MAX_LORAS = 6
VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov"}

# Wan's own recommended negative prompt (from ComfyUI's templates); Wan was trained with Chinese negatives.
NEGATIVE_DEFAULT = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
                    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
                    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
                    "杂乱的背景，三条腿，背景人很多，倒着走")


@dataclass(frozen=True)
class VFile:
    kind: str
    name: str
    url: str
    size: int


FILES = {
    "umt5": VFile("text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                  f"{HF21}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", 6_735_906_897),
    "vae22": VFile("vae", "wan2.2_vae.safetensors", f"{HF22}/vae/wan2.2_vae.safetensors", 1_409_400_960),
    "vae21": VFile("vae", "wan_2.1_vae.safetensors", f"{HF22}/vae/wan_2.1_vae.safetensors", 253_815_318),
    "ti2v5b": VFile("diffusion_models", "wan2.2_ti2v_5B_fp16.safetensors",
                    f"{HF22}/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors", 9_999_658_848),
    "t2v_high": VFile("diffusion_models", "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
                      f"{HF22}/diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors", 14_293_923_632),
    "t2v_low": VFile("diffusion_models", "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
                     f"{HF22}/diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors", 14_293_923_632),
    "i2v_high": VFile("diffusion_models", "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                      f"{HF22}/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", 14_294_742_832),
    "i2v_low": VFile("diffusion_models", "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                     f"{HF22}/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", 14_294_742_832),
    "t2v_fast_high": VFile("loras", "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
                           f"{HF22}/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors", 1_226_977_424),
    "t2v_fast_low": VFile("loras", "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
                          f"{HF22}/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors", 1_226_977_424),
    "i2v_fast_high": VFile("loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                           f"{HF22}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", 1_226_977_424),
    "i2v_fast_low": VFile("loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
                          f"{HF22}/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", 1_226_977_424),
    "anime_high": VFile("diffusion_models", "animegen_i2v_A14B_high_noise_bf16.safetensors",
                        f"{ANIMEGEN}/high_noise.safetensors", 28_577_915_912),
    "anime_low": VFile("diffusion_models", "animegen_i2v_A14B_low_noise_bf16.safetensors",
                       f"{ANIMEGEN}/low_noise.safetensors", 28_577_915_912),
    "anime_t2v_high": VFile("diffusion_models", "animegen_t2v_A14B_high_noise_bf16.safetensors",
                            f"{ANIMEGEN_T2V}/high_noise.safetensors", 28_577_096_712),
    "anime_t2v_low": VFile("diffusion_models", "animegen_t2v_A14B_low_noise_bf16.safetensors",
                           f"{ANIMEGEN_T2V}/low_noise.safetensors", 28_577_096_712),
}

# Which files each (model, mode) needs; "fast" files are only needed when 4-step mode is on.
MODELS: dict[str, dict[str, Any]] = {
    "wan22_5b": {
        "label": "Wan 2.2 5B", "short": "Wan 5B",
        "blurb": "One model for text and image to video. 1280×704, 24 fps. About 18 GB to download.",
        "needs": {"t2v": ["ti2v5b", "vae22", "umt5"], "i2v": ["ti2v5b", "vae22", "umt5"]}, "fast": {},
        "defaults": {"width": 1280, "height": 704, "seconds": 5, "fps": 24, "steps": 20, "cfg": 5.0, "shift": 8.0},
    },
    "wan22_14b": {
        "label": "Wan 2.2 14B", "short": "Wan 14B",
        "blurb": "Best quality and motion. 832×480, 16 fps. Text and image models download separately "
                 "(about 36 GB each, with the 4-step speed-up).",
        "needs": {"t2v": ["t2v_high", "t2v_low", "vae21", "umt5"], "i2v": ["i2v_high", "i2v_low", "vae21", "umt5"]},
        "fast": {"t2v": ["t2v_fast_high", "t2v_fast_low"], "i2v": ["i2v_fast_high", "i2v_fast_low"]},
        "experts": {"t2v": ("t2v_high", "t2v_low"), "i2v": ("i2v_high", "i2v_low")},
        "defaults": {"width": 832, "height": 480, "seconds": 5, "fps": 16, "steps": 20, "cfg": 3.5, "shift": 8.0},
    },
    "wan22_14b_anime": {
        "label": "Wan 2.2 14B Anime", "short": "Anime 14B",
        "blurb": "AnimeGen: Wan 2.2 14B retrained for Japanese anime motion and line art. "
                 "Text and image models download separately (about 66 GB each).",
        "needs": {"t2v": ["anime_t2v_high", "anime_t2v_low", "vae21", "umt5"],
                  "i2v": ["anime_high", "anime_low", "vae21", "umt5"]},
        "fast": {"t2v": ["t2v_fast_high", "t2v_fast_low"], "i2v": ["i2v_fast_high", "i2v_fast_low"]},
        "experts": {"t2v": ("anime_t2v_high", "anime_t2v_low"), "i2v": ("anime_high", "anime_low")},
        "dtype": "fp8_e4m3fn",              # the files are bf16 (28.6 GB each); fp8 on load fits a 24-32 GB card
        "prompt_prefix": "Japanese anime style, ",
        "negative_prefix": "3d, cg, photo, ",
        "defaults": {"width": 832, "height": 480, "seconds": 5, "fps": 16, "steps": 20, "cfg": 3.5, "shift": 8.0},
    },
}

SIZES = {  # (label, width, height) presets per model; all multiples of 16 (32 for the 5B)
    "wan22_5b": [("Landscape 1280×704", 1280, 704), ("Portrait 704×1280", 704, 1280), ("Square 960×960", 960, 960),
                 ("Small landscape 832×480", 832, 480)],
    "wan22_14b": [("Landscape 832×480", 832, 480), ("Portrait 480×832", 480, 832), ("Square 640×640", 640, 640),
                  ("HD landscape 1280×720", 1280, 720), ("HD portrait 720×1280", 720, 1280)],
}
SIZES["wan22_14b_anime"] = SIZES["wan22_14b"]
ATELIER_LORAS = {f.name for f in FILES.values() if f.kind == "loras"}   # the 4-step speed-ups, handled by Fast mode


class VideoError(Exception):
    def __init__(self, message: str, code: str = "video") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass
class VideoRequest:
    mode: str                     # t2v | i2v
    model: str                    # wan22_5b | wan22_14b
    positive: str
    negative: str = ""
    width: int = 832
    height: int = 480
    seconds: float = 5
    fps: int = 16
    steps: int = 20
    cfg: float = 3.5
    shift: float = 8.0
    seed: int = -1
    fast: bool = True
    image: str | None = None      # ComfyUI image reference for i2v
    loras: list[dict[str, Any]] = field(default_factory=list)   # {name, strength, expert: high|low|both}
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        """Frame count: Wan wants 4n+1 frames."""
        frames = max(5, int(round(self.seconds * self.fps)))
        return int(round((frames - 1) / 4)) * 4 + 1


def _num(v: Any, default: float, lo: float, hi: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, x))


def normalize(body: dict[str, Any]) -> VideoRequest:
    mode = str(body.get("mode") or "t2v")
    if mode not in ("t2v", "i2v"):
        raise VideoError("Unknown video mode")
    model = str(body.get("model") or "wan22_5b")
    if model not in MODELS:
        raise VideoError("Unknown video model")
    if mode not in MODELS[model]["needs"]:
        raise VideoError(f"{MODELS[model]['label']} only does image to video")
    d = MODELS[model]["defaults"]
    positive = str(body.get("positive") or "").strip()
    if not positive:
        raise VideoError("Describe the video you want first")
    image = str(body.get("image") or "").strip() or None
    if mode == "i2v" and not image:
        raise VideoError("Choose a starting image first")
    step = 32 if model == "wan22_5b" else 16
    w = int(_num(body.get("width"), d["width"], 256, 1920)) // step * step
    h = int(_num(body.get("height"), d["height"], 256, 1920)) // step * step
    fast = bool(body.get("fast", True)) and bool(MODELS[model]["fast"])
    return VideoRequest(
        mode=mode, model=model, positive=positive[:4000], negative=str(body.get("negative") or "")[:4000],
        width=w, height=h, seconds=_num(body.get("seconds"), d["seconds"], 1, 15),
        fps=int(_num(body.get("fps"), d["fps"], 8, 30)),
        steps=int(_num(body.get("steps"), 4 if fast else d["steps"], 1, 60)),
        cfg=_num(body.get("cfg"), 1.0 if fast else d["cfg"], 1, 15),
        shift=_num(body.get("shift"), 5.0 if fast else d["shift"], 1, 20),
        seed=int(_num(body.get("seed"), -1, -1, 2**53)), fast=fast, image=image if mode == "i2v" else None,
        loras=_loras(body.get("loras")))


def lora_expert(name: str) -> str:
    """Wan 2.2 14B LoRAs usually come as a high-noise and a low-noise file; guess which from the name."""
    n = re.sub(r"[^a-z0-9]+", " ", name.lower())
    if re.search(r"\b(high|hi|hn|high noise)\b|highnoise|_h_", n):
        return "high"
    if re.search(r"\b(low|lo|ln|low noise)\b|lownoise", n):
        return "low"
    return "both"


def _loras(raw: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or item.get("enabled") is False:
            continue
        name = str(item.get("name") or "").strip()
        if not name or name in ATELIER_LORAS or any(o["name"] == name for o in out):
            continue
        expert = item.get("expert") if item.get("expert") in ("high", "low", "both") else lora_expert(name)
        out.append({"name": name, "strength": round(_num(item.get("strength"), 1.0, -2, 3), 3), "expert": expert})
    return out[:MAX_LORAS]


def build(req: VideoRequest, seed: int, prefix: str) -> tuple[dict[str, Any], list[Stage]]:
    """API-format ComfyUI graph for a video request."""
    spec = MODELS[req.model]
    neg = req.negative.strip() or NEGATIVE_DEFAULT
    positive = req.positive
    if spec.get("prompt_prefix") and not positive.lower().startswith(spec["prompt_prefix"].strip(", ").lower()):
        positive = spec["prompt_prefix"] + positive
    if spec.get("negative_prefix"):
        neg = spec["negative_prefix"] + neg
    dtype = spec.get("dtype", "default")
    g: dict[str, Any] = {
        "te": {"class_type": "CLIPLoader", "inputs": {"clip_name": FILES["umt5"].name, "type": "wan", "device": "default"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": ["te", 0]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["te", 0]}},
    }
    if req.image:
        g["img"] = {"class_type": "LoadImage", "inputs": {"image": req.image}}
    stages: list[Stage] = []
    if req.model == "wan22_5b":
        g["unet"] = {"class_type": "UNETLoader", "inputs": {"unet_name": FILES["ti2v5b"].name, "weight_dtype": "default"}}
        src = _add_loras(g, ["unet", 0], req.loras, "5b")
        g["shift"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": src, "shift": req.shift}}
        g["vae"] = {"class_type": "VAELoader", "inputs": {"vae_name": FILES["vae22"].name}}
        lat = {"vae": ["vae", 0], "width": req.width, "height": req.height, "length": req.length, "batch_size": 1}
        if req.image:
            lat["start_image"] = ["img", 0]
        g["latent"] = {"class_type": "Wan22ImageToVideoLatent", "inputs": lat}
        g["ks"] = {"class_type": "KSampler", "inputs": {
            "model": ["shift", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
            "seed": seed, "steps": req.steps, "cfg": req.cfg, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0}}
        last = "ks"
        stages.append(Stage("ks", "Rendering frames", 10))
    else:
        hi, lo = spec["experts"][req.mode]
        g["vae"] = {"class_type": "VAELoader", "inputs": {"vae_name": FILES["vae21"].name}}
        for tag, key in (("h", hi), ("l", lo)):
            g[f"unet_{tag}"] = {"class_type": "UNETLoader", "inputs": {"unet_name": FILES[key].name, "weight_dtype": dtype}}
            src = [f"unet_{tag}", 0]
            if req.fast:
                lora = FILES[f"{req.mode}_fast_{'high' if tag == 'h' else 'low'}"].name
                g[f"lora_{tag}"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": src, "lora_name": lora,
                                                                                     "strength_model": 1.0}}
                src = [f"lora_{tag}", 0]
            src = _add_loras(g, src, [x for x in req.loras if x["expert"] in ("both", "high" if tag == "h" else "low")], tag)
            g[f"shift_{tag}"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": src, "shift": req.shift}}
        pos, negr = ["pos", 0], ["neg", 0]
        if req.mode == "i2v":
            g["latent"] = {"class_type": "WanImageToVideo", "inputs": {
                "positive": ["pos", 0], "negative": ["neg", 0], "vae": ["vae", 0], "width": req.width, "height": req.height,
                "length": req.length, "batch_size": 1, "start_image": ["img", 0]}}
            pos, negr, latent = ["latent", 0], ["latent", 1], ["latent", 2]
        else:
            g["latent"] = {"class_type": "EmptyHunyuanLatentVideo", "inputs": {
                "width": req.width, "height": req.height, "length": req.length, "batch_size": 1}}
            latent = ["latent", 0]
        split = max(1, req.steps // 2)
        common = {"positive": pos, "negative": negr, "steps": req.steps, "cfg": req.cfg, "sampler_name": "euler",
                  "scheduler": "simple"}
        g["ks_h"] = {"class_type": "KSamplerAdvanced", "inputs": {
            **common, "model": ["shift_h", 0], "latent_image": latent, "add_noise": "enable", "noise_seed": seed,
            "start_at_step": 0, "end_at_step": split, "return_with_leftover_noise": "enable"}}
        g["ks_l"] = {"class_type": "KSamplerAdvanced", "inputs": {
            **common, "model": ["shift_l", 0], "latent_image": ["ks_h", 0], "add_noise": "disable", "noise_seed": 0,
            "start_at_step": split, "end_at_step": 10000, "return_with_leftover_noise": "disable"}}
        last = "ks_l"
        stages += [Stage("ks_h", "Laying out motion", 5), Stage("ks_l", "Adding detail", 5)]
    g["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": [last, 0], "vae": ["vae", 0]}}
    g["video"] = {"class_type": "CreateVideo", "inputs": {"images": ["decode", 0], "fps": float(req.fps)}}
    g["save"] = {"class_type": "SaveVideo", "inputs": {"video": ["video", 0], "filename_prefix": prefix,
                                                       "format": "auto", "format.codec": "auto", "codec": "auto"}}
    stages.append(Stage("decode", "Decoding video", 1))
    return _renumber(g, stages)


def _add_loras(g: dict[str, Any], src: list[Any], loras: list[dict[str, Any]], tag: str) -> list[Any]:
    for i, lo in enumerate(loras):
        key = f"user_lora_{tag}_{i}"
        g[key] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": src, "lora_name": lo["name"],
                                                                 "strength_model": lo["strength"]}}
        src = [key, 0]
    return src


def _renumber(g: dict[str, Any], stages: list[Stage]) -> tuple[dict[str, Any], list[Stage]]:
    """Give nodes plain numeric ids like ComfyUI's own workflows (some nodes assume them)."""
    ids = {k: str(i) for i, k in enumerate(g, start=1)}
    out: dict[str, Any] = {}
    for k, node in g.items():
        inputs = {name: [ids[v[0]], v[1]] if isinstance(v, list) and len(v) == 2 and v[0] in ids else v
                  for name, v in node["inputs"].items()}
        out[ids[k]] = {**node, "inputs": inputs}
    return out, [Stage(ids[s.node], s.label, s.weight) for s in stages]


class VideoStudio:
    """Model status, downloads, generation and the list of finished clips."""

    def __init__(self, app: "App") -> None:
        self.app = app
        self.meta_file = app.paths.data / "videos.json"
        self._lock = threading.Lock()
        self.meta: dict[str, Any] = read_json(self.meta_file, {}) or {}

    # ---------------------------------------------------------------- models
    def _have(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for kind in {f.kind for f in FILES.values()}:
            out[kind] = {e.path.name for e in self.app.library.entries(kind)}
        return out

    def status(self) -> dict[str, Any]:
        have = self._have()
        active = {d.get("filename") for d in self.app.downloads.list()
                  if d.get("state") in ("queued", "downloading", "verifying")}
        models = {}
        for key, m in MODELS.items():
            modes = {}
            for mode, needs in m["needs"].items():
                fast = m["fast"].get(mode, [])
                missing = [k for k in needs if FILES[k].name not in have.get(FILES[k].kind, set())]
                fast_missing = [k for k in fast if FILES[k].name not in have.get(FILES[k].kind, set())]
                modes[mode] = {
                    "ready": not missing, "fast_ready": bool(fast) and not fast_missing, "has_fast": bool(fast),
                    "missing": [{"key": k, "file": FILES[k].name, "size": FILES[k].size} for k in missing],
                    "fast_missing": [{"key": k, "file": FILES[k].name, "size": FILES[k].size} for k in fast_missing],
                    "downloading": [FILES[k].name for k in needs + fast if FILES[k].name in active],
                }
            models[key] = {"label": m["label"], "short": m.get("short", m["label"]),
                           "blurb": m["blurb"], "defaults": m["defaults"], "modes": modes,
                           "sizes": [{"label": s[0], "width": s[1], "height": s[2]} for s in SIZES[key]]}
        return {"models": models, "comfy_online": self.app.monitor.online, "nodes": self._nodes_ok(),
                "negative_default": NEGATIVE_DEFAULT, "loras": self.loras()}

    def loras(self) -> list[dict[str, Any]]:
        """LoRAs that can go on a Wan model: Wan ones first, then ones whose type Atelier couldn't tell."""
        out = []
        for e in self.app.library.entries("loras"):
            arch = e.info.arch if e.info else "unknown"
            if e.path.name in ATELIER_LORAS or arch not in ("wan", "unknown"):
                continue
            out.append({"name": e.name, "label": (e.civitai or {}).get("model_name") or e.path.stem, "file": e.path.name,
                        "arch": arch, "triggers": e.triggers()[:8], "expert": lora_expert(e.path.name),
                        "base_model": (e.civitai or {}).get("base_model")})
        out.sort(key=lambda x: (x["arch"] != "wan", x["label"].lower(), x["file"].lower()))
        return out

    def _nodes_ok(self) -> bool | None:
        if not self.app.monitor.online:
            return None
        try:
            have = self.app.monitor.has_nodes(["Wan22ImageToVideoLatent", "WanImageToVideo", "CreateVideo", "SaveVideo"])
        except Exception:
            return None
        return all(have.values())

    def download(self, model: str, mode: str, fast: bool = True) -> list[dict[str, Any]]:
        if model not in MODELS or mode not in MODELS[model]["needs"]:
            raise VideoError("Unknown video model")
        have = self._have()
        keys = list(MODELS[model]["needs"][mode]) + (list(MODELS[model]["fast"].get(mode, [])) if fast else [])
        jobs = []
        for k in keys:
            f = FILES[k]
            if f.name in have.get(f.kind, set()):
                continue
            job = self.app.downloads.enqueue_url(f.url, kind=f.kind, filename=f.name, label=f.name, expected_size=f.size,
                                                 trusted=True, source="huggingface")
            jobs.append(job.public())
        return jobs

    # ---------------------------------------------------------------- generate
    def generate(self, body: dict[str, Any]) -> dict[str, Any]:
        req = normalize(body)
        status = self.status()
        known = {x["name"] for x in status["loras"]}
        missing = [x["name"] for x in req.loras if x["name"] not in known]
        if missing:
            raise VideoError(f"LoRA not found: {missing[0]}. It may have been moved or deleted.")
        st = status["models"][req.model]["modes"][req.mode]
        if not st["ready"]:
            raise VideoError("Download the model files first.", code="setup")
        if req.fast and not st["fast_ready"]:
            req.fast = False
            req.steps = int(_num(body.get("steps_slow"), MODELS[req.model]["defaults"]["steps"], 1, 60))
            req.cfg, req.shift = MODELS[req.model]["defaults"]["cfg"], MODELS[req.model]["defaults"]["shift"]
        if not self.app.monitor.online and not self.app.comfy.ping():
            raise VideoError("ComfyUI isn't running yet. Start it from the status menu.", code="comfy_offline")
        seed = req.seed if req.seed >= 0 else random.SystemRandom().randrange(0, 2**50)
        prefix = expand_prefix(f"atelier/video/%date:yyyy-MM-dd%/{'t2v' if req.mode == 't2v' else 'i2v'}")
        graph, stages = build(req, seed, prefix)
        result = self.app.comfy.submit(graph, client_id=self.app.monitor.client_id)
        summary = {"mode": req.mode, "video": True, "model": MODELS[req.model]["label"], "seed": seed,
                   "width": req.width, "height": req.height, "frames": req.length, "fps": req.fps,
                   "seconds": round(req.length / req.fps, 1), "fast": req.fast, "positive": req.positive[:400],
                   "loras": [x["name"] for x in req.loras],
                   "request": {**body, "seed": seed}}
        job = Job(id=result["prompt_id"], created=time.time(),
                  title=f"{'Text' if req.mode == 't2v' else 'Image'} to video", summary=summary, stages=stages)
        self.app.jobs.add(job)
        return {"job": job.public(), "seed": seed, "frames": req.length, "fast": req.fast}

    def on_finished(self, job: Job) -> None:
        if not (job.summary or {}).get("video") or job.state != "done":
            return
        root = self.app.comfy_paths().output
        added = []
        for o in job.outputs:
            rel = "/".join(p for p in (o.get("subfolder") or "", o.get("filename") or "") if p)
            if Path(rel).suffix.lower() in VIDEO_EXTS and (root / rel).is_file():
                added.append(rel)
                with self._lock:
                    self.meta[rel] = {k: job.summary.get(k) for k in
                                      ("mode", "model", "seed", "width", "height", "frames", "fps", "seconds", "fast",
                                       "positive", "loras", "request")} \
                    | {"created": time.time(), "elapsed": job.public().get("elapsed")}
        if added:
            with self._lock:
                write_json_atomic(self.meta_file, self.meta)
            self.app.bus.publish("video_done", {"job": job.id, "files": added})

    # ---------------------------------------------------------------- files
    def list(self, limit: int = 80) -> list[dict[str, Any]]:
        root = self.app.comfy_paths().output
        base = root / "atelier" / "video"
        items = []
        if base.is_dir():
            for dirpath, _dirs, files in os.walk(base):
                for fn in files:
                    p = Path(dirpath) / fn
                    if p.suffix.lower() in VIDEO_EXTS:
                        rel = p.relative_to(root).as_posix()
                        st = p.stat()
                        items.append({"id": rel, "name": fn, "size": st.st_size, "mtime": st.st_mtime,
                                      "meta": self.meta.get(rel)})
        items.sort(key=lambda x: x["mtime"], reverse=True)
        return items[:limit]

    def path_for(self, rel: str) -> Path:
        rel = (rel or "").replace("\\", "/")
        if not rel.startswith("atelier/video/") or ".." in rel.split("/") or re.search(r"[:]", rel):
            raise FileNotFoundError(rel)
        p = self.app.comfy_paths().output / rel
        if p.suffix.lower() not in VIDEO_EXTS or not p.is_file():
            raise FileNotFoundError(rel)
        return p

    def delete(self, rel: str) -> None:
        p = self.path_for(rel)
        from .winutil import recycle
        recycle([p], fallback_dir=self.app.comfy_paths().output / ".trash")
        with self._lock:
            self.meta.pop(rel, None)
            write_json_atomic(self.meta_file, self.meta)
