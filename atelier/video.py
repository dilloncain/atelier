"""Text to video and image to video with Wan 2.2, run by ComfyUI's built-in nodes.

Two model families, both from Comfy-Org's official repacks on Hugging Face:

* **Wan 2.2 5B** (TI2V): one ~10 GB model for both text and image to video, 1280x704 at 24 fps.
* **Wan 2.2 14B** (A14B): separate text and image models, each a high-noise and a low-noise
  expert (fp8, ~14 GB each), plus optional LightX2V 4-step LoRAs that make a clip take about a
  minute instead of ten. 832x480 at 16 fps by default.
* **Wan 2.2 14B Anime**: AIdeaLab's AnimeGen T2V and I2V (Apache-2.0), Wan 2.2 finetunes for Japanese
  anime motion and line art. Same graph as the 14B, loaded as fp8 to fit in VRAM.

Any Wan LoRA from the Library can be added on top, on the high-noise expert, the low-noise expert or both.

* **Your Wan models** ("custom"): any Wan 2.x model in the Library (a fine-tune or merge), with the text
  encoder and VAE of your choice. Atelier reads each file's first layer to tell text-to-video, image-to-video
  and the 5B apart, and pairs high- and low-noise files by name.

Options on top: sampler, scheduler, shift and the step where the high-noise model hands over; an end frame
(WanFirstLastFrameToVideo); and smoother motion with ComfyUI's built-in RIFE frame interpolation.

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
QS = "https://huggingface.co/QuantStack"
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
    sha256: str = ""       # when known, a download is checked and can resume after Atelier closes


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
    # Smaller 4-bit GGUF copies of the 14B (QuantStack conversions of Wan-AI's Apache-2.0 weights); need ComfyUI-GGUF
    "t2v_q4_high": VFile("diffusion_models", "Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf",
                         f"{QS}/Wan2.2-T2V-A14B-GGUF/resolve/main/HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf",
                         9_650_090_496),
    "t2v_q4_low": VFile("diffusion_models", "Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf",
                        f"{QS}/Wan2.2-T2V-A14B-GGUF/resolve/main/LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf",
                        9_650_090_496),
    "i2v_q4_high": VFile("diffusion_models", "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf",
                         f"{QS}/Wan2.2-I2V-A14B-GGUF/resolve/main/HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf",
                         9_651_728_896),
    "i2v_q4_low": VFile("diffusion_models", "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf",
                        f"{QS}/Wan2.2-I2V-A14B-GGUF/resolve/main/LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf",
                        9_651_728_896),
    # ComfyUI's built-in frame interpolation (FrameInterpolate), from Comfy-Org's repack of Practical-RIFE 4.26
    "rife": VFile("frame_interpolation", "rife_v4.26.safetensors",
                  "https://huggingface.co/Comfy-Org/frame_interpolation/resolve/main/frame_interpolation/"
                  "rife_v4.26.safetensors", 22_674_688),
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
    "wan22_14b_small": {
        "label": "Wan 2.2 14B (smaller)", "short": "14B small",
        "blurb": "The 14B compressed to 4 bits (GGUF): about a third smaller on disk and in graphics memory, "
                 "for cards with less VRAM, at a small cost in detail. Needs GGUF support (one click).",
        "needs": {"t2v": ["t2v_q4_high", "t2v_q4_low", "vae21", "umt5"], "i2v": ["i2v_q4_high", "i2v_q4_low", "vae21", "umt5"]},
        "fast": {"t2v": ["t2v_fast_high", "t2v_fast_low"], "i2v": ["i2v_fast_high", "i2v_fast_low"]},
        "experts": {"t2v": ("t2v_q4_high", "t2v_q4_low"), "i2v": ("i2v_q4_high", "i2v_q4_low")},
        "requires": "gguf",
        "defaults": {"width": 832, "height": 480, "seconds": 5, "fps": 16, "steps": 20, "cfg": 3.5, "shift": 8.0},
    },
    "custom": {
        "label": "Your Wan models", "short": "Your models",
        "blurb": "Any Wan 2.2 model in your Library, such as a fine-tune or merge, "
                 "with the text encoder and VAE you choose.",
        "needs": {"t2v": [], "i2v": []},          # the chosen files are checked when you press Generate
        "fast": {"t2v": ["t2v_fast_high", "t2v_fast_low"], "i2v": ["i2v_fast_high", "i2v_fast_low"]},
        "custom": True,
        "defaults": {"width": 832, "height": 480, "seconds": 5, "fps": 16, "steps": 20, "cfg": 3.5, "shift": 8.0},
    },
}
SAMPLER_DEFAULTS = {"5b": ("uni_pc", "simple"), "14b": ("euler", "simple")}
INTERP_CHOICES = (0, 2, 3, 4)

SIZES = {  # (label, width, height) presets per model; all multiples of 16 (32 for the 5B)
    "wan22_5b": [("Landscape 1280×704", 1280, 704), ("Portrait 704×1280", 704, 1280), ("Square 960×960", 960, 960),
                 ("Small landscape 832×480", 832, 480)],
    "wan22_14b": [("Landscape 832×480", 832, 480), ("Portrait 480×832", 480, 832), ("Square 640×640", 640, 640),
                  ("HD landscape 1280×720", 1280, 720), ("HD portrait 720×1280", 720, 1280)],
}
SIZES["wan22_14b_anime"] = SIZES["wan22_14b"]
SIZES["custom"] = SIZES["wan22_14b"]
SIZES["wan22_14b_small"] = SIZES["wan22_14b"]
SIZES_5B = SIZES["wan22_5b"]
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
    loras: list[dict[str, Any]] = field(default_factory=list)   # {name, strength, strength_low, expert}
    sampler: str | None = None    # None: the model family's default
    scheduler: str | None = None
    split: int | None = None      # 14B: step where the low-noise model takes over (None: half way)
    end_image: str | None = None  # i2v with a 14B-type model: last frame (WanFirstLastFrameToVideo)
    interp: int = 0               # smoother motion: 2/3/4 times the frames with RIFE; 0 = off
    custom: dict[str, Any] = field(default_factory=dict)  # model "custom": high, low, te, vae (+ family once resolved)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def family(self) -> str:
        if self.model == "custom":
            return self.custom.get("family") or ("5b" if not self.custom.get("low") else "14b")
        return "5b" if self.model == "wan22_5b" else "14b"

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
    custom = _custom(body.get("custom")) if model == "custom" else {}
    five = model == "wan22_5b" or (model == "custom" and not custom.get("low"))
    step = 32 if five else 16
    w = int(_num(body.get("width"), d["width"], 256, 1920)) // step * step
    h = int(_num(body.get("height"), d["height"], 256, 1920)) // step * step
    fast = bool(body.get("fast", True)) and bool(MODELS[model]["fast"]) and not five
    steps = int(_num(body.get("steps"), 4 if fast else d["steps"], 1, 60))
    split = body.get("split")
    split = int(_num(split, steps // 2, 1, max(1, steps - 1))) if split not in (None, "") and steps > 1 else None
    interp = int(_num(body.get("interp"), 0, 0, 4))
    end_image = str(body.get("end_image") or "").strip() or None
    return VideoRequest(
        mode=mode, model=model, positive=positive[:4000], negative=str(body.get("negative") or "")[:4000],
        width=w, height=h, seconds=_num(body.get("seconds"), d["seconds"], 1, 15),
        fps=int(_num(body.get("fps"), d["fps"], 8, 30)),
        steps=steps,
        cfg=_num(body.get("cfg"), 1.0 if fast else d["cfg"], 1, 15),
        shift=_num(body.get("shift"), 5.0 if fast else d["shift"], 1, 20),
        seed=int(_num(body.get("seed"), -1, -1, 2**53)), fast=fast, image=image if mode == "i2v" else None,
        loras=_loras(body.get("loras")),
        sampler=_name(body.get("sampler")), scheduler=_name(body.get("scheduler")), split=split,
        end_image=end_image if mode == "i2v" and not five else None,
        interp=interp if interp in INTERP_CHOICES else 0, custom=custom)


def _name(v: Any) -> str | None:
    v = str(v or "").strip()
    return v[:64] if re.fullmatch(r"[A-Za-z0-9_.+-]{1,64}", v) else None


def _custom(raw: Any) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    out = {k: str(raw.get(k) or "").strip()[:300] or None for k in ("high", "low", "te", "vae")}
    if not out["high"]:
        raise VideoError("Choose one of your Wan models first")
    return out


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
        strength = round(_num(item.get("strength"), 1.0, -2, 3), 3)
        low = item.get("strength_low")
        out.append({"name": name, "strength": strength, "expert": expert,
                    "strength_low": round(_num(low, strength, -2, 3), 3) if low not in (None, "") else strength})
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
    dtype = req.custom.get("dtype") or spec.get("dtype", "default")
    five = req.family == "5b"
    cu = req.custom
    te = cu.get("te") or FILES["umt5"].name
    vae = cu.get("vae") or FILES["vae22" if five else "vae21"].name
    sampler, scheduler = SAMPLER_DEFAULTS["5b" if five else "14b"]
    sampler, scheduler = req.sampler or sampler, req.scheduler or scheduler
    g: dict[str, Any] = {
        "te": ({"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": te, "type": "wan"}} if te.lower().endswith(".gguf")
               else {"class_type": "CLIPLoader", "inputs": {"clip_name": te, "type": "wan", "device": "default"}}),
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": ["te", 0]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["te", 0]}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
    }
    if req.image:
        g["img"] = {"class_type": "LoadImage", "inputs": {"image": req.image}}
    if req.end_image:
        g["img_end"] = {"class_type": "LoadImage", "inputs": {"image": req.end_image}}
    stages: list[Stage] = []
    if five:
        unet = cu.get("high") if req.model == "custom" else FILES["ti2v5b"].name
        g["unet"] = _unet(unet, "default")
        src = _add_loras(g, ["unet", 0], req.loras, "5b")
        g["shift"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": src, "shift": req.shift}}
        lat = {"vae": ["vae", 0], "width": req.width, "height": req.height, "length": req.length, "batch_size": 1}
        if req.image:
            lat["start_image"] = ["img", 0]
        g["latent"] = {"class_type": "Wan22ImageToVideoLatent", "inputs": lat}
        g["ks"] = {"class_type": "KSampler", "inputs": {
            "model": ["shift", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
            "seed": seed, "steps": req.steps, "cfg": req.cfg, "sampler_name": sampler, "scheduler": scheduler,
            "denoise": 1.0}}
        last = "ks"
        stages.append(Stage("ks", "Rendering frames", 10))
    else:
        if req.model == "custom":
            names = {"h": cu["high"], "l": cu["low"]}
        else:
            hi, lo = spec["experts"][req.mode]
            names = {"h": FILES[hi].name, "l": FILES[lo].name}
        for tag in ("h", "l"):
            g[f"unet_{tag}"] = _unet(names[tag], dtype)
            src = [f"unet_{tag}", 0]
            if req.fast:
                lora = FILES[f"{req.mode}_fast_{'high' if tag == 'h' else 'low'}"].name
                g[f"lora_{tag}"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": src, "lora_name": lora,
                                                                                     "strength_model": 1.0}}
                src = [f"lora_{tag}", 0]
            part = [x if tag == "h" else {**x, "strength": x.get("strength_low", x["strength"])}
                    for x in req.loras if x["expert"] in ("both", "high" if tag == "h" else "low")]
            src = _add_loras(g, src, part, tag)
            g[f"shift_{tag}"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": src, "shift": req.shift}}
        pos, negr = ["pos", 0], ["neg", 0]
        size = {"positive": ["pos", 0], "negative": ["neg", 0], "vae": ["vae", 0], "width": req.width,
                "height": req.height, "length": req.length, "batch_size": 1}
        if req.mode == "i2v" and req.end_image:
            g["latent"] = {"class_type": "WanFirstLastFrameToVideo", "inputs": {
                **size, "start_image": ["img", 0], "end_image": ["img_end", 0]}}
            pos, negr, latent = ["latent", 0], ["latent", 1], ["latent", 2]
        elif req.mode == "i2v":
            g["latent"] = {"class_type": "WanImageToVideo", "inputs": {**size, "start_image": ["img", 0]}}
            pos, negr, latent = ["latent", 0], ["latent", 1], ["latent", 2]
        else:
            g["latent"] = {"class_type": "EmptyHunyuanLatentVideo", "inputs": {
                "width": req.width, "height": req.height, "length": req.length, "batch_size": 1}}
            latent = ["latent", 0]
        split = req.split if req.split is not None else max(1, req.steps // 2)
        split = min(max(1, split), max(1, req.steps - 1))
        common = {"positive": pos, "negative": negr, "steps": req.steps, "cfg": req.cfg, "sampler_name": sampler,
                  "scheduler": scheduler}
        g["ks_h"] = {"class_type": "KSamplerAdvanced", "inputs": {
            **common, "model": ["shift_h", 0], "latent_image": latent, "add_noise": "enable", "noise_seed": seed,
            "start_at_step": 0, "end_at_step": split, "return_with_leftover_noise": "enable"}}
        g["ks_l"] = {"class_type": "KSamplerAdvanced", "inputs": {
            **common, "model": ["shift_l", 0], "latent_image": ["ks_h", 0], "add_noise": "disable", "noise_seed": 0,
            "start_at_step": split, "end_at_step": 10000, "return_with_leftover_noise": "disable"}}
        last = "ks_l"
        stages += [Stage("ks_h", "Laying out motion", 5), Stage("ks_l", "Adding detail", 5)]
    g["decode"] = {"class_type": "VAEDecode", "inputs": {"samples": [last, 0], "vae": ["vae", 0]}}
    frames = ["decode", 0]
    if req.interp:
        g["interp_model"] = {"class_type": "FrameInterpolationModelLoader", "inputs": {"model_name": FILES["rife"].name}}
        g["interp"] = {"class_type": "FrameInterpolate", "inputs": {"interp_model": ["interp_model", 0], "images": frames,
                                                                    "multiplier": req.interp}}
        frames = ["interp", 0]
        stages.append(Stage("interp", "Smoothing motion", 1))
    g["video"] = {"class_type": "CreateVideo", "inputs": {"images": frames, "fps": float(req.fps * max(1, req.interp))}}
    g["save"] = {"class_type": "SaveVideo", "inputs": {"video": ["video", 0], "filename_prefix": prefix,
                                                       "format": "auto", "format.codec": "auto", "codec": "auto"}}
    stages.append(Stage("decode", "Decoding video", 1))
    return _renumber(g, stages)


def _unet(name: str, dtype: str) -> dict[str, Any]:
    if name.lower().endswith(".gguf"):
        return {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": name}}      # ComfyUI-GGUF
    return {"class_type": "UNETLoader", "inputs": {"unet_name": name, "weight_dtype": dtype}}


def uses_gguf(req: VideoRequest) -> bool:
    names = [req.custom.get(k) or "" for k in ("high", "low", "te")]
    if req.model != "custom":
        names += [FILES[k].name for k in MODELS[req.model].get("experts", {}).get(req.mode, ())]
    return any(n.lower().endswith(".gguf") for n in names)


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


def gguf_te_names(app: "App", kind: str) -> set[str]:
    return {e.name for e in app.library.entries(kind) if e.path.suffix.lower() == ".gguf"} if kind == "text_encoders" else set()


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
            models[key] = {"label": m["label"], "short": m.get("short", m["label"]), "requires": m.get("requires"),
                           "blurb": m["blurb"], "defaults": m["defaults"], "modes": modes,
                           "sizes": [{"label": s[0], "width": s[1], "height": s[2]} for s in SIZES[key]]}
        online = self.app.monitor.online
        rife = FILES["rife"]
        extra_nodes = self._has(["WanFirstLastFrameToVideo", "FrameInterpolationModelLoader", "FrameInterpolate"])
        return {"models": models, "comfy_online": online, "nodes": self._nodes_ok(),
                "negative_default": NEGATIVE_DEFAULT, "loras": self.loras(),
                "custom": self.custom_choices(),
                "samplers": self._combo("sampler_name") if online else [],
                "schedulers": self._combo("scheduler") if online else [],
                "sampler_defaults": SAMPLER_DEFAULTS,
                "sizes_5b": [{"label": x[0], "width": x[1], "height": x[2]} for x in SIZES_5B],
                "end_frame": extra_nodes.get("WanFirstLastFrameToVideo"),
                "gguf": self.app.addons.gguf_status(),
                "interp": {"ready": rife.name in have.get(rife.kind, set()), "file": rife.name, "size": rife.size,
                           "downloading": rife.name in active, "choices": list(INTERP_CHOICES),
                           "nodes": extra_nodes.get("FrameInterpolate") and extra_nodes.get("FrameInterpolationModelLoader")}}

    def _combo(self, name: str) -> list[str]:
        return (self.app.monitor.combo_options("KSamplerAdvanced", name)
                or self.app.monitor.combo_options("KSampler", name))   # the same lists; older ComfyUIs differ

    def _has(self, names: list[str]) -> dict[str, bool | None]:
        if not self.app.monitor.online:
            return {n: None for n in names}
        try:
            return self.app.monitor.has_nodes(names)
        except Exception:
            return {n: None for n in names}

    def custom_choices(self) -> dict[str, Any]:
        """The Wan models, text encoders and VAEs in the Library, for the "Your Wan models" choice."""
        models = []
        for e in self.app.library.entries("diffusion_models"):
            info = e.info
            if not info or info.arch != "wan":
                continue
            models.append({"name": e.name, "file": e.path.name, "variant": info.variant, "expert": lora_expert(e.path.name),
                           "label": (e.civitai or {}).get("model_name") or e.path.stem, "size": e.size})
        models.sort(key=lambda x: x["label"].lower())
        tes = [e.name for e in self.app.library.entries("text_encoders") if "umt5" in e.path.name.lower()]
        vaes = [e.name for e in self.app.library.entries("vae") if "wan" in e.path.name.lower()]
        return {"models": models, "text_encoders": tes, "vaes": vaes,
                "default_te": FILES["umt5"].name, "default_vae": {"14b": FILES["vae21"].name, "5b": FILES["vae22"].name}}

    def resolve_custom(self, req: VideoRequest) -> None:
        """Check the chosen files exist and suit the tab; work out whether it's a two-part 14B or a 5B."""
        by_name = {m["name"]: m for m in self.custom_choices()["models"]}
        high = by_name.get(req.custom.get("high") or "")
        if not high:
            raise VideoError("That Wan model isn't in your Library any more. Choose another.")
        want = {"t2v": ("t2v", "ti2v", None), "i2v": ("i2v", "ti2v", None)}[req.mode]
        if high["variant"] not in want:
            raise VideoError(f"{high['label']} is a {'text' if high['variant'] == 't2v' else 'image'} to video model; "
                             f"use it on the other tab.")
        if high["variant"] == "ti2v":
            req.custom["family"], req.custom["low"] = "5b", None
        else:
            low = by_name.get(req.custom.get("low") or "")
            if not low:
                raise VideoError("Wan 2.2 14B models come in two parts: choose the low-noise model too.")
            if low["variant"] not in want or low["variant"] == "ti2v":
                raise VideoError(f"{low['label']} doesn't pair with {high['label']}.")
            req.custom["family"] = "14b"
            # A full-precision 14B part is ~28 GB: read it as fp8 so it fits a 24-32 GB card (as ComfyUI's own examples do)
            if max(high["size"] or 0, low["size"] or 0) > 20e9 and not high["file"].lower().endswith(".gguf"):
                req.custom["dtype"] = "fp8_e4m3fn"
        five = req.custom["family"] == "5b"
        if five:
            req.fast, req.end_image = False, None
            req.width, req.height = req.width // 32 * 32, req.height // 32 * 32
        for kind, key, default in (("text_encoders", "te", FILES["umt5"].name),
                                   ("vae", "vae", FILES["vae22" if five else "vae21"].name)):
            name = req.custom.get(key) or default
            if not self.app.library.get(kind, name) and name not in gguf_te_names(self.app, kind):
                raise VideoError(f"{name} isn't in your Library. Download it or choose another in the model settings.",
                                 code="setup")
            req.custom[key] = name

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

    def download(self, model: str, mode: str, fast: bool = True, extra: str = "") -> list[dict[str, Any]]:
        have = self._have()
        if extra == "interp":
            keys = ["rife"]
        elif model not in MODELS or mode not in MODELS[model]["needs"]:
            raise VideoError("Unknown video model")
        else:
            keys = list(MODELS[model]["needs"][mode]) + (list(MODELS[model]["fast"].get(mode, [])) if fast else [])
            if model == "custom":
                keys += ["umt5", "vae21"]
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
        if req.model == "custom":
            self.resolve_custom(req)
        for value, options, what in ((req.sampler, status["samplers"], "sampler"),
                                     (req.scheduler, status["schedulers"], "scheduler")):
            if value and options and value not in options:
                raise VideoError(f"This ComfyUI has no {what} called {value}.")
        if uses_gguf(req) and not self.app.addons.gguf_ready():
            st_g = status["gguf"]
            raise VideoError("Restart ComfyUI to finish setting up GGUF support." if st_g["needs_restart"]
                             else "This model is a GGUF file: install GGUF support first.", code="gguf")
        if req.interp and not status["interp"]["ready"]:
            raise VideoError("Download the smoother-motion model first (23 MB).", code="setup")
        if req.interp and status["interp"]["nodes"] is False:
            raise VideoError("Your ComfyUI is too old for smoother motion. Update ComfyUI, or turn it off.")
        if req.end_image and status["end_frame"] is False:
            raise VideoError("Your ComfyUI is too old for end frames. Update ComfyUI, or remove the end frame.")
        if req.fast and not (st["fast_ready"] or (req.model == "custom" and self._fast_ready(req.mode, status))):
            req.fast = False
            req.steps = int(_num(body.get("steps_slow"), MODELS[req.model]["defaults"]["steps"], 1, 60))
            req.cfg, req.shift = MODELS[req.model]["defaults"]["cfg"], MODELS[req.model]["defaults"]["shift"]
        if not self.app.monitor.online and not self.app.comfy.ping():
            raise VideoError("ComfyUI isn't running yet. Start it from the status menu.", code="comfy_offline")
        seed = req.seed if req.seed >= 0 else random.SystemRandom().randrange(0, 2**50)
        prefix = expand_prefix(f"atelier/video/%date:yyyy-MM-dd%/{'t2v' if req.mode == 't2v' else 'i2v'}")
        graph, stages = build(req, seed, prefix)
        result = self.app.comfy.submit(graph, client_id=self.app.monitor.client_id)
        label = MODELS[req.model]["label"]
        if req.model == "custom":
            label = Path(req.custom["high"]).stem
        summary = {"mode": req.mode, "video": True, "model": label, "seed": seed,
                   "width": req.width, "height": req.height, "frames": req.length * max(1, req.interp),
                   "fps": req.fps * max(1, req.interp), "seconds": round(req.length / req.fps, 1), "fast": req.fast,
                   "positive": req.positive[:400],
                   "loras": [x["name"] for x in req.loras],
                   "request": {**body, "seed": seed}}
        job = Job(id=result["prompt_id"], created=time.time(),
                  title=f"{'Text' if req.mode == 't2v' else 'Image'} to video", summary=summary, stages=stages)
        self.app.jobs.add(job)
        return {"job": job.public(), "seed": seed, "frames": req.length, "fast": req.fast}

    def _fast_ready(self, mode: str, status: dict[str, Any]) -> bool:
        return status["models"]["wan22_14b"]["modes"][mode]["fast_ready"]

    def on_finished(self, job: Job) -> None:
        if not (job.summary or {}).get("video") or job.state != "done":
            return
        root = self.app.comfy_paths().output
        added = []
        for o in job.outputs:
            rel = "/".join(p for p in (o.get("subfolder") or "", o.get("filename") or "") if p).replace("\\", "/")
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
                        try:
                            st = p.stat()
                        except OSError:           # deleted while listing
                            continue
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
