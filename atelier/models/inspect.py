"""Identify a model file from its safetensors header — no weights are loaded.

The header is a small JSON block at the start of the file listing every
tensor's name, dtype and shape (plus optional training metadata). That's
enough to tell SD 1.5 from SDXL, spot v-prediction checkpoints, recognise
Z-Image, and recover a LoRA's base model and most-used training tags.
"""

from __future__ import annotations

import json
import re
import struct
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MAX_HEADER = 100 * 1024 * 1024
PICKLE_EXTS = {".ckpt", ".pt", ".pt2", ".pth", ".bin", ".pkl"}

# Bump when detection changes, so cached results are inspected again.
INSPECT_VERSION = 5

ARCH_LABELS = {
    "sdxl": "SDXL",
    "sdxl_vpred": "SDXL v-pred",
    "sdxl_refiner": "SDXL refiner",
    "sd15": "SD 1.5",
    "sd2": "SD 2.x",
    "sd3": "SD 3",
    "flux": "Flux",
    "zimage": "Z-Image",
    "lumina2": "Lumina 2",
    "qwen_image": "Qwen-Image",
    "wan": "Wan video",
    "unknown": "Unknown",
}

_GENERIC_TAGS = {"1girl", "1boy", "solo", "looking at viewer", "simple background", "white background",
                 "highres", "absurdres", "masterpiece", "best quality", "smile", "blush", "open mouth"}


@dataclass
class ModelInfo:
    format: str = "unknown"                # safetensors | gguf | pickle | unknown
    arch: str = "unknown"
    role: str = "other"                    # checkpoint | diffusion | lora | vae | text_encoder | upscaler | ...
    vpred: bool = False
    dtype: str | None = None
    latent_channels: int | None = None
    title: str | None = None               # ss_output_name / modelspec.title
    trained_on: str | None = None          # base checkpoint a LoRA was trained on
    base_model: str | None = None          # e.g. "sdxl_base_v1-0"
    network_dim: int | None = None
    training_tags: list[str] = field(default_factory=list)
    trigger_phrase: str | None = None
    tensor_count: int = 0
    error: str | None = None
    variant: str | None = None             # Wan video models: t2v | i2v | ti2v (the 5B, both)

    def public(self) -> dict[str, Any]:
        data = asdict(self)
        data["arch_label"] = ARCH_LABELS.get(self.arch, self.arch)
        return data


def read_header(path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    with open(path, "rb") as fh:
        raw = fh.read(8)
        if len(raw) < 8:
            raise ValueError("file too small")
        (length,) = struct.unpack("<Q", raw)
        if length <= 1 or length > MAX_HEADER:
            raise ValueError("not a safetensors file")
        header = json.loads(fh.read(length).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("invalid header")
    meta = header.pop("__metadata__", None) or {}
    return header, {str(k): str(v) for k, v in meta.items()} if isinstance(meta, dict) else {}


def inspect_file(path: Path, kind_hint: str = "") -> ModelInfo:
    ext = path.suffix.lower()
    info = ModelInfo()
    info.role = _role_from_kind(kind_hint)
    if ext in (".safetensors", ".sft"):
        info.format = "safetensors"
        try:
            tensors, meta = read_header(path)
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            info.error = f"Unreadable header: {exc}"
            return info
        _analyse(info, tensors, meta, kind_hint)
    elif ext == ".gguf":
        info.format = "gguf"
        info.arch = _arch_from_name(path.name)
        n = path.name.lower()
        if "wan" in n and kind_hint == "diffusion_models":   # GGUF headers differ; Wan files say what they are
            info.arch, info.role = "wan", "diffusion"
            info.variant = "ti2v" if ("ti2v" in n or "5b" in n) else "i2v" if "i2v" in n else "t2v" if "t2v" in n else None
    elif ext in PICKLE_EXTS:
        info.format = "pickle"
        if kind_hint == "upscale_models":
            info.role = "upscaler"
        info.arch = _arch_from_name(path.name)
    return info


def _role_from_kind(kind: str) -> str:
    return {
        "checkpoints": "checkpoint", "diffusion_models": "diffusion", "loras": "lora", "vae": "vae",
        "text_encoders": "text_encoder", "upscale_models": "upscaler", "embeddings": "embedding",
        "controlnet": "controlnet", "clip_vision": "clip_vision", "ipadapter": "ipadapter",
        "inpaint": "inpaint", "vae_approx": "preview_decoder", "model_patches": "model_patch",
        "frame_interpolation": "frame_interpolation",
    }.get(kind, "other")


def _arch_from_name(name: str) -> str:
    n = name.lower()
    if "z_image" in n or "z-image" in n or "zimage" in n:
        return "zimage"
    if "flux" in n:
        return "flux"
    if "xl" in n or "illustrious" in n or "noob" in n or "pony" in n:
        return "sdxl"
    if "sd15" in n or "sd1.5" in n or "v1-5" in n:
        return "sd15"
    return "unknown"


def _majority_dtype(tensors: dict[str, Any]) -> str | None:
    counts = Counter(str(v.get("dtype")) for v in tensors.values() if isinstance(v, dict))
    return counts.most_common(1)[0][0] if counts else None


def _shape(tensors: dict[str, Any], key: str) -> list[int] | None:
    v = tensors.get(key)
    return v.get("shape") if isinstance(v, dict) else None


def _analyse(info: ModelInfo, tensors: dict[str, Any], meta: dict[str, str], kind_hint: str) -> None:
    keys = list(tensors.keys())
    info.tensor_count = len(keys)
    info.dtype = _majority_dtype(tensors)
    info.title = meta.get("ss_output_name") or meta.get("modelspec.title") or None
    info.trained_on = meta.get("ss_sd_model_name") or None
    info.base_model = meta.get("ss_base_model_version") or meta.get("modelspec.architecture") or None
    info.trigger_phrase = meta.get("modelspec.trigger_phrase") or None
    if meta.get("ss_network_dim", "").isdigit():
        info.network_dim = int(meta["ss_network_dim"])
    info.training_tags = _top_training_tags(meta.get("ss_tag_frequency"))
    keyset = set(keys)

    is_lora = kind_hint == "loras" or any(
        (".lora_up." in k or ".lora_down." in k or ".lora_A." in k or ".lora_B." in k
         or k.endswith(".hada_w1_a") or ".lokr_w1" in k) for k in keys[:400])
    if is_lora:
        info.role = "lora"
        info.arch = _lora_arch(keys, meta, tensors)
        return

    if kind_hint == "vae" or (len(keys) < 400 and any(k.startswith(("decoder.", "encoder.")) for k in keys)
                              and not any(k.startswith("model.diffusion_model.") for k in keys)):
        if "decoder.conv_in.weight" in keyset or "encoder.conv_in.weight" in keyset:
            shape = _shape(tensors, "decoder.conv_in.weight")
            if shape and len(shape) == 4:
                info.latent_channels = shape[1]
            info.role = "vae"
            info.arch = {4: "sd", 16: "flux", 32: "flux2"}.get(info.latent_channels or 0, "unknown")
            return

    if kind_hint in ("upscale_models", "embeddings", "controlnet", "clip_vision", "ipadapter", "inpaint",
                     "vae_approx", "model_patches", "taggers", "hypernetworks", "frame_interpolation"):
        info.role = _role_from_kind(kind_hint)   # architecture detection doesn't apply to these
        return

    if kind_hint == "text_encoders":
        info.role = "text_encoder"
        info.arch = _text_encoder_arch(keyset, tensors)
        return

    # Full checkpoints (UNet/DiT + text encoder + VAE in one file)
    if any(k.startswith("conditioner.embedders.1.") for k in keys):
        info.role = "checkpoint"
        info.arch = "sdxl"
        if "v_pred" in keyset or meta.get("modelspec.prediction_type", "").startswith("v"):
            info.arch, info.vpred = "sdxl_vpred", True
        return
    if any(k.startswith("conditioner.embedders.0.") for k in keys):
        info.role, info.arch = "checkpoint", "sdxl_refiner"
        return
    if any(k.startswith("cond_stage_model.model.transformer.resblocks.") for k in keys):
        info.role, info.arch = "checkpoint", "sd2"
        return
    if any(k.startswith("cond_stage_model.transformer.") for k in keys):
        info.role, info.arch = "checkpoint", "sd15"
        return

    # Diffusion-model-only files (optionally prefixed)
    prefix = ""
    for p in ("model.diffusion_model.", "diffusion_model.", "model."):
        if any(k.startswith(p) for k in keys[:50]):
            prefix = p
            break
    # A full checkpoint also bundles a VAE and text encoder(s); otherwise it is
    # a diffusion-model-only file that must go through UNETLoader.
    has_vae = any(k.startswith(("first_stage_model.", "vae.")) for k in keys)
    has_te = any(k.startswith(("text_encoders.", "cond_stage_model.", "conditioner.", "text_encoder.")) for k in keys)
    info.role = "checkpoint" if (has_vae and has_te) else "diffusion"

    cap = _shape(tensors, prefix + "cap_embedder.1.weight")
    if cap and (prefix + "noise_refiner.0.attention.k_norm.weight") in keyset:
        info.arch = "zimage" if cap[0] == 3840 else "lumina2"
        return
    if any(k.startswith(prefix + "double_blocks.") for k in keys):
        info.arch = "flux"
        return
    if (prefix + "joint_blocks.0.context_block.attn.qkv.weight") in keyset:
        info.arch = "sd3"
        return
    if any(k.startswith(prefix + "transformer_blocks.0.img_mod") for k in keys):
        info.arch = "qwen_image"
        return
    if (prefix + "patch_embedding.weight") in keyset and (prefix + "blocks.0.cross_attn.k.weight") in keyset:
        info.arch = "wan"                     # Wan 2.x video model: used by the Video page, not Create
        pe = _shape(tensors, prefix + "patch_embedding.weight") or []
        # Input channels: 16 latent (text to video), +20 for the start image (image to video), 48 for the 5B's VAE
        info.variant = {16: "t2v", 36: "i2v", 48: "ti2v"}.get(pe[1] if len(pe) > 1 else 0)
        return
    if (prefix + "input_blocks.0.0.weight") in keyset:
        info.arch = "sdxl" if (prefix + "label_emb.0.0.weight") in keyset else "sd15"
        if "v_pred" in keyset:
            info.arch, info.vpred = "sdxl_vpred", True
        return


def _lora_arch(keys: list[str], meta: dict[str, str], tensors: dict[str, Any]) -> str:
    base = (meta.get("ss_base_model_version") or "").lower()
    spec = (meta.get("modelspec.architecture") or "").lower()
    if base.startswith("sdxl") or "stable-diffusion-xl" in spec:
        return "sdxl"
    if base.startswith("sd_v1") or "stable-diffusion-v1" in spec:
        return "sd15"
    if base.startswith("sd_v2") or "stable-diffusion-v2" in spec:
        return "sd2"
    if "flux" in base or "flux" in spec:
        return "flux"
    if "z-image" in spec or "zimage" in base or "z_image" in base:
        return "zimage"
    joined = "\n".join(keys[:3000])
    if "lora_te2_" in joined or "text_encoder_2" in joined or "lora_unet_label_emb" in joined:
        return "sdxl"
    if "lora_unet_input_blocks_" in joined or "lora_unet_output_blocks_" in joined:
        return "sdxl"
    if "double_blocks" in joined or "single_transformer_blocks" in joined or "single_blocks" in joined:
        return "flux"
    if "cross_attn" in joined and ("self_attn" in joined or "ffn" in joined) and "blocks" in joined \
            and "transformer_blocks" not in joined and "input_blocks" not in joined:
        return "wan"
    if "img_mlp" in joined or "txt_mlp" in joined:
        return "qwen_image"
    if "noise_refiner" in joined or "context_refiner" in joined or (".layers." in joined and ".attention." in joined):
        for k in keys:
            if (".attention.qkv" in k or ".attention.to_q" in k) and (".lora_A." in k or ".lora_down." in k):
                shape = _shape(tensors, k)
                if shape and len(shape) == 2:
                    return "zimage" if shape[1] == 3840 else "lumina2"
        return "zimage"
    norm = joined.replace(".", "_")
    if any(t in norm for t in ("down_blocks_", "up_blocks_", "mid_block_", "lora_te_")):
        # Diffusers-style UNet names are used by SD 1.5, SD 2 *and* newer SDXL trainers (ai-toolkit, LECO
        # sliders), so the names alone don't tell. The cross-attention input width does: 768 / 1024 / 2048.
        width = _cross_attn_width(keys, tensors)
        if width:
            return {768: "sd15", 1024: "sd2", 2048: "sdxl"}.get(width, "unknown")
        if re.search(r"transformer_blocks_[1-9]", norm):      # SD 1.x / 2.x have one transformer block per stage
            return "sdxl"
        if "lora_te_" in norm and "lora_unet" not in norm:      # one text encoder only (SDXL has two)
            return "sd15"
        return "unknown"
    return "unknown"


def _cross_attn_width(keys: list[str], tensors: dict[str, Any]) -> int | None:
    """The text-conditioning width seen by the UNet's cross-attention (attn2 to_k / to_v) in a LoRA."""
    for k in keys:
        n = k.replace(".", "_")
        if "attn2" in n and ("to_k" in n or "to_v" in n) and ("lora_down" in n or "lora_A" in n or "lora_a_" in n):
            shape = _shape(tensors, k)
            if shape and len(shape) >= 2:
                return int(shape[1])
    return None


def _text_encoder_arch(keyset: set[str], tensors: dict[str, Any]) -> str:
    q = _shape(tensors, "model.layers.0.self_attn.q_proj.weight") or _shape(tensors, "layers.0.self_attn.q_proj.weight")
    if q:
        hidden = q[1]
        return {2560: "qwen3_4b", 4096: "qwen3_8b", 3584: "qwen2.5_vl_7b", 1024: "qwen3_0.6b"}.get(hidden, "llm")
    if any(k.startswith("encoder.block.") for k in keyset):
        return "t5xxl"
    emb = _shape(tensors, "text_model.embeddings.token_embedding.weight")
    if emb:
        return {768: "clip_l", 1280: "clip_g"}.get(emb[1], "clip")
    return "unknown"


def _top_training_tags(raw: str | None, limit: int = 12) -> list[str]:
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except ValueError:
        return []
    totals: Counter[str] = Counter()
    if isinstance(data, dict):
        for dataset in data.values():
            if isinstance(dataset, dict):
                for tag, count in dataset.items():
                    try:
                        totals[str(tag).strip()] += int(count)
                    except (TypeError, ValueError):
                        continue
    ranked = [t for t, _ in totals.most_common(limit * 3) if t and t.lower() not in _GENERIC_TAGS]
    return ranked[:limit]


def compatible(lora_arch: str, model_arch: str) -> bool | None:
    """Can a LoRA of ``lora_arch`` be applied to a model of ``model_arch``? (None = unknown)"""
    if lora_arch in ("unknown", "") or model_arch in ("unknown", ""):
        return None
    family = {"sdxl": "sdxl", "sdxl_vpred": "sdxl", "sdxl_refiner": "sdxl", "sd15": "sd15", "sd2": "sd2",
              "zimage": "zimage", "lumina2": "lumina2", "flux": "flux", "sd3": "sd3", "qwen_image": "qwen_image", "wan": "wan"}
    return family.get(lora_arch, lora_arch) == family.get(model_arch, model_arch)
