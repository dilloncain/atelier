"""Turns an Atelier generation request into a ComfyUI API graph."""

from __future__ import annotations

import copy
import random
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .. import __version__
from ..util import clamp, parse_bool
from .jobs import Stage

CHECKPOINT_ARCHS = {"sdxl", "sdxl_vpred", "sd15", "sd2"}
DIFFUSION_ARCHS = {"zimage"}
SUPPORTED_ARCHS = CHECKPOINT_ARCHS | DIFFUSION_ARCHS
MAX_SEED = 2**48 - 1


class ValidationError(ValueError):
    def __init__(self, field_name: str, message: str) -> None:
        super().__init__(f"{field_name}: {message}")
        self.field = field_name
        self.message = message


@dataclass
class LoraSpec:
    name: str
    strength: float = 1.0
    clip_strength: float | None = None
    triggers: list[str] = field(default_factory=list)


@dataclass
class HiresSpec:
    enabled: bool = False
    method: str = "model"          # model | latent
    upscaler: str = ""
    scale: float = 1.5
    denoise: float = 0.4
    steps: int = 14


@dataclass
class UpscaleSpec:
    upscaler: str = ""
    scale: float = 2.0
    refine: bool = False
    denoise: float = 0.25
    steps: int = 12


@dataclass
class ControlNetSpec:
    name: str
    strength: float = 1.0
    start: float = 0.0
    end: float = 1.0
    image: str = ""                 # empty = the image being worked on (Image to image, Upscale refine, texture tiles)


MODES = ("txt2img", "img2img", "upscale", "texture_tile")
MAX_SIDE = 4096
MAX_SIDE_TILED = 8192               # with the tiled VAE, large images fit in graphics memory
TILED_VAE = {"tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}


@dataclass
class GenRequest:
    mode: str = "txt2img"           # txt2img | img2img | upscale | texture_tile
    model: str = ""
    model_kind: str = "checkpoint"  # checkpoint | diffusion
    arch: str = "sdxl"
    clip: str = ""
    clip_type: str = "lumina2"
    vae: str = ""                   # empty = the checkpoint's own VAE
    shift: float = 3.0
    clip_skip: int = 1
    loras: list[LoraSpec] = field(default_factory=list)
    positive: str = ""
    negative: str = ""
    styles: list[str] = field(default_factory=list)
    quality: bool = True
    negative_preset: bool = True
    width: int = 1024
    height: int = 1024
    batch: int = 1
    steps: int = 28
    cfg: float = 6.0
    sampler: str = "euler"
    scheduler: str = "normal"
    seed: int = -1
    denoise: float = 0.6
    source_image: str = ""          # file name in ComfyUI's input folder
    hires: HiresSpec = field(default_factory=HiresSpec)
    upscale: UpscaleSpec = field(default_factory=UpscaleSpec)
    controlnets: list[ControlNetSpec] = field(default_factory=list)
    tiled_vae: bool = False         # VAEEncodeTiled / VAEDecodeTiled, for very large images
    prefix: str = ""

    def public(self) -> dict[str, Any]:
        return asdict(self)


def _round_to(value: int, multiple: int) -> int:
    return max(multiple, int(value / multiple + 0.5) * multiple)  # round half up, not banker's


def normalize(data: dict[str, Any]) -> GenRequest:
    """Validate and clamp a JSON request into a :class:`GenRequest`."""
    if not isinstance(data, dict):
        raise ValidationError("request", "expected an object")
    r = GenRequest()
    r.mode = str(data.get("mode") or "txt2img")
    if r.mode not in MODES:
        raise ValidationError("mode", "must be txt2img, img2img, upscale or texture_tile")
    r.model = str(data.get("model") or "").strip()
    r.model_kind = "diffusion" if data.get("model_kind") == "diffusion" else "checkpoint"
    r.arch = str(data.get("arch") or ("zimage" if r.model_kind == "diffusion" else "sdxl"))
    r.clip = str(data.get("clip") or "").strip()
    r.clip_type = str(data.get("clip_type") or "lumina2")
    r.vae = str(data.get("vae") or "").strip()
    r.shift = clamp(data.get("shift", 3.0), 0.0, 20.0, 3.0)
    r.clip_skip = int(clamp(data.get("clip_skip", 1), 1, 12, 1, int))
    for raw in data.get("loras") or []:
        if not isinstance(raw, dict) or not str(raw.get("name") or "").strip():
            continue
        if raw.get("enabled") is False:
            continue
        strength = clamp(raw.get("strength", 1.0), -4.0, 4.0, 1.0)
        clip_strength = raw.get("clip_strength")
        triggers = [str(t).strip() for t in (raw.get("triggers") or []) if str(t).strip()]
        r.loras.append(LoraSpec(str(raw["name"]).strip(), strength,
                                None if clip_strength in (None, "") else clamp(clip_strength, -4.0, 4.0, strength),
                                triggers))
    r.positive = str(data.get("positive") or "")
    r.negative = str(data.get("negative") or "")
    r.styles = [str(s) for s in (data.get("styles") or []) if s]
    r.quality = parse_bool(data.get("quality", True))
    r.negative_preset = parse_bool(data.get("negative_preset", True))
    multiple = 16 if r.arch in DIFFUSION_ARCHS else 8
    r.tiled_vae = parse_bool(data.get("tiled_vae", False)) and r.mode != "txt2img"
    side = MAX_SIDE_TILED if r.tiled_vae else MAX_SIDE
    r.width = _round_to(int(clamp(data.get("width", 1024), 256, side, 1024, int)), multiple)
    r.height = _round_to(int(clamp(data.get("height", 1024), 256, side, 1024, int)), multiple)
    r.batch = int(clamp(data.get("batch", 1), 1, 16, 1, int))
    r.steps = int(clamp(data.get("steps", 28), 1, 200, 28, int))
    r.cfg = round(clamp(data.get("cfg", 6.0), 0.0, 30.0, 6.0), 2)
    r.sampler = str(data.get("sampler") or "euler")
    r.scheduler = str(data.get("scheduler") or "normal")
    seed = data.get("seed", -1)
    try:
        r.seed = int(seed)
    except (TypeError, ValueError):
        r.seed = -1
    if r.seed > MAX_SEED:
        r.seed = r.seed % MAX_SEED
    r.denoise = round(clamp(data.get("denoise", 0.6), 0.01, 1.0, 0.6), 3)
    r.source_image = str(data.get("source_image") or "").strip()
    h = data.get("hires") or {}
    r.hires = HiresSpec(
        enabled=parse_bool(h.get("enabled", False)),
        method="latent" if h.get("method") == "latent" else "model",
        upscaler=str(h.get("upscaler") or "").strip(),
        scale=round(clamp(h.get("scale", 1.5), 1.05, 4.0, 1.5), 3),
        denoise=round(clamp(h.get("denoise", 0.4), 0.05, 1.0, 0.4), 3),
        steps=int(clamp(h.get("steps", 14), 1, 150, 14, int)),
    )
    u = data.get("upscale") or {}
    r.upscale = UpscaleSpec(
        upscaler=str(u.get("upscaler") or "").strip(),
        scale=round(clamp(u.get("scale", 2.0), 1.0, 8.0, 2.0), 3),
        refine=parse_bool(u.get("refine", False)),
        denoise=round(clamp(u.get("denoise", 0.25), 0.05, 1.0, 0.25), 3),
        steps=int(clamp(u.get("steps", 12), 1, 150, 12, int)),
    )
    r.prefix = str(data.get("prefix") or "").strip()
    for raw in data.get("controlnets") or []:
        if not isinstance(raw, dict) or not str(raw.get("name") or "").strip() or raw.get("enabled") is False:
            continue
        start = round(clamp(raw.get("start", 0.0), 0.0, 1.0, 0.0), 3)
        end = round(clamp(raw.get("end", 1.0), 0.0, 1.0, 1.0), 3)
        if end <= start:
            raise ValidationError("controlnets", "a ControlNet must end after it starts")
        cn = ControlNetSpec(str(raw["name"]).strip(), round(clamp(raw.get("strength", 1.0), 0.0, 10.0, 1.0), 3),
                            start, end, str(raw.get("image") or "").strip())
        if not cn.image and r.mode == "txt2img":
            raise ValidationError("controlnets", "in Text to image a ControlNet needs its own guide image")
        r.controlnets.append(cn)
    if len(r.controlnets) > 4:
        raise ValidationError("controlnets", "use up to 4 ControlNets")

    needs_model = r.mode != "upscale" or r.upscale.refine
    if needs_model:
        if not r.model:
            raise ValidationError("model", "choose a model first")
        if r.arch not in SUPPORTED_ARCHS:
            raise ValidationError("model", f"{r.arch} models aren't supported in Create yet — use ComfyUI")
        if r.arch in DIFFUSION_ARCHS:
            r.model_kind = "diffusion"
            if not r.clip:
                raise ValidationError("clip", "this model needs a text encoder")
            if not r.vae:
                raise ValidationError("vae", "this model needs a VAE")
    if r.controlnets and r.arch in DIFFUSION_ARCHS:
        raise ValidationError("controlnets", "ControlNets work with SDXL and SD 1.5 checkpoints here")
    if r.mode in ("img2img", "upscale", "texture_tile") and not r.source_image:
        raise ValidationError("source_image", "add a source image first")
    if r.mode == "upscale" and not r.upscale.upscaler and r.upscale.scale > 1 and not r.upscale.refine:
        raise ValidationError("upscale", "pick an upscale model")
    if r.mode != "txt2img":
        # Hi-res fix is a Text to image setting; the shared settings mustn't leak into other tabs.
        r.hires.enabled = False
    if r.hires.enabled and r.hires.method == "model" and not r.hires.upscaler:
        r.hires.method = "latent"
    return r


def resolve_seed(seed: int, rng: random.Random | None = None) -> int:
    if seed is None or seed < 0:
        return (rng or random.SystemRandom()).randint(0, MAX_SEED)
    return seed


class GraphBuilder:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self._next = 1

    def add(self, class_type: str, title: str | None = None, **inputs: Any) -> str:
        nid = str(self._next)
        self._next += 1
        node: dict[str, Any] = {"class_type": class_type, "inputs": inputs}
        if title:
            node["_meta"] = {"title": title}
        self.nodes[nid] = node
        return nid


def ref(nid: str, index: int = 0) -> list[Any]:
    return [nid, index]


@dataclass
class BuiltGraph:
    graph: dict[str, Any]
    stages: list[Stage]
    seed: int
    meta: dict[str, Any]


_DATE_TOKEN = re.compile(r"%date:([^%]+)%")
_DATE_PARTS = re.compile(r"yyyy|yy|MM|dd|HH|hh|mm|ss|M|d|h|m|s")


def expand_prefix(prefix: str, now: float | None = None) -> str:
    """Expand ``%date:yyyy-MM-dd%`` style tokens in a SaveImage prefix.

    ComfyUI's web editor expands these in the browser before queueing; the
    server only understands %year%, %month% and friends. A prefix sent through
    the API with the raw token makes SaveImage fail with "directory name is
    invalid" on Windows, so Atelier expands it itself.
    """
    t = time.localtime(now)
    parts = {"yyyy": f"{t.tm_year:04d}", "yy": f"{t.tm_year % 100:02d}", "MM": f"{t.tm_mon:02d}",
             "M": str(t.tm_mon), "dd": f"{t.tm_mday:02d}", "d": str(t.tm_mday), "HH": f"{t.tm_hour:02d}",
             "hh": f"{t.tm_hour:02d}", "H": str(t.tm_hour), "h": str(t.tm_hour), "mm": f"{t.tm_min:02d}",
             "m": str(t.tm_min), "ss": f"{t.tm_sec:02d}", "s": str(t.tm_sec)}

    def fmt(m: re.Match) -> str:
        return _DATE_PARTS.sub(lambda p: parts[p.group(0)], m.group(1))

    out = _DATE_TOKEN.sub(fmt, prefix)
    # Anything left that Windows can't put in a folder name would fail the same way.
    out = re.sub(r'[<>:"|?*]', "_", out.replace("\\", "/"))
    return out.strip("/ ") or "atelier/atelier"


def build(req: GenRequest, positive: str, negative: str, *, seed: int,
          source_size: tuple[int, int] | None = None, output_prefix: str = "atelier/atelier",
          extra_meta: dict[str, Any] | None = None) -> BuiltGraph:
    """Build the API graph. ``positive``/``negative`` are already-resolved prompts."""
    g = GraphBuilder()
    stages: list[Stage] = []

    def stage(nid: str, label: str, weight: float) -> str:
        stages.append(Stage(nid, label, weight))
        return nid

    prefix = expand_prefix(req.prefix or output_prefix)
    model_ref = clip_ref = vae_ref = None

    def load_model() -> None:
        nonlocal model_ref, clip_ref, vae_ref
        if req.model_kind == "diffusion":
            unet = stage(g.add("UNETLoader", "Load diffusion model", unet_name=req.model, weight_dtype="default"),
                         "Loading model", 3)
            clip = stage(g.add("CLIPLoader", "Load text encoder", clip_name=req.clip, type=req.clip_type),
                         "Loading text encoder", 2)
            vae = g.add("VAELoader", "Load VAE", vae_name=req.vae)
            model_ref, clip_ref, vae_ref = ref(unet), ref(clip), ref(vae)
            for lora in req.loras:
                nid = g.add("LoraLoaderModelOnly", f"LoRA {lora.name}", model=model_ref,
                            lora_name=lora.name, strength_model=lora.strength)
                model_ref = ref(nid)
            sampling = g.add("ModelSamplingAuraFlow", "Shift", model=model_ref, shift=req.shift)
            model_ref = ref(sampling)
        else:
            ckpt = stage(g.add("CheckpointLoaderSimple", "Load checkpoint", ckpt_name=req.model), "Loading model", 3)
            model_ref, clip_ref, vae_ref = ref(ckpt, 0), ref(ckpt, 1), ref(ckpt, 2)
            if req.vae:
                vae_ref = ref(g.add("VAELoader", "Load VAE", vae_name=req.vae))
            if req.clip_skip > 1:
                clip_ref = ref(g.add("CLIPSetLastLayer", "CLIP skip", clip=clip_ref,
                                     stop_at_clip_layer=-req.clip_skip))
            for lora in req.loras:
                nid = g.add("LoraLoader", f"LoRA {lora.name}", model=model_ref, clip=clip_ref,
                            lora_name=lora.name, strength_model=lora.strength,
                            strength_clip=lora.strength if lora.clip_strength is None else lora.clip_strength)
                model_ref, clip_ref = ref(nid, 0), ref(nid, 1)

    def encode() -> tuple[list, list]:
        pos = stage(g.add("CLIPTextEncode", "Positive", text=positive, clip=clip_ref), "Reading the prompt", 0.5)
        neg = g.add("CLIPTextEncode", "Negative", text=negative, clip=clip_ref)
        return ref(pos), ref(neg)

    def sampler(latent: list, pos: list, neg: list, *, steps: int, denoise: float, seed_: int, label: str,
                title: str) -> list:
        nid = g.add("KSampler", title, model=model_ref, positive=pos, negative=neg, latent_image=latent,
                    seed=seed_, steps=steps, cfg=req.cfg, sampler_name=req.sampler,
                    scheduler=req.scheduler, denoise=denoise)
        stage(nid, label, float(steps))
        return ref(nid)

    def load_source(width: int, height: int, crop: str = "center") -> list:
        img = g.add("LoadImage", "Source image", image=req.source_image.replace("\\", "/"))
        scaled = g.add("ImageScale", "Fit source", image=ref(img), upscale_method="lanczos",
                       width=width, height=height, crop=crop)
        return ref(scaled)

    def vae_encode(pixels: list, title: str) -> list:
        if req.tiled_vae:
            return ref(g.add("VAEEncodeTiled", f"{title} (tiled)", pixels=pixels, vae=vae_ref, **TILED_VAE))
        return ref(g.add("VAEEncode", title, pixels=pixels, vae=vae_ref))

    def vae_decode(samples: list, title: str = "Decode") -> list:
        if req.tiled_vae:
            return ref(stage(g.add("VAEDecodeTiled", f"{title} (tiled)", samples=samples, vae=vae_ref, **TILED_VAE),
                             "Decoding", 1))
        return ref(stage(g.add("VAEDecode", title, samples=samples, vae=vae_ref), "Decoding", 1))

    def controlnets(pos: list, neg: list, pixels: list | None) -> tuple[list, list]:
        """ControlNetApplyAdvanced takes and returns both conditionings."""
        for i, cn in enumerate(req.controlnets, 1):
            loader = stage(g.add("ControlNetLoader", f"ControlNet {i}", control_net_name=cn.name), "Loading ControlNet", 1)
            hint = ref(g.add("LoadImage", f"ControlNet {i} image", image=cn.image.replace("\\", "/"))) if cn.image else pixels
            nid = g.add("ControlNetApplyAdvanced", f"Apply ControlNet {i}", positive=pos, negative=neg,
                        control_net=ref(loader), image=hint, strength=cn.strength, start_percent=cn.start,
                        end_percent=cn.end, vae=vae_ref)
            pos, neg = ref(nid, 0), ref(nid, 1)
        return pos, neg

    def save(images: list) -> None:
        decode_target = images
        stage(g.add("SaveImage", "Save", images=decode_target, filename_prefix=prefix), "Saving", 0.3)

    if req.mode == "upscale":
        img_ref: list = ref(g.add("LoadImage", "Source image", image=req.source_image.replace("\\", "/")))
        sw, sh = source_size or (0, 0)
        target_w = _round_to(int(sw * req.upscale.scale), 8) if sw else 0
        target_h = _round_to(int(sh * req.upscale.scale), 8) if sh else 0
        if req.upscale.upscaler:
            loader = g.add("UpscaleModelLoader", "Load upscaler", model_name=req.upscale.upscaler)
            up = stage(g.add("ImageUpscaleWithModel", "Upscale", upscale_model=ref(loader), image=img_ref),
                       "Upscaling", 4)
            img_ref = ref(up)
        if target_w and target_h:
            img_ref = ref(g.add("ImageScale", "Resize to target", image=img_ref, upscale_method="lanczos",
                                width=target_w, height=target_h, crop="disabled"))
        else:
            img_ref = ref(g.add("ImageScaleBy", "Resize", image=img_ref, upscale_method="lanczos",
                                scale_by=req.upscale.scale / 4 if req.upscale.upscaler else req.upscale.scale))
        if req.upscale.refine:
            load_model()
            pos, neg = controlnets(*encode(), img_ref)
            latent = vae_encode(img_ref, "Encode")
            out = sampler(latent, pos, neg, steps=req.upscale.steps, denoise=req.upscale.denoise, seed_=seed,
                          label="Refining details", title="Refine")
            img_ref = vae_decode(out)
        save(img_ref)
    else:
        load_model()
        pos, neg = encode()
        if req.mode in ("img2img", "texture_tile"):
            if req.mode == "texture_tile":   # tiles arrive at their final size; never rescale or crop them
                pixels = ref(g.add("LoadImage", "Tile", image=req.source_image.replace("\\", "/")))
            else:
                pixels = load_source(req.width, req.height)
            pos, neg = controlnets(pos, neg, pixels)
            if req.batch > 1:
                pixels = ref(g.add("RepeatImageBatch", "Batch", image=pixels, amount=req.batch))
            latent = vae_encode(pixels, "Encode source")
            denoise = req.denoise
        else:
            pos, neg = controlnets(pos, neg, None)
            latent_cls = "EmptySD3LatentImage" if req.arch in DIFFUSION_ARCHS else "EmptyLatentImage"
            latent = ref(g.add(latent_cls, "Canvas", width=req.width, height=req.height, batch_size=req.batch))
            denoise = 1.0
        samples = sampler(latent, pos, neg, steps=req.steps, denoise=denoise, seed_=seed,
                          label="Sampling", title="Sampler")
        if req.hires.enabled:
            hr = req.hires
            tw, th = (_round_to(int(req.width * hr.scale), 16 if req.arch in DIFFUSION_ARCHS else 8),
                      _round_to(int(req.height * hr.scale), 16 if req.arch in DIFFUSION_ARCHS else 8))
            if hr.method == "model":
                decoded = g.add("VAEDecode", "Decode for hi-res", samples=samples, vae=vae_ref)
                loader = g.add("UpscaleModelLoader", "Load upscaler", model_name=hr.upscaler)
                up = stage(g.add("ImageUpscaleWithModel", "Upscale", upscale_model=ref(loader), image=ref(decoded)),
                           "Upscaling", 3)
                fitted = g.add("ImageScale", "Resize", image=ref(up), upscale_method="lanczos",
                               width=tw, height=th, crop="disabled")
                hr_latent = ref(g.add("VAEEncode", "Encode hi-res", pixels=ref(fitted), vae=vae_ref))
            else:
                hr_latent = ref(g.add("LatentUpscale", "Latent upscale", samples=samples,
                                      upscale_method="bislerp", width=tw, height=th, crop="disabled"))
            samples = sampler(hr_latent, pos, neg, steps=hr.steps, denoise=hr.denoise, seed_=seed,
                              label="Hi-res pass", title="Hi-res sampler")
        save(vae_decode(samples))

    meta = {
        "v": 1,
        "app": f"Atelier {__version__}",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": seed,
        "request": req.public(),
        "resolved": {"positive": positive, "negative": negative},
    }
    if extra_meta:
        meta.update(extra_meta)
    return BuiltGraph(graph=g.nodes, stages=stages, seed=seed, meta=meta)


# -- variants (compare grids) -----------------------------------------------------
ALLOWED_OVERRIDES = {
    "cfg", "steps", "sampler", "scheduler", "seed", "denoise", "model", "arch", "model_kind",
    "positive", "negative", "width", "height", "clip_skip", "shift",
    "hires.denoise", "hires.scale", "hires.steps", "lora_strength",
}


def apply_overrides(data: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a raw request with whitelisted ``overrides`` applied.

    ``lora_strength`` takes a number (every enabled LoRA) or ``{"index": i, "value": s}`` (one LoRA).
    """
    out = copy.deepcopy(data)
    for key, value in (overrides or {}).items():
        if key not in ALLOWED_OVERRIDES:
            raise ValidationError(key, "cannot be varied")
        if key == "lora_strength":
            loras = out.get("loras") or []
            if isinstance(value, dict):
                idx = int(value.get("index", 0))
                if 0 <= idx < len(loras):
                    loras[idx] = {**loras[idx], "strength": value.get("value")}
            else:
                out["loras"] = [{**l, "strength": value} if l.get("enabled", True) else l for l in loras]
        elif "." in key:
            head, tail = key.split(".", 1)
            out.setdefault(head, {})
            out[head] = {**(out.get(head) or {}), tail: value}
        else:
            out[key] = value
    return out


def check_against_comfy(req: GenRequest, combo: Any) -> list[str]:
    """Validate names against ComfyUI's live lists. ``combo(node, input)`` → options."""
    problems = []

    def check(node: str, field_name: str, value: str, label: str) -> None:
        if not value:
            return
        options = combo(node, field_name)
        if options and value not in options:
            problems.append(f"{label} “{value}” isn't available in ComfyUI")

    check("KSampler", "sampler_name", req.sampler, "Sampler")
    check("KSampler", "scheduler", req.scheduler, "Scheduler")
    if req.mode != "upscale" or req.upscale.refine:
        if req.model_kind == "diffusion":
            check("UNETLoader", "unet_name", req.model, "Model")
            check("CLIPLoader", "clip_name", req.clip, "Text encoder")
            check("CLIPLoader", "type", req.clip_type, "Text encoder type")
            check("VAELoader", "vae_name", req.vae, "VAE")
        else:
            check("CheckpointLoaderSimple", "ckpt_name", req.model, "Checkpoint")
            check("VAELoader", "vae_name", req.vae, "VAE")
        for lora in req.loras:
            check("LoraLoader", "lora_name", lora.name, "LoRA")
    if req.hires.enabled and req.hires.method == "model":
        check("UpscaleModelLoader", "model_name", req.hires.upscaler, "Upscaler")
    if req.mode == "upscale":
        check("UpscaleModelLoader", "model_name", req.upscale.upscaler, "Upscaler")
    for cn in req.controlnets:
        check("ControlNetLoader", "control_net_name", cn.name, "ControlNet")
    return problems
