"""The Materials page: PBR materials from a picture or a prompt with Comfy Tatami (Comfy Org, Apache-2.0).

Comfy Tatami is five LoRAs for Qwen-Image-Edit-2509, fine-tuned from Marigold V2. Each turns a flat, top-down
texture into one map in a single step: base colour (lighting removed), normal (DirectX), height, roughness and
ambient occlusion. There is no metalness map; Atelier adds one from clicked colours or a painted mask.

The graphs follow ComfyUI's own templates *Comfy Tatami: Image to Material* and *Text to Material*
(``comfyui-workflow-templates`` 0.11.139, ComfyUI 0.49), checked node by node:

    UNETLoader(qwen_image_edit_2509_int8_convrot) -> SeamlessTiling -> ModelSamplingAuraFlow(1.73, img_to_img_velocity)
    -> LoraLoaderModelOnly(comfy_tatami_<map>) -> BasicGuider(ConditioningLoader(marigold_v2_<task>_conditioning))
    VAEEncode(picture, SeamlessTilingVAE(marigold_v2_<task>_vae)) -> SamplerCustomAdvanced(DisableNoise, euler,
    ManualSigmas "0.5, 0") -> VAEDecode -> MarigoldV2PostProcess (albedo for base colour, normals, depth for height)

The template's text-to-texture step uses MiniMax H3 Image, which has no local weights for Dillon's region; Atelier
uses Z-Image Turbo instead, which the seamless tiling nodes also support and which is already installed.

What Atelier adds around it:

* **Make it tile**: a picture that doesn't tile is rolled by half its size so its seams form a cross in the middle;
  Z-Image repaints only that cross (with wrapped attention), and the picture is rolled back.
* **Exports** for Unity (Built-in/VRChat, URP, HDRP), Unreal, Blender and glTF: the normal map flipped to OpenGL
  where the engine wants it, smoothness, packed mask textures, Unity ``.meta`` import settings and a ``.mat``,
  and a Blender script that builds the node tree.
* **UV atlas mode** for avatars and models: no tiling, the alpha kept, maps padded outward from the islands.

Pixel work happens in ``tools/materialworker.py``; this module is standard library only.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import __version__, winutil
from .comfy.client import ComfyError
from .comfy.jobs import Job
from .antitile import (BLENDER_HEX, SHADER_FILE, SHADER_GUID, SHADER_META, UNITY_SHADER, auto_mode,
                       unity_antitile_material)
from .graph import Graph, Ref
from .util import clamp, read_json, sanitize_filename, write_json_atomic
from .video import VFile

if TYPE_CHECKING:
    from .app import App

log = logging.getLogger("atelier.materials")

TATAMI = "https://huggingface.co/Comfy-Org/Comfy-Tatami/resolve/main"
ZIMG = "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files"

FILES: dict[str, VFile] = {
    "qwen_edit": VFile("diffusion_models", "qwen_image_edit_2509_int8_convrot.safetensors",
                       f"{TATAMI}/diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors", 20_499_083_752),
    "lora_basecolor": VFile("loras", "comfy_tatami_basecolor.safetensors",
                            f"{TATAMI}/loras/comfy_tatami_basecolor.safetensors", 1_703_764_632),
    "lora_normal": VFile("loras", "comfy_tatami_normal.safetensors", f"{TATAMI}/loras/comfy_tatami_normal.safetensors",
                         1_703_764_632),
    "lora_height": VFile("loras", "comfy_tatami_height.safetensors", f"{TATAMI}/loras/comfy_tatami_height.safetensors",
                         1_703_764_632),
    "lora_roughness": VFile("loras", "comfy_tatami_roughness.safetensors",
                            f"{TATAMI}/loras/comfy_tatami_roughness.safetensors", 1_703_764_632),
    "lora_ao": VFile("loras", "comfy_tatami_ao.safetensors", f"{TATAMI}/loras/comfy_tatami_ao.safetensors", 1_703_764_632),
    "cond_albedo": VFile("embeddings", "marigold_v2_albedo_conditioning.safetensors",
                         f"{TATAMI}/embeddings/marigold_v2_albedo_conditioning.safetensors", 2_573_432),
    "cond_depth": VFile("embeddings", "marigold_v2_depth_conditioning.safetensors",
                        f"{TATAMI}/embeddings/marigold_v2_depth_conditioning.safetensors", 2_422_904),
    "cond_normals": VFile("embeddings", "marigold_v2_normals_conditioning.safetensors",
                          f"{TATAMI}/embeddings/marigold_v2_normals_conditioning.safetensors", 2_537_592),
    "vae_albedo": VFile("vae", "marigold_v2_albedo_vae.safetensors", f"{TATAMI}/vae/marigold_v2_albedo_vae.safetensors",
                        253_806_278),
    "vae_depth": VFile("vae", "marigold_v2_depth_log_stage2_vae.safetensors",
                       f"{TATAMI}/vae/marigold_v2_depth_log_stage2_vae.safetensors", 253_806_278),
    "vae_normals": VFile("vae", "marigold_v2_normals_vae.safetensors", f"{TATAMI}/vae/marigold_v2_normals_vae.safetensors",
                         253_806_278),
    # Z-Image Turbo: text to texture and "make it tile"
    "zimage": VFile("diffusion_models", "z_image_turbo_bf16.safetensors",
                    f"{ZIMG}/diffusion_models/z_image_turbo_bf16.safetensors", 12_309_866_400),
    "zimage_te": VFile("text_encoders", "qwen_3_4b.safetensors", f"{ZIMG}/text_encoders/qwen_3_4b.safetensors",
                       8_044_982_048),
    "zimage_vae": VFile("vae", "ae.safetensors", f"{ZIMG}/vae/ae.safetensors", 335_304_388),
}

# map -> (LoRA, conditioning / VAE task, post-process)
MAPS: dict[str, tuple[str, str, str | None]] = {
    "basecolor": ("lora_basecolor", "albedo", "albedo"),
    "normal": ("lora_normal", "normals", "normals"),
    "height": ("lora_height", "depth", "depth"),
    "roughness": ("lora_roughness", "albedo", None),
    "ao": ("lora_ao", "depth", None),
}
MAP_LABELS = {"basecolor": "Base colour", "normal": "Normal", "height": "Height", "roughness": "Roughness",
              "ao": "Ambient occlusion"}

GROUPS = {
    "tatami": {"label": "Comfy Tatami", "files": ("qwen_edit", "lora_basecolor", "lora_normal", "lora_height",
                                                  "lora_roughness", "lora_ao", "cond_albedo", "cond_depth",
                                                  "cond_normals", "vae_albedo", "vae_depth", "vae_normals"),
               "nodes": ("ConditioningLoader", "MarigoldV2PostProcess", "SeamlessTiling", "SeamlessTilingVAE",
                         "SaveImageAdvanced", "ManualSigmas", "DisableNoise"),
               "licence": "Apache-2.0 (LoRAs and Marigold V2); Qwen-Image-Edit-2509 is Apache-2.0",
               "blurb": "Five maps from one flat, top-down texture picture. Best at 2048 px."},
    "zimage": {"label": "Z-Image Turbo", "files": ("zimage", "zimage_te", "zimage_vae"),
               "nodes": ("SeamlessTiling", "SeamlessTilingVAE", "SetLatentNoiseMask", "ImageOffset"),
               "licence": "Apache-2.0", "blurb": "Seamless textures from a prompt, and the seam repair in Make it tile."},
}

TARGETS = {
    "unity": "Unity Built-in / VRChat (Standard shader)",
    "urp": "Unity URP (Lit)",
    "hdrp": "Unity HDRP (Lit, mask map)",
    "poiyomi": "Poiyomi Toon (VRChat avatars)",
    "liltoon": "lilToon (VRChat avatars)",
    "unreal": "Unreal Engine (ORM, DirectX normal)",
    "blender": "Blender (Principled BSDF, script included)",
    "gltf": "glTF / three.js / Godot",
}

SOURCE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tga", ".tif", ".tiff", ".bmp"}
WORK_SIZES = (0, 1024, 1536, 2048, 3072, 4096)
TEXTURE_SIZES = (1024, 1536, 2048)
TEXT_STEPS, TEXT_SHIFT = 8, 3.0
TEXTURE_PROMPT_HINT = ("Seamless tileable texture, flat top-down orthographic view of {subject}, even soft lighting, "
                       "no shadows from above, no vignette, no perspective, photorealistic, highly detailed.")
HEAL_PROMPT = ("seamless tileable texture, flat top-down orthographic view, even soft lighting, no perspective, "
               "photorealistic, highly detailed")
DEFAULT_OPTIONS: dict[str, Any] = {
    "normal_strength": 1.0, "height_contrast": 1.0, "rough_contrast": 1.0, "rough_offset": 0.0, "ao_strength": 1.0,
    "metal": "none", "metal_value": 1.0, "metal_polish": 0.0, "metal_soften": 0.6, "base_saturation": 1.0,
    "base_brightness": 1.0, "base_from": "tatami", "pad": True, "keep_alpha": True,
    # wear and grime, baked into the maps (0 = off)
    "wear_dirt": 0.0, "wear_edges": 0.0, "wear_stains": 0.0, "wear_moss": 0.0, "wear_scale": 0.5, "wear_seed": 7,
    "wear_dirt_color": [0.23, 0.19, 0.15],
    # hiding the repeat in the engine: auto (hex for organic surfaces, macro for bricks/tiles/planks), hex, macro, off
    "anti_tiling": "auto", "mix_with": None,
}
STATE_ACTIVE = ("preparing", "running", "finishing")
_VERSION = re.compile(r"_v(\d{2,})$")


class MaterialError(Exception):
    def __init__(self, message: str, code: str = "materials") -> None:
        super().__init__(message)
        self.message, self.code = message, code


# ============================================================================================ graphs
def fname(key: str) -> str:
    return FILES[key].name


def build_tatami(*, image: str, maps: list[str], tile: bool, prefix: str) -> tuple[dict[str, Any], list]:
    """One job for every chosen map. The base model loads once; each map adds its own LoRA."""
    g = Graph()
    model: Ref = g.add("UNETLoader", unet_name=fname("qwen_edit"), weight_dtype="default")
    if tile:
        model = g.add("SeamlessTiling", model=model, tile_x=True, tile_y=True)
    model = g.add("ModelSamplingAuraFlow", model=model, shift=1.73, sampling="img_to_img_velocity")
    picture = g.add("LoadImage", image=image)
    noise = g.add("DisableNoise")
    sampler = g.add("KSamplerSelect", sampler_name="euler")
    sigmas = g.add("ManualSigmas", sigmas="0.5, 0")
    vaes: dict[str, tuple[Ref, Ref]] = {}       # task -> (vae, latent)
    conds: dict[str, Ref] = {}
    for m in [m for m in MAPS if m in maps]:
        lora, task, post = MAPS[m]
        if task not in vaes:
            vae = g.add("VAELoader", vae_name=fname(f"vae_{task}"))
            if tile:
                vae = g.add("SeamlessTilingVAE", vae=vae, tile_x=True, tile_y=True)
            vaes[task] = (vae, g.add("VAEEncode", pixels=picture, vae=vae))
            conds[task] = g.add("ConditioningLoader", conditioning_name=fname(f"cond_{task}"))
        vae, latent = vaes[task]
        m_model = g.add("LoraLoaderModelOnly", model=model, lora_name=fname(lora), strength_model=1.0)
        guider = g.add("BasicGuider", model=m_model, conditioning=conds[task])
        s = g.add("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler, sigmas=sigmas, latent_image=latent)
        g.stage(s, MAP_LABELS[m], 10)
        out = g.add("VAEDecode", samples=s, vae=vae)
        if post:
            out = g.add("MarigoldV2PostProcess", image=out, prediction=post)
        rgb = m in ("basecolor", "normal")
        g.add("SaveImageAdvanced", images=out, filename_prefix=f"{prefix}/{m}", format="png", **{
            "format.bit_depth": "8-bit" if rgb else "16-bit", "format.input_color_space": "sRGB",
            "format.channels": "RGB (3 channels)" if rgb else "grayscale (1 channel)"})
    return g.result()


def _zimage(g: Graph, tile: bool) -> tuple[Ref, Ref, Ref]:
    model: Ref = g.add("UNETLoader", unet_name=fname("zimage"), weight_dtype="default")
    if tile:
        model = g.add("SeamlessTiling", model=model, tile_x=True, tile_y=True)
    model = g.add("ModelSamplingAuraFlow", model=model, shift=TEXT_SHIFT)
    clip = g.add("CLIPLoader", clip_name=fname("zimage_te"), type="lumina2", device="default")
    vae: Ref = g.add("VAELoader", vae_name=fname("zimage_vae"))
    if tile:
        vae = g.add("SeamlessTilingVAE", vae=vae, tile_x=True, tile_y=True)
    return model, clip, vae


def build_texture(*, prompt: str, size: int, seed: int, count: int, tile: bool, prefix: str) -> tuple[dict[str, Any], list]:
    """Seamless texture(s) from a prompt with Z-Image Turbo and the seamless tiling nodes."""
    g = Graph()
    model, clip, vae = _zimage(g, tile)
    pos = g.add("CLIPTextEncode", text=prompt, clip=clip)
    neg = g.add("ConditioningZeroOut", conditioning=pos)
    lat = g.add("EmptySD3LatentImage", width=size, height=size, batch_size=count)
    ks = g.add("KSampler", model=model, positive=pos, negative=neg, latent_image=lat, seed=seed, steps=TEXT_STEPS,
               cfg=1.0, sampler_name="res_multistep", scheduler="simple", denoise=1.0)
    g.stage(ks, "Painting the texture", 10)
    dec = g.add("VAEDecode", samples=ks, vae=vae)
    g.stage(dec, "Decoding", 1)
    g.add("SaveImage", images=dec, filename_prefix=prefix)
    return g.result()


def build_variations(*, image: str, prompt: str, seed: int, count: int, denoise: float, tile: bool,
                     prefix: str) -> tuple[dict[str, Any], list]:
    """New versions of a texture: the same picture repainted at ``denoise`` with Z-Image Turbo, tiling kept."""
    g = Graph()
    model, clip, vae = _zimage(g, tile)
    pos = g.add("CLIPTextEncode", text=prompt, clip=clip)
    neg = g.add("ConditioningZeroOut", conditioning=pos)
    lat: Ref = g.add("VAEEncode", pixels=g.add("LoadImage", image=image), vae=vae)
    if count > 1:
        lat = g.add("RepeatLatentBatch", samples=lat, amount=count)
    ks = g.add("KSampler", model=model, positive=pos, negative=neg, latent_image=lat, seed=seed, steps=TEXT_STEPS,
               cfg=1.0, sampler_name="res_multistep", scheduler="simple", denoise=denoise)
    g.stage(ks, "Painting variations", 10)
    dec = g.add("VAEDecode", samples=ks, vae=vae)
    g.stage(dec, "Decoding", 1)
    g.add("SaveImage", images=dec, filename_prefix=prefix)
    return g.result()


def build_heal(*, image: str, mask: str, prompt: str, seed: int, denoise: float, prefix: str) -> tuple[dict[str, Any], list]:
    """Repaint the cross where a half-rolled picture's seams meet, with wrapped attention, then roll it back."""
    g = Graph()
    model, clip, vae = _zimage(g, True)
    pos = g.add("CLIPTextEncode", text=prompt, clip=clip)
    neg = g.add("ConditioningZeroOut", conditioning=pos)
    picture = g.add("LoadImage", image=image)
    m = g.add("LoadImageMask", image=mask, channel="red")
    lat = g.add("SetLatentNoiseMask", samples=g.add("VAEEncode", pixels=picture, vae=vae), mask=m)
    ks = g.add("KSampler", model=model, positive=pos, negative=neg, latent_image=lat, seed=seed, steps=TEXT_STEPS,
               cfg=1.0, sampler_name="res_multistep", scheduler="simple", denoise=denoise)
    g.stage(ks, "Mending the seams", 10)
    dec = g.add("VAEDecode", samples=ks, vae=vae)
    comp = g.add("ImageCompositeMasked", destination=picture, source=dec, x=0, y=0, resize_source=False, mask=m)
    back = g.add("ImageOffset", image=comp, unit="percent", repeat_x=1, repeat_y=1,
                 **{"unit.offset_x": 50.0, "unit.offset_y": 50.0})
    g.add("SaveImage", images=back, filename_prefix=prefix)
    return g.result()


# ============================================================================================ engine notes
def new_guid(seed: str) -> str:
    return hashlib.md5(seed.encode()).hexdigest()


def unity_texture_meta(guid: str, *, normal: bool = False, srgb: bool = True, alpha: bool = False,
                       max_size: int = 2048) -> str:
    """A TextureImporter .meta: Unity fills every field left out with its default."""
    return "\n".join([
        "fileFormatVersion: 2", f"guid: {guid}", "TextureImporter:", "  internalIDToNameTable: []",
        "  externalObjects: {}", "  serializedVersion: 12", "  mipmaps:", "    mipMapMode: 0", "    enableMipMap: 1",
        f"    sRGBTexture: {1 if srgb and not normal else 0}", "    linearTexture: 0", "    fadeOut: 0",
        "  bumpmap:", "    convertToNormalMap: 0", "    externalNormalMap: 0", "    heightScale: 0.25",
        "    normalMapFilter: 0", "  isReadable: 0", "  streamingMipmaps: 0", "  grayScaleToAlpha: 0",
        "  textureFormat: 1", f"  maxTextureSize: {max_size}", "  textureSettings:", "    serializedVersion: 2",
        "    filterMode: 1", "    aniso: 4", "    mipBias: 0", "    wrapU: 0", "    wrapV: 0", "    wrapW: 0",
        "  nPOTScale: 1", "  lightmap: 0", "  compressionQuality: 50", "  spriteMode: 0",
        f"  alphaUsage: {1 if alpha else 0}", f"  alphaIsTransparency: 0", "  spriteTessellationDetail: -1",
        f"  textureType: {1 if normal else 0}", "  textureShape: 1", "  singleChannelComponent: 0",
        "  platformSettings:", "  - serializedVersion: 3", "    buildTarget: DefaultTexturePlatform",
        f"    maxTextureSize: {max_size}", "    resizeAlgorithm: 0", "    textureFormat: -1",
        "    textureCompression: 1", "    compressionQuality: 50", "    crunchedCompression: 0",
        "    allowsAlphaSplitting: 0", "    overridden: 0",
        "  userData: ", "  assetBundleName: ", "  assetBundleVariant: ", ""])


def _unity_size(px: int) -> int:
    """Unity's Max Size: the next power of two at or above the picture (32..8192)."""
    n = 32
    while n < px and n < 8192:
        n *= 2
    return n


def _tex(name: str, guid: str | None, scale: float = 1.0) -> list[str]:
    ref = f"{{fileID: 2800000, guid: {guid}, type: 3}}" if guid else "{fileID: 0}"
    return [f"    - {name}:", f"        m_Texture: {ref}", f"        m_Scale: {{x: {scale:g}, y: {scale:g}}}",
            "        m_Offset: {x: 0, y: 0}"]


def unity_material(name: str, pipeline: str, guids: dict[str, str | None], *, tiling: float = 1.0,
                   parallax: float = 0.02, normal_scale: float = 1.0, alpha: bool = False) -> str:
    """A .mat for the Built-in Standard shader or URP Lit, wired to the exported textures."""
    urp = pipeline == "urp"
    shader = ("{fileID: 4800000, guid: 933532a4fcc9baf4fa0491de14d08ed7, type: 3}" if urp
              else "{fileID: 46, guid: 0000000000000000f000000000000000, type: 0}")
    kw = []
    if guids.get("normal"):
        kw.append("_NORMALMAP")
    if guids.get("metallic_smoothness"):
        kw.append("_METALLICSPECGLOSSMAP" if urp else "_METALLICGLOSSMAP")
    if guids.get("height") and parallax > 0:
        kw.append("_PARALLAXMAP")
    if urp and guids.get("occlusion"):
        kw.append("_OCCLUSIONMAP")
    if alpha:
        kw.append("_ALPHATEST_ON")
    tex = []
    tex += _tex("_BumpMap", guids.get("normal"), tiling)
    if urp:
        tex += _tex("_BaseMap", guids.get("albedo"), tiling)
    tex += _tex("_MainTex", guids.get("albedo"), tiling)
    tex += _tex("_MetallicGlossMap", guids.get("metallic_smoothness"), tiling)
    tex += _tex("_OcclusionMap", guids.get("occlusion"), tiling)
    tex += _tex("_ParallaxMap", guids.get("height") if parallax > 0 else None, tiling)
    floats = {"_BumpScale": normal_scale, "_Cutoff": 0.5, "_GlossMapScale": 1, "_Glossiness": 0.5, "_Smoothness": 1,
              "_Metallic": 1 if guids.get("metallic_smoothness") else 0, "_OcclusionStrength": 1,
              "_Parallax": parallax, "_SmoothnessTextureChannel": 0, "_SpecularHighlights": 1,
              "_GlossyReflections": 1, "_Mode": 1 if alpha else 0, "_AlphaClip": 1 if alpha else 0}
    if urp:
        floats.update({"_WorkflowMode": 1, "_Surface": 0, "_ReceiveShadows": 1, "_EnvironmentReflections": 1,
                       "_Smoothness": 1 if guids.get("metallic_smoothness") else 0.5})
    lines = ["%YAML 1.1", "%TAG !u! tag:unity3d.com,2011:", "--- !u!21 &2100000", "Material:", "  serializedVersion: 8",
             "  m_ObjectHideFlags: 0", "  m_CorrespondingSourceObject: {fileID: 0}", "  m_PrefabInstance: {fileID: 0}",
             "  m_PrefabAsset: {fileID: 0}", f"  m_Name: {name}", f"  m_Shader: {shader}",
             f"  m_ValidKeywords: [{', '.join(kw)}]" if kw else "  m_ValidKeywords: []", "  m_InvalidKeywords: []",
             "  m_LightmapFlags: 4", "  m_EnableInstancingVariants: 0", "  m_DoubleSidedGI: 0",
             f"  m_CustomRenderQueue: {2450 if alpha else -1}",
             "  stringTagMap:" + (" {RenderType: TransparentCutout}" if alpha else " {}"), "  disabledShaderPasses: []",
             "  m_SavedProperties:", "    serializedVersion: 3", "    m_TexEnvs:", *tex, "    m_Ints: []", "    m_Floats:",
             *[f"    - {k}: {v:g}" for k, v in floats.items()], "    m_Colors:",
             "    - _BaseColor: {r: 1, g: 1, b: 1, a: 1}" if urp else "    - _EmissionColor: {r: 0, g: 0, b: 0, a: 1}",
             "    - _Color: {r: 1, g: 1, b: 1, a: 1}", "  m_BuildTextureStacks: []", ""]
    return "\n".join(lines)


POIYOMI_GUID = "e9f30272e2d12c945851329f504df73d"   # .poiyomi/Poiyomi Toon (Poiyomi 9 and 10)
LILTOON_GUID = "df12117ecd77c31469c224178886498e"   # lilToon (lts.shader)


def toon_material(name: str, kind: str, guids: dict[str, str | None], *, tiling: float = 1.0,
                  hextile: bool = False, alpha: bool = False) -> str:
    """A .mat for Poiyomi Toon or lilToon with Atelier's maps in their slots (the shader fills in the rest)."""
    def tex(prop: str, guid: str | None) -> list[str]:
        ref = f"{{fileID: 2800000, guid: {guid}, type: 3}}" if guid else "{fileID: 0}"
        return [f"    - {prop}:", f"        m_Texture: {ref}", f"        m_Scale: {{x: {tiling:g}, y: {tiling:g}}}",
                "        m_Offset: {x: 0, y: 0}"]
    if kind == "poiyomi":
        shader = f"{{fileID: 4800000, guid: {POIYOMI_GUID}, type: 3}}"
        kw = ["MOCHIE_PBR", "PROP_MOCHIEMETALLICMAPS"] + (["PROP_BUMPMAP"] if guids.get("normal") else []) \
            + (["PROP_LIGHTINGAOMAPS"] if guids.get("ao") else []) + (["_STOCHASTICMODE_HEXTILE"] if hextile else [])
        texs = (tex("_MainTex", guids.get("albedo")) + tex("_BumpMap", guids.get("normal"))
                + tex("_MochieMetallicMaps", guids.get("packed")) + tex("_LightingAOMaps", guids.get("ao")))
        floats = {"_BumpScale": 1, "_MochieBRDF": 1, "_MochieMetallicMultiplier": 1, "_MochieRoughnessMultiplier": 1,
                  "_MochieMetallicMapsMetallicChannel": 0, "_MochieMetallicMapsRoughnessChannel": 1,
                  "_MochieMetallicMapsReflectionMaskChannel": 2, "_MochieMetallicMapsSpecularMaskChannel": 3,
                  "_MochieReflectionStrength": 1, "_MochieSpecularStrength": 1, "_LightDataAOStrengthR": 1,
                  "_StochasticMode": 1 if hextile else 0,
                  "_MainTexStochastic": int(hextile), "_BumpMapStochastic": int(hextile),
                  "_MochieMetallicMapsStochastic": int(hextile)}
        if alpha:
            floats.update({"_Mode": 1, "_Cutoff": 0.5})
    else:
        shader = f"{{fileID: 4800000, guid: {LILTOON_GUID}, type: 3}}"
        kw = []
        texs = (tex("_MainTex", guids.get("albedo")) + tex("_BumpMap", guids.get("normal"))
                + tex("_SmoothnessTex", guids.get("smoothness")) + tex("_MetallicGlossMap", guids.get("metallic"))
                + tex("_ShadowBorderMask", guids.get("ao")))
        floats = {"_UseBumpMap": 1 if guids.get("normal") else 0, "_BumpScale": 1,
                  "_UseReflection": 1, "_Smoothness": 1, "_Metallic": 1, "_Reflectance": 0.04,
                  "_ApplySpecular": 1, "_ApplyReflection": 0, "_UseShadow": 1}
        if alpha:
            floats.update({"_TransparentMode": 1, "_Cutoff": 0.5})
    lines = ["%YAML 1.1", "%TAG !u! tag:unity3d.com,2011:", "--- !u!21 &2100000", "Material:", "  serializedVersion: 8",
             "  m_ObjectHideFlags: 0", "  m_CorrespondingSourceObject: {fileID: 0}", "  m_PrefabInstance: {fileID: 0}",
             "  m_PrefabAsset: {fileID: 0}", f"  m_Name: {name}", f"  m_Shader: {shader}",
             f"  m_ValidKeywords: [{', '.join(kw)}]" if kw else "  m_ValidKeywords: []", "  m_InvalidKeywords: []",
             "  m_LightmapFlags: 4", "  m_EnableInstancingVariants: 0", "  m_DoubleSidedGI: 0",
             f"  m_CustomRenderQueue: {2450 if alpha else -1}", "  stringTagMap: {}", "  disabledShaderPasses: []",
             "  m_SavedProperties:", "    serializedVersion: 3", "    m_TexEnvs:", *texs, "    m_Ints: []", "    m_Floats:",
             *[f"    - {k}: {v:g}" for k, v in floats.items()], "    m_Colors:", "    - _Color: {r: 1, g: 1, b: 1, a: 1}",
             "  m_BuildTextureStacks: []", ""]
    return "\n".join(lines)


def blender_script(name: str, maps: dict[str, str], *, tiling: float = 1.0, displacement: float = 0.03,
                   anti_tiling: str = "off") -> str:
    """A script for Blender's Text Editor (or ``blender --python``): builds the material from the maps/ folder."""
    files = {k: Path(v).name for k, v in maps.items()}
    return f'''# Made by Atelier {__version__}. In Blender: Scripting tab > Open this file > Run Script.
# Builds the material "{name}" (Principled BSDF) from the PNGs next to this script and gives it to the
# selected objects. Normal maps are OpenGL, which is what Blender expects.
import os
import bpy

NAME = {name!r}
TILING = {tiling!r}          # how often the texture repeats across the object's UVs
DISPLACEMENT = {displacement!r}  # metres; used by Cycles when the material's displacement is on
# Hides the repeat on big surfaces: "hex" (ground, rock, plaster, grass), "macro" (light and dark areas only,
# right for bricks, tiles and planks, whose joints hex tiling would cut) or "off".
ANTI_TILING = {anti_tiling!r}
MACRO_STRENGTH = 0.5
HEX_SIZE = 1.0               # hexagons per texture repeat
HERE = os.path.dirname(os.path.abspath(bpy.context.space_data.text.filepath if bpy.context.space_data and
                       getattr(bpy.context.space_data, "text", None) and bpy.context.space_data.text.filepath else __file__))
FILES = {files!r}


def image(key, colour):
    path = os.path.join(HERE, FILES[key])
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    return img
''' + BLENDER_HEX + '''

def build():
    mat = bpy.data.materials.get(NAME) or bpy.data.materials.new(NAME)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (1400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (1000, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    coord = nt.nodes.new("ShaderNodeTexCoord"); coord.location = (-1100, 0)
    mapping = nt.nodes.new("ShaderNodeMapping"); mapping.location = (-900, 0)
    mapping.inputs["Scale"].default_value = (TILING, TILING, 1)
    nt.links.new(coord.outputs["UV"], mapping.inputs["Vector"])
    hexnode = None
    if ANTI_TILING == "hex":
        hexnode = nt.nodes.new("ShaderNodeGroup"); hexnode.node_tree = hex_group(); hexnode.location = (-700, 0)
        hexnode.inputs["Hex size"].default_value = HEX_SIZE
        nt.links.new(mapping.outputs["Vector"], hexnode.inputs["UV"])
    y = 900

    def tex(key, colour, label):
        """The map's colour socket: one Image Texture, or three blended ones with hex tiling."""
        nonlocal y
        if hexnode is not None:
            sock = hex_sample(nt, hexnode, image(key, colour), label, -400, y); y -= 820
            return sock
        node = nt.nodes.new("ShaderNodeTexImage"); node.location = (-400, y); y -= 280
        node.image = image(key, colour); node.label = label
        nt.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
        return node.outputs["Color"]

    if "basecolor" in FILES:
        col = tex("basecolor", True, "Base colour")
        if ANTI_TILING in ("hex", "macro"):
            col = macro_variation(nt, col, mapping.outputs["Vector"], MACRO_STRENGTH, 300, 600)
        nt.links.new(col, bsdf.inputs["Base Color"])
    if "roughness" in FILES:
        nt.links.new(tex("roughness", False, "Roughness"), bsdf.inputs["Roughness"])
    if "metallic" in FILES:
        nt.links.new(tex("metallic", False, "Metallic"), bsdf.inputs["Metallic"])
    if "normal_gl" in FILES:
        nmap = nt.nodes.new("ShaderNodeNormalMap"); nmap.location = (700, -300)
        nt.links.new(tex("normal_gl", False, "Normal (OpenGL)"), nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    if "height" in FILES:
        disp = nt.nodes.new("ShaderNodeDisplacement"); disp.location = (1000, -500)
        disp.inputs["Midlevel"].default_value = 0.5
        disp.inputs["Scale"].default_value = DISPLACEMENT
        nt.links.new(tex("height", False, "Height"), disp.inputs["Height"])
        nt.links.new(disp.outputs["Displacement"], out.inputs["Displacement"])
        try:
            mat.displacement_method = "BOTH"
        except (AttributeError, TypeError):
            pass
    if "ao" in FILES:
        node = nt.nodes.new("ShaderNodeTexImage"); node.location = (-400, y)
        node.image = image("ao", False); node.label = "Ambient occlusion (for baking or glTF export)"
    return mat


mat = build()
for obj in bpy.context.selected_objects:
    if obj.type == "MESH":
        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)
print("Atelier: material", mat.name, "ready")
'''


def readme(name: str, rec: dict[str, Any], files: dict[str, str], targets: list[str]) -> str:
    o = rec.get("options") or {}
    tile = rec.get("tile")
    lines = [f"# {name}", "", f"PBR material made by Atelier {__version__} with Comfy Tatami (Comfy Org, Apache-2.0), "
             f"{rec.get('width')}×{rec.get('height')} px, {'tiles seamlessly' if tile else 'not tiling (UV atlas or picture)'}.",
             "", "Comfy Tatami makes base colour (lighting removed), normal, height, roughness and ambient occlusion. "
             "It has no metalness: " + ({"none": "this material is set to non-metal everywhere.",
                                         "all": "this material is set to metal everywhere.",
                                         "mask": "metal comes from the mask chosen in Atelier."}.get(o.get("metal", "none"), "")),
             "", "## maps/ (any engine)", "",
             "| File | What | Colour space |", "|---|---|---|"]
    desc = {"basecolor": ("Base colour / albedo", "sRGB"), "normal_gl": ("Normal, OpenGL (green up): Unity, Blender, glTF", "Linear"),
            "normal_dx": ("Normal, DirectX (green down): Unreal, Substance's DirectX mode", "Linear"),
            "height": ("Height, 16-bit, white = high, 50 % grey = midlevel", "Linear"),
            "roughness": ("Roughness, white = rough", "Linear"), "ao": ("Ambient occlusion, white = open", "Linear"),
            "metallic": ("Metalness, white = metal", "Linear")}
    for k, (what, cs) in desc.items():
        if f"maps/{k}" in files:
            lines.append(f"| `{Path(files[f'maps/{k}']).name}` | {what} | {cs} |")
    lines.append("")
    if "unity" in targets or "urp" in targets:
        lines += ["## Unity (Built-in / VRChat avatars, and URP)", "",
                  f"Copy `{'unity_builtin' if 'unity' in targets else 'unity_urp'}/` into your project's Assets "
                  "folder; the `.meta` files already set each texture's import settings and the `.mat` is wired up "
                  "(Standard for Built-in, Lit for URP). Or use **Export to Unity project** in Atelier.", "",
                  "- `albedo`: sRGB on. `normal`: Texture Type Normal map. `metallic_smoothness`: sRGB off; "
                  "R = metallic, A = smoothness (1 − roughness), the Standard / URP Lit layout.",
                  "- `occlusion` and `height`: sRGB off. Height drives parallax (Height Map slot, start at 0.02).",
                  "- Poiyomi and lilToon: albedo in the main texture, normal in Normal Map; for metal and gloss use "
                  "`maps/metallic.png` and `maps/roughness.png` (invert roughness where the shader asks for smoothness).",
                  "- Crunch compression off for the normal map; BC5 or BC7 keeps it clean.", ""]
    if "poiyomi" in targets or "liltoon" in targets:
        lines += ["## Poiyomi Toon and lilToon (VRChat avatars)", "",
                  "`unity_poiyomi/` and `unity_liltoon/` each have a ready `.mat` with the maps in place; copy the folder "
                  "into a project that has the shader installed (Poiyomi 9 or 10, lilToon 1.x), or use **Export to Unity "
                  "project** in Atelier.", "",
                  "- Poiyomi: albedo in Main Texture, normal in Normal Map, Reflections & Specular on with the packed map "
                  "(R metallic, G smoothness, B reflection mask, A specular mask), AO in R of Light Data's AO Maps. "
                  "Tiling materials with hex anti-tiling use Poiyomi's own Hextile stochastic sampling. Lock the "
                  "material before uploading, as usual.",
                  "- lilToon: albedo in Main Color, Normal Map on, Reflection on with the smoothness and metallic maps, "
                  "AO in the shadow's AO map (Shadow on).", ""]
    if "hdrp" in targets:
        lines += ["## Unity HDRP", "", "`unity_hdrp/maskmap`: R metallic, G AO, B detail mask (white), A smoothness. "
                  "sRGB off. Normal: Texture Type Normal map. Height (16-bit) goes in the Height Map slot.", ""]
    if "unreal" in targets:
        lines += ["## Unreal Engine", "", "`unreal/ORM`: R occlusion, G roughness, B metallic; turn sRGB off and use "
                  "Compression Settings *Masks*. `Normal` is DirectX, as Unreal expects (no flip).", ""]
    if "blender" in targets:
        lines += ["## Blender", "", "Open `maps/make_blender_material.py` in Blender's Scripting tab and press Run "
                  "Script: it builds the material (Principled BSDF, OpenGL normal, height as displacement) and gives "
                  "it to the selected objects. Or press **Open in Blender** in Atelier.", ""]
    if "gltf" in targets:
        lines += ["## glTF, three.js, Godot", "", "`gltf/occlusionRoughnessMetallic`: R occlusion, G roughness, "
                  "B metallic (glTF's metallicRoughness and occlusion textures can share it). Normal is OpenGL.", ""]
    lines += ["## Settings", "", "```json", json.dumps({k: rec.get(k) for k in ("source_name", "maps", "work_size", "tile",
                                                                              "options", "seed")}, indent=1), "```", ""]
    return "\n".join(lines)


# ============================================================================================ service
class MaterialStudio:
    def __init__(self, app: "App") -> None:
        self.app = app
        self.script = app.paths.package / "tools" / "materialworker.py"
        self.python_override: str | None = None
        self.db_file = app.paths.data / "materials.json"
        self._lock = threading.RLock()
        self._tool_lock = threading.Lock()
        self._files: dict[str, Path] = {}
        self.sources: dict[str, dict[str, Any]] = {}
        self.runs: dict[str, dict[str, Any]] = {}          # job id -> what it is for
        self.items: list[dict[str, Any]] = [i for i in (read_json(self.db_file, []) or []) if isinstance(i, dict)]
        for i in self.items:                                 # a restart while a job ran: it won't come back
            if i.get("state") in STATE_ACTIVE:
                i["state"], i["message"] = "error", "Atelier restarted before this material was finished. Run it again."

    # -- helpers -----------------------------------------------------------------------------------------
    def _python(self) -> str:
        if self.python_override:
            return self.python_override
        py = self.app.comfy_paths().python
        if not py or not Path(py).exists():
            raise MaterialError("Atelier can't find ComfyUI's Python, which the Materials page uses for the image work.",
                                "setup")
        return str(py)

    def worker(self, cmd: str, payload: dict[str, Any], timeout: float = 900) -> dict[str, Any]:
        try:
            r = winutil.run_quiet([self._python(), "-I", str(self.script), cmd], timeout=timeout,
                                  input=json.dumps(payload), env=winutil.clean_env())
        except OSError as exc:
            raise MaterialError(f"The materials helper couldn't start ({exc}).", "setup") from exc
        except Exception as exc:  # subprocess.TimeoutExpired
            raise MaterialError(f"The materials helper took too long ({cmd}).") from exc
        lines = [line for line in (r.stdout or "").splitlines() if line.strip()]
        try:
            out = json.loads(lines[-1]) if lines else {}
        except ValueError:
            out = {}
        if not out:
            log.warning("materials helper %s failed: %s", cmd, (r.stderr or r.stdout or "")[-1500:])
            raise MaterialError("The materials helper stopped unexpectedly (details in logs\\atelier.log).")
        if not out.get("ok"):
            raise MaterialError(out.get("error") or "The materials helper failed.", "setup" if out.get("fatal") else "materials")
        return out

    def token(self, path: Path) -> str:
        t = hashlib.sha1(str(path).encode()).hexdigest()[:20]
        self._files[t] = Path(path)
        return t

    def file_for(self, token: str) -> Path:
        path = self._files.get(token)
        if path is None:
            for i in self.items:          # tokens of saved materials survive a restart
                self._public(i)
            path = self._files.get(token)
        if path is None or not path.exists():
            raise FileNotFoundError(token)
        return path

    def _save_db(self) -> None:
        with self._lock:
            write_json_atomic(self.db_file, self.items[:500])

    def _item(self, mid: str) -> dict[str, Any]:
        for i in self.items:
            if i.get("id") == mid:
                return i
        raise MaterialError("That material isn't there any more.", "missing")

    def _online(self) -> None:
        if not self.app.monitor.online and not self.app.comfy.ping():
            raise MaterialError("ComfyUI isn't running yet. Start it from the status menu.", "comfy_offline")

    def _have(self) -> dict[str, set[str]]:
        kinds = {f.kind for f in FILES.values()}
        return {k: {e.path.name for e in self.app.library.entries(k)} for k in kinds}

    def output_root(self) -> Path:
        custom = (getattr(self.app.settings.current, "materials_folder", "") or "").strip()
        if custom:
            return Path(os.path.expandvars(os.path.expanduser(custom)))
        return self.app.comfy_paths().output / "atelier" / "materials"

    # -- status and downloads ----------------------------------------------------------------------------
    def engines(self) -> dict[str, Any]:
        have = self._have()
        active = {d.get("filename") for d in self.app.downloads.list()
                  if d.get("state") in ("queued", "downloading", "verifying")}
        online = self.app.monitor.online
        out = {}
        for key, grp in GROUPS.items():
            missing = [k for k in grp["files"] if FILES[k].name not in have.get(FILES[k].kind, set())]
            nodes = None
            if online:
                try:
                    found = self.app.monitor.has_nodes(list(grp["nodes"]))
                    nodes = all(found.values())
                except Exception:
                    nodes = None
            out[key] = {"label": grp["label"], "blurb": grp["blurb"], "licence": grp["licence"], "ready": not missing,
                        "size": sum(FILES[k].size for k in missing),
                        "total": sum(FILES[k].size for k in grp["files"]),
                        "missing": [{"file": FILES[k].name, "size": FILES[k].size, "kind": FILES[k].kind} for k in missing],
                        "downloading": [FILES[k].name for k in grp["files"] if FILES[k].name in active],
                        "nodes": nodes}
        return out

    def status(self) -> dict[str, Any]:
        with self._lock:
            items = [self._public(i) for i in self.items[:60]]
        return {"engines": self.engines(), "comfy_online": self.app.monitor.online, "items": items,
                "maps": MAP_LABELS, "targets": TARGETS, "work_sizes": WORK_SIZES, "texture_sizes": TEXTURE_SIZES,
                "options": DEFAULT_OPTIONS, "prompt_hint": TEXTURE_PROMPT_HINT, "heal_prompt": HEAL_PROMPT,
                "folder": str(self.output_root()), "blender": bool(self.find_blender()),
                "comfy_version": self._comfy_version()}

    def _comfy_version(self) -> str | None:
        try:
            return (getattr(self.app.monitor, "system", None) or {}).get("system", {}).get("comfyui_version")
        except Exception:
            return None

    def download(self, group: str) -> list[dict[str, Any]]:
        grp = GROUPS.get(group)
        if not grp:
            raise MaterialError("Unknown download")
        have = self._have()
        jobs = []
        for k in grp["files"]:
            f = FILES[k]
            if f.name in have.get(f.kind, set()):
                continue
            job = self.app.downloads.enqueue_url(f.url, kind=f.kind, filename=f.name, label=f.name,
                                                 expected_size=f.size, trusted=True, source="huggingface")
            jobs.append(job.public())
        return jobs

    def _need(self, group: str) -> None:
        st = self.engines()[group]
        if not st["ready"]:
            raise MaterialError(f"Download {st['label']} first (the Models panel on this page).", "setup")
        if st["nodes"] is False:
            raise MaterialError(f"Your ComfyUI is too old for {st['label']}: it needs ComfyUI 0.49 or newer. "
                                "Update ComfyUI (System → Health check).", "setup")
        self._online()

    # -- sources -----------------------------------------------------------------------------------------
    def _resolve(self, body: dict[str, Any]) -> Path:
        raw = str(body.get("path") or "").strip().strip('"')
        if body.get("upload"):
            rel = str(body["upload"]).replace("\\", "/").lstrip("/")
            if ".." in rel.split("/"):
                raise MaterialError("That upload name isn't valid.", "invalid")
            path = self.app.comfy_paths().input / rel
        elif body.get("gallery"):
            rel = str(body["gallery"]).replace("\\", "/").lstrip("/")
            if ".." in rel.split("/"):
                raise MaterialError("That Gallery path isn't valid.", "invalid")
            path = self.app.comfy_paths().output / rel
        elif raw:
            path = Path(os.path.expandvars(os.path.expanduser(raw)))
        else:
            raise MaterialError("Choose a picture: a flat, top-down photo or render of a surface.", "invalid")
        if path.suffix.lower() not in SOURCE_EXTS:
            raise MaterialError("Use a PNG, JPEG, WebP, TGA or TIFF picture.", "invalid")
        if not path.is_file():
            raise MaterialError(f"Atelier can't find {path}.", "invalid")
        return path

    def _work(self) -> Path:
        return self.app.paths.data / "materials_work"

    def open(self, body: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve(body)
        st = path.stat()
        key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
        with self._lock:
            if key in self.sources:
                return self.sources[key]
        prev = self._work() / key / "preview.png"
        info = self.worker("inspect", {"src": str(path), "preview": str(prev)}, timeout=300)
        src = {"key": key, "path": str(path), "name": path.name, "width": info["width"], "height": info["height"],
               "alpha": info["alpha"], "cover": info["cover"], "seam_score": info["seam_score"], "tiles": info["tiles"],
               "preview": self.token(prev), "atlas": bool(info["alpha"] or body.get("atlas"))}
        with self._lock:
            self.sources[key] = src
        return src

    def source(self, key: str) -> dict[str, Any]:
        with self._lock:
            src = self.sources.get(key)
        if not src:
            raise MaterialError("Open the picture again (Atelier restarted).", "invalid")
        return src

    # -- submit --------------------------------------------------------------------------------------------
    def _submit(self, graph: dict[str, Any], stages: list, *, title: str, run: dict[str, Any]) -> Job:
        try:
            result = self.app.comfy.submit(graph, client_id=self.app.monitor.client_id)
        except ComfyError as exc:
            raise MaterialError(exc.message, "comfy_error") from exc
        job = Job(id=result["prompt_id"], created=time.time(), title=title,
                  summary={"material": run, "mode": "material", "batch": 1}, stages=stages, batch_id=run.get("id"))
        with self._lock:
            self.runs[job.id] = run
        self.app.jobs.add(job)
        return job

    def _comfy_name(self, path: Path) -> str:
        """Copy a picture into ComfyUI's input folder (``atelier/materials/...``) and return its input name."""
        inp = self.app.comfy_paths().input
        try:
            return path.resolve().relative_to(inp.resolve()).as_posix()
        except ValueError:
            pass
        digest = hashlib.sha1(f"{path}|{path.stat().st_mtime_ns}".encode()).hexdigest()[:10]
        dst = inp / "atelier" / "materials" / f"{path.stem[:40]}-{digest}{path.suffix.lower()}"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
        return dst.relative_to(inp).as_posix()

    # -- text to texture -------------------------------------------------------------------------------------
    def start_texture(self, body: dict[str, Any]) -> dict[str, Any]:
        self._need("zimage")
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise MaterialError("Describe the surface first (for example: weathered oak planks with knots).", "invalid")
        if len(prompt) < 120 and "top-down" not in prompt.lower() and body.get("wrap", True):
            prompt = TEXTURE_PROMPT_HINT.format(subject=prompt.rstrip("."))
        size = int(body.get("size") or 2048)
        if size not in TEXTURE_SIZES:
            size = 2048
        count = int(clamp(body.get("count", 1), 1, 4, 1, int))
        seed = self._seed(body.get("seed"))
        tile = body.get("tile", True) is not False
        rid = uuid.uuid4().hex[:10]
        graph, stages = build_texture(prompt=prompt, size=size, seed=seed, count=count, tile=tile,
                                      prefix=f"atelier/material_textures/{rid}")
        run = {"id": rid, "kind": "texture", "prompt": prompt, "seed": seed, "size": size, "tile": tile,
               "then": body.get("then") if isinstance(body.get("then"), dict) else None}
        job = self._submit(graph, stages, title="Painting a texture", run=run)
        return {"job": job.id, "run": rid, "seed": seed, "prompt": prompt}

    @staticmethod
    def _seed(raw: Any) -> int:
        try:
            s = int(raw)
            if s >= 0:
                return s % (2**48)
        except (TypeError, ValueError):
            pass
        return int.from_bytes(os.urandom(6), "big")

    # -- make it tile ------------------------------------------------------------------------------------------
    def start_heal(self, body: dict[str, Any]) -> dict[str, Any]:
        self._need("zimage")
        src = self.source(str(body.get("source") or ""))
        if src.get("atlas"):
            raise MaterialError("This picture has transparent parts (a UV atlas). Make it tile only works on whole "
                                "textures.", "invalid")
        rid = uuid.uuid4().hex[:10]
        inp = self.app.comfy_paths().input / "atelier" / "materials" / f"heal-{rid}.png"
        mask = inp.with_name(f"heal-{rid}-mask.png")
        size = int(body.get("size") or 0)
        info = self.worker("heal", {"src": src["path"], "out": str(inp), "mask_out": str(mask),
                                    "size": size if size in WORK_SIZES else 0,
                                    "band": clamp(body.get("band", 0.12), 0.04, 0.3, 0.12)}, timeout=600)
        prompt = str(body.get("prompt") or "").strip() or HEAL_PROMPT
        seed = self._seed(body.get("seed"))
        denoise = round(clamp(body.get("denoise", 0.6), 0.2, 1.0, 0.6), 2)
        graph, stages = build_heal(image=f"atelier/materials/{inp.name}", mask=f"atelier/materials/{mask.name}",
                                   prompt=prompt, seed=seed, denoise=denoise, prefix=f"atelier/material_textures/tiled_{rid}")
        run = {"id": rid, "kind": "heal", "source": src["key"], "source_name": src["name"], "seed": seed,
               "score_before": info.get("score_before")}
        job = self._submit(graph, stages, title="Making a texture tile", run=run)
        return {"job": job.id, "run": rid}

    # -- variations ----------------------------------------------------------------------------------------------
    def start_variations(self, body: dict[str, Any]) -> dict[str, Any]:
        """Repaint a finished material's picture a few times and make each into a material of its own, to mix."""
        self._need("zimage")
        self._need("tatami")
        rec = self._item(str(body.get("id") or ""))
        if rec.get("state") != "done":
            raise MaterialError("This material isn't finished yet.", "invalid")
        if rec.get("atlas"):
            raise MaterialError("Variations are for tiling textures, not UV atlases.", "invalid")
        src_path = rec.get("source_copy") or rec["source"]
        if not Path(src_path).is_file():
            raise MaterialError("The material's source picture is gone.", "invalid")
        count = int(clamp(body.get("count", 2), 1, 4, 2, int))
        denoise = round(clamp(body.get("strength", 0.5), 0.2, 0.9, 0.5), 2)
        seed = self._seed(body.get("seed"))
        rid = uuid.uuid4().hex[:10]
        inp = self.app.comfy_paths().input / "atelier" / "materials" / f"vary-{rid}.png"
        size = rec.get("work_size") or 0
        self.worker("prepare", {"src": src_path, "out": str(inp), "size": min(int(size), 2048) if size else 2048},
                    timeout=600)
        subject = rec.get("prompt") or rec["name"].replace("_", " ")
        prompt = subject if len(subject) >= 120 else TEXTURE_PROMPT_HINT.format(subject=subject.rstrip("."))
        graph, stages = build_variations(image=f"atelier/materials/{inp.name}", prompt=prompt, seed=seed, count=count,
                                         denoise=denoise, tile=bool(rec.get("tile", True)),
                                         prefix=f"atelier/material_textures/var_{rid}")
        run = {"id": rid, "kind": "variations", "parent": rec["id"], "seed": seed, "count": count}
        job = self._submit(graph, stages, title=f"Variations of {rec['name']}", run=run)
        return {"job": job.id, "run": rid, "seed": seed}

    def _variations_done(self, run: dict[str, Any], job: Job) -> None:
        if job.state != "done":
            raise MaterialError(job.error or "The variations weren't painted.")
        parent = self._item(run["parent"])
        siblings = {i["name"] for i in self.items}
        made = []
        letters = "bcdefghijklmnopqrstuvwxyz"
        for p in self._outputs(job):
            src = self.open({"path": str(p)})
            tags = itertools.chain(letters, (str(n) for n in itertools.count(2)))
            name = next(f"{parent['name']}_{c}" for c in tags if f"{parent['name']}_{c}" not in siblings)
            siblings.add(name)
            opts = {**parent["options"], "mix_with": None}
            rec = self._start_material(src, {"maps": parent["maps"], "tile": parent.get("tile", True), "name": name,
                                             "targets": parent["targets"], "options": opts,
                                             "work_size": parent.get("work_size"), "prompt": parent.get("prompt"),
                                             "variant_of": parent["id"]})
            made.append(rec["name"])
        self.app.gallery.invalidate()
        self.app.bus.publish("toast", {"message": f"Making {len(made)} variation material(s): {', '.join(made)}",
                                       "level": "info"})

    # -- picture to material -----------------------------------------------------------------------------------
    def start_material(self, body: dict[str, Any]) -> dict[str, Any]:
        self._need("tatami")
        src = self.source(str(body.get("source") or ""))
        return self._start_material(src, body)

    def _start_material(self, src: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        maps = [m for m in MAPS if m in (body.get("maps") or list(MAPS))]
        if not maps:
            raise MaterialError("Tick at least one map.", "invalid")
        atlas = bool(src.get("atlas"))
        tile = bool(body.get("tile", src.get("tiles"))) and not atlas
        size = int(body.get("work_size") or 0)
        if size not in WORK_SIZES:
            size = 0
        if not size:
            size = min(2048, max(src["width"], src["height"]))
        mid = uuid.uuid4().hex[:10]
        name = sanitize_filename(str(body.get("name") or "").strip() or Path(src["name"]).stem)[:60] or "material"
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "material"
        inp_dir = self.app.comfy_paths().input / "atelier" / "materials"
        inp = inp_dir / f"tatami-{mid}.png"
        island = inp_dir / f"tatami-{mid}-islands.png"
        info = self.worker("prepare", {"src": src["path"], "out": str(inp), "size": size,
                                       "mask_out": str(island) if atlas else None}, timeout=600)
        out_size = [src["width"], src["height"]] if body.get("keep_size", atlas) else [info["width"], info["height"]]
        targets = [t for t in (body.get("targets") or ["unity", "blender"]) if t in TARGETS] or ["unity"]
        options = self._options(body.get("options"))
        rec = {"id": mid, "name": name, "source": src["path"], "source_name": src["name"], "created": time.time(),
               "state": "running", "message": "", "maps": maps, "tile": tile, "atlas": atlas, "work_size": size,
               "width": out_size[0], "height": out_size[1], "work": [info["width"], info["height"]],
               "targets": targets, "options": options, "island_mask": str(island) if atlas else None,
               "input": str(inp), "raw": {}, "folder": None, "files": {}, "previews": {}, "metal_mask": None,
               "prompt": str(body.get("prompt") or "")[:600] or None, "variant_of": body.get("variant_of")}
        graph, stages = build_tatami(image=f"atelier/materials/{inp.name}", maps=maps, tile=tile,
                                     prefix=f"atelier/materials_raw/{mid}")
        run = {"id": mid, "kind": "material"}
        with self._lock:
            self.items.insert(0, rec)
        self._save_db()
        try:
            job = self._submit(graph, stages, title=f"Material: {name}", run=run)
        except MaterialError as exc:
            rec["state"], rec["message"] = "error", exc.message
            self._save_db()
            raise
        rec["job"] = job.id
        self._publish(rec)
        return self._public(rec)

    def _options(self, raw: Any) -> dict[str, Any]:
        o = dict(DEFAULT_OPTIONS)
        raw = raw if isinstance(raw, dict) else {}
        num = {"normal_strength": (0, 4), "height_contrast": (0, 4), "rough_contrast": (0, 4), "rough_offset": (-1, 1),
               "ao_strength": (0, 3), "metal_value": (0, 1), "metal_polish": (0, 1), "metal_soften": (0, 8),
               "base_saturation": (0, 2), "base_brightness": (0.2, 2), "wear_dirt": (0, 1), "wear_edges": (0, 1),
               "wear_stains": (0, 1), "wear_moss": (0, 1), "wear_scale": (0, 1)}
        for k, (lo, hi) in num.items():
            if k in raw:
                o[k] = round(clamp(raw[k], lo, hi, DEFAULT_OPTIONS[k]), 3)
        if raw.get("metal") in ("none", "all", "mask"):
            o["metal"] = raw["metal"]
        if "wear_seed" in raw:
            o["wear_seed"] = int(clamp(raw["wear_seed"], 0, 2**31 - 1, 7, int))
        col = raw.get("wear_dirt_color")
        if isinstance(col, str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", col.strip()):
            h = col.strip().lstrip("#")
            col = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        if isinstance(col, list) and len(col) == 3:
            o["wear_dirt_color"] = [round(clamp(c, 0, 1, 0.2), 3) for c in col]
        if raw.get("anti_tiling") in ("auto", "hex", "macro", "off"):
            o["anti_tiling"] = raw["anti_tiling"]
        if "mix_with" in raw:
            o["mix_with"] = str(raw["mix_with"])[:16] if raw["mix_with"] else None
        if raw.get("base_from") in ("tatami", "source"):
            o["base_from"] = raw["base_from"]
        for k in ("pad", "keep_alpha"):
            if k in raw:
                o[k] = bool(raw[k])
        return o

    # -- job events ---------------------------------------------------------------------------------------------
    def on_job(self, job: Job) -> None:
        with self._lock:
            run = self.runs.pop(job.id, None) or (job.summary or {}).get("material")
        if not run:
            return
        kind = run.get("kind")
        try:
            if kind == "material":
                self._material_done(run["id"], job)
            elif kind == "texture":
                self._texture_done(run, job)
            elif kind == "heal":
                self._heal_done(run, job)
            elif kind == "variations":
                self._variations_done(run, job)
        except MaterialError as exc:
            self._fail(run, exc.message)
        except Exception as exc:  # noqa: BLE001
            log.exception("Material job %s", job.id)
            self._fail(run, str(exc))

    def _fail(self, run: dict[str, Any], message: str) -> None:
        if run.get("kind") == "material":
            try:
                rec = self._item(run["id"])
            except MaterialError:
                return
            rec["state"], rec["message"] = "error", message
            self._save_db()
            self._publish(rec)
        else:
            self.app.bus.publish("materials", {"run": run, "state": "error", "message": message})

    def _outputs(self, job: Job) -> list[Path]:
        root = self.app.comfy_paths().output
        return [root / (o.get("subfolder") or "") / (o.get("filename") or "") for o in job.outputs if o.get("filename")]

    def _texture_done(self, run: dict[str, Any], job: Job) -> None:
        if job.state != "done":
            raise MaterialError(job.error or "The texture wasn't painted.")
        pics = []
        for p in self._outputs(job):
            src = self.open({"path": str(p)})
            pics.append(src)
        self.app.gallery.invalidate()
        self.app.bus.publish("materials", {"run": run, "state": "done", "sources": pics})
        then = run.get("then")
        if then and pics:
            try:
                rec = self._start_material(pics[0], {**then, "tile": run.get("tile", True), "prompt": run.get("prompt")})
                self.app.bus.publish("toast", {"message": f"Texture painted; making the material {rec['name']}…",
                                               "level": "info"})
            except MaterialError as exc:
                self.app.bus.publish("toast", {"message": exc.message, "level": "error"})

    def _heal_done(self, run: dict[str, Any], job: Job) -> None:
        if job.state != "done":
            raise MaterialError(job.error or "The seams weren't mended.")
        outs = self._outputs(job)
        if not outs:
            raise MaterialError("ComfyUI returned no picture.")
        src = self.open({"path": str(outs[0])})
        src["tiles"] = True
        self.app.gallery.invalidate()
        self.app.bus.publish("materials", {"run": run, "state": "done", "sources": [src],
                                           "score_before": run.get("score_before"), "score_after": src.get("seam_score")})

    def _material_done(self, mid: str, job: Job) -> None:
        rec = self._item(mid)
        if job.state != "done":
            rec["state"] = "error"
            rec["message"] = job.error or ("Cancelled" if job.state == "interrupted" else "ComfyUI couldn't make the maps.")
            self._save_db()
            self._publish(rec)
            return
        raw: dict[str, str] = {}
        for p in self._outputs(job):
            for m in MAPS:
                if p.name.startswith(f"{m}_"):
                    raw[m] = str(p)
        if not raw:
            raise MaterialError("ComfyUI returned no maps.")
        rec["state"] = "finishing"
        self._publish(rec)
        folder = self._new_folder(rec["name"])
        raw_dir = folder / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        kept = {}
        for m, p in raw.items():
            dst = raw_dir / f"tatami_{m}.png"
            shutil.copy2(p, dst)
            kept[m] = str(dst)
        shutil.rmtree(Path(next(iter(raw.values()))).parent, ignore_errors=True)
        src_copy = folder / f"source{Path(rec['source']).suffix.lower()}"
        try:
            shutil.copy2(rec["source"], src_copy)
            rec["source_copy"] = str(src_copy)
        except OSError:
            rec["source_copy"] = None
        rec.update(raw=kept, folder=str(folder))
        self._finish(rec)
        rec["state"] = "done"
        rec["finished"] = time.time()
        self._save_db()
        self._publish(rec)
        self.app.bus.publish("toast", {"message": f"Material {rec['name']} is ready", "level": "success"})
        self._link_variation(rec)

    def _link_variation(self, rec: dict[str, Any]) -> None:
        """The first finished variation becomes the one its material mixes with, so the anti-tiling .mat uses it."""
        pid = rec.get("variant_of")
        if not pid:
            return
        try:
            parent = self._item(pid)
        except MaterialError:
            return
        if parent.get("state") == "done" and not (parent.get("options") or {}).get("mix_with"):
            try:
                self.export({"id": pid, "options": {"mix_with": rec["id"]}})
            except MaterialError:
                log.warning("Couldn't link variation %s to %s", rec["id"], pid)

    def _new_folder(self, name: str) -> Path:
        root = self.output_root()
        root.mkdir(parents=True, exist_ok=True)
        n = 1
        while True:
            d = root / f"{name}_v{n:02d}"
            try:
                d.mkdir()
                return d
            except FileExistsError:
                n += 1

    def _finish(self, rec: dict[str, Any]) -> None:
        """Turn the raw maps into the deliverables (again, after a settings change)."""
        folder = Path(rec["folder"])
        for sub in ("maps", "unity_builtin", "unity_urp", "unity_hdrp", "unity_poiyomi", "unity_liltoon", "unreal", "gltf",
                    ".preview"):
            shutil.rmtree(folder / sub, ignore_errors=True)
        o = rec["options"]
        base_from = rec.get("source_copy") if o.get("base_from") == "source" else None
        if base_from is None and "basecolor" not in rec["raw"] and rec.get("source_copy"):
            base_from = rec["source_copy"]          # no AI base colour asked for: use the picture
        res = self.worker("finish", {"raw": rec["raw"], "out_dir": str(folder), "stem": rec["name"],
                                     "size": [rec["width"], rec["height"]], "options": o, "targets": rec["targets"],
                                     "island_mask": rec.get("island_mask") if rec.get("atlas") else None,
                                     "metal_mask": rec.get("metal_mask"), "basecolor_from": base_from, "tile": bool(rec.get("tile")),
                                     "preview_dir": str(folder / ".preview")}, timeout=1800)
        files = res["files"]
        self._write_extras(rec, folder, files)
        rec["files"] = files
        rec["previews"] = res["previews"]
        rec["stats"] = res.get("stats") or {}

    def anti_tiling_mode(self, rec: dict[str, Any]) -> str:
        if not rec.get("tile") or rec.get("atlas"):
            return "off"
        mode = (rec.get("options") or {}).get("anti_tiling", "auto")
        return auto_mode(rec.get("name"), rec.get("prompt"), rec.get("source_name")) if mode == "auto" else mode

    def _mix_partner(self, rec: dict[str, Any]) -> dict[str, Any] | None:
        oid = (rec.get("options") or {}).get("mix_with")
        if not oid or oid == rec["id"]:
            return None
        other = next((i for i in self.items if i["id"] == oid), None)
        if not other or other.get("state") != "done" or "unity" not in (other.get("targets") or []):
            return None
        return other

    def _write_extras(self, rec: dict[str, Any], folder: Path, files: dict[str, str]) -> None:
        name = rec["name"]
        anti = self.anti_tiling_mode(rec)
        alpha = bool(rec.get("atlas") and rec["options"].get("keep_alpha", True))
        for t, sub in (("unity", "unity_builtin"), ("urp", "unity_urp"), ("hdrp", "unity_hdrp"),
                       ("poiyomi", "unity_poiyomi"), ("liltoon", "unity_liltoon")):
            if t not in rec["targets"]:
                continue
            guids = {}
            for key, path in files.items():
                if not key.startswith(f"{t}/"):
                    continue
                slot = key.split("/", 1)[1]
                guid = new_guid(f"{rec['id']}|{t}|{slot}")
                guids[slot] = guid
                normal = slot == "normal"
                srgb = slot in ("albedo", "basecolor")
                Path(path + ".meta").write_text(unity_texture_meta(
                    guid, normal=normal, srgb=srgb, alpha=srgb and alpha,
                    max_size=_unity_size(max(rec["width"], rec["height"]))),
                    encoding="utf-8")
            if t in ("poiyomi", "liltoon"):
                mat = folder / sub / f"{name}_{t}.mat"
                mat.write_text(toon_material(f"{name}_{t}", t, guids, hextile=anti == "hex", alpha=alpha), encoding="utf-8")
                (folder / sub / f"{name}_{t}.mat.meta").write_text(
                    f"fileFormatVersion: 2\nguid: {new_guid(rec['id'] + '|' + t + '|mat')}\nNativeFormatImporter:\n"
                    "  externalObjects: {}\n  mainObjectFileID: 2100000\n  userData: \n  assetBundleName: \n"
                    "  assetBundleVariant: \n", encoding="utf-8")
                files[f"{t}/material"] = str(mat)
            if t in ("unity", "urp"):
                mat = folder / sub / f"{name}.mat"
                mat.write_text(unity_material(name, t, guids, parallax=0.02 if "height" in guids and not rec.get("atlas") else 0,
                                              alpha=alpha), encoding="utf-8")
                (folder / sub / f"{name}.mat.meta").write_text(
                    f"fileFormatVersion: 2\nguid: {new_guid(rec['id'] + '|' + t + '|mat')}\nNativeFormatImporter:\n"
                    "  externalObjects: {}\n  mainObjectFileID: 2100000\n  userData: \n  assetBundleName: \n"
                    "  assetBundleVariant: \n", encoding="utf-8")
                files[f"{t}/material"] = str(mat)
                if t == "unity" and anti != "off":
                    sh_dir = folder / sub / "Shaders"
                    sh_dir.mkdir(exist_ok=True)
                    (sh_dir / SHADER_FILE).write_text(UNITY_SHADER, encoding="utf-8")
                    (sh_dir / (SHADER_FILE + ".meta")).write_text(SHADER_META, encoding="utf-8")
                    (sh_dir.with_name("Shaders.meta")).write_text(
                        f"fileFormatVersion: 2\nguid: {new_guid(rec['id'] + '|shaders-folder')}\nfolderAsset: yes\n"
                        "DefaultImporter:\n  externalObjects: {}\n  userData: \n  assetBundleName: \n"
                        "  assetBundleVariant: \n", encoding="utf-8")
                    other = self._mix_partner(rec)
                    var = None
                    if other:
                        var = {slot: new_guid(f"{other['id']}|unity|{slot}") for slot in
                               ("albedo", "normal", "metallic_smoothness", "occlusion")
                               if f"unity/{slot}" in (other.get("files") or {})}
                    amat = folder / sub / f"{name}_antitile.mat"
                    amat.write_text(unity_antitile_material(f"{name}_antitile", guids, mode=anti, variation=var),
                                    encoding="utf-8")
                    (folder / sub / f"{name}_antitile.mat.meta").write_text(
                        f"fileFormatVersion: 2\nguid: {new_guid(rec['id'] + '|unity|antitile-mat')}\nNativeFormatImporter:\n"
                        "  externalObjects: {}\n  mainObjectFileID: 2100000\n  userData: \n  assetBundleName: \n"
                        "  assetBundleVariant: \n", encoding="utf-8")
                    files["unity/antitile_material"] = str(amat)
                    files["unity/antitile_shader"] = str(sh_dir / SHADER_FILE)
        if "blender" in rec["targets"]:
            maps = {k.split("/", 1)[1]: v for k, v in files.items() if k.startswith("maps/")}
            script = folder / "maps" / "make_blender_material.py"
            maps.pop("grime", None)
            script.write_text(blender_script(name, maps, anti_tiling=anti), encoding="utf-8")
            files["blender/script"] = str(script)
        note = folder / "README.md"
        note.write_text(readme(name, rec, files, rec["targets"]), encoding="utf-8")
        files["readme"] = str(note)
        write_json_atomic(folder / "material.json", {
            "app": f"Atelier {__version__}", "model": "Comfy Tatami (Comfy-Org/Comfy-Tatami), Apache-2.0",
            **{k: rec.get(k) for k in ("name", "source", "maps", "tile", "atlas", "work_size", "width", "height", "targets",
                                       "options", "created", "prompt", "variant_of")}, "anti_tiling": anti, "files": {k: Path(v).name for k, v in files.items()}})

    # -- re-export, metal, copy to a project ---------------------------------------------------------------------
    def export(self, body: dict[str, Any]) -> dict[str, Any]:
        rec = self._item(str(body.get("id") or ""))
        if rec.get("state") != "done":
            raise MaterialError("This material isn't finished yet.", "invalid")
        if "options" in body:
            rec["options"] = self._options({**rec["options"], **(body.get("options") or {})})
        if "targets" in body:
            rec["targets"] = [t for t in (body.get("targets") or []) if t in TARGETS] or rec["targets"]
        if body.get("name"):
            new = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(body["name"]))[:60].strip("_")
            if new:
                rec["name"] = new
        if not self._tool_lock.acquire(blocking=False):
            raise MaterialError("Atelier is still saving the last change. Try again in a moment.", "busy")
        try:
            self._finish(rec)
        finally:
            self._tool_lock.release()
        self._save_db()
        self._publish(rec)
        return self._public(rec)

    def metal_mask(self, body: dict[str, Any]) -> dict[str, Any]:
        rec = self._item(str(body.get("id") or ""))
        if rec.get("state") != "done":
            raise MaterialError("This material isn't finished yet.", "invalid")
        folder = Path(rec["folder"])
        pick = rec["files"].get("maps/basecolor") or rec.get("source_copy")
        out = folder / "raw" / "metal_mask.png"
        prev = folder / ".preview" / "metal_pick.png"
        if body.get("clear"):
            out.unlink(missing_ok=True)
            rec["metal_mask"] = None
            rec["options"]["metal"] = "none"
            return self.export({"id": rec["id"]})
        if body.get("path"):
            p = Path(str(body["path"]).strip().strip('"'))
            if not p.is_file() or p.suffix.lower() not in SOURCE_EXTS:
                raise MaterialError("Choose a mask picture (white = metal).", "invalid")
            shutil.copy2(p, out)
            r = {"cover": None}
        else:
            pts = [[float(x), float(y)] for x, y in (body.get("points") or [])][:64]
            r = self.worker("metal", {"src": pick, "points": pts, "tolerance": clamp(body.get("tolerance", 14), 1, 80, 14),
                                      "connected": bool(body.get("connected")), "grow": int(clamp(body.get("grow", 0), -32, 32, 0, int)),
                                      "out": str(out), "preview": str(prev)})
        rec["metal_mask"] = str(out)
        rec["options"]["metal"] = "mask"
        pub = self.export({"id": rec["id"]})
        pub["metal_cover"] = r.get("cover")
        pub["metal_preview"] = self.token(prev) if prev.exists() else None
        return pub

    def copy_to(self, body: dict[str, Any]) -> dict[str, Any]:
        """Copy one engine's files into a project folder (a Unity project's Assets, for example)."""
        rec = self._item(str(body.get("id") or ""))
        target = str(body.get("target") or "unity")
        if target not in TARGETS:
            raise MaterialError("Unknown target.", "invalid")
        dest_root = Path(os.path.expandvars(os.path.expanduser(str(body.get("folder") or "").strip().strip('"'))))
        if not str(dest_root) or not dest_root.is_dir():
            raise MaterialError("Choose a folder that exists, for example your Unity project's Assets folder.", "invalid")
        if (dest_root / "Assets").is_dir() and target in ("unity", "urp", "hdrp", "poiyomi", "liltoon"):
            dest_root = dest_root / "Assets"          # the project folder itself was chosen
        if target not in rec["targets"]:
            rec["targets"].append(target)
            self.export({"id": rec["id"]})
        folder = Path(rec["folder"])
        sub = {"unity": "unity_builtin", "urp": "unity_urp", "hdrp": "unity_hdrp", "unreal": "unreal", "gltf": "gltf",
               "poiyomi": "unity_poiyomi", "liltoon": "unity_liltoon", "blender": "maps"}[target]
        src = folder / sub
        if not src.is_dir():
            raise MaterialError("Those files weren't made. Export again.", "invalid")
        unity_kind = target in ("unity", "urp", "hdrp", "poiyomi", "liltoon")
        label = {"urp": "URP", "hdrp": "HDRP", "poiyomi": "Poiyomi", "liltoon": "lilToon"}.get(target)
        # each Unity flavour in its own folder: their textures share names but not import settings
        dest = (dest_root / "Atelier Materials" / rec["name"] / label if unity_kind and label
                else dest_root / "Atelier Materials" / rec["name"] if unity_kind else dest_root / rec["name"])
        dest.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in src.iterdir():
            if f.is_file():
                shutil.copy2(f, dest / f.name)
                n += 1
        folders = [dest]
        while unity_kind and folders[-1].parent != dest_root and folders[-1].parent.name != "Assets":
            folders.append(folders[-1].parent)
        shader = src / "Shaders" / SHADER_FILE
        if target == "unity" and shader.exists():   # one shared copy of the anti-tiling shader per project
            sh_dir = dest.parent / "Shaders"
            sh_dir.mkdir(exist_ok=True)
            shutil.copy2(shader, sh_dir / SHADER_FILE)
            shutil.copy2(shader.with_name(SHADER_FILE + ".meta"), sh_dir / (SHADER_FILE + ".meta"))
            folders.append(sh_dir)
            n += 1
            other = self._mix_partner(rec)
            if other and not body.get("_partner"):    # the variation it mixes with has to be there too
                try:
                    n += self.copy_to({"id": other["id"], "target": "unity", "folder": str(dest_root), "_partner": True})["files"]
                except MaterialError:
                    pass
        if target in ("unity", "urp", "hdrp", "poiyomi", "liltoon"):     # Unity wants a .meta for every folder it finds, too
            for d in folders:
                meta = d.with_name(d.name + ".meta")
                if not meta.exists():
                    meta.write_text(f"fileFormatVersion: 2\nguid: {new_guid(str(d))}\nfolderAsset: yes\n"
                                    "DefaultImporter:\n  externalObjects: {}\n  userData: \n  assetBundleName: \n"
                                    "  assetBundleVariant: \n", encoding="utf-8")
        return {"folder": str(dest), "files": n}

    # -- Blender -------------------------------------------------------------------------------------------------
    @staticmethod
    def find_blender() -> str | None:
        found = shutil.which("blender")
        if found:
            return found
        roots = [Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation"]
        best = None
        for root in roots:
            try:
                for d in sorted(root.iterdir(), reverse=True):
                    exe = d / "blender.exe"
                    if exe.is_file():
                        best = best or str(exe)
            except OSError:
                continue
        return best

    def open_blender(self, body: dict[str, Any]) -> dict[str, Any]:
        rec = self._item(str(body.get("id") or ""))
        exe = self.find_blender()
        if not exe:
            raise MaterialError("Blender isn't installed where Atelier looks (Program Files\\Blender Foundation).", "setup")
        if "blender" not in rec["targets"]:
            rec["targets"].append("blender")
            self.export({"id": rec["id"]})
        maps = Path(rec["folder"]) / "maps"
        preview = maps / "atelier_preview_scene.py"
        preview.write_text(
            "import bpy, runpy, os\n"
            "bpy.ops.wm.read_homefile(use_empty=True)\n"
            "bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, location=(-1.2, 0, 1))\n"
            "bpy.ops.object.shade_smooth()\n"
            "bpy.ops.mesh.primitive_plane_add(size=2, location=(1.2, 0, 0.0))\n"
            "bpy.ops.object.select_all(action='SELECT')\n"
            "bpy.ops.object.light_add(type='SUN', location=(3, -3, 5)); bpy.context.object.data.energy = 3\n"
            "bpy.ops.object.camera_add(location=(0, -6, 3.2), rotation=(1.13, 0, 0)); bpy.context.scene.camera = bpy.context.object\n"
            "for o in bpy.context.scene.objects: o.select_set(o.type == 'MESH')\n"
            f"runpy.run_path(os.path.join({str(maps)!r}, 'make_blender_material.py'))\n", encoding="utf-8")
        flags = 0x00000008 | 0x00000200 if os.name == "nt" else 0   # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        subprocess.Popen([exe, "--python", str(preview)], cwd=str(maps), env=winutil.clean_env(),
                         creationflags=flags, close_fds=True)
        return {"ok": True}

    # -- public shape -----------------------------------------------------------------------------------------------
    def _public(self, rec: dict[str, Any]) -> dict[str, Any]:
        prev = {k: self.token(Path(v)) for k, v in (rec.get("previews") or {}).items() if v}
        files = {k: {"name": Path(v).name, "token": self.token(Path(v))} for k, v in (rec.get("files") or {}).items()}
        out = {k: rec.get(k) for k in ("id", "name", "source_name", "created", "finished", "state", "message", "maps",
                                       "tile", "atlas", "work_size", "width", "height", "targets", "options", "folder",
                                       "stats", "job", "metal_mask", "variant_of", "prompt")}
        out["anti_tiling_mode"] = self.anti_tiling_mode(rec)
        out["previews"] = prev
        out["files"] = files
        if rec.get("folder"):
            out["folder_token"] = self.token(Path(rec["folder"]) / "README.md")
        if rec.get("source_copy") and Path(rec["source_copy"]).exists():
            out["source_token"] = self.token(Path(rec["source_copy"]))
        return out

    def get(self, mid: str) -> dict[str, Any]:
        return self._public(self._item(mid))

    def forget(self, mid: str) -> dict[str, Any]:
        """Remove a material from the list; its folder goes to the Recycle Bin."""
        rec = self._item(mid)
        if rec.get("state") in STATE_ACTIVE:
            raise MaterialError("Wait until this material is finished.", "busy")
        if rec.get("folder") and Path(rec["folder"]).is_dir():
            try:
                winutil.recycle([Path(rec["folder"])])
            except Exception:  # noqa: BLE001 - not on Windows, or the bin refused: leave the folder
                log.info("Could not recycle %s", rec["folder"])
        with self._lock:
            self.items = [i for i in self.items if i.get("id") != mid]
        self._save_db()
        return {"ok": True}

    def _publish(self, rec: dict[str, Any]) -> None:
        self.app.bus.publish("materials", {"item": self._public(rec)})
