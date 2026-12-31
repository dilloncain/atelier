"""Image to 3D: a textured GLB model from one picture, run by ComfyUI's built-in nodes.

Two engines, both from Comfy-Org's repacks on Hugging Face:

* **Pixal3D** (TencentARC): follows the picture pixel by pixel, so the front matches best. MoGe-2 estimates the
  camera's field of view first.
* **TRELLIS.2** (Microsoft): the model Pixal3D is built on; treats the picture as a looser guide.

They share the DINOv3 picture encoder, the two TRELLIS.2 decoders and BiRefNet (background removal). The graph follows
ComfyUI's own template (3d_pixal3d_trellis2_image_to_model): a coarse shape, a fine shape, colours in 3D, then one
closed surface is rebuilt, reduced to the chosen number of triangles, unwrapped, and base colour, metallic, roughness,
occlusion and a normal map are baked onto it. The result is one .glb file in ``output/atelier/3d``.

What it doesn't do: no skeleton, no clean quads, and the sides the picture doesn't show are guessed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from . import winutil
from .comfy.jobs import Job
from .comfy.workflows import expand_prefix
from .graph import Graph
from .util import read_json, sanitize_filename, write_json_atomic
from .video import VFile

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

log = logging.getLogger(__name__)

HF = "https://huggingface.co/Comfy-Org"
MODEL_EXTS = {".glb"}
MIN_COMFY = (0, 34)                # the first ComfyUI with the Pixal3D and TRELLIS.2 nodes

FILES: dict[str, VFile] = {
    "pixal3d": VFile("diffusion_models", "pixal3d_int8_convrot.safetensors",
                     f"{HF}/Pixal3D/resolve/main/diffusion_models/pixal3d_int8_convrot.safetensors", 5_584_555_824),
    "trellis2": VFile("diffusion_models", "trellis_2_int8_convrot.safetensors",
                      f"{HF}/TRELLIS.2/resolve/main/diffusion_models/trellis_2_int8_convrot.safetensors", 5_253_048_192),
    "dino": VFile("clip_vision", "dino_v3_L_naf_fp32.safetensors",
                  f"{HF}/Pixal3D/resolve/main/clip_vision/dino_v3_L_naf_fp32.safetensors", 1_215_214_176),
    "shape_vae": VFile("vae", "trellis_2_shape_vae_bf16.safetensors",
                       f"{HF}/Pixal3D/resolve/main/vae/trellis_2_shape_vae_bf16.safetensors", 1_095_844_024),
    "texture_vae": VFile("vae", "trellis_2_texture_vae_bf16.safetensors",
                         f"{HF}/Pixal3D/resolve/main/vae/trellis_2_texture_vae_bf16.safetensors", 948_461_364),
    "moge": VFile("geometry_estimation", "moge_2_vitl_normal_fp16.safetensors",
                  f"{HF}/MoGe/resolve/main/geometry_estimation/moge_2_vitl_normal_fp16.safetensors", 661_859_924),
    "birefnet": VFile("background_removal", "birefnet.safetensors",
                      f"{HF}/BiRefNet/resolve/main/background_removal/birefnet.safetensors", 444_473_596),
}

MODELS: dict[str, dict[str, Any]] = {
    "pixal3d": {"label": "Pixal3D", "needs": ("pixal3d", "dino", "shape_vae", "texture_vae", "moge", "birefnet"),
                "blurb": "Follows the picture pixel by pixel, so the front matches it best."},
    "trellis2": {"label": "TRELLIS.2", "needs": ("trellis2", "dino", "shape_vae", "texture_vae", "birefnet"),
                 "blurb": "Uses the picture as a looser guide. Worth a try when Pixal3D gets the shape wrong."},
}

NODES = ("Pixal3DConditioning", "Trellis2Conditioning", "EmptyTrellis2LatentStructure", "Trellis2ShapeStage",
         "Trellis2UpsampleStage", "Trellis2TextureStage", "VaeDecodeStructureTrellis2", "VaeDecodeShapeTrellis",
         "VaeDecodeTextureTrellis", "LoadMoGeModel", "MoGeInference", "MoGeGeometryToFOV",
         "LoadBackgroundRemovalModel", "RemoveBackground", "ImageCropToMask", "CFGOverride", "RemeshMesh",
         "DecimateMesh", "MeshSmoothNormals", "UnwrapMesh", "BakeTextureFromVoxel", "BakeNormalMapFromMesh",
         "BakeAmbientOcclusion", "ApplyTextureToMesh", "RenderMesh", "SaveGLB")

DETAILS = (1024, 1280, 1536)       # voxel resolution of the fine shape
TEXTURES = (1024, 2048, 4096)
MIN_FACES, MAX_FACES = 1_000, 1_000_000
PRESETS: dict[str, dict[str, Any]] = {
    "light": {"label": "Light", "detail": 1024, "faces": 20_000, "texture": 1024},
    "balanced": {"label": "Balanced", "detail": 1024, "faces": 100_000, "texture": 2048},
    "high": {"label": "High", "detail": 1536, "faces": 300_000, "texture": 4096},
    "max": {"label": "Maximum", "detail": 1536, "faces": 700_000, "texture": 4096},
}
DEFAULT_PRESET = "balanced"


class Model3DError(Exception):
    def __init__(self, message: str, code: str = "model3d") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass
class Model3DRequest:
    model: str
    image: str
    background: str = "remove"     # remove: BiRefNet cuts the subject out; alpha: the picture is already cut out
    detail: int = 1024
    faces: int = 100_000
    texture: int = 2048
    seed: int = -1
    name: str = ""


def _int(value: Any, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


def normalize(body: dict[str, Any]) -> Model3DRequest:
    model = str(body.get("model") or "pixal3d")
    if model not in MODELS:
        raise Model3DError("Unknown 3D model")
    image = str(body.get("image") or "").strip()
    if not image:
        raise Model3DError("Choose a picture first")
    d = PRESETS[DEFAULT_PRESET]
    detail, texture = _int(body.get("detail"), d["detail"]), _int(body.get("texture"), d["texture"])
    return Model3DRequest(
        model=model, image=image, background="alpha" if body.get("background") == "alpha" else "remove",
        detail=min(DETAILS, key=lambda x: abs(x - detail)), texture=min(TEXTURES, key=lambda x: abs(x - texture)),
        faces=max(MIN_FACES, min(MAX_FACES, _int(body.get("faces"), d["faces"]))),
        seed=max(-1, min(2**50, _int(body.get("seed"), -1))), name=str(body.get("name") or "")[:60])


def build(req: Model3DRequest, seed: int, prefix: str, thumb_prefix: str, *, solid: bool = True) -> tuple[dict[str, Any], list]:
    """API-format graph. ``solid`` is ComfyUI 0.42's watertight remesh; older ones use the unsigned one."""
    g = Graph()
    pixal = req.model == "pixal3d"
    picture = g.add("LoadImage", image=req.image)
    if req.background == "remove":
        mask = g.add("RemoveBackground", image=picture, bg_removal_model=g.add(
            "LoadBackgroundRemovalModel", bg_removal_name=FILES["birefnet"].name))
        g.stage(mask, "Cutting out the subject", 1)
    else:
        mask = g.add("InvertMask", mask=picture.o(1))          # LoadImage's mask is 1 where the picture is transparent
    subject = g.add("ImageCropToMask", images=picture, masks=mask, width=1024, height=1024,
                    pad_factor=1.1 if pixal else 1.0, grow_mask=0, background="#000000")
    vision = g.add("CLIPVisionLoader", clip_name=FILES["dino"].name)
    if pixal:
        geometry = g.add("MoGeInference", moge_model=g.add("LoadMoGeModel", model_name=FILES["moge"].name),
                         image=subject, resolution_level=9, fov_x_degrees=0.0, batch_size=4, force_projection=True,
                         apply_mask=True)
        fov = g.add("MoGeGeometryToFOV", moge_geometry=geometry, axis="horizontal", unit="degrees")
        cond = g.add("Pixal3DConditioning", clip_vision_model=vision, image=subject, camera_angle_x=fov)
    else:
        cond = g.add("Trellis2Conditioning", clip_vision_model=vision, image=subject)
    g.stage(cond, "Studying the picture", 1)

    unet = g.add("UNETLoader", unet_name=FILES[req.model].name, weight_dtype="default")
    shape_vae = g.add("VAELoader", vae_name=FILES["shape_vae"].name)
    texture_vae = g.add("VAELoader", vae_name=FILES["texture_vae"].name)
    # guidance only for the first part of the steps, rescaled: what the original pipeline does
    coarse_model = g.add("ModelSamplingSD3", shift=5.0, model=g.add("RescaleCFG", multiplier=0.7, model=g.add(
        "CFGOverride", model=unet, cfg=1.0, start_percent=0.667, end_percent=1.0)))
    shape_model = g.add("RescaleCFG", multiplier=0.5, model=g.add(
        "CFGOverride", model=unet, cfg=1.0, start_percent=0.769, end_percent=1.0))

    def sample(model, stage, steps: int, cfg: float, scheduler: str, label: str):
        ks = g.add("KSampler", model=model, positive=stage, negative=stage.o(1), latent_image=stage.o(2), seed=seed,
                   steps=steps, cfg=cfg, sampler_name="euler", scheduler=scheduler, denoise=1.0)
        g.stage(ks, label, steps)
        return ks

    rough = g.add("KSampler", model=coarse_model, positive=cond, negative=cond.o(1),
                  latent_image=g.add("EmptyTrellis2LatentStructure", batch_size=1), seed=seed, steps=12, cfg=7.5,
                  sampler_name="euler", scheduler="normal", denoise=1.0)
    g.stage(rough, "Finding the rough shape", 4)
    voxels = g.add("VaeDecodeStructureTrellis2", samples=rough, vae=shape_vae, resolution="32")
    coarse = sample(shape_model, g.add("Trellis2ShapeStage", positive=cond, negative=cond.o(1), voxel=voxels),
                    20, 7.5, "normal", "Shaping")
    up = g.add("Trellis2UpsampleStage", positive=cond, negative=cond.o(1), shape_latent=coarse, vae=shape_vae,
               target_resolution=req.detail)
    fine = sample(shape_model, up, 12, 7.5, "simple", "Adding shape detail")
    raw = g.add("VaeDecodeShapeTrellis", samples=fine, vae=shape_vae)
    colours = sample(unet, g.add("Trellis2TextureStage", positive=up, negative=up.o(1), shape_latent=fine),
                     12, 1.0, "normal", "Painting")
    colour_voxels = g.add("VaeDecodeTextureTrellis", samples=colours, vae=texture_vae, shape_subdivides=raw.o(1))

    dense = g.add("RemeshMesh", mesh=raw, resolution=req.detail // 2, sign_mode="solid" if solid else "udf", band=1.0,
                  project_back=0.0, fix_poles=False, smooth_iters=0 if solid else 2, drop_small_components=0.01,
                  precluster_max_verts=20_000_000, **({} if solid else {
                      "sign_mode.qef": False, "sign_mode.drop_inverted_components": True,
                      "sign_mode.drop_enclosed_components": False}))
    g.stage(dense, "Rebuilding the surface", 6)
    low = g.add("DecimateMesh", mesh=dense, target_face_count=req.faces, placement_mode="midpoint")
    g.stage(low, "Reducing triangles", 3)
    low = g.add("UnwrapMesh", mesh=g.add("MeshSmoothNormals", mesh=low, crease_angle=180.0), segmenter="pec",
                resolution=req.texture, padding=1, weld_distance=0.0002)
    g.stage(low, "Unwrapping", 3)
    baked = g.add("BakeTextureFromVoxel", mesh=low, voxel_colors=colour_voxels, texture_size=req.texture, reference_mesh=raw)
    g.stage(baked, "Baking textures", 3)
    normal = g.add("BakeNormalMapFromMesh", low_poly=low, high_poly=dense, resolution=req.texture, cage_distance=0.05,
                   ignore_backfaces=True)
    g.stage(normal, "Baking the normal map", 2)
    ao = g.add("BakeAmbientOcclusion", low_poly=low, high_poly=dense, resolution=1024, samples=64, max_distance=0.71,
               strength=1.0, bias=0.01)
    g.stage(ao, "Baking soft shadows", 2)
    mesh = g.add("ApplyTextureToMesh", mesh=low, base_color=baked, metallic=baked.o(1), roughness=baked.o(2),
                 occlusion=ao, normal_map=normal)
    save = g.add("SaveGLB", mesh=mesh, filename_prefix=prefix)
    g.stage(save, "Saving", 1)
    g.add("SaveImage", filename_prefix=thumb_prefix, images=g.add(
        "RenderMesh", mesh=mesh, mode="texture", width=512, height=512, background="#1b1a19"))
    return g.result()


def complete(graph: dict[str, Any], node_info: Callable[[str], dict[str, Any]]) -> dict[str, Any]:
    """Fill in required inputs the graph doesn't set with this ComfyUI's own defaults: newer versions add some."""
    def fill(inputs: dict[str, Any], specs: dict[str, Any], prefix: str = "") -> None:
        for name, spec in (specs or {}).items():
            opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if prefix + name not in inputs and "default" in opts:
                inputs[prefix + name] = opts["default"]
            if spec[0] == "COMFY_DYNAMICCOMBO_V3":              # the choice brings its own inputs: sign_mode.fill
                chosen = next((o for o in opts.get("options") or [] if o.get("key") == inputs.get(prefix + name)), {})
                fill(inputs, (chosen.get("inputs") or {}).get("required") or {}, f"{prefix}{name}.")

    for node in graph.values():
        fill(node["inputs"], (node_info(node["class_type"]).get("input") or {}).get("required") or {})
    return graph


# -- reading .glb files (any program's) --------------------------------------------------------------------------
def read_glb(path: Path) -> dict[str, Any]:
    """Triangles, vertices, texture size and, for files ComfyUI saved, the seed, engine and picture. {} if unreadable."""
    try:
        with open(path, "rb") as fh:
            magic, _version, _length, size, kind = struct.unpack("<4sIIII", fh.read(20))
            if magic != b"glTF" or kind != 0x4E4F534A or size > 64 * 1024 * 1024:
                return {}
            doc = json.loads(fh.read(size))
            info = _glb_counts(doc)
            info["texture"] = _glb_texture(doc, fh, 20 + size + 8)
    except (OSError, ValueError, struct.error, AttributeError, TypeError, KeyError, IndexError):
        return {}
    info.update(_glb_origin(doc))
    return info


def _glb_counts(doc: dict[str, Any]) -> dict[str, Any]:
    accessors = doc.get("accessors") or []
    faces = verts = 0
    for mesh in doc.get("meshes") or []:
        for p in mesh.get("primitives") or []:
            points = accessors[p["attributes"]["POSITION"]]["count"]
            verts += points
            if p.get("mode", 4) == 4:
                faces += (accessors[p["indices"]]["count"] if "indices" in p else points) // 3
    return {"faces": faces, "vertices": verts, "rigged": bool(doc.get("skins"))}


def _glb_texture(doc: dict[str, Any], fh, bin_start: int) -> int | None:
    """Longest side of the biggest embedded PNG."""
    best = None
    for img in doc.get("images") or []:
        if "bufferView" not in img:
            continue
        view = doc["bufferViews"][img["bufferView"]]
        fh.seek(bin_start + int(view.get("byteOffset") or 0))
        head = fh.read(24)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            best = max(best or 0, *struct.unpack(">II", head[16:24]))
    return best


def _glb_origin(doc: dict[str, Any]) -> dict[str, Any]:
    raw = ((doc.get("asset") or {}).get("extras") or {}) if isinstance(doc.get("asset"), dict) else {}
    try:
        graph = json.loads(raw.get("prompt") or "{}") if isinstance(raw, dict) else {}
    except (TypeError, ValueError):
        graph = {}
    out: dict[str, Any] = {}
    for node in graph.values() if isinstance(graph, dict) else []:
        inputs = node.get("inputs") if isinstance(node, dict) else None
        if not isinstance(inputs, dict):
            continue
        if node.get("class_type") == "KSampler" and "seed" not in out and isinstance(inputs.get("seed"), int):
            out["seed"] = inputs["seed"]
        elif node.get("class_type") == "UNETLoader" and isinstance(inputs.get("unet_name"), str):
            name = inputs["unet_name"]
            out["model"] = next((m["label"] for k, m in MODELS.items() if FILES[k].name == Path(name).name), name)
        elif node.get("class_type") == "LoadImage" and isinstance(inputs.get("image"), str):
            out["image"] = inputs["image"]
    return out


def comfy_version(text: Any) -> tuple[int, int] | None:
    m = re.match(r"v?(\d+)\.(\d+)", str(text or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


class Model3DStudio:
    """Model status, downloads, generation and what is known about each finished model."""

    def __init__(self, app: "App") -> None:
        self.app = app
        self.meta_file = app.paths.data / "models3d.json"
        self.thumb_dir = app.paths.data / "thumbs3d"
        self._lock = threading.Lock()
        self.meta: dict[str, Any] = read_json(self.meta_file, {}) or {}

    # -- status and downloads --------------------------------------------------------------------------------------
    def _missing(self, model: str) -> list[str]:
        have = {k: {e.path.name for e in self.app.library.entries(k)} for k in {FILES[x].kind for x in MODELS[model]["needs"]}}
        return [k for k in MODELS[model]["needs"] if FILES[k].name not in have[FILES[k].kind]]

    def support(self) -> dict[str, Any]:
        """Whether this ComfyUI can do it: ok is None while it's offline."""
        monitor = self.app.monitor
        if not monitor.online:
            return {"ok": None, "message": None}
        version = monitor.status().get("version")
        parsed = comfy_version(version)
        if parsed and parsed < MIN_COMFY:
            return {"ok": False, "message": f"Your ComfyUI is version {version}. Image to 3D needs 0.34 or newer. "
                                            f"Update ComfyUI, then restart it."}
        missing = [n for n, there in monitor.has_nodes(list(NODES)).items() if not there]
        if missing:
            shown = ", ".join(missing[:3]) + (f" and {len(missing) - 3} more" if len(missing) > 3 else "")
            return {"ok": False, "message": f"This ComfyUI is missing nodes that Image to 3D needs ({shown}). "
                                            f"Update ComfyUI to 0.34 or newer, then restart it."}
        return {"ok": True, "message": None}

    def _solid(self) -> bool:
        try:
            spec = self.app.monitor.node_info("RemeshMesh")["input"]["required"]["sign_mode"][1]
            return any(o.get("key") == "solid" for o in spec["options"])
        except Exception:  # noqa: BLE001 - an unknown shape: use the mode every version has
            return False

    def status(self) -> dict[str, Any]:
        active = {d.get("filename") for d in self.app.downloads.list()
                  if d.get("state") in ("queued", "downloading", "verifying")}
        models = {}
        for key, m in MODELS.items():
            missing = self._missing(key)
            models[key] = {"label": m["label"], "blurb": m["blurb"], "ready": not missing,
                           "missing": [{"file": FILES[k].name, "size": FILES[k].size} for k in missing],
                           "downloading": [FILES[k].name for k in m["needs"] if FILES[k].name in active]}
        return {"models": models, "support": self.support(), "presets": PRESETS, "default_preset": DEFAULT_PRESET,
                "details": list(DETAILS), "textures": list(TEXTURES), "faces": [MIN_FACES, MAX_FACES],
                "blender": bool(self.app.materials.find_blender())}

    def download(self, model: str) -> list[dict[str, Any]]:
        if model not in MODELS:
            raise Model3DError("Unknown 3D model")
        jobs = []
        for k in self._missing(model):
            f = FILES[k]
            jobs.append(self.app.downloads.enqueue_url(f.url, kind=f.kind, filename=f.name, label=f.name,
                                                       expected_size=f.size, trusted=True, source="huggingface").public())
        return jobs

    # -- generate ----------------------------------------------------------------------------------------------------
    def generate(self, body: dict[str, Any]) -> dict[str, Any]:
        req = normalize(body)
        if self._missing(req.model):
            raise Model3DError("Download the model files first.", code="setup")
        if not self.app.monitor.online and not self.app.comfy.ping():
            raise Model3DError("ComfyUI isn't running yet. Start it from the status menu.", code="comfy_offline")
        support = self.support()
        if support["ok"] is False:
            raise Model3DError(support["message"], code="comfy_old")
        seed = req.seed if req.seed >= 0 else random.SystemRandom().randrange(0, 2**50)
        source = re.sub(r"\s*\[(output|input|temp)\]$", "", req.image)
        name = re.sub(r"-[0-9a-f]{12}$", "", Path(req.name or source).stem)   # uploads end in a hash
        name = re.sub(r"[^\w-]+", "_", sanitize_filename(name)).strip("_")[:40] or "model"
        folder = expand_prefix("atelier/3d/%date:yyyy-MM-dd%")
        graph, stages = build(req, seed, f"{folder}/{name}", f"atelier/3d/.thumbs/{name}", solid=self._solid())
        complete(graph, self.app.monitor.node_info)
        result = self.app.comfy.submit(graph, client_id=self.app.monitor.client_id)
        label = MODELS[req.model]["label"]
        job = Job(id=result["prompt_id"], created=time.time(), title="Image to 3D", stages=stages, summary={
            "model3d": True, "model": label, "name": name, "seed": seed, "detail": req.detail, "faces": req.faces,
            "texture": req.texture, "request": {**body, "seed": seed}})
        self.app.jobs.add(job)
        return {"job": job.public(), "seed": seed}

    def on_finished(self, job: Job) -> None:
        if job.state != "done":
            return
        root = self.app.comfy_paths().output
        files = ["/".join(p for p in (o.get("subfolder") or "", o.get("filename") or "") if p).replace("\\", "/")
                 for o in job.outputs]
        models = [f for f in files if Path(f).suffix.lower() in MODEL_EXTS and (root / f).is_file()]
        picture = next((root / f for f in files if "/.thumbs/" in f and (root / f).is_file()), None)
        for rel in models:
            if picture:
                try:
                    self.thumb_dir.mkdir(parents=True, exist_ok=True)
                    os.replace(picture, self._thumb_path(rel))
                except OSError:                                  # another drive, or a file in use
                    try:
                        self._thumb_path(rel).write_bytes(picture.read_bytes())
                        picture.unlink(missing_ok=True)
                    except OSError as exc:
                        log.info("No thumbnail for %s: %s", rel, exc)
                picture = None
            with self._lock:
                self.meta[rel] = {"request": job.summary.get("request"), "elapsed": job.public().get("elapsed"),
                                  "created": time.time()}
                write_json_atomic(self.meta_file, self.meta)
        if models:
            items = self.app.gallery.add_outputs([{"filename": m} for m in models], kind="model")
            self.app.bus.publish("model3d_done", {"job": job.id, "items": items})

    # -- files -------------------------------------------------------------------------------------------------------
    def _thumb_path(self, rel: str) -> Path:
        return self.thumb_dir / f"{hashlib.sha1(rel.encode('utf-8')).hexdigest()}.png"

    def thumb(self, rel: str, model: Path) -> Path | None:
        """The rendered preview, unless the file was replaced since (ComfyUI reuses numbers of deleted files)."""
        p = self._thumb_path(rel)
        try:
            return p if p.stat().st_mtime >= model.stat().st_mtime - 5 else None
        except OSError:
            return None

    def details(self, rel: str) -> dict[str, Any]:
        with self._lock:
            return dict(self.meta.get(rel) or {})

    def forget(self, ids: list[str]) -> None:
        """Drop what was stored about deleted models."""
        with self._lock:
            known = [i for i in ids if self.meta.pop(i, None) is not None]
            if known:
                write_json_atomic(self.meta_file, self.meta)
        for i in known:
            try:
                self._thumb_path(i).unlink(missing_ok=True)
            except OSError:
                pass

    def open_blender(self, path: Path) -> dict[str, Any]:
        exe = self.app.materials.find_blender()
        if not exe:
            raise Model3DError("Blender isn't installed where Atelier looks (Program Files\\Blender Foundation).", "setup")
        script = self.app.paths.package / "tools" / "blender_open_glb.py"
        flags = 0x00000008 | 0x00000200 if os.name == "nt" else 0   # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        subprocess.Popen([exe, "--python", str(script), "--", str(path)], cwd=str(path.parent), env=winutil.clean_env(),
                         creationflags=flags, close_fds=True)
        return {"ok": True}
