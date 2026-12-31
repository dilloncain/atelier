"""Find ComfyUI installs and model folders from other apps on this PC.

Linking existing model folders uses ComfyUI's own mechanism, ``extra_model_paths.yaml``
in the ComfyUI folder, so ComfyUI, Krita and Atelier all see the same models
without copying gigabytes around.
"""

from __future__ import annotations

import os
import re
import string
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from . import winutil

SKIP_DIRS = {"windows", "$recycle.bin", "system volume information", "programdata", "recovery", "msocache",
             "node_modules", ".git", "__pycache__", "site-packages", "dist-packages", ".cache", "temp", "tmp",
             "windowsapps", "perflogs", "intel", "amd", "nvidia", "steamapps", "drivers", "boot", "config.msi",
             "appdata", "program files", "program files (x86)", "onedrive"}
MODEL_EXTS = {".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".sft", ".bin"}

KIND_ALIASES = {"unet": "diffusion_models", "clip": "text_encoders", "t2i_adapter": "controlnet"}

# ComfyUI model kind -> relative folders inside another app (first match wins per app).
LAYOUTS: dict[str, dict[str, Any]] = {
    "comfyui": {"label": "ComfyUI", "base": "models", "map": {
        "checkpoints": ["checkpoints"], "diffusion_models": ["diffusion_models", "unet"], "loras": ["loras"],
        "vae": ["vae"], "text_encoders": ["text_encoders", "clip"], "upscale_models": ["upscale_models"],
        "embeddings": ["embeddings"], "controlnet": ["controlnet"], "clip_vision": ["clip_vision"],
        "ipadapter": ["ipadapter"]}},
    "a1111": {"label": "Automatic1111 / Forge", "base": "", "map": {
        "checkpoints": ["models/Stable-diffusion"], "loras": ["models/Lora", "models/LyCORIS"],
        "vae": ["models/VAE"], "upscale_models": ["models/ESRGAN", "models/RealESRGAN", "models/DAT"],
        "embeddings": ["embeddings", "models/embeddings"], "controlnet": ["models/ControlNet"],
        "text_encoders": ["models/text_encoder"], "diffusion_models": ["models/unet"]}},
    "stabilitymatrix": {"label": "Stability Matrix (shared models)", "base": "", "map": {
        "checkpoints": ["StableDiffusion"], "loras": ["Lora", "LyCORIS"], "vae": ["VAE"],
        "upscale_models": ["ESRGAN", "RealESRGAN"], "embeddings": ["TextualInversion", "Embeddings"],
        "controlnet": ["ControlNet"], "diffusion_models": ["DiffusionModels", "Unet"],
        "text_encoders": ["TextEncoders", "CLIP"], "clip_vision": ["ClipVision"], "ipadapter": ["IpAdapter"]}},
    "swarmui": {"label": "SwarmUI", "base": "Models", "map": {
        "checkpoints": ["Stable-Diffusion"], "loras": ["Lora", "LyCORIS"], "vae": ["VAE"],
        "upscale_models": ["upscale_models", "ESRGAN"], "embeddings": ["Embeddings"],
        "controlnet": ["controlnet", "ControlNet"], "diffusion_models": ["diffusion_models"],
        "text_encoders": ["text_encoders", "clip"], "clip_vision": ["clip_vision"]}},
    "fooocus": {"label": "Fooocus", "base": "models", "map": {
        "checkpoints": ["checkpoints"], "loras": ["loras"], "vae": ["vae"], "upscale_models": ["upscale_models"],
        "embeddings": ["embeddings"], "controlnet": ["controlnet"], "clip_vision": ["clip_vision"]}},
    "invokeai": {"label": "InvokeAI", "base": "models", "map": {
        "checkpoints": ["sdxl/main", "sd-1/main"], "loras": ["sdxl/lora", "sd-1/lora"], "vae": ["sdxl/vae", "sd-1/vae"],
        "embeddings": ["sdxl/embedding", "sd-1/embedding"]}},
}


@dataclass
class Found:
    path: str
    kind: str                       # "comfyui" install, or a layout key for model folders
    label: str
    detail: str = ""
    version: str = ""
    python: str = ""
    model_count: int = 0
    model_bytes: int = 0
    folders: dict[str, list[str]] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return self.__dict__.copy()


# ---------------------------------------------------------------------------- walking
def _roots() -> list[Path]:
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    roots = [home, home / "Documents", home / "Desktop", home / "Downloads",
             Path(os.environ.get("LOCALAPPDATA", "")) / "Programs", Path(os.environ.get("APPDATA", ""))]
    if winutil.IS_WINDOWS:
        for letter in string.ascii_uppercase:
            d = Path(f"{letter}:\\")
            try:
                if d.exists():
                    roots.append(d)
            except OSError:
                continue
    else:
        roots.append(Path("/"))
    seen, out = set(), []
    for r in roots:
        key = os.path.normcase(str(r))
        if str(r) and key not in seen and r.is_dir():
            seen.add(key)
            out.append(r)
    return out


def _walk(root: Path, max_depth: int, deadline: float) -> Iterator[tuple[Path, list[str], list[str]]]:
    stack = [(root, 0)]
    while stack:
        if time.monotonic() > deadline:
            return
        d, depth = stack.pop()
        try:
            with os.scandir(d) as it:
                dirs, files = [], []
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            dirs.append(e.name)
                        else:
                            files.append(e.name)
                    except OSError:
                        continue
        except OSError:
            continue
        yield d, dirs, files
        if depth < max_depth:
            for n in dirs:
                if n.lower() in SKIP_DIRS or n.startswith((".", "$")):
                    continue
                stack.append((d / n, depth + 1))


def _model_stats(folder: Path, limit: float) -> tuple[int, int]:
    count = size = 0
    deadline = time.monotonic() + limit
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = [n for n in dirnames if not n.startswith(".")]
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in MODEL_EXTS:
                try:
                    size += os.path.getsize(os.path.join(dirpath, fn))
                    count += 1
                except OSError:
                    pass
        if time.monotonic() > deadline:
            break
    return count, size


# ---------------------------------------------------------------------------- ComfyUI
def is_comfy(d: Path) -> bool:
    return (d / "main.py").is_file() and (d / "comfy").is_dir() and (d / "folder_paths.py").is_file()


def comfy_from_path(p: Path) -> Path | None:
    """Find the ComfyUI folder from any pasted path: the folder itself, a file inside it, a parent
    (e.g. ComfyUI_windows_portable) or something deeper (models\\checkpoints\\x.safetensors)."""
    try:
        p = p.expanduser()
        start = p.parent if p.is_file() else p
        if not start.exists():
            return None
        for c in (start, start / "ComfyUI", start / "ComfyUI_windows_portable" / "ComfyUI"):
            if is_comfy(c):
                return c.resolve()
        for parent in list(start.parents)[:5]:
            for c in (parent, parent / "ComfyUI"):
                if is_comfy(c):
                    return c.resolve()
    except OSError:
        return None
    return None


def comfy_version(d: Path) -> str:
    try:
        m = re.search(r'__version__\s*=\s*"([^"]+)"', (d / "comfyui_version.py").read_text("utf-8", "replace"))
        return m.group(1) if m else ""
    except OSError:
        return ""


def comfy_python(d: Path) -> str:
    for rel in ("venv/Scripts/python.exe", ".venv/Scripts/python.exe", "../python_embeded/python.exe",
                "venv/bin/python", ".venv/bin/python"):
        p = d / rel
        if p.exists():
            return str(p.resolve())
    return ""


def find_comfyui(time_limit: float = 25.0, extra: list[Path] | None = None) -> list[dict[str, Any]]:
    deadline = time.monotonic() + time_limit
    found: dict[str, Found] = {}

    def consider(d: Path) -> None:
        for c in (d, d / "ComfyUI", d / "app", d / "resources" / "ComfyUI"):
            try:
                if is_comfy(c):
                    key = os.path.normcase(str(c.resolve()))
                    if key not in found:
                        n, size = _model_stats(c / "models", 2.0)
                        py = comfy_python(c)
                        kind = ("Portable" if "python_embeded" in py else "Desktop app" if ".venv" in py
                                else "Manual install" if py else "No Python found")
                        found[key] = Found(path=str(c.resolve()), kind="comfyui", label="ComfyUI", detail=kind,
                                           version=comfy_version(c), python=py, model_count=n, model_bytes=size)
            except OSError:
                continue

    for p in (extra or []):
        consider(p)
    for root in _roots():
        depth = 2 if len(root.parts) > 1 and root.parent != root else 4
        for d, dirs, files in _walk(root, depth, deadline):
            if "main.py" in files or any(n.lower().startswith("comfyui") for n in dirs):
                consider(d)
                for n in dirs:
                    if n.lower().startswith("comfyui"):
                        consider(d / n)
        if time.monotonic() > deadline:
            break
    return sorted((f.public() for f in found.values()), key=lambda f: (-f["model_count"], f["path"]))


# ---------------------------------------------------------------------------- model folders
def _detect_layout(d: Path, dirs: list[str], files: list[str]) -> str | None:
    lower = {n.lower() for n in dirs}
    if is_comfy(d):
        return "comfyui"
    if "webui.py" in files or ("launch.py" in files and "models" in lower and (d / "models" / "Stable-diffusion").is_dir()):
        return "a1111"
    if {"stablediffusion", "lora"} <= lower and d.name.lower() == "models":
        return "stabilitymatrix"
    if d.name.lower() == "swarmui" or ("models" in lower and (d / "Models" / "Stable-Diffusion").is_dir()):
        return "swarmui"
    if "entry_with_update.py" in files or ("fooocus" in d.name.lower() and "models" in lower):
        return "fooocus"
    if "invokeai.yaml" in files:
        return "invokeai"
    return None


def describe_layout(d: Path, layout: str) -> Found | None:
    spec = LAYOUTS[layout]
    base = d / spec["base"] if spec["base"] else d
    folders: dict[str, list[str]] = {}
    total_n = total_b = 0
    for kind, rels in spec["map"].items():
        for rel in rels:
            p = base / rel
            if p.is_dir():
                n, b = _model_stats(p, 1.5)
                if n:
                    folders.setdefault(kind, []).append(str(p))
                    total_n += n
                    total_b += b
    if not folders:
        return None
    return Found(path=str(d.resolve()), kind=layout, label=spec["label"], model_count=total_n,
                 model_bytes=total_b, folders=folders)


def find_model_folders(exclude: Path | None = None, time_limit: float = 25.0) -> list[dict[str, Any]]:
    deadline = time.monotonic() + time_limit
    out: dict[str, Found] = {}
    skip = os.path.normcase(str(exclude.resolve())) if exclude else None
    for root in _roots():
        depth = 3 if len(root.parts) > 1 and root.parent != root else 5
        for d, dirs, files in _walk(root, depth, deadline):
            layout = _detect_layout(d, dirs, files)
            if not layout:
                continue
            key = os.path.normcase(str(d.resolve()))
            if key == skip or key in out:
                continue
            f = describe_layout(d, layout)
            if f:
                out[key] = f
        if time.monotonic() > deadline:
            break
    return sorted((f.public() for f in out.values()), key=lambda f: -f["model_bytes"])


# ---------------------------------------------------------------------------- extra_model_paths.yaml
def read_extra_paths(comfy_dir: Path) -> dict[str, dict[str, Any]]:
    """Parse the simple subset of YAML that extra_model_paths.yaml uses (no PyYAML needed)."""
    path = comfy_dir / "extra_model_paths.yaml"
    try:
        lines = path.read_text("utf-8", "replace").splitlines()
    except OSError:
        return {}
    data: dict[str, dict[str, Any]] = {}
    section = key = None
    block_indent = None
    for raw in lines:
        line = raw.split(" #")[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        text = line.strip()
        if indent == 0 and text.endswith(":"):
            section, key = text[:-1].strip(), None
            data[section] = {}
            continue
        if section is None:
            continue
        if key is not None and block_indent is not None and indent >= block_indent:
            data[section][key].append(text)
            continue
        if ":" in text:
            k, _, v = text.partition(":")
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if v == "|":
                key, block_indent = k, indent + 1
                data[section][k] = []
            else:
                key, block_indent = None, None
                data[section][k] = v.lower() == "true" if v.lower() in ("true", "false") else v
    return data


def extra_dirs(comfy_dir: Path) -> dict[str, list[Path]]:
    """kind -> extra folders declared in extra_model_paths.yaml."""
    result: dict[str, list[Path]] = {}
    for _name, sec in read_extra_paths(comfy_dir).items():
        base = Path(str(sec.get("base_path") or ""))
        if str(base) and not base.is_absolute():
            base = comfy_dir / base
        for k, v in sec.items():
            if k in ("base_path", "is_default"):
                continue
            for rel in (v if isinstance(v, list) else [v]):
                if not isinstance(rel, str) or not rel:
                    continue
                p = Path(rel)
                p = p if p.is_absolute() else base / rel
                result.setdefault(KIND_ALIASES.get(k, k), []).append(p)
    return result


def link_folders(comfy_dir: Path, name: str, folders: dict[str, list[str]]) -> Path:
    """Append (or replace) an ``atelier_<name>`` section in extra_model_paths.yaml."""
    section = "atelier_" + re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")[:40]
    path = comfy_dir / "extra_model_paths.yaml"
    try:
        text = path.read_text("utf-8")
    except FileNotFoundError:             # any other problem is reported: never write over a file we couldn't read
        text = ""
    # drop an earlier section with the same name
    out, skipping = [], False
    for line in text.splitlines():
        if line and not line[0].isspace() and line.rstrip().endswith(":"):
            skipping = line.rstrip()[:-1].strip() == section
        if not skipping:
            out.append(line)
    body = [f"{section}:"]
    for kind, paths in folders.items():
        if not paths:
            continue
        if len(paths) == 1:
            body.append(f"    {kind}: {_yaml_path(paths[0])}")
        else:
            body.append(f"    {kind}: |")
            body.extend(f"        {_yaml_path(p)}" for p in paths)
    new = "\n".join(out).rstrip()
    new = (new + "\n\n" if new else "# Model folders from other apps, linked by Atelier.\n") + "\n".join(body) + "\n"
    if path.exists():
        backup = path.with_name(f"extra_model_paths.yaml.atelier-backup-{int(time.time())}")
        try:
            backup.write_text(text, "utf-8")
        except OSError:
            pass
    path.write_text(new, "utf-8")
    return path


def unlink_section(comfy_dir: Path, section: str) -> None:
    path = comfy_dir / "extra_model_paths.yaml"
    try:
        text = path.read_text("utf-8")
    except OSError:
        return
    out, skipping = [], False
    for line in text.splitlines():
        if line and not line[0].isspace() and line.rstrip().endswith(":"):
            skipping = line.rstrip()[:-1].strip() == section
        if not skipping:
            out.append(line)
    path.write_text("\n".join(out).rstrip() + "\n", "utf-8")


def _yaml_path(p: str) -> str:
    return str(p).replace("\\", "/")
