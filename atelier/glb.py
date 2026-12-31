"""Read facts about .glb files (binary glTF) without a 3D library."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any


def read_glb(path: Path) -> dict[str, Any]:
    """Triangles, vertices, texture size and, for files ComfyUI saved, the seed, model file and picture. {} if unreadable."""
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
            out["model"] = inputs["unet_name"]
        elif node.get("class_type") == "LoadImage" and isinstance(inputs.get("image"), str):
            out["image"] = inputs["image"]
    return out
