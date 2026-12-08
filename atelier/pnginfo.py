"""Read image dimensions and generation metadata without Pillow."""

from __future__ import annotations

import json
import re
import struct
import zlib
from pathlib import Path
from typing import Any

PNG_SIG = b"\x89PNG\r\n\x1a\n"


def image_size(path: Path) -> tuple[int, int] | None:
    """(width, height) for PNG, JPEG, WebP and GIF files."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(32)
            if head.startswith(PNG_SIG) and head[12:16] == b"IHDR":
                return struct.unpack(">II", head[16:24])
            if head[:6] in (b"GIF87a", b"GIF89a"):
                return struct.unpack("<HH", head[6:10])
            if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
                return _webp_size(head, fh)
            if head[:2] == b"\xff\xd8":
                return _jpeg_size(fh)
    except (OSError, struct.error):
        return None
    return None


def _webp_size(head: bytes, fh) -> tuple[int, int] | None:
    chunk = head[12:16]
    fh.seek(0)
    data = fh.read(40)
    if chunk == b"VP8X":
        w = 1 + int.from_bytes(data[24:27], "little")
        h = 1 + int.from_bytes(data[27:30], "little")
        return w, h
    if chunk == b"VP8 ":
        w, h = struct.unpack("<HH", data[26:30])
        return w & 0x3FFF, h & 0x3FFF
    if chunk == b"VP8L":
        b = data[21:25]
        bits = int.from_bytes(b, "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    return None


def _jpeg_size(fh) -> tuple[int, int] | None:
    fh.seek(2)
    while True:
        marker = fh.read(2)
        if len(marker) < 2 or marker[0] != 0xFF:
            return None
        code = marker[1]
        if code in (0xD8, 0x01) or 0xD0 <= code <= 0xD7:
            continue
        length_bytes = fh.read(2)
        if len(length_bytes) < 2:
            return None
        (length,) = struct.unpack(">H", length_bytes)
        if code in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            data = fh.read(5)
            h, w = struct.unpack(">HH", data[1:5])
            return w, h
        fh.seek(length - 2, 1)


def png_text_chunks(path: Path, max_bytes: int = 32 * 1024 * 1024) -> dict[str, str]:
    """All tEXt / zTXt / iTXt chunks of a PNG (image data is skipped, not read)."""
    out: dict[str, str] = {}
    try:
        with open(path, "rb") as fh:
            if fh.read(8) != PNG_SIG:
                return out
            read_total = 0
            while True:
                header = fh.read(8)
                if len(header) < 8:
                    break
                length, ctype = struct.unpack(">I4s", header)
                if ctype in (b"tEXt", b"zTXt", b"iTXt"):
                    read_total += length
                    if read_total > max_bytes:
                        break
                    data = fh.read(length)
                    fh.seek(4, 1)  # CRC
                    key, value = _decode_text_chunk(ctype, data)
                    if key:
                        out[key] = value
                elif ctype == b"IEND":
                    break
                else:
                    fh.seek(length + 4, 1)
    except (OSError, struct.error, zlib.error):
        pass
    return out


def _decode_text_chunk(ctype: bytes, data: bytes) -> tuple[str | None, str]:
    try:
        if ctype == b"tEXt":
            key, _, value = data.partition(b"\0")
            return key.decode("latin-1"), value.decode("latin-1")
        if ctype == b"zTXt":
            key, _, rest = data.partition(b"\0")
            return key.decode("latin-1"), zlib.decompress(rest[1:]).decode("latin-1")
        if ctype == b"iTXt":
            key, _, rest = data.partition(b"\0")
            comp_flag = rest[0]
            rest = rest[2:]
            _lang, _, rest = rest.partition(b"\0")
            _tkey, _, text = rest.partition(b"\0")
            if comp_flag:
                text = zlib.decompress(text)
            return key.decode("latin-1"), text.decode("utf-8", "replace")
    except (IndexError, zlib.error, UnicodeDecodeError):
        pass
    return None, ""


def _fix_latin1(text: str) -> str:
    """ComfyUI writes UTF-8 JSON into tEXt (Latin-1 by spec); undo the mojibake."""
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def read_generation_info(path: Path) -> dict[str, Any]:
    """Normalised settings from Atelier, ComfyUI or A1111-style metadata."""
    chunks = png_text_chunks(path) if path.suffix.lower() == ".png" else {}
    info: dict[str, Any] = {"source": None}
    if "atelier" in chunks:
        try:
            data = json.loads(_fix_latin1(chunks["atelier"]))
            if isinstance(data, dict):
                info.update(source="atelier", atelier=data)
                req = data.get("request", {}) or {}
                resolved = data.get("resolved", {}) or {}
                info.update(_summary_from_request(req, resolved, data.get("seed")))
                return info
        except ValueError:
            pass
    if "prompt" in chunks:
        try:
            graph = json.loads(_fix_latin1(chunks["prompt"]))
            if isinstance(graph, dict):
                info.update(source="comfyui")
                info.update(summarize_comfy_graph(graph))
                return info
        except ValueError:
            pass
    if "parameters" in chunks:
        info.update(source="a1111")
        info.update(parse_a1111(_fix_latin1(chunks["parameters"])))
    return info


def _summary_from_request(req: dict, resolved: dict, seed: Any) -> dict[str, Any]:
    return {
        "positive": resolved.get("positive", req.get("positive", "")),
        "negative": resolved.get("negative", req.get("negative", "")),
        "model": req.get("model"),
        "loras": [{"name": l.get("name"), "strength": l.get("strength")} for l in req.get("loras") or []],
        "seed": seed if seed is not None else req.get("seed"),
        "steps": req.get("steps"), "cfg": req.get("cfg"),
        "sampler": req.get("sampler"), "scheduler": req.get("scheduler"),
        "width": req.get("width"), "height": req.get("height"),
    }


def summarize_comfy_graph(graph: dict[str, Any]) -> dict[str, Any]:
    """Best-effort extraction of the main settings from an API-format graph."""
    def node(ref: Any) -> tuple[str | None, dict]:
        if isinstance(ref, list) and ref:
            nid = str(ref[0])
            return nid, graph.get(nid, {}) or {}
        return None, {}

    def text_of(ref: Any, depth: int = 0) -> str:
        nid, n = node(ref)
        if not n or depth > 8:
            return ""
        inputs = n.get("inputs", {}) or {}
        for key in ("text", "text_g", "prompt", "string", "value"):
            v = inputs.get(key)
            if isinstance(v, str):
                return v
            if isinstance(v, list):
                return text_of(v, depth + 1)
        for key in ("conditioning", "conditioning_1", "positive", "cond"):
            if key in inputs:
                return text_of(inputs[key], depth + 1)
        return ""

    out: dict[str, Any] = {"loras": []}
    samplers = [(nid, n) for nid, n in graph.items()
                if isinstance(n, dict) and n.get("class_type") in ("KSampler", "KSamplerAdvanced", "SamplerCustom")]
    if samplers:
        samplers.sort(key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0)
        _, ks = samplers[0]
        inp = ks.get("inputs", {}) or {}
        out.update(seed=inp.get("seed", inp.get("noise_seed")), steps=inp.get("steps"), cfg=inp.get("cfg"),
                   sampler=inp.get("sampler_name"), scheduler=inp.get("scheduler"))
        out["positive"] = text_of(inp.get("positive"))
        out["negative"] = text_of(inp.get("negative"))
    for n in graph.values():
        if not isinstance(n, dict):
            continue
        ct = n.get("class_type", "")
        inp = n.get("inputs", {}) or {}
        if ct in ("CheckpointLoaderSimple", "CheckpointLoader") and not out.get("model"):
            out["model"] = inp.get("ckpt_name")
        elif ct in ("UNETLoader", "UnetLoaderGGUF") and not out.get("model"):
            out["model"] = inp.get("unet_name")
        elif ct in ("LoraLoader", "LoraLoaderModelOnly"):
            out["loras"].append({"name": inp.get("lora_name"), "strength": inp.get("strength_model")})
        elif ct in ("EmptyLatentImage", "EmptySD3LatentImage") and not out.get("width"):
            out["width"], out["height"] = inp.get("width"), inp.get("height")
    return out


_A1111_KV = re.compile(r"\s*([\w ]+):\s*(\"[^\"]*\"|[^,]*)(?:,|$)")


def parse_a1111(text: str) -> dict[str, Any]:
    lines = text.strip().split("\n")
    out: dict[str, Any] = {"positive": "", "negative": ""}
    params_line = lines[-1] if lines and "Steps:" in lines[-1] else ""
    body = lines[:-1] if params_line else lines
    pos, neg, in_neg = [], [], False
    for line in body:
        if line.startswith("Negative prompt:"):
            in_neg = True
            line = line[len("Negative prompt:"):].strip()
        (neg if in_neg else pos).append(line)
    out["positive"], out["negative"] = "\n".join(pos).strip(), "\n".join(neg).strip()
    for key, value in _A1111_KV.findall(params_line):
        k = key.strip().lower()
        v = value.strip().strip('"')
        if k == "steps":
            out["steps"] = _num(v)
        elif k == "cfg scale":
            out["cfg"] = _num(v)
        elif k == "seed":
            out["seed"] = _num(v)
        elif k == "sampler":
            out["sampler"] = v
        elif k == "size" and "x" in v:
            w, h = v.split("x", 1)
            out["width"], out["height"] = _num(w), _num(h)
        elif k == "model":
            out["model"] = v
    return out


def _num(v: str) -> Any:
    try:
        f = float(v)
        return int(f) if f.is_integer() else f
    except ValueError:
        return v
