"""Materials helper: runs inside ComfyUI's Python (numpy, Pillow and scipy come with ComfyUI).

Atelier's server is standard library only, so every pixel operation of the Materials page happens here.
Usage: ``python -I materialworker.py <command>`` with a JSON request on stdin; the last line of stdout is the
JSON answer: {"ok": true, ...} or {"ok": false, "error": "..."}.

Commands
  inspect   size, alpha, whether the picture already tiles (seam score) and a preview
  prepare   the picture Comfy Tatami reads: flattened (transparent areas filled with the nearest colour),
            resized to the work size (a multiple of 16)
  heal      the "make it tile" input: the picture rolled by half its size, so the seams form a cross in the
            middle, and the cross-shaped mask the AI repaints
  unroll    roll a healed picture back so its centre is where it was
  metal     a metal mask from clicked colours (ΔE tolerance), with a preview
  finish    the raw Tatami maps -> the deliverables for Unity (Built-in, URP, HDRP), Unreal, Blender, glTF:
            normal flipped to OpenGL where needed, smoothness, packed mask textures, metalness, edge padding
            for UV atlases, previews for the 3D view and a tiling check sheet
  tilesheet 2 × 2 repeat of a picture, to check seams by eye

Conventions
  Comfy Tatami's normal map is DirectX (green = down). Unity, Blender and glTF use OpenGL (green = up), so
  their files get the green channel flipped; Unreal keeps DirectX. Height is per-material normalised, white high.
"""

from __future__ import annotations

import json
import os
import sys
import time

try:
    import numpy as np
    from PIL import Image
    from scipy import ndimage
except Exception as exc:  # pragma: no cover - environment dependent
    print(json.dumps({"ok": False, "fatal": True,
                      "error": f"ComfyUI's Python is missing a package the Materials page needs ({exc})"}))
    sys.exit(1)

Image.MAX_IMAGE_PIXELS = 1 << 30
PREVIEW = 1024          # maps for the 3D preview
STRIP = 512


# -- maths shared with the tests ------------------------------------------------------------------------
def work_size(w: int, h: int, target: int) -> tuple[int, int]:
    """Scale so the longer side is ``target`` (0 = keep, capped at 4096) and round both sides to 16."""
    long = max(w, h)
    t = min(target or long, 4096)
    s = t / long
    return max(16, int(round(w * s / 16)) * 16), max(16, int(round(h * s / 16)) * 16)


def seam_score(rgb: "np.ndarray") -> float:
    """How much the wrap-around edges differ compared with ordinary neighbouring pixels.

    About 1 for a picture that tiles; a photo that doesn't tile usually scores 3 or more.
    """
    a = rgb.astype(np.float32)
    inner_x = np.abs(np.diff(a, axis=1)).mean()
    inner_y = np.abs(np.diff(a, axis=0)).mean()
    edge_x = np.abs(a[:, 0] - a[:, -1]).mean()
    edge_y = np.abs(a[0] - a[-1]).mean()
    return float(max(edge_x / max(inner_x, 1e-3), edge_y / max(inner_y, 1e-3)))


def cross_mask(w: int, h: int, frac: float = 0.12) -> "np.ndarray":
    """A soft cross through the middle (0..1): the band the seam heal repaints after a half roll."""
    bw, bh = max(24, int(w * frac)), max(24, int(h * frac))

    def band(n: int, b: int) -> "np.ndarray":
        d = np.abs(np.arange(n, dtype=np.float32) + 0.5 - n / 2)
        core, soft = b / 2 * 0.6, b / 2
        return np.clip((soft - d) / max(soft - core, 1), 0, 1)

    return np.maximum(band(w, bw)[None, :].repeat(h, 0), band(h, bh)[:, None].repeat(w, 1))


def flip_green(normal: "np.ndarray") -> "np.ndarray":
    out = normal.copy()
    out[..., 1] = 255 - out[..., 1]
    return out


def scale_normal(normal: "np.ndarray", strength: float) -> "np.ndarray":
    """Steeper (>1) or flatter (<1) bumps: scale X and Y, renormalise. Input and output uint8 RGB."""
    if abs(strength - 1.0) < 1e-3:
        return normal
    n = normal.astype(np.float32) / 127.5 - 1.0
    n[..., :2] *= strength
    n[..., 2] = np.maximum(n[..., 2], 1e-3)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.clip(np.round((n + 1.0) * 127.5), 0, 255).astype(np.uint8)


def renormalize(normal: "np.ndarray") -> "np.ndarray":
    n = normal.astype(np.float32) / 127.5 - 1.0
    n[..., 2] = np.maximum(n[..., 2], 1e-3)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.clip(np.round((n + 1.0) * 127.5), 0, 255).astype(np.uint8)


def levels(g: "np.ndarray", gain: float = 1.0, offset: float = 0.0, gamma: float = 1.0) -> "np.ndarray":
    """0..1 float grey -> adjusted 0..1 (gamma, then contrast around 0.5, then offset)."""
    x = np.clip(g, 0, 1)
    if abs(gamma - 1) > 1e-3:
        x = x ** gamma
    x = (x - 0.5) * gain + 0.5 + offset
    return np.clip(x, 0, 1)


def lab(rgb: "np.ndarray") -> "np.ndarray":
    a = rgb.astype(np.float32) / 255
    a = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    x = a @ m.T / np.array([0.9505, 1, 1.089], np.float32)
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def color_mask(rgb: "np.ndarray", points: list, tolerance: float, connected: bool, grow: int) -> "np.ndarray":
    h, w = rgb.shape[:2]
    seeds = []
    for x, y in points:
        x, y = int(min(max(x, 0), w - 1)), int(min(max(y, 0), h - 1))
        patch = rgb[max(0, y - 2):y + 3, max(0, x - 2):x + 3].reshape(-1, 3)
        seeds.append(lab(patch[None]).reshape(-1, 3).mean(0))
    mask = np.zeros((h, w), bool)
    for r0 in range(0, h, STRIP):
        part = lab(rgb[r0:r0 + STRIP])
        best = np.full(part.shape[:2], np.inf, np.float32)
        for c in seeds:
            best = np.minimum(best, np.linalg.norm(part - c, axis=-1))
        mask[r0:r0 + STRIP] = best <= tolerance
    if connected and points:
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3), bool))
        keep = {int(labels[int(min(max(y, 0), h - 1)), int(min(max(x, 0), w - 1))]) for x, y in points} - {0}
        if keep:
            mask = np.isin(labels, list(keep))
    if grow > 0:
        mask = ndimage.distance_transform_edt(~mask) <= grow
    elif grow < 0:
        mask = ndimage.distance_transform_edt(mask) > -grow
    return mask


def pad_from(mask: "np.ndarray") -> "np.ndarray | None":
    """Indices of the nearest pixel inside ``mask`` for every pixel (edge padding for UV atlases)."""
    if mask.all() or not mask.any():
        return None
    return ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)


# -- io -------------------------------------------------------------------------------------------------
def _open_rgba(path: str) -> tuple["np.ndarray", bool]:
    with Image.open(path) as im:
        had_alpha = "A" in im.getbands() or "transparency" in im.info
        return np.asarray(im.convert("RGBA")).copy(), had_alpha


def _grey(path: str, size: tuple[int, int] | None = None) -> "np.ndarray":
    """A grey map as float 0..1 (16-bit PNGs keep their precision)."""
    with Image.open(path) as im:
        if im.mode in ("I;16", "I;16B", "I;16L", "I"):
            arr = np.asarray(im, dtype=np.float32) / (65535.0 if im.mode != "I" or np.asarray(im).max() > 255 else 255.0)
            if size and im.size != tuple(size):
                arr = np.asarray(Image.fromarray(arr, "F").resize(size, Image.BICUBIC))
        else:
            g = im.convert("L")
            if size and g.size != tuple(size):
                g = g.resize(size, Image.BICUBIC)
            arr = np.asarray(g, dtype=np.float32) / 255.0
    return np.clip(arr, 0, 1)


def _rgb(path: str, size: tuple[int, int] | None = None) -> "np.ndarray":
    with Image.open(path) as im:
        im = im.convert("RGB")
        if size and im.size != tuple(size):
            im = im.resize(size, Image.LANCZOS)
        return np.asarray(im).copy()


def _save(arr: "np.ndarray", path: str, mode: str | None = None) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part"
    Image.fromarray(arr, mode).save(tmp, "PNG", compress_level=6)
    os.replace(tmp, path)
    return path


def _save16(g: "np.ndarray", path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part"
    Image.fromarray(np.round(np.clip(g, 0, 1) * 65535).astype(np.uint16)).save(tmp, "PNG")
    os.replace(tmp, path)
    return path


def _u8(g: "np.ndarray") -> "np.ndarray":
    return np.round(np.clip(g, 0, 1) * 255).astype(np.uint8)


def _preview(arr: "np.ndarray", path: str, size: int = PREVIEW) -> str:
    im = Image.fromarray(arr)
    if max(im.size) > size:
        im.thumbnail((size, size), Image.LANCZOS)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part"
    im.save(tmp, "PNG", compress_level=3)
    os.replace(tmp, path)
    return path


# -- commands -------------------------------------------------------------------------------------------
def cmd_inspect(req: dict) -> dict:
    arr, had_alpha = _open_rgba(req["src"])
    h, w = arr.shape[:2]
    vis = arr[..., 3] > 0
    alpha = bool(had_alpha) and not bool(vis.all())
    small = arr
    if max(w, h) > 1024:      # the seam score is about the edges; a smaller copy is plenty
        im = Image.fromarray(arr)
        im.thumbnail((1024, 1024), Image.BILINEAR)
        small = np.asarray(im)
    score = seam_score(small[..., :3]) if not alpha else None
    if req.get("preview"):
        _preview(arr, req["preview"], 1024)
    return {"ok": True, "width": w, "height": h, "alpha": alpha, "cover": round(float(vis.mean()), 4),
            "seam_score": None if score is None else round(score, 2),
            "tiles": bool(score is not None and score < 1.8)}


def cmd_prepare(req: dict) -> dict:
    arr, had_alpha = _open_rgba(req["src"])
    h, w = arr.shape[:2]
    vis = arr[..., 3] > 0
    if not vis.any():
        return {"ok": False, "error": "This picture is fully transparent."}
    rgb = arr[..., :3]
    idx = pad_from(vis) if had_alpha else None
    if idx is not None:
        rgb = rgb[idx[0], idx[1]]
    ww, hh = work_size(w, h, int(req.get("size") or 0))
    im = Image.fromarray(np.ascontiguousarray(rgb))
    if (ww, hh) != (w, h):
        im = im.resize((ww, hh), Image.LANCZOS)
    _save(np.asarray(im), req["out"], "RGB")
    if idx is not None and req.get("mask_out"):
        m = Image.fromarray(np.where(vis, 255, 0).astype(np.uint8), "L")
        _save(np.asarray(m), req["mask_out"], "L")
    return {"ok": True, "width": ww, "height": hh, "source": [w, h], "alpha": idx is not None}


def cmd_heal(req: dict) -> dict:
    rgb = _rgb(req["src"])
    h, w = rgb.shape[:2]
    ww, hh = work_size(w, h, int(req.get("size") or 0))
    if (ww, hh) != (w, h):
        rgb = np.asarray(Image.fromarray(rgb).resize((ww, hh), Image.LANCZOS))
    rolled = np.roll(rgb, (hh // 2, ww // 2), axis=(0, 1))
    _save(np.ascontiguousarray(rolled), req["out"], "RGB")
    m = cross_mask(ww, hh, float(req.get("band", 0.12)))
    _save(_u8(m), req["mask_out"], "L")
    return {"ok": True, "width": ww, "height": hh, "score_before": round(seam_score(rgb), 2)}


def cmd_unroll(req: dict) -> dict:
    rgb = _rgb(req["src"])
    h, w = rgb.shape[:2]
    out = np.roll(rgb, (-(h // 2), -(w // 2)), axis=(0, 1))
    _save(np.ascontiguousarray(out), req["out"], "RGB")
    return {"ok": True, "width": w, "height": h, "seam_score": round(seam_score(out), 2)}


def cmd_metal(req: dict) -> dict:
    rgb = _rgb(req["src"])
    if not req.get("points"):
        return {"ok": False, "error": "Click the metal parts at least once."}
    mask = color_mask(rgb, req["points"], float(req.get("tolerance", 14)), bool(req.get("connected", False)),
                      int(req.get("grow", 0)))
    if not mask.any():
        return {"ok": False, "error": "No pixels matched. Raise the tolerance or click again."}
    _save(np.where(mask, 255, 0).astype(np.uint8), req["out"], "L")
    if req.get("preview"):
        tint = rgb.copy()
        tint[mask] = (tint[mask].astype(np.uint16) // 2 + np.array([110, 90, 20], np.uint16)).clip(0, 255).astype(np.uint8)
        tint[~mask] = (tint[~mask].astype(np.uint16) * 4 // 10).astype(np.uint8)
        _preview(tint, req["preview"], 1024)
    return {"ok": True, "cover": round(float(mask.mean()), 4)}


def _tilesheet(rgb: "np.ndarray", path: str, size: int = 1024) -> str:
    im = Image.fromarray(rgb)
    im.thumbnail((size // 2, size // 2), Image.LANCZOS)
    a = np.asarray(im)
    return _save(np.ascontiguousarray(np.tile(a, (2, 2, 1))), path, "RGB")


def cmd_tilesheet(req: dict) -> dict:
    _tilesheet(_rgb(req["src"]), req["out"], int(req.get("size", 1024)))
    return {"ok": True}


# ---------------------------------------------------------------------------------------------- wear and grime
def periodic_noise(shape: tuple[int, int], cells: float, seed: int, wrap: bool) -> "np.ndarray":
    """Soft value noise, 0..1. With wrap it tiles exactly, so a seamless material stays seamless."""
    h, w = shape
    rng = np.random.default_rng(seed)
    gh, gw = max(2, int(round(cells * h / max(h, w)))), max(2, int(round(cells)))
    grid = rng.random((gh, gw)).astype(np.float32)
    out = ndimage.zoom(grid, (h / gh, w / gw), order=3, mode="grid-wrap" if wrap else "reflect", grid_mode=True)
    out = out[:h, :w]
    if out.shape != (h, w):
        out = np.pad(out, ((0, h - out.shape[0]), (0, w - out.shape[1])), mode="edge")
    lo, hi = float(out.min()), float(out.max())
    return (out - lo) / max(hi - lo, 1e-6)


def fbm(shape: tuple[int, int], cells: float, seed: int, wrap: bool, octaves: int = 3) -> "np.ndarray":
    acc = np.zeros(shape, np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        acc += periodic_noise(shape, cells * (2 ** o), seed + 101 * o, wrap) * amp
        tot += amp
        amp *= 0.5
    return acc / tot


def wear_layers(base, rough, height, ao, opt: dict, wrap: bool) -> tuple:
    """Dirt in the crevices, worn edges, big stains and moss: what makes a clean texture look lived in.

    Everything is worked out in texture space from the height and AO maps, with wrap-around filters and tiling
    noise, so a seamless material stays seamless. Returns the changed (base, rough, ao) and the grime mask.
    """
    dirt, edges = float(opt.get("wear_dirt", 0)), float(opt.get("wear_edges", 0))
    stains, moss = float(opt.get("wear_stains", 0)), float(opt.get("wear_moss", 0))
    if max(dirt, edges, stains, moss) <= 0.001 or base is None:
        return base, rough, ao, None
    shape = base.shape[:2]
    seed = int(opt.get("wear_seed", 7)) & 0x7FFFFFFF
    scale = float(opt.get("wear_scale", 0.5))          # 0 = fine, 1 = big blotches
    mode = "wrap" if wrap else "reflect"
    side = max(shape)
    if height is None:                                    # no height asked for: the base colour's brightness stands in
        height = ndimage.gaussian_filter(base.astype(np.float32).mean(-1) / 255.0, 1.5, mode=mode)
    hb = ndimage.gaussian_filter(height, side / 96, mode=mode)
    cav = np.clip((hb - height) * 6.0, 0, 1)             # lower than the surroundings: crevices, joints
    edge = np.clip((height - hb) * 6.0, 0, 1)            # higher than the surroundings: corners and ridges
    occl = 1 - ao if ao is not None else cav
    big = fbm(shape, 2 + (1 - scale) * 6, seed, wrap)
    fine = fbm(shape, 24 + (1 - scale) * 40, seed + 7, wrap)
    f = base.astype(np.float32) / 255.0
    r = rough if rough is not None else np.full(shape, 0.6, np.float32)

    grime = np.zeros(shape, np.float32)
    if dirt > 0:      # dirt where it belongs: crevices and occluded spots, more in some areas than others
        d = np.clip((cav * 0.7 + occl * 0.6) * (0.55 + 0.9 * big) * (0.75 + 0.5 * fine), 0, 1)
        grime = np.maximum(grime, np.clip(d * dirt * 1.4, 0, 1))
    if stains > 0:    # big soft stains and colour shifts (rain marks, damp, sun-bleach)
        st = np.clip((big - 0.45) * 3.0, 0, 1) * (0.6 + 0.4 * fine)
        grime = np.maximum(grime, st * stains * 0.8)
    col = np.array(opt.get("wear_dirt_color") or [0.23, 0.19, 0.15], np.float32)
    f = f * (1 - grime[..., None] * 0.85) + col * grime[..., None] * 0.85
    r = np.clip(r + grime * 0.25, 0, 1)                   # dirt is matte
    if ao is not None:
        ao = np.clip(ao * (1 - grime * 0.3), 0, 1)

    if moss > 0:      # moss and damp in the crevices, in patches
        patches = fbm(shape, 3 + (1 - scale) * 5, seed + 31, wrap)
        mm = np.clip((cav * 0.8 + occl * 0.4) * np.clip((patches - 0.35) * 2.5, 0, 1) * (0.6 + 0.8 * fine), 0, 1)
        mm = np.clip(mm * moss * 1.6, 0, 1)
        green = np.array([0.20, 0.27, 0.09], np.float32) * (0.75 + 0.5 * fine[..., None])
        f = f * (1 - mm[..., None]) + green * mm[..., None]
        r = np.clip(r * (1 - mm) + 0.9 * mm, 0, 1)
        grime = np.maximum(grime, mm)

    if edges > 0:     # worn, chipped and polished edges: lighter, less saturated and smoother
        chips = np.clip((fine - 0.5) * 4 + 0.5, 0, 1)
        e = np.clip(edge * 1.5 * (0.35 + 0.65 * chips) * edges * 1.5, 0, 1)
        grey = f.mean(-1, keepdims=True)
        worn = np.clip((grey + (f - grey) * 0.55) * 1.35 + 0.04, 0, 1)
        f = f * (1 - e[..., None]) + worn * e[..., None]
        r = np.clip(r - e * 0.25, 0, 1)
    base = np.clip(np.round(f * 255), 0, 255).astype(np.uint8)
    return base, (r if rough is not None else rough), ao, grime


TARGETS = ("unity", "urp", "hdrp", "poiyomi", "liltoon", "unreal", "blender", "gltf")


def cmd_finish(req: dict) -> dict:
    """Raw Tatami maps -> deliverables. ``raw`` maps names to ComfyUI outputs (any subset of the five)."""
    t0 = time.time()
    raw = req["raw"]
    out_dir, stem = req["out_dir"], req["stem"]
    os.makedirs(out_dir, exist_ok=True)
    first = next(iter(raw.values()))
    with Image.open(first) as im:
        work = im.size
    size = tuple(req.get("size") or work)                 # final size (w, h)
    opt = req.get("options") or {}
    files: dict[str, str] = {}

    # alpha / UV islands (atlas mode): pad every map outward so mipmaps don't bleed the background in
    mask = None
    if req.get("island_mask"):
        with Image.open(req["island_mask"]) as im:
            m = im.convert("L")
            if m.size != size:
                m = m.resize(size, Image.NEAREST)
            mask = np.asarray(m) >= 128
    idx = pad_from(mask) if mask is not None and opt.get("pad", True) else None

    def pad(a: "np.ndarray") -> "np.ndarray":
        return a if idx is None else a[idx[0], idx[1]]

    # base colour
    base = None
    if req.get("basecolor_from") and os.path.isfile(req["basecolor_from"]):
        base = _rgb(req["basecolor_from"], size)
    elif "basecolor" in raw:
        base = _rgb(raw["basecolor"], size)
    if base is not None:
        if abs(float(opt.get("base_saturation", 1)) - 1) > 1e-3 or abs(float(opt.get("base_brightness", 1)) - 1) > 1e-3:
            f = base.astype(np.float32)
            grey = f.mean(-1, keepdims=True)
            f = (grey + (f - grey) * float(opt.get("base_saturation", 1))) * float(opt.get("base_brightness", 1))
            base = np.clip(np.round(f), 0, 255).astype(np.uint8)
        base = pad(base)

    # normal (DirectX from Tatami)
    normal_dx = None
    if "normal" in raw:
        n = _rgb(raw["normal"], size)
        n = renormalize(n) if size != work else n
        n = scale_normal(n, float(opt.get("normal_strength", 1.0)))
        if mask is not None:
            flat = np.array([128, 128, 255], np.uint8)
            n = np.where(mask[..., None], n, flat)
        normal_dx = pad(n) if idx is not None else n
    normal_gl = flip_green(normal_dx) if normal_dx is not None else None

    rough = None
    if "roughness" in raw:
        rough = levels(_grey(raw["roughness"], size), float(opt.get("rough_contrast", 1)), float(opt.get("rough_offset", 0)))
        rough = pad(rough)
    ao = None
    if "ao" in raw:
        ao = _grey(raw["ao"], size)
        k = float(opt.get("ao_strength", 1))
        ao = np.clip(1 - (1 - ao) * k, 0, 1)
        if mask is not None:
            ao = np.where(mask, ao, 1.0)
        ao = pad(ao)
    height = None
    if "height" in raw:
        height = levels(_grey(raw["height"], size), float(opt.get("height_contrast", 1)), 0.0)
        height = pad(height)

    # wear and grime (optional): dirt, stains, moss, worn edges, worked out before the alpha padding is final
    base, rough, ao, grime = wear_layers(base, rough, height, ao, opt, bool(req.get("tile")))
    if grime is not None and mask is not None:
        grime = np.where(mask, grime, 0)

    # metalness: none, all, or a mask (clicked colours or a painted file); "workaround" for Tatami's missing map
    metal_mode = opt.get("metal", "none")
    metal = None
    if metal_mode == "all":
        metal = np.ones(size[::-1], np.float32)
    elif metal_mode == "mask" and req.get("metal_mask") and os.path.isfile(req["metal_mask"]):
        g = _grey(req["metal_mask"], size)
        metal = ndimage.gaussian_filter(g, float(opt.get("metal_soften", 0.6))) if opt.get("metal_soften", 0.6) else g
    if metal is not None:
        metal = pad(np.clip(metal * float(opt.get("metal_value", 1.0)), 0, 1).astype(np.float32))
        if rough is not None and float(opt.get("metal_polish", 0)) > 0:      # metal parts a bit glossier
            rough = np.clip(rough - metal * float(opt.get("metal_polish", 0)), 0, 1)
    zeros = np.zeros(size[::-1], np.float32)
    ones = np.ones(size[::-1], np.float32)
    met = metal if metal is not None else zeros
    smooth = 1 - rough if rough is not None else np.full(size[::-1], 0.5, np.float32)

    a_out = None
    if mask is not None and opt.get("keep_alpha", True):
        a_out = np.where(mask, 255, 0).astype(np.uint8)

    def base_png(path: str) -> str:
        if a_out is not None:
            return _save(np.dstack([base, a_out]), path, "RGBA")
        return _save(base, path, "RGB")

    targets = [t for t in (req.get("targets") or ["unity"]) if t in TARGETS]
    p = lambda folder, name: os.path.join(out_dir, folder, f"{stem}_{name}.png")  # noqa: E731

    # common source maps (any engine can use them)
    src = {}
    if base is not None:
        src["basecolor"] = base_png(p("maps", "basecolor"))
    if normal_gl is not None:
        src["normal_gl"] = _save(normal_gl, p("maps", "normal_gl"), "RGB")
        src["normal_dx"] = _save(normal_dx, p("maps", "normal_dx"), "RGB")
    if height is not None:
        src["height"] = _save16(height, p("maps", "height"))
    if rough is not None:
        src["roughness"] = _save(_u8(rough), p("maps", "roughness"), "L")
    if ao is not None:
        src["ao"] = _save(_u8(ao), p("maps", "ao"), "L")
    if metal is not None:
        src["metallic"] = _save(_u8(metal), p("maps", "metallic"), "L")
    if grime is not None:      # where the wear went, for blending decals or a second material in an engine
        src["grime"] = _save(_u8(grime), p("maps", "grime"), "L")
    files.update({f"maps/{k}": v for k, v in src.items()})

    for t in targets:
        if t in ("unity", "urp"):
            folder = "unity_builtin" if t == "unity" else "unity_urp"
            if base is not None:
                files[f"{t}/albedo"] = base_png(p(folder, "albedo"))
            if normal_gl is not None:
                files[f"{t}/normal"] = _save(normal_gl, p(folder, "normal"), "RGB")
            # Standard and URP Lit: metallic in R, smoothness in A
            files[f"{t}/metallic_smoothness"] = _save(np.dstack([_u8(met), _u8(met), _u8(met), _u8(smooth)]),
                                                      p(folder, "metallic_smoothness"), "RGBA")
            if ao is not None:
                files[f"{t}/occlusion"] = _save(_u8(ao), p(folder, "occlusion"), "L")
            if height is not None:
                files[f"{t}/height"] = _save(_u8(height), p(folder, "height"), "L")
        elif t == "hdrp":
            if base is not None:
                files["hdrp/basecolor"] = base_png(p("unity_hdrp", "basecolor"))
            if normal_gl is not None:
                files["hdrp/normal"] = _save(normal_gl, p("unity_hdrp", "normal"), "RGB")
            # HDRP mask map: R metallic, G ambient occlusion, B detail mask, A smoothness
            files["hdrp/maskmap"] = _save(np.dstack([_u8(met), _u8(ao if ao is not None else ones), _u8(ones), _u8(smooth)]),
                                          p("unity_hdrp", "maskmap"), "RGBA")
            if height is not None:
                files["hdrp/height"] = _save16(height, p("unity_hdrp", "height"))
        elif t == "unreal":
            if base is not None:
                files["unreal/basecolor"] = base_png(p("unreal", "BaseColor"))
            if normal_dx is not None:
                files["unreal/normal"] = _save(normal_dx, p("unreal", "Normal"), "RGB")
            # ORM: R occlusion, G roughness, B metallic
            files["unreal/orm"] = _save(np.dstack([_u8(ao if ao is not None else ones),
                                                   _u8(rough if rough is not None else 1 - smooth), _u8(met)]),
                                        p("unreal", "ORM"), "RGB")
            if height is not None:
                files["unreal/height"] = _save16(height, p("unreal", "Height"))
        elif t == "gltf":
            if base is not None:
                files["gltf/basecolor"] = base_png(p("gltf", "baseColor"))
            if normal_gl is not None:
                files["gltf/normal"] = _save(normal_gl, p("gltf", "normal"), "RGB")
            # glTF metallicRoughness: G roughness, B metallic; occlusion reads R (packed here too)
            files["gltf/orm"] = _save(np.dstack([_u8(ao if ao is not None else ones),
                                                 _u8(rough if rough is not None else 1 - smooth), _u8(met)]),
                                      p("gltf", "occlusionRoughnessMetallic"), "RGB")
        elif t == "poiyomi":     # Poiyomi Toon: normal OpenGL, AO in R of "AO Maps", Mochie packed PBR map
            if base is not None:
                files["poiyomi/albedo"] = base_png(p("unity_poiyomi", "albedo"))
            if normal_gl is not None:
                files["poiyomi/normal"] = _save(normal_gl, p("unity_poiyomi", "normal"), "RGB")
            # Reflections & Specular (Mochie) packed: R metallic, G smoothness, B reflection mask, A specular mask
            files["poiyomi/packed"] = _save(np.dstack([_u8(met), _u8(smooth), _u8(ones), _u8(ones)]),
                                            p("unity_poiyomi", "metallic_smoothness_packed"), "RGBA")
            if ao is not None:
                files["poiyomi/ao"] = _save(_u8(ao), p("unity_poiyomi", "ao"), "L")
        elif t == "liltoon":     # lilToon: grey smoothness and metallic maps, AO as the shadow border mask
            if base is not None:
                files["liltoon/albedo"] = base_png(p("unity_liltoon", "albedo"))
            if normal_gl is not None:
                files["liltoon/normal"] = _save(normal_gl, p("unity_liltoon", "normal"), "RGB")
            files["liltoon/smoothness"] = _save(_u8(smooth), p("unity_liltoon", "smoothness"), "L")
            files["liltoon/metallic"] = _save(_u8(met), p("unity_liltoon", "metallic"), "L")
            if ao is not None:
                files["liltoon/ao"] = _save(_u8(ao), p("unity_liltoon", "ao"), "L")
        elif t == "blender":
            pass                     # the Blender script reads the maps/ folder

    # previews for the 3D view (sRGB colour, OpenGL normal, grey data maps) and a tiling sheet
    prev_dir = req.get("preview_dir") or os.path.join(out_dir, ".preview")
    previews = {}
    if base is not None:
        previews["basecolor"] = _preview(base, os.path.join(prev_dir, "basecolor.png"))
        _tilesheet(base, os.path.join(prev_dir, "tilesheet.png"))
        previews["tilesheet"] = os.path.join(prev_dir, "tilesheet.png")
    if normal_gl is not None:
        previews["normal"] = _preview(normal_gl, os.path.join(prev_dir, "normal.png"))
    if rough is not None:
        previews["roughness"] = _preview(_u8(rough), os.path.join(prev_dir, "roughness.png"))
    if ao is not None:
        previews["ao"] = _preview(_u8(ao), os.path.join(prev_dir, "ao.png"))
    if height is not None:
        previews["height"] = _preview(_u8(height), os.path.join(prev_dir, "height.png"))
    if metal is not None:
        previews["metallic"] = _preview(_u8(metal), os.path.join(prev_dir, "metallic.png"))
    stats = {}
    if base is not None:
        stats["seam_score"] = round(seam_score(base), 2)
    if rough is not None:
        stats["roughness_mean"] = round(float(rough.mean()), 3)
    if grime is not None:
        stats["grime_cover"] = round(float((grime > 0.25).mean()), 4)
    if metal is not None:
        stats["metal_cover"] = round(float((metal > 0.5).mean()), 4)
    return {"ok": True, "files": files, "previews": previews, "width": size[0], "height": size[1],
            "stats": stats, "seconds": round(time.time() - t0, 1)}


COMMANDS = {"inspect": cmd_inspect, "prepare": cmd_prepare, "heal": cmd_heal, "unroll": cmd_unroll,
            "metal": cmd_metal, "finish": cmd_finish, "tilesheet": cmd_tilesheet}


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        req = json.loads(sys.stdin.read() or "{}")
        fn = COMMANDS.get(cmd)
        out = fn(req) if fn else {"ok": False, "error": f"unknown command {cmd!r}"}
    except MemoryError:
        out = {"ok": False, "error": "Not enough memory for this picture."}
    except Exception as exc:  # report it; Atelier shows the message
        out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write("\n" + json.dumps(out) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
