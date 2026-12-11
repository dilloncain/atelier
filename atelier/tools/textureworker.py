"""Texture helper: runs inside ComfyUI's Python (numpy, Pillow and scipy come with ComfyUI).

Atelier's server is standard library only, so every pixel operation of the Texture page happens here.
Usage: ``python -I textureworker.py <command>`` with a JSON request on stdin; the last line of stdout is the
JSON answer: {"ok": true, ...} or {"ok": false, "error": "..."}.

Commands
  prepare  read an RGBA atlas once: island mask, background filled with the nearest island colour, previews
  tiles    the tile grid for a tile size / overlap / minimum island cover (numbers match island_pass.py)
  cut      write the chosen tiles (background already filled) as RGB PNGs for ComfyUI
  crop     write one square crop (for the seed check)
  blend    feather the finished tiles back in, only inside the islands; alpha and every other pixel unchanged;
           optional fine-detail-only (high pass) and skip-small-islands; check sheet and before/after picture

The behaviour follows Sildar's island_pass.py (tested 2026-12-05). The blend runs in horizontal strips so an
8192 px atlas needs a few hundred MB instead of several GB; the result is identical to the whole-image maths.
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
                      "error": f"ComfyUI's Python is missing a package the Texture page needs ({exc})"}))
    sys.exit(1)

Image.MAX_IMAGE_PIXELS = 1 << 30   # 16k × 16k atlases are fine; Pillow's bomb check would refuse 8192²+
PREVIEW = 2048
STRIP = 512


# -- maths shared with the tests ------------------------------------------------------------------------
def tile_starts(size: int, tile: int, overlap: int) -> list[int]:
    """Tile origins along one side, spread evenly from edge to edge.

    island_pass.py stepped by ``tile - overlap`` and pushed the last tile flush with the far edge, so when the
    sizes didn't divide (768 px tiles on a 4096 atlas) the last row and column bunched up. Here the same number
    of tiles is spaced evenly (on an 8 px grid), so every overlap is at least ``overlap``. When the step divides
    the atlas (1024 / 256 on 4096) the positions are the same as before.
    """
    if size <= tile:
        return [0]
    span = size - tile
    n = -(-span // (tile - overlap))                       # steps needed, rounded up
    starts = [min(span, round(i * span / n / 8) * 8) for i in range(n)] + [span]
    return sorted(set(starts))


def ramp(tile: int, overlap: int) -> "np.ndarray":
    """Feather weights: 1 in the middle, falling linearly to near 0 across ``overlap`` at every edge."""
    r = np.ones(tile, np.float32)
    if overlap > 0:
        x = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
        r[:overlap] = x
        r[-overlap:] = x[::-1]
    return np.outer(r, r)


def effective_tile(tile: int, width: int, height: int) -> int:
    """A tile can't be larger than the atlas; keep it a multiple of 8 for the VAE."""
    return max(64, min(tile, width, height) // 8 * 8)


def grid(isl: "np.ndarray", tile: int, overlap: int, min_cover: float) -> list[list]:
    """Tiles that islands cover by at least ``min_cover``, numbered row by row like island_pass.py."""
    h, w = isl.shape
    integ = np.zeros((h + 1, w + 1), np.int64)
    integ[1:, 1:] = isl.astype(np.int32).cumsum(0).cumsum(1)
    out = []
    for y in tile_starts(h, tile, overlap):
        for x in tile_starts(w, tile, overlap):
            y1, x1 = min(y + tile, h), min(x + tile, w)
            n = integ[y1, x1] - integ[y, x1] - integ[y1, x] + integ[y, x]
            cov = float(n) / float((y1 - y) * (x1 - x))
            if cov >= min_cover:
                out.append([len(out), y, x, round(cov, 4)])
    return out


def lab(rgb: "np.ndarray") -> "np.ndarray":
    a = rgb.astype(np.float32) / 255
    a = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    x = a @ m.T / np.array([0.9505, 1, 1.089], np.float32)
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def blend_into(arr: "np.ndarray", filled: "np.ndarray", isl: "np.ndarray", results: list[tuple[int, int, "np.ndarray"]],
               tile: int, overlap: int, detail_sigma: float = 0.0, keep_mask: "np.ndarray | None" = None,
               strip: int = STRIP) -> "np.ndarray":
    """Return a copy of ``arr`` (RGBA) with the tile results feathered in, inside the islands only.

    Where only one tile covers a pixel the ramp fades to the original (no hard square edge); where tiles
    overlap their weights sum to 1 and the original gets none. Same maths as island_pass.py, done strip by
    strip: each strip is padded by the Gaussian's reach, so the high pass matches the whole-image result.
    """
    h, w = isl.shape
    new = arr.copy()
    win = ramp(tile, overlap)
    pad = int(4.0 * detail_sigma + 0.5) + 1 if detail_sigma > 0 else 0
    for r0 in range(0, h, strip):
        r1 = min(h, r0 + strip)
        p0, p1 = max(0, r0 - pad), min(h, r1 + pad)
        acc = np.zeros((p1 - p0, w, 3), np.float32)
        wsum = np.zeros((p1 - p0, w), np.float32)
        for y, x, res in results:
            a0, a1 = max(p0, y), min(p1, y + tile)
            if a0 >= a1:
                continue
            ty0, ty1 = a0 - y, a1 - y
            acc[a0 - p0:a1 - p0, x:x + tile] += res[ty0:ty1].astype(np.float32) * win[ty0:ty1, :, None]
            wsum[a0 - p0:a1 - p0, x:x + tile] += win[ty0:ty1]
        if not wsum.any():
            continue
        orig = filled[p0:p1].astype(np.float32)
        keep = np.clip(1.0 - wsum, 0, 1)
        has = wsum > 0
        blended = orig.copy()
        blended[has] = (acc[has] + orig[has] * keep[has, None]) / (wsum[has] + keep[has])[:, None]
        if detail_sigma > 0:
            # low frequencies (colour, soft shading, shapes) from the original, fine detail from the AI
            for c in range(3):
                blended[..., c] = (blended[..., c] - ndimage.gaussian_filter(blended[..., c], detail_sigma)
                                   + ndimage.gaussian_filter(orig[..., c], detail_sigma))
        s0, s1 = r0 - p0, r1 - p0
        m = isl[r0:r1] & has[s0:s1]
        if keep_mask is not None:
            m &= keep_mask[r0:r1]
        part = new[r0:r1, :, :3]
        part[m] = np.clip(np.round(blended[s0:s1][m]), 0, 255).astype(np.uint8)
    return new


def speck_area(height: int, width: int) -> int:
    """Largest spot (in px) that counts as a speck: about 150 px on a 4096² atlas, scaled with the atlas."""
    return max(16, round(150 * height * width / 4096 ** 2))


def remove_specks(arr: "np.ndarray", new: "np.ndarray", threshold: float = 15.0, max_area: int | None = None,
                  strip: int = STRIP) -> dict:
    """Put back the source pixels of tiny isolated spots the AI changed a lot (white dots on skin).

    A speck is a connected spot where the colour moved by more than ``threshold`` ΔE and that covers at most
    ``max_area`` pixels; it and a 2 px ring around it get the source pixels back. Bigger changes are left alone.
    Changes ``new`` in place and returns {"count", "px"}.
    """
    h, w = new.shape[:2]
    max_area = max_area or speck_area(h, w)
    hot = np.zeros((h, w), bool)
    for r0 in range(0, h, strip):
        r1 = min(h, r0 + strip)
        changed = np.any(arr[r0:r1, :, :3] != new[r0:r1, :, :3], axis=-1)
        if not changed.any():
            continue
        de = np.linalg.norm(lab(new[r0:r1, :, :3][changed]) - lab(arr[r0:r1, :, :3][changed]), axis=-1)
        part = hot[r0:r1]
        part[changed] = de > threshold
    if not hot.any():
        return {"count": 0, "px": 0}
    labels, n = ndimage.label(hot, structure=np.ones((3, 3), bool))
    sizes = np.bincount(labels.ravel())
    small = sizes <= max_area
    small[0] = False
    if not small.any():
        return {"count": 0, "px": 0}
    count = int(small.sum())
    mask = np.zeros((h, w), bool)
    for i, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None or not small[i]:
            continue
        y0, y1 = max(0, sl[0].start - 3), min(h, sl[0].stop + 3)
        x0, x1 = max(0, sl[1].start - 3), min(w, sl[1].stop + 3)
        local = ndimage.binary_dilation(labels[y0:y1, x0:x1] == i, iterations=2)
        mask[y0:y1, x0:x1] |= local
    mask &= np.any(arr[..., :3] != new[..., :3], axis=-1)     # only pixels the pass changed
    new[..., :3][mask] = arr[..., :3][mask]
    return {"count": count, "px": int(mask.sum())}


# -- commands ------------------------------------------------------------------------------------------
def _load_rgba(path: str) -> "np.ndarray":
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA")).copy()


def _save_png(arr: "np.ndarray", path: str, mode: str) -> None:
    tmp = path + ".part"
    Image.fromarray(arr, mode).save(tmp, "PNG", compress_level=6)
    os.replace(tmp, path)


def _preview(arr: "np.ndarray", path: str, size: int = PREVIEW) -> None:
    im = Image.fromarray(arr)
    im.thumbnail((size, size), Image.LANCZOS)
    tmp = path + ".part"
    im.save(tmp, "PNG", compress_level=3)
    os.replace(tmp, path)


def cmd_prepare(req: dict) -> dict:
    src, work = req["src"], req["work"]
    os.makedirs(work, exist_ok=True)
    stamp = req.get("stamp")
    meta_path = os.path.join(work, "meta.json")
    if stamp and os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        if meta.get("stamp") == stamp and all(os.path.isfile(os.path.join(work, f))
                                              for f in ("island.npy", "filled.npy", "preview.png")):
            return {"ok": True, **meta, "cached": True}
    t0 = time.time()
    with Image.open(src) as im:
        had_alpha = "A" in im.getbands() or "transparency" in im.info
        arr = np.asarray(im.convert("RGBA")).copy()
    h, w = arr.shape[:2]
    isl = arr[..., 3] > 0
    cover = float(isl.mean())
    if not isl.any():
        return {"ok": False, "error": "This picture is fully transparent: there are no UV islands to work on."}
    # nearest island colour into the empty background (AI input only; the saved result keeps the original)
    if isl.all():
        filled = arr[..., :3]
    else:
        idx = ndimage.distance_transform_edt(~isl, return_distances=False, return_indices=True)
        filled = arr[..., :3][idx[0], idx[1]]
        del idx
    np.save(os.path.join(work, "island.npy"), isl)
    np.save(os.path.join(work, "filled.npy"), np.ascontiguousarray(filled))
    _preview(arr, os.path.join(work, "preview.png"))
    _, islands = ndimage.label(isl[::4, ::4])
    meta = {"stamp": stamp, "width": w, "height": h, "cover": round(cover, 4), "islands": int(islands),
            "alpha": bool(had_alpha), "seconds": round(time.time() - t0, 1)}
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    return {"ok": True, **meta, "cached": False}


def cmd_tiles(req: dict) -> dict:
    isl = np.load(os.path.join(req["work"], "island.npy"), mmap_mode="r")
    h, w = isl.shape
    tile = effective_tile(int(req["tile"]), w, h)
    overlap = max(0, min(int(req["overlap"]), tile // 2))
    return {"ok": True, "tile": tile, "overlap": overlap,
            "tiles": grid(np.asarray(isl), tile, overlap, float(req.get("min_cover", 0.02)))}


def cmd_cut(req: dict) -> dict:
    filled = np.load(os.path.join(req["work"], "filled.npy"), mmap_mode="r")
    tile = int(req["tile"])
    os.makedirs(req["out_dir"], exist_ok=True)
    files = {}
    for n, y, x in req["tiles"]:
        path = os.path.join(req["out_dir"], f"t{int(n):02d}.png")
        _save_png(np.ascontiguousarray(filled[y:y + tile, x:x + tile]), path, "RGB")
        files[str(n)] = path
    return {"ok": True, "files": files}


def cmd_crop(req: dict) -> dict:
    filled = np.load(os.path.join(req["work"], "filled.npy"), mmap_mode="r")
    x, y, size = (int(v) for v in req["box"])
    os.makedirs(os.path.dirname(req["out"]), exist_ok=True)
    _save_png(np.ascontiguousarray(filled[y:y + size, x:x + size]), req["out"], "RGB")
    return {"ok": True}


def cmd_blend(req: dict) -> dict:
    t0 = time.time()
    work = req["work"]
    arr = _load_rgba(req["src"])
    isl = np.load(os.path.join(work, "island.npy"))
    filled = np.load(os.path.join(work, "filled.npy"), mmap_mode="r")
    if isl.shape != arr.shape[:2]:
        return {"ok": False, "error": "The source picture changed since it was opened. Open it again."}
    tile, overlap = int(req["tile"]), int(req["overlap"])
    results = []
    for r in req["results"]:
        with Image.open(r["path"]) as im:
            res = np.asarray(im.convert("RGB"))
        if res.shape[:2] != (tile, tile):
            return {"ok": False, "error": f"Tile {r['n']} came back at the wrong size ({res.shape[1]}×{res.shape[0]})."}
        results.append((int(r["y"]), int(r["x"]), res))
    keep_mask = None
    changed_islands = None
    min_island = int(req.get("min_island") or 0)
    if min_island > 0:
        labels, n_full = ndimage.label(isl)
        sizes = np.bincount(labels.ravel())
        big = sizes >= min_island
        big[0] = False
        keep_mask = big[labels]
        changed_islands = [int(big.sum()), int(n_full)]
        del labels
    new = blend_into(arr, filled, isl, results, tile, overlap, float(req.get("detail_sigma") or 0), keep_mask)
    specks = remove_specks(arr, new) if req.get("clean_specks", True) else None
    _save_png(new, req["out"], "RGBA")

    # check sheet: colour shift (CIE ΔE) on a quarter-size copy, overall and per island
    a4, n4 = arr[::4, ::4, :3], new[::4, ::4, :3]
    changed4 = np.any(a4 != n4, axis=-1)
    lab0, lab1 = lab(a4), lab(n4)
    de = np.linalg.norm(lab1 - lab0, axis=-1)
    covered = np.zeros(isl.shape, bool)
    for y, x, _ in results:
        covered[y:y + tile, x:x + tile] = True
    m4 = (isl & covered)[::4, ::4]
    if keep_mask is not None:
        m4 &= keep_mask[::4, ::4]
    labels4, nlab = ndimage.label(isl[::4, ::4])
    per_island = []
    for i in range(1, nlab + 1):
        sel = (labels4 == i) & m4
        if sel.sum() < 200:
            continue
        per_island.append({"island": i, "px": int(sel.sum()), "de": round(float(de[sel].mean()), 2),
                           "dl": round(float((lab1[..., 0] - lab0[..., 0])[sel].mean()), 2),
                           "db": round(float((lab1[..., 2] - lab0[..., 2])[sel].mean()), 2)})
    skipped = []
    if keep_mask is not None:
        k4 = keep_mask[::4, ::4]
        for i, sl in enumerate(ndimage.find_objects(labels4), 1):
            if sl is None:
                continue
            sel = labels4[sl] == i
            if not (k4[sl] & sel).any():
                skipped.append({"island": i, "px": int(sel.sum()),
                                "x": int((sl[1].start + sl[1].stop) * 2), "y": int((sl[0].start + sl[0].stop) * 2)})
    per_tile = []
    for r in req["results"]:
        y4, x4, t4 = int(r["y"]) // 4, int(r["x"]) // 4, tile // 4
        sel = m4[y4:y4 + t4, x4:x4 + t4]
        if sel.any():
            per_tile.append({"tile": int(r["n"]), "de": round(float(de[y4:y4 + t4, x4:x4 + t4][sel].mean()), 2)})
    stats = {"mean_de": round(float(de[m4].mean()), 2) if m4.any() else 0.0,
             "p95_de": round(float(np.percentile(de[m4], 95)), 2) if m4.any() else 0.0,
             "changed_px_quarter": int(changed4.sum()), "islands": per_island, "tiles": per_tile,
             "changed_islands": changed_islands, "skipped_islands": skipped, "specks": specks}
    side = Image.new("RGB", (2048, 1024))
    side.paste(Image.fromarray(np.ascontiguousarray(arr[..., :3])).resize((1024, 1024), Image.LANCZOS), (0, 0))
    side.paste(Image.fromarray(np.ascontiguousarray(new[..., :3])).resize((1024, 1024), Image.LANCZOS), (1024, 0))
    side.save(req["before_after"], "PNG")
    if req.get("preview"):
        _preview(new, req["preview"])
    return {"ok": True, "stats": stats, "seconds": round(time.time() - t0, 1)}


COMMANDS = {"prepare": cmd_prepare, "tiles": cmd_tiles, "cut": cmd_cut, "crop": cmd_crop, "blend": cmd_blend}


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
