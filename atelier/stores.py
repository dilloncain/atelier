"""Small JSON-backed stores for prompt tools: styles, snippets, favorites,
history and recipes."""

from __future__ import annotations

import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .util import read_json, write_json_atomic

_SNIPPET_NAME = re.compile(r"^[A-Za-z][\w\-]{0,63}$")


class CollectionStore:
    """A list of dicts with ``id`` keys persisted to one JSON file."""

    def __init__(self, path: Path, *, seed: Callable[[], list[dict[str, Any]]] | None = None,
                 cap: int | None = None) -> None:
        self.path = path
        self.cap = cap
        self._lock = threading.Lock()
        data = read_json(path, None)
        if not isinstance(data, list):
            data = seed() if seed else []
            write_json_atomic(path, data)
        self._items: list[dict[str, Any]] = [d for d in data if isinstance(d, dict) and d.get("id")]

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(i) for i in self._items]

    def get(self, item_id: str) -> dict[str, Any] | None:
        with self._lock:
            return next((dict(i) for i in self._items if i["id"] == item_id), None)

    def upsert(self, item: dict[str, Any]) -> dict[str, Any]:
        item = dict(item)
        with self._lock:
            if item.get("id"):
                for idx, existing in enumerate(self._items):
                    if existing["id"] == item["id"]:
                        merged = {**existing, **item, "updated": time.time()}
                        self._items[idx] = merged
                        self._save()
                        return dict(merged)
            item["id"] = item.get("id") or uuid.uuid4().hex[:12]
            item.setdefault("created", time.time())
            self._items.insert(0, item)
            if self.cap:
                self._trim()
            self._save()
            return dict(item)

    def delete(self, item_id: str) -> bool:
        with self._lock:
            before = len(self._items)
            self._items = [i for i in self._items if i["id"] != item_id]
            changed = len(self._items) != before
            if changed:
                self._save()
            return changed

    def reorder(self, ids: list[str]) -> None:
        with self._lock:
            order = {iid: n for n, iid in enumerate(ids)}
            self._items.sort(key=lambda i: order.get(i["id"], len(order)))
            self._save()

    def _trim(self) -> None:
        assert self.cap is not None
        if len(self._items) <= self.cap:
            return
        keep = [i for i in self._items if i.get("starred")]
        rest = [i for i in self._items if not i.get("starred")]
        rest = rest[: max(0, self.cap - len(keep))]
        ids = {i["id"] for i in keep + rest}
        self._items = [i for i in self._items if i["id"] in ids]

    def _save(self) -> None:
        write_json_atomic(self.path, self._items)


def builtin_styles() -> list[dict[str, Any]]:
    styles = [
        ("Anime screencap", "anime screencap, {prompt}, cel shading, flat color", "3d, realistic, photo"),
        ("Painterly", "{prompt}, painterly, oil painting \\(medium\\), visible brush strokes, soft lighting",
         "flat color, cel shading"),
        ("Watercolor", "{prompt}, watercolor \\(medium\\), traditional media, soft edges, paper texture",
         "3d, digital art, harsh lines"),
        ("Ink sketch", "{prompt}, monochrome, greyscale, lineart, ink \\(medium\\), sketch", "color"),
        ("Cinematic light", "{prompt}, cinematic lighting, rim light, volumetric lighting, depth of field, "
                            "dramatic shadows", ""),
        ("Electric accents", "{prompt}, electricity, lightning, electric aura, speed lines, motion blur", ""),
        ("Retro 90s", "{prompt}, 1990s \\(style\\), retro artstyle, film grain", "modern"),
        ("Bold lineart", "{prompt}, thick lineart, bold outlines, vibrant colors, high contrast", "sketch, blurry"),
    ]
    now = time.time()
    return [{"id": f"builtin-{n}", "name": name, "positive": pos, "negative": neg, "builtin": True,
             "created": now} for n, (name, pos, neg) in enumerate(styles)]


def builtin_snippets() -> list[dict[str, Any]]:
    now = time.time()
    return [
        {"id": "snip-quality", "name": "quality", "category": "Quality",
         "text": "masterpiece, best quality, absurdres, highres", "created": now},
        {"id": "snip-neg", "name": "basicneg", "category": "Negative",
         "text": "lowres, worst quality, bad anatomy, bad hands, extra digits, jpeg artifacts, watermark, signature",
         "created": now},
        {"id": "snip-angle", "name": "angle", "category": "Camera",
         "text": "{from above|from below|from side|dutch angle|straight-on}", "created": now},
        {"id": "snip-light", "name": "light", "category": "Lighting",
         "text": "{rim light|backlighting|soft lighting|dramatic lighting|sunlight}", "created": now},
    ]


def validate_snippet(item: dict[str, Any]) -> dict[str, Any]:
    name = str(item.get("name") or "").strip().lstrip("@")
    if not _SNIPPET_NAME.match(name):
        raise ValueError("Snippet names start with a letter and use letters, numbers, - or _ (e.g. @soft_light)")
    return {**item, "name": name, "text": str(item.get("text") or ""),
            "category": str(item.get("category") or "General").strip()[:40] or "General"}


class FavoritesStore:
    """Favourite tags (quick-add chips) and favourite prompt pairs."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        data = read_json(path, {}) or {}
        self._tags: list[str] = [str(t) for t in data.get("tags") or []]
        self._prompts: list[dict[str, Any]] = [p for p in data.get("prompts") or [] if isinstance(p, dict)]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"tags": list(self._tags), "prompts": [dict(p) for p in self._prompts]}

    def toggle_tag(self, tag: str) -> bool:
        tag = tag.strip()
        if not tag:
            raise ValueError("Empty tag")
        with self._lock:
            if tag in self._tags:
                self._tags.remove(tag)
                on = False
            else:
                self._tags.append(tag)
                on = True
            self._save()
        return on

    def set_tags(self, tags: list[str]) -> None:
        with self._lock:
            seen, out = set(), []
            for t in tags:
                t = str(t).strip()
                if t and t not in seen:
                    seen.add(t)
                    out.append(t)
            self._tags = out
            self._save()

    def add_prompt(self, positive: str, negative: str, name: str = "") -> dict[str, Any]:
        item = {"id": uuid.uuid4().hex[:12], "name": name.strip()[:80], "positive": positive,
                "negative": negative, "created": time.time()}
        with self._lock:
            self._prompts.insert(0, item)
            self._save()
        return item

    def delete_prompt(self, item_id: str) -> None:
        with self._lock:
            self._prompts = [p for p in self._prompts if p.get("id") != item_id]
            self._save()

    def _save(self) -> None:
        write_json_atomic(self.path, {"tags": self._tags, "prompts": self._prompts})


def migrated_recipes() -> list[dict[str, Any]]:
    """The prompt presets that shipped with Comfy Companion, kept as recipes."""
    now = time.time()
    old = [
        ("Quality base", "masterpiece, best quality, highly detailed, absurdres",
         "lowres, worst quality, bad quality, jpeg artifacts, blurry, bad anatomy, bad hands, extra digits, "
         "watermark, signature, censor"),
        ("Yoruichi", "1girl, solo, yoruichi_shihoin, bleach, mature female, tall female, long black hair, "
                     "black ponytail, amber eyes, dark skin, tanned skin, muscular female, large breasts, "
                     "narrow waist, seductive smile, looking at viewer, parted lips, blush, sweat, glossy skin",
         "lowres, worst quality, bad quality, censored, bad anatomy, bad hands, child, loli, short hair, "
         "blonde hair, blue eyes, bright skin"),
        ("2koma comic", "2koma, comic, multiple views, storyboard, masterpiece, best quality",
         "lowres, worst quality, bad quality, bad anatomy, watermark"),
        ("Z-Image example", "anime RPG game style, cute anime girl with fluffy fox ears and a big fox tail, long "
                            "wavy blonde hair, blue eyes, pink sweater, oversized winter coat, sitting beside a "
                            "campfire in the wilderness at night",
         "low quality, bad anatomy, extra digits, missing digits, extra limbs, missing limbs"),
    ]
    return [{"id": f"migrated-{n}", "name": name, "request": {"positive": pos, "negative": neg},
             "note": "Imported from Comfy Companion", "created": now - n}
            for n, (name, pos, neg) in enumerate(old)]
