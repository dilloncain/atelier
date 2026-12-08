"""Booru tag autocomplete.

Uses the tag lists that ship with Krita's AI Diffusion plugin (Danbooru,
CSV ``tag,type,count,aliases``) or any CSV dropped into ``data/tags``.
"""

from __future__ import annotations

import bisect
import csv
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .prompts import escape_tag

log = logging.getLogger(__name__)

CATEGORIES = {0: "general", 1: "artist", 3: "copyright", 4: "character", 5: "meta"}
#: Never suggested (they can still be typed). Keeps suggestions away from
#: content involving minors.
BLOCKED = {"loli", "shota", "child", "children", "toddler", "aged_down", "kindergarten", "kindergarten_uniform",
           "elementary_school", "younger", "lolicon", "shotacon", "baby", "infant", "underage",
           "bestiality", "zoophilia"}
BLOCKED_PARTS = ("loli", "shota", "toddler", "kindergarten", "elementary_school", "underage")


@dataclass(frozen=True)
class Tag:
    name: str          # danbooru form, underscores
    category: int
    count: int
    aliases: tuple[str, ...]


class TagIndex:
    def __init__(self, sources: Callable[[], list[Path]]) -> None:
        self._sources = sources
        self._lock = threading.Lock()
        self._loaded_from: tuple[str, ...] | None = None
        self._tags: list[Tag] = []
        self._keys: list[tuple[str, int]] = []   # (searchable key, tag index), sorted

    def _load(self) -> None:
        paths = tuple(str(p) for p in self._sources() if p.is_file())
        if paths == self._loaded_from:
            return
        tags: dict[str, Tag] = {}
        for p in paths:
            try:
                with open(p, newline="", encoding="utf-8", errors="replace") as fh:
                    reader = csv.reader(fh)
                    for row in reader:
                        if not row or row[0] == "tag":
                            continue
                        name = row[0].strip()
                        if not name or self._blocked(name):
                            continue
                        try:
                            category = int(row[1]) if len(row) > 1 and row[1].strip() else 0
                            count = int(row[2]) if len(row) > 2 and row[2].strip() else 0
                        except ValueError:
                            category, count = 0, 0
                        aliases = tuple(a.strip() for a in (row[3].split(",") if len(row) > 3 else []) if a.strip()
                                        and not self._blocked(a.strip()))
                        prev = tags.get(name)
                        if prev is None or prev.count < count:
                            tags[name] = Tag(name, category, count, aliases)
            except OSError as exc:
                log.warning("Could not read tag list %s: %s", p, exc)
        ordered = sorted(tags.values(), key=lambda t: -t.count)
        keys: list[tuple[str, int]] = []
        for idx, tag in enumerate(ordered):
            keys.append((tag.name.lower(), idx))
            for alias in tag.aliases[:6]:
                keys.append((alias.lower(), idx))
        keys.sort()
        self._tags, self._keys, self._loaded_from = ordered, keys, paths
        log.info("Loaded %d tags from %d list(s)", len(ordered), len(paths))

    @staticmethod
    def _blocked(name: str) -> bool:
        n = name.lower()
        return n in BLOCKED or any(part in n for part in BLOCKED_PARTS)

    def search(self, query: str, limit: int = 12) -> list[dict[str, object]]:
        q = query.strip().lower().replace(" ", "_").lstrip("(").replace("\\", "")
        if len(q) < 2:
            return []
        with self._lock:
            self._load()
            keys, tags = self._keys, self._tags
        lo = bisect.bisect_left(keys, (q, -1))
        found: dict[int, str] = {}
        for key, idx in keys[lo:lo + 4000]:
            if not key.startswith(q):
                break
            if idx not in found:
                found[idx] = key
        ranked = sorted(found.items(), key=lambda kv: -tags[kv[0]].count)[:limit]
        out = []
        for idx, key in ranked:
            t = tags[idx]
            out.append({
                "tag": t.name,
                "insert": escape_tag(t.name),
                "category": CATEGORIES.get(t.category, "general"),
                "count": t.count,
                "alias": key if key != t.name.lower() else None,
            })
        return out

    def category(self, name: str) -> str | None:
        """Danbooru category of an exact tag (or alias), or None if the tag list doesn't know it."""
        q = name.strip().lower().replace(" ", "_")
        if not q:
            return None
        with self._lock:
            self._load()
            keys, tags = self._keys, self._tags
        i = bisect.bisect_left(keys, (q, -1))
        if i < len(keys) and keys[i][0] == q:
            return CATEGORIES.get(tags[keys[i][1]].category, "general")
        return None

    @property
    def size(self) -> int:
        with self._lock:
            self._load()
            return len(self._tags)
