"""The output gallery: listing, search, favorites, boards and safe deletion."""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from . import winutil
from .events import EventBus
from .glb import read_glb
from .pnginfo import image_size, read_generation_info
from .util import Debouncer, read_json, safe_join, write_json_atomic

log = logging.getLogger(__name__)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MODEL_EXTS = {".glb"}              # 3D models
ALL_EXTS = IMAGE_EXTS | MODEL_EXTS
EXTS = {"image": IMAGE_EXTS, "model": MODEL_EXTS}
SKIP_DIRS = {".trash", "companion_meta", "_thumbs", ".atelier", "texture_tmp", "materials", "materials_raw"}   # texture_tmp: tiles mid-pass


def _is_link(entry: os.DirEntry) -> bool:
    """Links aren't followed, the same as os.walk in scan()."""
    return entry.is_symlink() or bool(getattr(entry, "is_junction", lambda: False)())


@dataclass
class GalleryItem:
    id: str           # path relative to the output folder, with forward slashes
    path: Path
    size: int
    mtime: float

    @property
    def folder(self) -> str:
        return self.id.rsplit("/", 1)[0] if "/" in self.id else ""

    @property
    def kind(self) -> str:
        return "model" if self.path.suffix.lower() in MODEL_EXTS else "image"


class Gallery:
    def __init__(self, output_dir: Callable[[], Path], data_file: Path, index_file: Path, bus: EventBus) -> None:
        self._output = output_dir
        self.data_file = data_file
        self.index_file = index_file
        self.bus = bus
        self._lock = threading.RLock()
        self._items: list[GalleryItem] = []
        self._scanned = 0.0
        data = read_json(data_file, {}) or {}
        self._favorites: set[str] = set(data.get("favorites") or [])
        self._boards: dict[str, dict[str, Any]] = data.get("boards") or {}
        raw_index = read_json(index_file, {}) or {}
        self._index: dict[str, dict[str, Any]] = raw_index if isinstance(raw_index, dict) else {}
        self._save_data = Debouncer(self._write_data, 0.5)
        self._save_index = Debouncer(self._write_index, 3.0)
        self._indexer: threading.Thread | None = None
        self._stop = threading.Event()
        self._names: set[str] | None = None   # what the watcher saw last time
        self._names_root: Path | None = None

    @property
    def root(self) -> Path:
        return self._output()

    # -- persistence -------------------------------------------------------------
    def _write_data(self) -> None:
        with self._lock:
            data = {"favorites": sorted(self._favorites), "boards": self._boards}
        write_json_atomic(self.data_file, data)

    def _write_index(self) -> None:
        with self._lock:
            data = dict(self._index)
        write_json_atomic(self.index_file, data, indent=None)

    def flush(self) -> None:
        self._save_data.flush()
        self._save_index.flush()

    # -- scanning -------------------------------------------------------------------
    def invalidate(self) -> None:
        with self._lock:
            self._scanned = 0.0

    def scan(self, force: bool = False) -> list[GalleryItem]:
        with self._lock:
            if not force and self._items and time.monotonic() - self._scanned < 3.0:
                return self._items
        root = self.root
        items: list[GalleryItem] = []
        if root.is_dir():
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
                for fn in filenames:
                    if os.path.splitext(fn)[1].lower() not in ALL_EXTS:
                        continue
                    full = Path(dirpath) / fn
                    try:
                        st = full.stat()
                    except OSError:
                        continue
                    rel = full.relative_to(root).as_posix()
                    items.append(GalleryItem(rel, full, st.st_size, st.st_mtime))
        items.sort(key=lambda i: i.mtime, reverse=True)
        with self._lock:
            self._items = items
            self._scanned = time.monotonic()
        return items

    def start_indexer(self) -> None:
        self._indexer = threading.Thread(target=self._index_all, name="gallery-index", daemon=True)
        self._indexer.start()

    # -- noticing changes made outside Atelier ------------------------------------------
    def start_watcher(self) -> None:
        threading.Thread(target=self._watch, name="gallery-watch", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _watch(self) -> None:
        pause = 2.0
        while not self._stop.wait(pause):
            if not self.bus.subscriber_count:
                continue                      # nobody is looking; differences are reported to the next window
            started = time.monotonic()
            try:
                self.check_folder()
            except Exception:
                log.exception("Checking the output folder failed")
            pause = max(2.0, min(60.0, (time.monotonic() - started) * 20))   # at most 5% of the time on huge folders

    def _list_names(self, root: Path) -> set[str] | None:
        """Every image and 3D model id under ``root`` (names only, so it's quick), or None if the folder can't be read right now."""
        names: set[str] = set()
        stack = [(str(root), "")]
        while stack:
            folder, prefix = stack.pop()
            try:
                with os.scandir(folder) as entries:
                    for e in entries:
                        if e.is_dir():
                            if e.name not in SKIP_DIRS and not e.name.startswith(".") and not _is_link(e):
                                stack.append((e.path, f"{prefix}{e.name}/"))
                        elif os.path.splitext(e.name)[1].lower() in ALL_EXTS:
                            names.add(prefix + e.name)
            except FileNotFoundError:
                if not prefix:
                    return None
            except OSError:
                return None                   # unreadable is not the same as deleted
        return names

    def check_folder(self) -> None:
        """Publish ``gallery_removed`` / ``gallery_added`` for files deleted, moved or added since the last check."""
        root = self.root
        with self._lock:
            before = self._names if self._names_root == root else None
        now = self._list_names(root)
        if now is None:
            return
        with self._lock:
            self._names, self._names_root = now, root
        if before is None:
            return
        removed, added = before - now, now - before
        if removed or added:
            self.invalidate()
        if removed:
            self.bus.publish("gallery_removed", {"ids": sorted(removed)})
        if added:
            self.bus.publish("gallery_added", {"count": len(added)})

    def _index_all(self) -> None:
        try:
            for item in self.scan(force=True):
                self._indexed(item)
            self._save_index.trigger()
        except Exception:
            log.exception("Gallery indexing failed")

    def _indexed(self, item: GalleryItem) -> dict[str, Any]:
        stamp = [item.size, int(item.mtime * 1000)]
        with self._lock:
            cached = self._index.get(item.id)
        if cached and cached.get("stamp") == stamp:
            return cached
        if item.kind == "model":
            glb = read_glb(item.path)
            entry = {"stamp": stamp, "w": None, "h": None, "source": "comfyui" if glb.get("model") else None,
                     "positive": "", "loras": [], **{k: glb.get(k) for k in ("model", "seed", "faces", "vertices", "texture")}}
            with self._lock:
                self._index[item.id] = entry
            self._save_index.trigger()
            return entry
        info = read_generation_info(item.path)
        dims = image_size(item.path) or (None, None)
        entry = {
            "stamp": stamp,
            "w": dims[0], "h": dims[1],
            "source": info.get("source"),
            "positive": (info.get("positive") or "")[:2000],
            "model": info.get("model"),
            "loras": [l.get("name") for l in info.get("loras") or [] if l.get("name")],
            "seed": info.get("seed"),
        }
        with self._lock:
            self._index[item.id] = entry
        self._save_index.trigger()
        return entry

    # -- queries -------------------------------------------------------------------
    def query(self, *, offset: int = 0, limit: int = 60, q: str = "", favorites: bool = False,
              board: str | None = None, model: str | None = None, kind: str = "image") -> dict[str, Any]:
        """``kind``: image, model (3D) or all."""
        items = self.scan()
        terms = [t for t in q.lower().split() if t]
        with self._lock:
            favs = set(self._favorites)
            board_items = set((self._boards.get(board) or {}).get("items") or []) if board else None
        selected = []
        for item in items:
            if kind != "all" and item.kind != kind:
                continue
            if favorites and item.id not in favs:
                continue
            if board_items is not None and item.id not in board_items:
                continue
            if terms or model:
                meta = self._indexed(item)
                hay = " ".join([item.id, meta.get("positive") or "", meta.get("model") or "",
                                " ".join(meta.get("loras") or [])]).lower()
                if terms and not all(t in hay for t in terms):
                    continue
                if model and (meta.get("model") or "") != model:
                    continue
            selected.append(item)
        page = selected[offset:offset + limit]
        return {"total": len(selected), "offset": offset,
                "items": [self.public(i, favs) for i in page]}

    def public(self, item: GalleryItem, favs: set[str] | None = None) -> dict[str, Any]:
        meta = self._indexed(item)
        favs = self._favorites if favs is None else favs
        extra = {k: meta.get(k) for k in ("faces", "vertices", "texture")} if item.kind == "model" else {}
        return {
            "kind": item.kind, **extra,
            "id": item.id, "name": item.path.name, "folder": item.folder, "size": item.size,
            "mtime": item.mtime, "width": meta.get("w"), "height": meta.get("h"),
            "favorite": item.id in favs, "model": meta.get("model"), "seed": meta.get("seed"),
            "prompt": (meta.get("positive") or "")[:300], "source": meta.get("source"),
            "boards": [bid for bid, b in self._boards.items() if item.id in (b.get("items") or [])],
        }

    def path_for(self, item_id: str, kind: str = "image") -> Path:
        """The file behind an id. Only images unless asked: most callers feed it to something that reads pictures."""
        path = safe_join(self.root, item_id)
        if path.suffix.lower() not in EXTS.get(kind, ALL_EXTS) or not path.is_file():
            raise FileNotFoundError(item_id)
        return path

    def details(self, item_id: str) -> dict[str, Any]:
        path = self.path_for(item_id, "all")
        st = path.stat()
        item = GalleryItem(item_id, path, st.st_size, st.st_mtime)
        data = self.public(item)
        data["info"] = read_glb(path) if item.kind == "model" else read_generation_info(path)
        return data

    def models_used(self) -> list[str]:
        names = set()
        for item in self.scan():
            meta = self._indexed(item)
            if meta.get("model"):
                names.add(meta["model"])
        return sorted(names, key=str.lower)

    def add_outputs(self, outputs: Iterable[dict[str, Any]], kind: str = "image") -> list[dict[str, Any]]:
        """Register freshly generated images (or 3D models) and return their gallery entries."""
        self.invalidate()
        result = []
        for o in outputs:
            rel = "/".join(p for p in (o.get("subfolder") or "", o.get("filename") or "") if p).replace("\\", "/")
            try:
                path = self.path_for(rel, kind)
            except (FileNotFoundError, ValueError):
                continue
            st = path.stat()
            result.append(self.public(GalleryItem(rel, path, st.st_size, st.st_mtime)))
        return result

    # -- favorites & boards -------------------------------------------------------------
    def set_favorite(self, ids: list[str], value: bool) -> None:
        with self._lock:
            for i in ids:
                (self._favorites.add if value else self._favorites.discard)(i)
        self._save_data.trigger()

    def boards(self) -> list[dict[str, Any]]:
        existing = {i.id for i in self.scan()}
        with self._lock:
            return [{"id": bid, "name": b.get("name"), "count": len([x for x in b.get("items") or [] if x in existing]),
                     "created": b.get("created")} for bid, b in sorted(self._boards.items(),
                                                                       key=lambda kv: kv[1].get("created") or 0)]

    def create_board(self, name: str) -> dict[str, Any]:
        name = name.strip()[:60]
        if not name:
            raise ValueError("Give the board a name")
        bid = uuid.uuid4().hex[:10]
        with self._lock:
            self._boards[bid] = {"name": name, "items": [], "created": time.time()}
        self._save_data.trigger()
        return {"id": bid, "name": name, "count": 0}

    def rename_board(self, board_id: str, name: str) -> None:
        with self._lock:
            if board_id not in self._boards:
                raise KeyError(board_id)
            self._boards[board_id]["name"] = name.strip()[:60] or self._boards[board_id]["name"]
        self._save_data.trigger()

    def delete_board(self, board_id: str) -> None:
        with self._lock:
            self._boards.pop(board_id, None)
        self._save_data.trigger()

    def board_add(self, board_id: str, ids: list[str], remove: bool = False) -> None:
        with self._lock:
            board = self._boards.get(board_id)
            if board is None:
                raise KeyError(board_id)
            items = list(board.get("items") or [])
            for i in ids:
                if remove and i in items:
                    items.remove(i)
                elif not remove and i not in items:
                    items.append(i)
            board["items"] = items
        self._save_data.trigger()

    # -- deletion -----------------------------------------------------------------------
    def delete(self, ids: list[str]) -> list[str]:
        paths = []
        for i in ids:
            try:
                paths.append(self.path_for(i, "all"))
            except (FileNotFoundError, ValueError):
                continue
        removed = winutil.recycle(paths, fallback_dir=self.root / ".trash")
        removed_ids = {p.resolve().relative_to(self.root.resolve()).as_posix() for p in removed}
        with self._lock:
            if self._names is not None:
                self._names -= removed_ids    # already announced by the caller
            self._favorites -= removed_ids
            for b in self._boards.values():
                b["items"] = [x for x in b.get("items") or [] if x not in removed_ids]
            for rid in removed_ids:
                self._index.pop(rid, None)
        self._save_data.trigger()
        self._save_index.trigger()
        self.invalidate()
        return sorted(removed_ids)
