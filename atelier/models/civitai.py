"""Civitai API: search, model details, identify-by-hash."""

from __future__ import annotations

import re
import urllib.parse
from typing import Any, Callable

from .netutil import NetError, get_json

API = "https://civitai.com/api/v1"

#: Civitai model type -> ComfyUI model folder kind
TYPE_TO_KIND = {
    "Checkpoint": "checkpoints",
    "LORA": "loras",
    "LoCon": "loras",
    "DoRA": "loras",
    "LyCORIS": "loras",
    "TextualInversion": "embeddings",
    "VAE": "vae",
    "Controlnet": "controlnet",
    "Upscaler": "upscale_models",
    "Hypernetwork": "hypernetworks",
    "MotionModule": "animatediff_models",
}
SEARCH_TYPES = ["Checkpoint", "LORA", "LoCon", "DoRA", "TextualInversion", "VAE", "Upscaler", "Controlnet"]
SORTS = ["Highest Rated", "Most Downloaded", "Newest", "Most Collected"]
PERIODS = ["AllTime", "Year", "Month", "Week", "Day"]

_MODEL_URL = re.compile(r"civitai\.[a-z]+/models/(\d+)(?:/[^?#]*)?(?:\?[^#]*?modelVersionId=(\d+))?", re.I)
_DOWNLOAD_URL = re.compile(r"civitai\.[a-z]+/api/download/models/(\d+)", re.I)
_AIR = re.compile(r"urn:air:[^:]+:[^:]+:civitai:(\d+)@(\d+)", re.I)
_PAIR = re.compile(r"^(\d+)@(\d+)$")


def parse_ref(text: str) -> dict[str, int | None]:
    """Understand model links, download links, AIR URNs, ``id@version`` and bare ids."""
    t = (text or "").strip()
    m = _AIR.search(t)
    if m:
        return {"model_id": int(m.group(1)), "version_id": int(m.group(2))}
    m = _DOWNLOAD_URL.search(t)
    if m:
        return {"model_id": None, "version_id": int(m.group(1))}
    m = _MODEL_URL.search(t)
    if m:
        return {"model_id": int(m.group(1)), "version_id": int(m.group(2)) if m.group(2) else None}
    m = _PAIR.match(t)
    if m:
        return {"model_id": int(m.group(1)), "version_id": int(m.group(2))}
    if t.isdigit():
        return {"model_id": int(t), "version_id": None}
    raise ValueError("Paste a Civitai model link, download link, AIR (urn:air:…) or numeric id")


def small_image(url: str, width: int = 450) -> str:
    """Ask Civitai's image CDN for a smaller rendition."""
    if not url:
        return url
    if re.search(r"/width=\d+/", url):
        return re.sub(r"/width=\d+/", f"/width={width}/", url)
    if "image.civitai.com" in url and "/original=true/" in url:
        return url.replace("/original=true/", f"/width={width}/")
    if "image.civitai.com" in url:
        head, _, name = url.rpartition("/")
        return f"{head}/width={width}/{name}"
    return url


def _file(f: dict[str, Any]) -> dict[str, Any]:
    meta = f.get("metadata") or {}
    hashes = f.get("hashes") or {}
    name = str(f.get("name") or "")
    fmt = meta.get("format") or ("SafeTensor" if name.lower().endswith(".safetensors") else None)
    return {
        "id": f.get("id"),
        "name": name,
        "type": f.get("type"),
        "size": int(float(f.get("sizeKB") or 0) * 1024),
        "format": fmt,
        "fp": meta.get("fp"),
        "precision_size": meta.get("size"),
        "sha256": (hashes.get("SHA256") or "").lower() or None,
        "autov2": (hashes.get("AutoV2") or "").lower() or None,
        "primary": bool(f.get("primary")),
        "pickle": not name.lower().endswith((".safetensors", ".sft", ".gguf")),
        "url": f.get("downloadUrl"),
        "virus_scan": f.get("virusScanResult"),
        "pickle_scan": f.get("pickleScanResult"),
    }


def _image(img: dict[str, Any]) -> dict[str, Any]:
    return {
        "url": small_image(img.get("url") or ""),
        "full": img.get("url"),
        "nsfw": img.get("nsfwLevel") if isinstance(img.get("nsfwLevel"), (int, str)) else img.get("nsfw"),
        "nsfw_level": img.get("nsfwLevel"),
        "width": img.get("width"),
        "height": img.get("height"),
        "type": img.get("type") or "image",
        "meta": img.get("meta") if isinstance(img.get("meta"), dict) else None,
    }


def _now_iso() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def normalize_version(v: dict[str, Any], model: dict[str, Any] | None = None) -> dict[str, Any]:
    model = model or v.get("model") or {}
    files = [_file(f) for f in v.get("files") or []]
    files.sort(key=lambda f: (not f["primary"], f["pickle"], f["type"] != "Model"))
    words = v.get("trainedWords") or []
    return {
        "id": v.get("id"),
        "model_id": v.get("modelId") or model.get("id"),
        "name": v.get("name"),
        "base_model": v.get("baseModel"),
        "base_model_type": v.get("baseModelType"),
        "trained_words": [str(w).strip() for w in words if str(w).strip()][:40],
        "published": v.get("publishedAt") or v.get("createdAt"),
        "files": files,
        "images": [_image(i) for i in (v.get("images") or [])[:12] if (i.get("type") or "image") == "image"],
        "download_count": (v.get("stats") or {}).get("downloadCount"),
        "model_name": model.get("name"),
        "model_type": model.get("type"),
        "nsfw": bool(model.get("nsfw")),
        "description": v.get("description"),
        "air": v.get("air"),
        "early_access": str(v.get("availability") or "").lower() == "earlyaccess"
        or bool(v.get("earlyAccessEndsAt") and str(v.get("earlyAccessEndsAt")) > _now_iso()),
        "early_access_ends": v.get("earlyAccessEndsAt"),
    }


def normalize_model(m: dict[str, Any]) -> dict[str, Any]:
    versions = [normalize_version(v, m) for v in m.get("modelVersions") or []]
    stats = m.get("stats") or {}
    creator = m.get("creator") or {}
    cover = next((img for v in versions for img in v["images"]), None)
    return {
        "id": m.get("id"),
        "name": m.get("name"),
        "type": m.get("type"),
        "kind": TYPE_TO_KIND.get(m.get("type") or "", "checkpoints"),
        "nsfw": bool(m.get("nsfw")),
        "nsfw_level": m.get("nsfwLevel"),
        "tags": (m.get("tags") or [])[:12],
        "creator": creator.get("username"),
        "downloads": stats.get("downloadCount"),
        "rating": stats.get("rating"),
        "thumbs_up": stats.get("thumbsUpCount"),
        "url": f"https://civitai.com/models/{m.get('id')}",
        "cover": cover,
        "versions": versions,
    }


class CivitaiClient:
    def __init__(self, token: Callable[[], str | None]) -> None:
        self._token = token

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = API + path
        if params:
            pairs = []
            for k, v in params.items():
                if v is None or v == "":
                    continue
                for item in (v if isinstance(v, (list, tuple)) else [v]):
                    pairs.append((k, str(item).lower() if isinstance(item, bool) else str(item)))
            url += "?" + urllib.parse.urlencode(pairs)
        return get_json(url, token=self._token(), timeout=30)

    def search(self, query: str = "", *, types: list[str] | None = None, sort: str = "Highest Rated",
               period: str = "AllTime", nsfw: bool = False, base_models: list[str] | None = None,
               cursor: str | None = None, limit: int = 24) -> dict[str, Any]:
        params: dict[str, Any] = {
            "limit": max(1, min(int(limit), 100)),
            "types": [t for t in (types or []) if t in SEARCH_TYPES] or None,
            "sort": sort if sort in SORTS else "Highest Rated",
            "period": period if period in PERIODS else "AllTime",
            "nsfw": "true" if nsfw else "false",
            "baseModels": base_models or None,
            "cursor": cursor or None,
        }
        if query.strip():
            params["query"] = query.strip()  # text search requires cursor (not page) paging
        data = self._get("/models", params)
        items = [normalize_model(m) for m in data.get("items") or []]
        meta = data.get("metadata") or {}
        return {"items": items, "next_cursor": meta.get("nextCursor")}

    def model(self, model_id: int) -> dict[str, Any]:
        return normalize_model(self._get(f"/models/{int(model_id)}"))

    def version(self, version_id: int) -> dict[str, Any]:
        return normalize_version(self._get(f"/model-versions/{int(version_id)}"))

    def raw_version(self, version_id: int) -> dict[str, Any]:
        return self._get(f"/model-versions/{int(version_id)}")

    def by_hash(self, sha256: str) -> dict[str, Any] | None:
        """Civitai's model-version record for a file hash, or ``None`` if unknown."""
        try:
            return self._get(f"/model-versions/by-hash/{sha256}")
        except NetError as exc:
            if exc.status == 404:
                return None
            raise

    def resolve(self, ref_text: str) -> dict[str, Any]:
        ref = parse_ref(ref_text)
        if ref["model_id"]:
            model = self.model(int(ref["model_id"]))
            if ref["version_id"]:
                model["selected_version"] = ref["version_id"]
            return model
        version = self.version(int(ref["version_id"] or 0))
        model = self.model(int(version["model_id"]))
        model["selected_version"] = version["id"]
        return model


CIVARCHIVE = "https://civarchive.com"
PLATFORM_LABELS = {"civitai": "Civitai", "tensorart": "Tensor.Art", "tensorhub": "TensorHub",
                   "huggingface": "Hugging Face", "seaart": "SeaArt", "liblib": "LiblibAI", "shakker": "Shakker"}


def civarchive_by_hash(sha256: str, timeout: float = 20) -> dict[str, Any] | None:
    """Look a file up on CivArchive, which indexes Civitai (deleted models included), Tensor.Art,
    Hugging Face and other sites by SHA-256. Returns a Civitai-shaped version record or ``None``."""
    sha = sha256.lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        return None
    try:
        data = get_json(f"{CIVARCHIVE}/api/sha256/{sha}", timeout=timeout)
    except NetError as exc:
        if exc.status in (404, 400):
            return None
        raise
    return civarchive_record(data, sha)


def civarchive_record(data: dict[str, Any], sha: str) -> dict[str, Any] | None:
    model = (data or {}).get("model") or {}
    if not model:
        return None
    v = model.get("version") or {}
    platform = str(data.get("platform") or "")
    words: list[str] = []
    for t in model.get("trigger") or []:
        words += [w.strip() for w in str(t).split(",") if w.strip()] if len(str(t)) > 60 else [str(t).strip()]
    images = [{"url": i.get("image_url") or i.get("url"), "type": "image", "width": i.get("width"),
               "height": i.get("height"), "nsfwLevel": i.get("nsfwLevel")}
              for i in model.get("images") or []
              if (i.get("image_url") or i.get("url")) and (i.get("type") or "image") == "image"]
    civitai_id, civitai_vid = model.get("civitai_model_id"), model.get("civitai_model_version_id")
    deleted = bool(model.get("deletedAt") or v.get("deletedAt"))
    if platform == "civitai" and civitai_id and not deleted:
        page = f"https://civitai.com/models/{civitai_id}" + (f"?modelVersionId={civitai_vid}" if civitai_vid else "")
    else:
        page = f"{CIVARCHIVE}/sha256/{sha}"
    return {
        "id": v.get("id") or civitai_vid,
        "modelId": v.get("modelId") or model.get("id"),
        "name": v.get("name"),
        "baseModel": v.get("baseModel"),
        "trainedWords": words[:40],
        "description": v.get("description"),
        "model": {"name": model.get("name"), "type": model.get("type"), "nsfw": bool(model.get("is_nsfw")),
                  "tags": model.get("tags") or [], "creator": model.get("creator_username")},
        "images": images[:12],
        "files": [{"name": f.get("name"), "sizeKB": f.get("sizeKB"), "hashes": {"SHA256": (f.get("sha256") or "").upper()}}
                  for f in v.get("files") or [] if (f.get("sha256") or "").lower() == sha],
        "_source": "civarchive",
        "_platform": platform,
        "_platform_label": PLATFORM_LABELS.get(platform, platform.title() or "CivArchive"),
        "_deleted": deleted,
        "_page_url": page,
    }
