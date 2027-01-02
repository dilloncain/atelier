"""Model library, Civitai / Hugging Face lookups and downloads."""

from __future__ import annotations

import logging
import re
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..httpd import ApiError, Request, Response, Router
from ..models.civitai import SEARCH_TYPES, TYPE_TO_KIND, civarchive_by_hash, small_image
from ..models.huggingface import parse_hf_url
from ..models.library import KINDS
from ..models.netutil import NetError, open_url
from ..models.profiles import ARCH_DEFAULTS

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App

log = logging.getLogger(__name__)


def _kind(value: Any) -> str:
    kind = str(value or "")
    if kind not in KINDS:
        raise ApiError(400, f"Unknown model folder “{kind}”")
    return kind


_GENERIC_NAMES = {"lora", "model", "checkpoint", "lycoris", "locon", "embedding", "vae", "pytorch_lora_weights",
                  "diffusion_pytorch_model", "pruned", "output", "last", "final"}


def _civitai_filename(name: str | None, record: dict) -> str | None:
    """Civitai files are often called just "LoRA.safetensors"; give those a real name so they don't collide."""
    if not name:
        return name
    p = Path(name)
    if p.stem.lower().replace("-", "_").replace(" ", "_") not in _GENERIC_NAMES:
        return name
    model = (record.get("model") or {}).get("name") or ""
    version = record.get("name") or ""
    base = re.sub(r"[^A-Za-z0-9._ -]+", "", f"{model} {version}").strip()
    base = re.sub(r"\s+", "_", base)[:80].strip("._-")
    return f"{base or p.stem}{p.suffix}"


def register(r: Router, app: "App") -> None:
    @r.get("/api/models")
    def models(req: Request):
        kind = req.q("kind")
        if kind and kind not in KINDS:
            raise ApiError(400, "Unknown model folder")
        return {"items": app.library.to_json(kind), "kinds": {k: v["label"] for k, v in KINDS.items()},
                "counts": app.library.counts(), "hashing": app.hashes.current,
                "hash_queue": app.hashes.pending()}

    @r.get("/api/models/options")
    def options(_req: Request):
        data = app.library.options()
        samplers = app.monitor.combo_options("KSampler", "sampler_name") if app.monitor.online else []
        schedulers = app.monitor.combo_options("KSampler", "scheduler") if app.monitor.online else []
        clip_types = app.monitor.combo_options("CLIPLoader", "type") if app.monitor.online else []
        data.update(samplers=samplers or ["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde",
                                          "res_multistep", "uni_pc", "lcm", "ddim"],
                    schedulers=schedulers or ["normal", "karras", "exponential", "sgm_uniform", "simple",
                                              "beta", "linear_quadratic", "kl_optimal"],
                    clip_types=clip_types or ["lumina2"], live=bool(samplers), arch_defaults=ARCH_DEFAULTS)
        return data

    @r.post("/api/models/refresh")
    def refresh(_req: Request):
        app.library.invalidate()
        app.library.scan(force=True)
        app.monitor.invalidate_object_info()
        app.bus.publish("models_changed", {})
        return {"ok": True, "counts": app.library.counts()}

    @r.post("/api/models/identify")
    def identify(req: Request):
        body = req.json_object()
        kind = _kind(body.get("kind"))
        try:
            entry = app.library.require(kind, str(body.get("name") or ""))
        except FileNotFoundError as exc:
            raise ApiError(404, str(exc)) from exc
        sha = app.hashes.hash_now(entry.path, timeout=900)
        if not sha:
            raise ApiError(500, "Could not hash the file")
        try:
            record = app.civitai.by_hash(sha)
        except NetError as exc:
            raise ApiError(502, f"Civitai lookup failed: {exc.message}") from exc
        if not record:
            try:
                record = civarchive_by_hash(sha)
            except NetError as exc:
                log.info("CivArchive lookup failed: %s", exc.message)
        if not record:
            return {"found": False, "sha256": sha,
                    "message": "Neither Civitai nor CivArchive (which also indexes Tensor.Art, Hugging Face and deleted "
                               "Civitai models) knows this exact file. It may be private, merged, converted or renamed "
                               "from another file; Atelier still reads what it can from the file itself."}
        app.library.write_civitai(entry.path, record)
        preview = _first_image(record)
        if preview and app.settings.current.download_previews:
            try:
                with open_url(small_image(preview, 450), timeout=30) as resp:
                    data = resp.read(20 * 1024 * 1024)
                app.library.save_preview(entry.path, data, Path(urllib.parse.urlsplit(preview).path).suffix or ".jpg")
            except (NetError, OSError) as exc:
                log.info("No preview saved for %s: %s", entry.path.name, exc)
        app.bus.publish("models_changed", {"kind": kind})
        refreshed = app.library.get(kind, entry.name)
        return {"found": True, "sha256": sha, "model": refreshed.public() if refreshed else None}

    @r.post("/api/models/hash-all")
    def hash_all(req: Request):
        kind = req.json_object().get("kind")
        entries = app.library.entries(_kind(kind) if kind else None)
        queued = 0
        for e in entries:
            if not e.sha256:
                app.hashes.enqueue(e.path, priority=5)
                queued += 1
        return {"queued": queued}

    @r.post("/api/models/rename")
    def rename(req: Request):
        body = req.json_object()
        try:
            entry = app.library.rename(_kind(body.get("kind")), str(body.get("name") or ""),
                                       str(body.get("new_name") or ""))
        except (FileNotFoundError, FileExistsError, ValueError, OSError) as exc:
            raise ApiError(400, str(exc)) from exc
        app.monitor.invalidate_object_info()
        return {"ok": True, "model": entry.public()}

    @r.post("/api/models/delete")
    def delete(req: Request):
        body = req.json_object()
        kind = _kind(body.get("kind"))
        try:
            removed = app.library.delete(kind, str(body.get("name") or ""), app.comfy_paths().models / ".trash")
        except (FileNotFoundError, OSError) as exc:
            raise ApiError(400, str(exc)) from exc
        app.monitor.invalidate_object_info()
        return {"ok": True, "removed": removed}

    @r.get("/api/models/atelier")
    def atelier_downloads(_req: Request):
        from ..models.recommended import groups
        return {"groups": groups(app)}

    @r.post("/api/models/atelier/delete")
    def atelier_delete(req: Request):
        """Body: ``groups`` (feature ids; files other features need are kept) or ``items`` (exact files).
        With ``dry_run``, only says what removing those groups would delete."""
        from ..models.recommended import RemoveError, delete_many, plan, remove_groups
        body = req.json_object()
        ids = [str(x) for x in body["groups"]] if isinstance(body.get("groups"), list) else None
        if body.get("dry_run"):
            return plan(app, ids or [])
        try:
            result = remove_groups(app, ids) if ids is not None else delete_many(app, body.get("items") or [])
        except RemoveError as exc:
            raise ApiError(409, str(exc), code="busy") from exc
        if result["errors"] and not result["removed"]:
            raise ApiError(400, "; ".join(result["errors"][:3]))
        return {"ok": True, **result}

    @r.get("/api/models/duplicates")
    def duplicates(_req: Request):
        return app.library.duplicates()

    @r.get("/api/models/preview")
    def preview(req: Request):
        entry = app.library.get(_kind(req.q("kind")), req.q("name") or "")
        if not entry or not entry.preview:
            return Response.empty(404)
        return Response.send_file(entry.preview, cache="private, no-cache")

    # -- Civitai -------------------------------------------------------------------
    @r.get("/api/civitai/search")
    def civitai_search(req: Request):
        types = [t for t in (req.q("types") or "").split(",") if t in SEARCH_TYPES]
        base = [b for b in (req.q("base") or "").split(",") if b]
        try:
            result = app.civitai.search(req.q("q") or "", types=types, sort=req.q("sort") or "Highest Rated",
                                        period=req.q("period") or "AllTime", nsfw=req.q_bool("nsfw"),
                                        base_models=base, cursor=req.q("cursor"),
                                        limit=req.q_int("limit", 24, 1, 60))
        except NetError as exc:
            raise ApiError(502, exc.message) from exc
        _annotate_owned(app, result["items"])
        return result

    @r.get("/api/civitai/resolve")
    def civitai_resolve(req: Request):
        try:
            model = app.civitai.resolve(req.q("ref") or "")
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        except NetError as exc:
            raise ApiError(502, exc.message) from exc
        _annotate_owned(app, [model])
        return model

    # -- downloads -------------------------------------------------------------------
    @r.get("/api/downloads")
    def downloads(_req: Request):
        return {"items": app.downloads.list()}

    @r.post("/api/downloads/civitai")
    def download_civitai(req: Request):
        body = req.json_object()
        version_id = int(body.get("version_id") or 0)
        if not version_id:
            raise ApiError(400, "Missing version")
        try:
            record = app.civitai.raw_version(version_id)
        except NetError as exc:
            raise ApiError(502, exc.message) from exc
        files = record.get("files") or []
        file_id = body.get("file_id")
        f = next((x for x in files if str(x.get("id")) == str(file_id)), None) if file_id else \
            next((x for x in files if x.get("primary")), files[0] if files else None)
        if not f:
            raise ApiError(404, "That file isn't part of this version")
        model_type = (record.get("model") or {}).get("type") or ""
        kind = str(body.get("kind") or "") or TYPE_TO_KIND.get(model_type, "checkpoints")
        if f.get("type") == "VAE":
            kind = "vae"
        kind = _kind(kind)
        sha = ((f.get("hashes") or {}).get("SHA256") or "").lower() or None
        if sha and not body.get("force"):
            existing = app.downloads.duplicate_of(sha)
            if existing:
                return {"duplicate": True, "existing": existing,
                        "message": f"You already have this file: {Path(existing[0]).name}"}
        url = f.get("downloadUrl") or f"https://civitai.com/api/download/models/{version_id}"
        try:
            job = app.downloads.enqueue_url(
                url, kind=kind, filename=_civitai_filename(f.get("name"), record),
                label=f"{(record.get('model') or {}).get('name', '')} — "
                f"{record.get('name', '')}".strip(" —"), expected_sha256=sha,
                expected_size=int(float(f.get("sizeKB") or 0) * 1024) or None, meta=record,
                preview_url=small_image(_first_image(record) or "", 450) or None, force=bool(body.get("force")),
                source="civitai")
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        return {"job": job.public()}

    @r.post("/api/downloads/url")
    def download_url(req: Request):
        body = req.json_object()
        url = str(body.get("url") or "").strip()
        kind = _kind(body.get("kind"))
        expected_sha, expected_size, filename = None, None, body.get("filename") or None
        hf = parse_hf_url(url)
        if hf:
            url = hf.url
            filename = filename or hf.filename
            try:
                head = app.hf.head(hf)
                expected_sha, expected_size = head.get("sha256"), head.get("size")
            except NetError as exc:
                raise ApiError(502, exc.message) from exc
            if expected_sha and not body.get("force"):
                existing = app.downloads.duplicate_of(expected_sha)
                if existing:
                    return {"duplicate": True, "existing": existing,
                            "message": f"You already have this file: {Path(existing[0]).name}"}
        try:
            job = app.downloads.enqueue_url(url, kind=kind, filename=filename, expected_sha256=expected_sha,
                                            expected_size=expected_size, force=bool(body.get("force")))
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        return {"job": job.public()}

    @r.post("/api/downloads/{job_id}/cancel")
    def dl_cancel(req: Request):
        try:
            return {"job": app.downloads.cancel(req.params["job_id"],
                                                discard=bool(req.json_object().get("discard"))).public()}
        except KeyError as exc:
            raise ApiError(404, str(exc)) from exc

    @r.post("/api/downloads/{job_id}/retry")
    def dl_retry(req: Request):
        try:
            return {"job": app.downloads.retry(req.params["job_id"],
                                               force=bool(req.json_object().get("force"))).public()}
        except KeyError as exc:
            raise ApiError(404, str(exc)) from exc

    @r.post("/api/downloads/{job_id}/dismiss")
    def dl_dismiss(req: Request):
        app.downloads.dismiss(req.params["job_id"])
        return {"ok": True}

    @r.post("/api/downloads/clear")
    def dl_clear(_req: Request):
        app.downloads.clear_finished()
        return {"ok": True}


def _first_image(record: dict[str, Any]) -> str | None:
    for img in record.get("images") or []:
        if (img.get("type") or "image") == "image" and img.get("url"):
            return img["url"]
    return None


def _annotate_owned(app: "App", models: list[dict[str, Any]]) -> None:
    """Mark Civitai files you already have (exact hash match)."""
    for m in models:
        for v in m.get("versions") or []:
            for f in v.get("files") or []:
                if f.get("sha256"):
                    owned = app.downloads.duplicate_of(f["sha256"])
                    f["owned"] = Path(owned[0]).name if owned else None
