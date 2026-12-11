"""Generation, jobs, uploads, profiles and the prompt tools."""

from __future__ import annotations

import hashlib
import random
import re
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import prompts
from ..comfy import workflows
from ..comfy.client import ComfyError
from ..comfy.jobs import Job
from ..httpd import MAX_UPLOAD_BODY, ApiError, Request, Response, Router
from ..models.profiles import ARCH_DEFAULTS
from ..pnginfo import image_size
from ..stores import validate_snippet
from ..util import clamp, safe_join, sanitize_filename

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App

TAESD_FOR_ARCH = {"sdxl": "taesdxl_decoder", "sdxl_vpred": "taesdxl_decoder", "sd15": "taesd_decoder",
                  "sd2": "taesd_decoder", "zimage": "taef1_decoder"}
_IMAGE_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"RIFF")


def preview_method(app: "App", arch: str) -> str | None:
    choice = app.settings.current.preview_method
    if choice == "none":
        return None
    if choice in ("taesd", "latent2rgb"):
        return choice
    decoder = TAESD_FOR_ARCH.get(arch)
    folder = app.comfy_paths().models / "vae_approx"
    if decoder and folder.is_dir() and any(p.name.startswith(decoder) for p in folder.iterdir()):
        return "taesd"
    return "latent2rgb"


def _fill_components(app: "App", data: dict[str, Any]) -> dict[str, Any]:
    """Pick sensible text encoder / VAE / arch for a model when the UI left them blank."""
    data = dict(data)
    name = str(data.get("model") or "")
    kind = data.get("model_kind") or "checkpoint"
    entry = app.library.get("diffusion_models" if kind == "diffusion" else "checkpoints", name) if name else None
    if entry and entry.info and not data.get("arch"):
        data["arch"] = entry.info.arch
    arch = data.get("arch") or (entry.info.arch if entry and entry.info else "sdxl")
    if arch == "zimage":
        data["model_kind"] = "diffusion"
        if not data.get("clip"):
            encs = app.library.entries("text_encoders")
            pick = next((e for e in encs if e.info and e.info.arch == "qwen3_4b"), None) or \
                next((e for e in encs if "qwen" in e.name.lower()), None)
            if pick:
                data["clip"] = pick.name
        if not data.get("vae"):
            vaes = app.library.entries("vae")
            pick = next((e for e in vaes if e.info and e.info.latent_channels == 16), None) or \
                next((e for e in vaes if e.path.name.lower() in ("ae.safetensors", "flux_vae.safetensors")), None)
            if pick:
                data["vae"] = pick.name
        data.setdefault("clip_type", ARCH_DEFAULTS["zimage"]["clip_type"])
    return data


_PROMPT_LORA = re.compile(r"<(?:lora|lyco):([^:>]+)(?::([-+]?\d*\.?\d+))?(?::[^>]*)?>", re.I)


def _norm(text: str) -> str:
    """'MGE Monster Girls' / 'mge-monster-girls' / 'MGE_monster_girls' -> 'mgemonstergirls'."""
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _lora_aliases(e: Any) -> list[str]:
    """Names a prompt might use for this LoRA: file name, plus its Civitai model name once identified."""
    stem = e.path.stem
    names = [stem.lower(), _norm(stem)]
    civ = e.civitai or {}
    for key in ("model_name",):
        if civ.get(key):
            names.append(_norm(civ[key]))
    if civ.get("model_name") and civ.get("version_name"):
        names.append(_norm(f"{civ['model_name']} {civ['version_name']}"))
    return [n for n in names if n]


def _prompt_loras(app: "App", data: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    """Turn A1111-style ``<lora:name:0.8>`` tags in the prompt into real LoRA loads.

    ComfyUI's text encoder treats them as plain words, so a pasted Civitai prompt
    would silently run without its LoRAs. Missing files are reported, not fatal.
    """
    text = str(data.get("positive") or "")
    found = list(_PROMPT_LORA.finditer(text))
    if not found:
        return data
    by_alias: dict[str, str] = {}
    for e in app.library.entries("loras"):
        for alias in _lora_aliases(e):
            by_alias.setdefault(alias, e.name)
    loras = list(data.get("loras") or [])
    have = {str(l.get("name", "")).lower() for l in loras if isinstance(l, dict)}
    for m in found:
        name = m.group(1).strip()
        strength = float(m.group(2)) if m.group(2) else 1.0
        match = next((by_alias[a] for a in (Path(name).stem.lower(), name.lower(), _norm(name), _norm(Path(name).stem))
                      if a in by_alias), None)
        if not match:
            note = f"LoRA “{name}” from the prompt isn't installed, so it was skipped. Find it in Library."
            if note not in notes:
                notes.append(note)
        elif match.lower() not in have:
            loras.append({"name": match, "strength": strength, "enabled": True, "triggers": []})
            have.add(match.lower())
    cleaned = _PROMPT_LORA.sub("", text)
    cleaned = re.sub(r"\s*,\s*(,\s*)+", ", ", cleaned).strip(" ,\n")
    return {**data, "positive": cleaned, "loras": loras}


_EMBEDDING = re.compile(r"embedding:([^\s,()<>:]+)", re.I)


def _check_embeddings(app: "App", data: dict[str, Any], notes: list[str]) -> None:
    """Warn about ``embedding:name`` references ComfyUI can't find (it silently ignores them)."""
    text = f"{data.get('positive') or ''} {data.get('negative') or ''}"
    names = {m.group(1) for m in _EMBEDDING.finditer(text)}
    if not names:
        return
    have = {e.path.stem.lower() for e in app.library.entries("embeddings")}
    missing = sorted(n for n in names if Path(n).stem.lower() not in have)
    if missing:
        note = (f"Embedding{'s' if len(missing) > 1 else ''} not installed, so ComfyUI ignores "
                f"{'them' if len(missing) > 1 else 'it'}: {', '.join(missing)}. Find them in Library → Embeddings.")
        if note not in notes:
            notes.append(note)


def register(r: Router, app: "App") -> None:
    # -- generation -------------------------------------------------------------
    @r.post("/api/generate")
    def generate(req: Request):
        body = req.json_object()
        raw = body.get("request") if isinstance(body.get("request"), dict) else body
        count = int(clamp(body.get("count", 1), 1, 100, 1, int))
        seed_mode = str(body.get("seed_mode") or "random")
        variants = body.get("variants") or [None]
        if len(variants) * count > 200:
            raise ApiError(400, "That would queue more than 200 images — reduce the count or grid size")
        if not app.monitor.online and not app.comfy.ping():
            raise ApiError(503, "ComfyUI isn't running yet. Start it from the status menu.", code="comfy_offline")

        batch_id = uuid.uuid4().hex[:10]
        rng = random.SystemRandom()
        notes: list[str] = []
        jobs: list[dict[str, Any]] = []
        styles_all = {s["id"]: s for s in app.styles.all()}
        snippets = {s["name"]: s.get("text", "") for s in app.snippets.all()}
        history_id = None
        base_seed = None

        for variant in variants:
            data = workflows.apply_overrides(raw, (variant or {}).get("overrides") or {}) if variant else raw
            data = _fill_components(app, data)
            data = _prompt_loras(app, data, notes)
            _check_embeddings(app, data, notes)
            try:
                gen = workflows.normalize(data)
            except workflows.ValidationError as exc:
                raise ApiError(400, exc.message, code="invalid", detail={"field": exc.field}) from exc
            problems = workflows.check_against_comfy(gen, app.monitor.combo_options)
            if problems:
                raise ApiError(400, problems[0], code="unavailable", detail=problems)
            for w in app.library.lora_warnings(gen.arch, [l.name for l in gen.loras]):
                if w not in notes:
                    notes.append(w)
            profile = app.profiles.resolved(gen.model, gen.arch) if gen.model else {}
            if gen.scheduler in (profile.get("avoid_schedulers") or []):
                hint = profile.get("hint") or "This scheduler is a poor fit for this model"
                if hint not in notes:
                    notes.append(hint)
            styles = [prompts.Style(s["id"], s.get("name", ""), s.get("positive", ""), s.get("negative", ""))
                      for sid in gen.styles if (s := styles_all.get(sid))]
            triggers = [t for l in gen.loras for t in l.triggers]
            source_size = None
            if gen.mode == "upscale" and gen.source_image:
                source_size = _source_size(app, gen.source_image)

            if base_seed is None:  # shared by every variant so compare grids are fair
                base_seed = gen.seed if gen.seed >= 0 else workflows.resolve_seed(-1, rng)
            start = gen.seed if gen.seed >= 0 else base_seed
            for i in range(count):
                if variant is not None or seed_mode == "increment":
                    seed = start + i
                elif seed_mode == "fixed":
                    seed = start
                else:
                    seed = start if i == 0 else workflows.resolve_seed(-1, rng)
                ctx = prompts.ResolveContext(
                    seed=seed, snippets=snippets, wildcard_dir=app.wildcards_dir, styles=styles,
                    quality_prefix=(profile.get("quality") or "") if gen.quality else "",
                    negative_preset=(profile.get("negative") or "") if gen.negative_preset else "",
                    triggers=triggers, use_negative=gen.cfg > 1.0001 or gen.mode == "upscale")
                resolved = prompts.resolve(gen.positive, gen.negative, ctx)
                for n in resolved.notes:
                    if n not in notes:
                        notes.append(n)
                built = workflows.build(
                    gen, resolved.positive, resolved.negative, seed=seed, source_size=source_size,
                    output_prefix=app.settings.current.output_prefix or "atelier/atelier",
                    extra_meta={"styles": [s.name for s in styles], "wildcards": resolved.wildcards_used,
                                "variant": (variant or {}).get("label")})
                extra: dict[str, Any] = {"extra_pnginfo": {"atelier": built.meta}}
                pm = preview_method(app, gen.arch)
                if pm:
                    extra["preview_method"] = pm
                try:
                    result = app.comfy.submit(built.graph, client_id=app.monitor.client_id, extra_data=extra)
                except ComfyError as exc:
                    if jobs:
                        notes.append(f"Stopped after {len(jobs)} job(s): {exc.message}")
                        break
                    raise ApiError(503 if exc.offline else 400, exc.message, code="comfy_error") from exc
                if history_id is None:
                    entry = app.history.upsert({
                        "positive": raw.get("positive", ""), "negative": raw.get("negative", ""),
                        "model": gen.model, "arch": gen.arch, "seed": seed, "count": count * len(variants),
                        "styles": gen.styles, "request": raw})
                    history_id = entry["id"]
                job = Job(id=result["prompt_id"], created=time.time(),
                          title=Path(gen.model).stem if gen.model else gen.mode,
                          summary={"seed": seed, "model": gen.model, "mode": gen.mode, "width": gen.width,
                                   "height": gen.height, "batch": gen.batch, "history_id": history_id,
                                   "positive": resolved.positive[:400]},
                          stages=built.stages, batch_id=batch_id,
                          variant=(variant or {}).get("label") or {})
                app.jobs.add(job)
                jobs.append(job.public())
        return {"jobs": jobs, "batch_id": batch_id, "notes": notes}

    @r.post("/api/prompt/preview")
    def prompt_preview(req: Request):
        body = req.json_object()
        data = _fill_components(app, body.get("request") or body)
        model = str(data.get("model") or "")
        arch = str(data.get("arch") or "sdxl")
        profile = app.profiles.resolved(model, arch) if model else ARCH_DEFAULTS.get(arch, {})
        styles_all = {s["id"]: s for s in app.styles.all()}
        styles = [prompts.Style(s["id"], s.get("name", ""), s.get("positive", ""), s.get("negative", ""))
                  for sid in data.get("styles") or [] if (s := styles_all.get(sid))]
        triggers = [t for l in data.get("loras") or [] if l.get("enabled", True) for t in l.get("triggers") or []]
        seed = int(data.get("seed") if isinstance(data.get("seed"), int) and data["seed"] >= 0 else 1)
        cfg = float(data.get("cfg") or 6)
        ctx = prompts.ResolveContext(
            seed=seed, snippets={s["name"]: s.get("text", "") for s in app.snippets.all()},
            wildcard_dir=app.wildcards_dir, styles=styles,
            quality_prefix=(profile.get("quality") or "") if data.get("quality", True) else "",
            negative_preset=(profile.get("negative") or "") if data.get("negative_preset", True) else "",
            triggers=triggers, use_negative=cfg > 1.0001)
        res = prompts.resolve(str(data.get("positive") or ""), str(data.get("negative") or ""), ctx)
        return {"positive": res.positive, "negative": res.negative, "notes": res.notes,
                "wildcards": res.wildcards_used}

    # -- jobs ------------------------------------------------------------------------
    @r.get("/api/jobs")
    def jobs_list(req: Request):
        return {"jobs": [j.public() for j in app.jobs.list(req.q_int("limit", 50, 1, 300))]}

    @r.post("/api/jobs/{job_id}/cancel")
    def job_cancel(req: Request):
        job = app.jobs.get(req.params["job_id"])
        if job is None:
            raise ApiError(404, "No such job")
        try:
            if job.state == "running":
                app.comfy.interrupt(job.id)
            elif job.state == "queued":
                app.comfy.queue_delete([job.id])
                app.jobs.finish(job.id, "interrupted", error="Removed from the queue")
        except ComfyError as exc:
            raise ApiError(503, exc.message) from exc
        return {"ok": True}

    @r.post("/api/jobs/cancel-all")
    def jobs_cancel_all(_req: Request):
        active = app.jobs.active()
        queued = [j.id for j in active if j.state == "queued"]
        try:
            if queued:
                app.comfy.queue_delete(queued)
                for jid in queued:
                    app.jobs.finish(jid, "interrupted", error="Removed from the queue")
            if any(j.state == "running" for j in active):
                app.comfy.interrupt()
        except ComfyError as exc:
            raise ApiError(503, exc.message) from exc
        return {"ok": True, "cancelled": len(active)}

    @r.get("/api/preview")
    def preview(_req: Request):
        seq, job_id, data, mime = app.monitor.latest_preview()
        if not data:
            return Response.empty(204)
        resp = Response.data(data, mime)
        resp.headers["X-Preview-Seq"] = str(seq)
        return resp

    # -- uploads (img2img / upscale sources) ----------------------------------------------
    @r.post("/api/upload", max_body=MAX_UPLOAD_BODY)
    def upload(req: Request):
        data = req.body
        if not data or not data.startswith(_IMAGE_MAGIC):
            raise ApiError(400, "Upload a PNG, JPEG or WebP image")
        name = sanitize_filename(req.q("name") or "image.png")
        ext = Path(name).suffix.lower() if Path(name).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".png"
        digest = hashlib.sha1(data).hexdigest()[:12]
        folder = app.comfy_paths().input / "atelier"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{Path(name).stem[:40]}-{digest}{ext}"
        if not target.exists():
            tmp = target.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(target)
        size = image_size(target)
        return {"name": f"atelier/{target.name}", "width": size[0] if size else None,
                "height": size[1] if size else None}

    # -- profiles ----------------------------------------------------------------------
    @r.get("/api/profiles")
    def profile_get(req: Request):
        model = req.q("model") or ""
        arch = req.q("arch") or "sdxl"
        return app.profiles.resolved(model, arch)

    @r.post("/api/profiles")
    def profile_save(req: Request):
        body = req.json_object()
        model = str(body.get("model") or "")
        if not model:
            raise ApiError(400, "Pick a model")
        saved = app.profiles.save(model, body.get("values") or {})
        return {"ok": True, "saved": saved}

    @r.post("/api/profiles/reset")
    def profile_reset(req: Request):
        app.profiles.reset(str(req.json_object().get("model") or ""))
        return {"ok": True}

    # -- prompt tools ---------------------------------------------------------------------
    collection_routes(r, "/api/prompt/styles", app.styles, validate=_validate_style)
    collection_routes(r, "/api/prompt/snippets", app.snippets, validate=validate_snippet)
    collection_routes(r, "/api/recipes", app.recipes, validate=_validate_recipe)

    # -- prompts from other programs ---------------------------------------------
    @r.post("/api/prompt/send")
    def prompt_send(req: Request):
        """Put a prompt into Create (or Video) for the person to review, from another program on this PC."""
        body = req.json_object()
        item = _inbox_item(body)
        if app.bus.subscriber_count > 0:
            app.bus.publish("prompt_inbox", item)
            return {"ok": True, "delivered": "window"}
        app.prompt_inbox = item                       # picked up when a window opens
        if body.get("open", True) is not False:
            try:
                app.open_ui()
            except Exception:  # noqa: BLE001 - no browser to open is not the caller's problem
                pass
            return {"ok": True, "delivered": "opening"}
        return {"ok": True, "delivered": "waiting"}

    @r.get("/api/prompt/inbox")
    def prompt_inbox(_req: Request):
        item, app.prompt_inbox = getattr(app, "prompt_inbox", None), None
        if item and time.time() - item["received"] > 600:
            item = None                               # don't surprise anyone with a prompt from long ago
        return {"item": item}

    @r.post("/api/recipes/import")
    def import_profiles(req: Request):
        raw = req.json_object().get("items")
        if not isinstance(raw, list) or not raw:
            raise ApiError(400, "That file has no profiles in it.")
        added = []
        for item in raw[:200]:
            if not isinstance(item, dict):
                continue
            try:
                clean = _validate_recipe({k: v for k, v in item.items() if k != "id"})
            except ValueError:
                continue
            added.append(app.recipes.upsert(clean))
        if not added:
            raise ApiError(400, "None of the profiles in that file could be read.")
        return {"ok": True, "added": len(added), "items": added}

    @r.get("/api/prompt/history")
    def history(req: Request):
        q = (req.q("q") or "").lower().strip()
        items = app.history.all()
        if req.q_bool("starred"):
            items = [i for i in items if i.get("starred")]
        if q:
            items = [i for i in items if q in (i.get("positive", "") + " " + i.get("negative", "")).lower()]
        return {"items": items[: req.q_int("limit", 100, 1, 400)]}

    @r.post("/api/prompt/history/star")
    def history_star(req: Request):
        body = req.json_object()
        item = app.history.get(str(body.get("id")))
        if not item:
            raise ApiError(404, "Not found")
        return app.history.upsert({"id": item["id"], "starred": bool(body.get("starred"))})

    @r.post("/api/prompt/history/delete")
    def history_delete(req: Request):
        app.history.delete(str(req.json_object().get("id")))
        return {"ok": True}

    @r.get("/api/prompt/favorites")
    def favorites(_req: Request):
        return app.favorites.snapshot()

    @r.post("/api/prompt/favorites/tag")
    def favorite_tag(req: Request):
        try:
            on = app.favorites.toggle_tag(str(req.json_object().get("tag") or ""))
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        return {"favorite": on, **app.favorites.snapshot()}

    @r.post("/api/prompt/favorites/tags")
    def favorite_tags(req: Request):
        app.favorites.set_tags([str(t) for t in req.json_object().get("tags") or []])
        return app.favorites.snapshot()

    @r.post("/api/prompt/favorites/prompt")
    def favorite_prompt(req: Request):
        body = req.json_object()
        item = app.favorites.add_prompt(str(body.get("positive") or ""), str(body.get("negative") or ""),
                                        str(body.get("name") or ""))
        return {"item": item, **app.favorites.snapshot()}

    @r.post("/api/prompt/favorites/prompt/delete")
    def favorite_prompt_delete(req: Request):
        app.favorites.delete_prompt(str(req.json_object().get("id") or ""))
        return app.favorites.snapshot()

    @r.get("/api/prompt/wildcards")
    def wildcards(_req: Request):
        return {"items": prompts.list_wildcards(app.wildcards_dir), "folder": str(app.wildcards_dir)}

    @r.get("/api/prompt/wildcards/file")
    def wildcard_get(req: Request):
        path = _wildcard_path(app, req.q("name") or "")
        if not path.is_file():
            raise ApiError(404, "No such wildcard")
        return {"name": req.q("name"), "text": path.read_text(encoding="utf-8-sig", errors="replace")}

    @r.post("/api/prompt/wildcards/file")
    def wildcard_save(req: Request):
        body = req.json_object()
        path = _wildcard_path(app, str(body.get("name") or ""))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(body.get("text") or ""), encoding="utf-8")
        return {"ok": True, "items": prompts.list_wildcards(app.wildcards_dir)}

    @r.post("/api/prompt/wildcards/delete")
    def wildcard_delete(req: Request):
        path = _wildcard_path(app, str(req.json_object().get("name") or ""))
        path.unlink(missing_ok=True)
        return {"ok": True, "items": prompts.list_wildcards(app.wildcards_dir)}

    @r.get("/api/tags")
    def tags(req: Request):
        return {"items": app.tags.search(req.q("q") or "", req.q_int("limit", 12, 1, 40))}

    @r.post("/api/prompt/sort")
    def sort_tags(req: Request):
        from .. import tagsort
        body = req.json_object()
        style = str(body.get("style") or "auto")
        if style not in ("auto", "booru", "pony"):
            raise ApiError(400, "Unknown tag order")
        if style == "auto":
            style = tagsort.detect_style(str(body.get("model") or ""), str(body.get("quality") or ""))
        return tagsort.sort_prompt(str(body.get("text") or "")[:20000], app.tags.category, style)


def collection_routes(r: Router, base: str, store, *, validate=None) -> None:
    def list_(_req: Request):
        return {"items": store.all()}

    def save(req: Request):
        body = req.json_object()
        try:
            item = validate(body) if validate else body
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        return store.upsert(item)

    def delete(req: Request):
        store.delete(str(req.json_object().get("id") or ""))
        return {"ok": True}

    def reorder(req: Request):
        store.reorder([str(i) for i in req.json_object().get("ids") or []])
        return {"ok": True}

    r.add("GET", base, list_)
    r.add("POST", base, save)
    r.add("POST", base + "/delete", delete)
    r.add("POST", base + "/reorder", reorder)


def _validate_style(item: dict[str, Any]) -> dict[str, Any]:
    name = str(item.get("name") or "").strip()
    if not name:
        raise ValueError("Give the style a name")
    return {**item, "name": name[:60], "positive": str(item.get("positive") or ""),
            "negative": str(item.get("negative") or "")}


def _inbox_item(body: dict[str, Any]) -> dict[str, Any]:
    positive = body.get("positive", body.get("prompt"))
    negative = body.get("negative")
    if positive is not None and not isinstance(positive, str) or negative is not None and not isinstance(negative, str):
        raise ApiError(400, "positive and negative must be text")
    if not (positive or "").strip() and not (negative or "").strip():
        raise ApiError(400, "Send a prompt: {\"positive\": \"...\"}")
    target = str(body.get("target") or "create")
    if target not in ("create", "t2v", "i2v", "texture"):
        raise ApiError(400, "target must be create, t2v, i2v or texture")
    source = re.sub(r"[^\w .,'()+-]", "", str(body.get("from") or ""))[:60].strip()
    return {"positive": positive[:20000] if positive is not None else None,
            "negative": negative[:20000] if negative is not None else None,
            "append": body.get("append") is True, "target": target, "from": source, "received": time.time()}


def _validate_recipe(item: dict[str, Any]) -> dict[str, Any]:
    """A profile (called a recipe before 1.5): a named set of Create, Video or Texture settings."""
    name = str(item.get("name") or "").strip()
    if not name:
        raise ValueError("Give the profile a name")
    if not isinstance(item.get("request"), dict):
        raise ValueError("A profile needs settings")
    kind = item.get("kind") if item.get("kind") in ("image", "video", "texture") else "image"
    keep = {k: item[k] for k in ("id", "request") if k in item}
    return {**keep, "name": name[:80], "kind": kind, "include_prompt": item.get("include_prompt", True) is not False}


def _wildcard_path(app: "App", name: str) -> Path:
    name = name.strip().strip("/").replace("\\", "/")
    if not name or not all(part and part not in (".", "..") for part in name.split("/")):
        raise ApiError(400, "Invalid wildcard name")
    try:
        return safe_join(app.wildcards_dir, name + ".txt")
    except ValueError as exc:
        raise ApiError(400, "Invalid wildcard name") from exc


def _source_size(app: "App", name: str) -> tuple[int, int] | None:
    raw = name
    folder = app.comfy_paths().input
    if raw.endswith(" [output]"):
        raw, folder = raw[: -len(" [output]")], app.comfy_paths().output
    try:
        return image_size(safe_join(folder, raw))
    except ValueError:
        return None
