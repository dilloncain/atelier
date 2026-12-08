"""Image to prompt: Danbooru tags (WD tagger) and descriptions (ComfyUI's Generate Text)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..describe import VLM_DOWNLOADS, DescribeError
from ..httpd import ApiError, Request, Router
from ..models.netutil import NetError
from ..util import safe_join

if TYPE_CHECKING:  # pragma: no cover
    from ..app import App


def _resolve(app: "App", ref: str) -> Path:
    """A ComfyUI image reference ("atelier/x.png" in input, or "<id> [output]") -> file on disk."""
    ref = (ref or "").strip()
    if not ref:
        raise ApiError(400, "Choose an image first")
    paths = app.comfy_paths()
    try:
        if ref.endswith(" [output]"):
            return app.gallery.path_for(ref[: -len(" [output]")])
        p = safe_join(paths.input, ref)
    except (ValueError, FileNotFoundError) as exc:
        raise ApiError(404, "Image not found") from exc
    if not p.is_file():
        raise ApiError(404, "Image not found")
    return p


def _err(exc: DescribeError) -> ApiError:
    status = {"setup": 409, "comfy_offline": 503}.get(exc.code, 500)
    return ApiError(status, exc.message, code=exc.code)


def register(r: Router, app: "App") -> None:
    @r.get("/api/describe/status")
    def status(_req: Request):
        return app.describer.status()

    @r.post("/api/describe/setup")
    def setup(_req: Request):
        try:
            return app.describer.setup_tagger()
        except DescribeError as exc:
            raise _err(exc) from exc

    @r.post("/api/describe/vlm-download")
    def vlm_download(req: Request):
        file = str(req.json_object().get("file") or "")
        spec = next((v for v in VLM_DOWNLOADS if v["file"] == file), None)
        if not spec:
            raise ApiError(400, "Unknown model")
        sha, size = None, spec["size"]
        try:
            from ..models.huggingface import parse_hf_url
            hf = parse_hf_url(spec["url"])
            if hf:
                head = app.hf.head(hf)
                sha, size = head.get("sha256"), head.get("size") or size
        except NetError:
            pass  # downloads still verify size; the hash check is a bonus
        job = app.downloads.enqueue_url(spec["url"], kind="text_encoders", filename=spec["file"],
                                        label=spec["label"], expected_sha256=sha, expected_size=size)
        return {"job": job.public()}

    @r.post("/api/describe/tags")
    def tags(req: Request):
        body = req.json_object()
        path = _resolve(app, str(body.get("image") or ""))
        try:
            return app.describer.tag(path)
        except DescribeError as exc:
            raise _err(exc) from exc

    @r.post("/api/describe/enhance")
    def enhance(req: Request):
        """Turn a short idea into a fuller prompt with the local vision/text model."""
        from ..describe import ENHANCE
        body = req.json_object()
        target = str(body.get("target") or "image")
        idea = str(body.get("prompt") or "").strip()
        if target not in ENHANCE:
            raise ApiError(400, "Unknown prompt type")
        if not idea:
            raise ApiError(400, "Write a short idea first")
        models = app.describer.vlm_models()
        if not models:
            raise ApiError(409, "Improving prompts uses a Qwen3.5 model. Download one on the Image to prompt page "
                                "(Description) first.", code="setup")
        model = str(body.get("model") or "")
        model = model if model in models else next((m for m in models if "9b" in m.lower()), models[0])
        image = str(body.get("image") or "").strip() or None
        if image:
            _resolve(app, image)
        try:
            res = app.describer.describe(image if target == "i2v" else None, model=model,
                                         instruction=ENHANCE[target].format(prompt=idea[:2000]), max_length=400,
                                         seed=int(body.get("seed") or 0))
        except DescribeError as exc:
            raise _err(exc) from exc
        text = res["text"].strip().strip('"').strip()
        return {"prompt": text, "model": model}

    @r.post("/api/describe/text")
    def text(req: Request):
        body = req.json_object()
        ref = str(body.get("image") or "")
        _resolve(app, ref)
        model = str(body.get("model") or "")
        if model not in app.describer.vlm_models():
            raise ApiError(409, "Download a description model first", code="setup")
        instruction = str(body.get("instruction") or "").strip()
        if not instruction:
            raise ApiError(400, "Write what you'd like the model to do")
        try:
            return app.describer.describe(ref, model=model, instruction=instruction[:4000],
                                          max_length=int(body.get("max_length") or 512),
                                          seed=int(body.get("seed") or 0))
        except DescribeError as exc:
            raise _err(exc) from exc
