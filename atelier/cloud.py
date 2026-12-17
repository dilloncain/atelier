"""Bring-your-own-key cloud video through fal.ai: Seedance 2.5 and Kling 4.0.

Nothing here runs unless the user has saved a fal.ai key in Settings, and every request needs the price the
user was shown and agreed to (``confirm_cost``) - the Studio asks before each one. Pictures are sent inline as
data URIs, so nothing is uploaded anywhere else. fal's queue API: POST https://queue.fal.run/<model>, then poll
the returned status URL and fetch the response URL; the finished video is downloaded into ComfyUI's output folder.

Prices are fal.ai's published per-second prices (checked 2026-12-15); fal bills the account, not Atelier.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import socket
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

QUEUE = "https://queue.fal.run"
UA = "Atelier (local AI studio)"


class CloudError(Exception):
    def __init__(self, message: str, code: str = "cloud") -> None:
        super().__init__(message)
        self.message, self.code = message, code


@dataclass(frozen=True)
class CloudModel:
    key: str
    label: str
    endpoint_i2v: str
    endpoint_ref: str | None
    resolutions: tuple[str, ...]
    price: dict[str, float]          # US$ per second of video
    min_s: int
    max_s: int
    audio: bool
    blurb: str


MODELS: dict[str, CloudModel] = {m.key: m for m in (
    CloudModel("seedance25", "Seedance 2.5 (ByteDance)", "bytedance/seedance-2.5/image-to-video",
               "bytedance/seedance-2.5/reference-to-video", ("480p", "720p"), {"480p": 0.22, "720p": 0.47}, 4, 15,
               True, "Strong at multi-shot story and character consistency, with sound. Can take up to 9 reference "
                     "pictures (characters, props, place) instead of a first frame."),
    CloudModel("kling4", "Kling 4.0", "kling/v4/image-to-video", None, ("720p", "1080p"),
               {"720p": 0.157, "1080p": 0.235}, 3, 15, False,
               "Smooth, cinematic motion from a first frame, optionally to a last frame."),
)}


def estimate(model: str, resolution: str, seconds: float) -> float:
    m = MODELS[model]
    return round(m.price.get(resolution, max(m.price.values())) * max(m.min_s, round(seconds)), 2)


def data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _call(url: str, key: str, body: dict | None = None, timeout: float = 60) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    req.add_header("Authorization", f"Key {key}")
    req.add_header("User-Agent", UA)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8", "replace"))
            msg = detail.get("detail") or detail.get("message") or detail
            if isinstance(msg, list):
                msg = "; ".join(str(x.get("msg", x)) if isinstance(x, dict) else str(x) for x in msg)
        except Exception:
            msg = exc.reason
        if exc.code in (401, 403):
            raise CloudError("fal.ai didn't accept the key. Check it in Settings.", "key") from exc
        if exc.code == 402:
            raise CloudError("Your fal.ai account is out of credit.", "credit") from exc
        raise CloudError(f"fal.ai said: {msg}") from exc
    except (urllib.error.URLError, socket.timeout, TimeoutError, ssl.SSLError, ConnectionError) as exc:
        raise CloudError(f"Couldn't reach fal.ai ({getattr(exc, 'reason', exc)}).") from exc


def build_input(model: str, *, prompt: str, seconds: float, resolution: str, first: Path | None,
                last: Path | None, references: list[Path], audio: bool, seed: int | None,
                aspect: str = "16:9") -> tuple[str, dict[str, Any]]:
    m = MODELS[model]
    secs = int(max(m.min_s, min(m.max_s, round(seconds))))
    if resolution not in m.resolutions:
        resolution = m.resolutions[0]
    if model == "seedance25":
        if first is None and references and m.endpoint_ref:
            body: dict[str, Any] = {"prompt": prompt, "image_urls": [data_uri(p) for p in references[:9]],
                                    "resolution": resolution, "duration": str(secs), "aspect_ratio": aspect,
                                    "generate_audio": audio}
            if seed is not None:
                body["seed"] = seed
            return m.endpoint_ref, body
        if first is None:
            raise CloudError("Seedance needs a first frame or at least one reference picture.")
        body = {"prompt": prompt, "image_url": data_uri(first), "resolution": resolution, "duration": str(secs),
                "generate_audio": audio}
        if last is not None:
            body["end_image_url"] = data_uri(last)
        if seed is not None:
            body["seed"] = seed
        return m.endpoint_i2v, body
    if first is None:
        raise CloudError("Kling needs a first frame.")
    body = {"prompt": prompt, "start_image_url": data_uri(first), "duration": secs, "resolution": resolution}
    if last is not None:
        body["end_image_url"] = data_uri(last)
    return m.endpoint_i2v, body


def run(endpoint: str, body: dict[str, Any], key: str, *, progress: Callable[[str], None] | None = None,
        cancelled: Callable[[], bool] | None = None, timeout: float = 1800) -> dict[str, Any]:
    """Submit to fal's queue, wait for it, return the result JSON."""
    sub = _call(f"{QUEUE}/{endpoint}", key, body)
    status_url, response_url = sub.get("status_url"), sub.get("response_url")
    if not status_url or not response_url:
        raise CloudError("fal.ai gave an unexpected answer.")
    start = time.time()
    delay = 2.0
    while True:
        if cancelled and cancelled():
            if sub.get("cancel_url"):
                try:
                    req = urllib.request.Request(sub["cancel_url"], method="PUT")
                    req.add_header("Authorization", f"Key {key}")
                    urllib.request.urlopen(req, timeout=20).close()
                except Exception:
                    pass
            raise CloudError("Cancelled.", "cancelled")
        st = _call(status_url, key)
        state = st.get("status")
        if progress:
            progress({"IN_QUEUE": "Waiting in fal.ai's queue", "IN_PROGRESS": "Filming in the cloud"}.get(state, state or ""))
        if state == "COMPLETED":
            break
        if time.time() - start > timeout:
            raise CloudError("The cloud took too long; check your fal.ai dashboard.")
        time.sleep(delay)
        delay = min(8.0, delay * 1.3)
    return _call(response_url, key)


def download(url: str, target: Path) -> Path:
    req = urllib.request.Request(url)
    req.add_header("User-Agent", UA)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise CloudError(f"Couldn't download the finished video ({exc}).") from exc
    tmp.replace(target)
    return target
