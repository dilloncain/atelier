"""Image to prompt.

Two ways to read a prompt back out of a picture:

* **Tags**: SmilingWolf's WD EVA02-Large tagger v3, the standard Danbooru
  tagger for anime models (Illustrious, NoobAI, Pony). Runs in a small helper
  process with ComfyUI's Python (``tools/tagworker.py``), which needs ``timm``.
* **Description**: a vision-language model (Qwen3.5 / Qwen3-VL / Gemma) run by
  ComfyUI's own built-in *Generate Text* node, so no custom nodes are needed.
"""

from __future__ import annotations

import json
import logging
import queue
import re
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from . import winutil
from .models.netutil import NetError, open_url
from .prompts import escape_tag
from .util import write_json_atomic

if TYPE_CHECKING:  # pragma: no cover
    from .app import App

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TaggerSpec:
    id: str
    label: str
    repo: str
    sha256: str
    size: int
    config: dict


TAGGERS = {
    "wd-eva02-large-tagger-v3": TaggerSpec(
        id="wd-eva02-large-tagger-v3",
        label="WD EVA02-Large tagger v3",
        repo="SmilingWolf/wd-eva02-large-tagger-v3",
        sha256="74f05b0aad869d9f91fbc597bc8d157d98abdead573d5c23509a195dbb8a7ef5",
        size=1260796004,
        config={"architecture": "eva02_large_patch14_448", "num_classes": 10861,
                "model_args": {"img_size": 448, "ref_feat_shape": [32, 32]},
                "pretrained_cfg": {"input_size": [3, 448, 448]}},
    ),
}
DEFAULT_TAGGER = "wd-eva02-large-tagger-v3"

# Vision-language models ComfyUI's Generate Text node can run (Comfy-Org repacks).
VLM_DOWNLOADS = [
    {"file": "qwen3.5_9b_w4a8_gptq.safetensors", "label": "Qwen3.5 9B (recommended)", "size": 7_340_000_000,
     "url": "https://huggingface.co/Comfy-Org/Qwen3.5/resolve/main/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors"},
    {"file": "qwen3.5_9b_int8_convrot.safetensors", "label": "Qwen3.5 9B, higher fidelity", "size": 9_750_000_000,
     "url": "https://huggingface.co/Comfy-Org/Qwen3.5/resolve/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors"},
    {"file": "qwen3.5_2b_bf16.safetensors", "label": "Qwen3.5 2B, for low VRAM", "size": 4_550_000_000,
     "url": "https://huggingface.co/Comfy-Org/Qwen3.5/resolve/main/text_encoders/qwen3.5_2b_bf16.safetensors"},
]
VLM_NAME = re.compile(r"qwen3[._-]?5|qwen3[._-]?vl|qwen2[._-]?5[._-]?vl|gemma[._-]?[34]", re.I)

ENHANCE = {
    "t2v": ("Rewrite the idea below as a prompt for the Wan 2.2 text-to-video model. Write one paragraph of 60 to 110 "
            "words in English: the subject and what they look like, what moves and how, the setting, the lighting and "
            "mood, and the camera (shot size and movement). Keep every detail the user gave and add only what makes "
            "the shot clearer. Output only the prompt.\n\nIdea: {prompt}"),
    "i2v": ("The image is the first frame of a short video. Rewrite the idea below as a prompt for the Wan 2.2 "
            "image-to-video model: one paragraph of 40 to 90 words in English that says what moves, how it moves and "
            "how the camera moves, mentioning the subject briefly so the motion is clear. Don't describe details "
            "that stay still at length. Keep every detail the user gave. Output only the prompt.\n\nIdea: {prompt}"),
    "image": ("Rewrite the idea below as a detailed prompt for an image generator: concise comma-separated phrases "
              "covering the subject, appearance, clothing, pose, setting, lighting, colours, composition and style. "
              "Keep every detail and any tags the user gave, in the same style they used. Output only the prompt."
              "\n\nIdea: {prompt}"),
}

INSTRUCTIONS = {
    "prompt": ("Write a prompt that would recreate this image with an image generator. Describe the subject, "
               "their appearance, clothing, pose and expression, the setting, lighting, colours, composition, "
               "camera angle and art style. Use concise comma-separated phrases. Output only the prompt."),
    "detailed": ("Describe this image in detail in two or three paragraphs of plain prose: the main subject, "
                 "appearance and clothing, pose, setting and background, lighting, colours, composition and "
                 "art style. Output only the description."),
    "short": "Describe this image in one sentence. Output only the sentence.",
}

KAOMOJI = {"0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<", "3_3", "6_9", ">_o",
           "@_@", "^_^", "o_o", "u_u", "x_x", "|_|", "||_||"}


def tag_to_prompt(tag: str) -> str:
    return tag if tag in KAOMOJI else escape_tag(tag)


class DescribeError(Exception):
    def __init__(self, message: str, code: str = "describe") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class Describer:
    IDLE_SECONDS = 600   # free the tagger's memory after ten idle minutes

    def __init__(self, app: "App") -> None:
        self.app = app
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._lines: "queue.Queue[str]" = queue.Queue()
        self._last_used = 0.0
        self._device = ""
        self._deps: Optional[bool] = None
        self._installing = False
        threading.Thread(target=self._idle_loop, name="tagger-idle", daemon=True).start()

    # ------------------------------------------------------------------ paths
    @property
    def tagger_dir(self) -> Path:
        return self.app.comfy_paths().models / "taggers"

    def tagger_files(self, tid: str = DEFAULT_TAGGER) -> dict[str, Path]:
        d = self.tagger_dir
        return {"weights": d / f"{tid}.safetensors", "tags": d / f"{tid}.csv", "config": d / f"{tid}.json"}

    def vlm_models(self) -> list[str]:
        return sorted(e.name for e in self.app.library.entries("text_encoders") if VLM_NAME.search(e.path.name))

    # ------------------------------------------------------------------ status
    def check_deps(self, refresh: bool = False) -> bool:
        if self._deps is not None and not refresh:
            return self._deps
        py = self.app.comfy_paths().python
        if not py.exists():
            self._deps = False
            return False
        try:
            r = winutil.run_quiet([str(py), "-s", "-c", "import timm, safetensors, PIL, torch"], timeout=120,
                                  env=winutil.clean_env())
            self._deps = r.returncode == 0
        except Exception:
            self._deps = False
        return self._deps

    def status(self) -> dict[str, Any]:
        files = self.tagger_files()
        vlm_files = {v["file"] for v in VLM_DOWNLOADS}
        downloading = [d for d in self.app.downloads.list()
                       if d.get("state") in ("queued", "downloading", "verifying")
                       and (d.get("kind") == "taggers" or (d.get("filename") or "") in vlm_files)]
        return {
            "tagger": {"id": DEFAULT_TAGGER, "label": TAGGERS[DEFAULT_TAGGER].label,
                       "model": files["weights"].is_file() and files["tags"].is_file(),
                       "deps": self.check_deps(), "installing": self._installing,
                       "loaded": self._proc is not None and self._proc.poll() is None, "device": self._device,
                       "size": TAGGERS[DEFAULT_TAGGER].size},
            "vlm": {"models": self.vlm_models(), "downloads": VLM_DOWNLOADS,
                    "comfy_online": self.app.monitor.online,
                    "node": self._has_textgen()},
            "downloads": downloading,
            "instructions": {k: v for k, v in INSTRUCTIONS.items()},
        }

    def _has_textgen(self) -> bool:
        if not self.app.monitor.online:
            return False
        try:
            return any(self.app.monitor.has_nodes(["TextGenerateV2", "TextGenerate"]).values())
        except Exception:
            return False

    # ------------------------------------------------------------------ setup
    def setup_tagger(self) -> dict[str, Any]:
        spec = TAGGERS[DEFAULT_TAGGER]
        files = self.tagger_files()
        self.tagger_dir.mkdir(parents=True, exist_ok=True)
        if not files["config"].is_file():
            write_json_atomic(files["config"], spec.config)
        if not files["tags"].is_file():
            try:
                with open_url(f"https://huggingface.co/{spec.repo}/resolve/main/selected_tags.csv", timeout=60) as resp:
                    data = resp.read()
            except NetError as exc:
                raise DescribeError(f"Couldn't download the tag list: {exc.message}") from exc
            if not data.startswith(b"tag_id,name,category"):
                raise DescribeError("The tag list download didn't look right. Try again later.")
            files["tags"].write_bytes(data)
        job = None
        if not files["weights"].is_file():
            job = self.app.downloads.enqueue_url(
                f"https://huggingface.co/{spec.repo}/resolve/main/model.safetensors", kind="taggers",
                filename=files["weights"].name, label=spec.label, expected_sha256=spec.sha256,
                expected_size=spec.size, force=True)
        if not self.check_deps(refresh=True) and not self._installing:
            threading.Thread(target=self._install_deps, name="tagger-deps", daemon=True).start()
        return {"job": job.public() if job else None,
                "message": "Setting up the tagger: downloading the model (1.3 GB) and adding its one Python package."}

    def _install_deps(self) -> None:
        """Add timm to ComfyUI's Python. --no-deps so torch and friends are never touched."""
        self._installing = True
        self.app.bus.publish("describe", {"installing": True})
        try:
            py = self.app.comfy_paths().python
            r = winutil.run_quiet([str(py), "-s", "-m", "pip", "install", "--no-deps", "--disable-pip-version-check",
                                   "timm"], timeout=600, env=winutil.clean_env())
            ok = self.check_deps(refresh=True)
            if not ok:
                log.warning("timm install failed: %s", (r.stderr or r.stdout)[-800:])
            self.app.bus.publish("toast", {"message": "Tagger support installed." if ok else
                                           "Couldn't install the tagger's Python package. See logs\\atelier.log.",
                                           "level": "success" if ok else "error"})
        except Exception as exc:
            log.warning("timm install failed: %s", exc)
        finally:
            self._installing = False
            self.app.bus.publish("describe", {"installing": False})

    # ------------------------------------------------------------------ tagger
    def _start(self) -> None:
        files = self.tagger_files()
        if not (files["weights"].is_file() and files["tags"].is_file()):
            raise DescribeError("The tagger model isn't downloaded yet.", "setup")
        if not files["config"].is_file():
            write_json_atomic(files["config"], TAGGERS[DEFAULT_TAGGER].config)
        py = self.app.comfy_paths().python
        script = self.app.paths.package / "tools" / "tagworker.py"
        self._proc = subprocess.Popen(
            [str(py), "-s", str(script), str(files["weights"]), str(files["tags"]), str(files["config"])],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
            creationflags=winutil.creationflags(hidden=True), env=winutil.clean_env())
        self._lines = queue.Queue()
        proc = self._proc

        def pump() -> None:
            for line in proc.stdout:  # type: ignore[union-attr]
                self._lines.put(line)
            self._lines.put("")

        threading.Thread(target=pump, name="tagger-out", daemon=True).start()
        first = self._read(timeout=300)
        if not first.get("ok"):
            self._stop()
            if first.get("fatal") and "timm" in str(first.get("error", "")):
                self._deps = False
                raise DescribeError("The tagger's Python package isn't installed yet.", "setup")
            raise DescribeError(f"The tagger couldn't start: {first.get('error', 'unknown error')}")
        self._device = first.get("device", "")

    def _read(self, timeout: float) -> dict[str, Any]:
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            self._stop()
            raise DescribeError("The tagger took too long to answer.") from None
        if not line:
            self._stop()
            return {"ok": False, "error": "the helper process stopped"}
        try:
            return json.loads(line)
        except ValueError:
            return {"ok": False, "error": line.strip()[:200]}

    def _stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            try:
                proc.stdin.close()  # type: ignore[union-attr]
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    def _idle_loop(self) -> None:
        while True:
            time.sleep(30)
            if self._proc is not None and time.monotonic() - self._last_used > self.IDLE_SECONDS:
                with self._lock:
                    if time.monotonic() - self._last_used > self.IDLE_SECONDS:
                        log.info("Unloading the tagger after %s idle minutes", self.IDLE_SECONDS // 60)
                        self._stop()

    def tag(self, image: Path) -> dict[str, Any]:
        with self._lock:
            self._last_used = time.monotonic()
            if self._proc is None or self._proc.poll() is not None:
                self._start()
            self._proc.stdin.write(json.dumps({"image": str(image)}) + "\n")  # type: ignore[union-attr]
            self._proc.stdin.flush()  # type: ignore[union-attr]
            res = self._read(timeout=120)
            self._last_used = time.monotonic()
        if not res.get("ok"):
            raise DescribeError(f"Tagging failed: {res.get('error', 'unknown error')}")
        for group in ("general", "character"):
            res[group] = [{"tag": t, "prompt": tag_to_prompt(t), "score": s} for t, s in res[group]]
        res["device"] = self._device
        return res

    # ------------------------------------------------------------------ describe (ComfyUI)
    def describe(self, comfy_image: str | None, *, model: str, instruction: str, max_length: int = 512,
                 seed: int = 0, legacy: bool = False) -> dict[str, Any]:
        if not self.app.monitor.online:
            raise DescribeError("ComfyUI isn't running.", "comfy_offline")
        node = "TextGenerate" if legacy else "TextGenerateV2"
        gen: dict[str, Any] = {
            "clip": ["2", 0], "prompt": instruction, "max_length": int(max_length),
            "sampling_mode": "on", "sampling_mode.temperature": 0.6, "sampling_mode.top_k": 64,
            "sampling_mode.top_p": 0.95, "sampling_mode.min_p": 0.05, "sampling_mode.repetition_penalty": 1.05,
            "sampling_mode.presence_penalty": 0.0, "sampling_mode.seed": int(seed),
            "thinking": False, "use_default_template": True,
        }
        graph: dict[str, Any] = {
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": model, "type": "stable_diffusion"}},
            "3": {"class_type": node, "inputs": gen},
            "4": {"class_type": "PreviewAny", "inputs": {"source": ["3", 0]}},
        }
        if comfy_image:
            gen["image" if legacy else "images.image1"] = ["1", 0]
            graph["1"] = {"class_type": "LoadImage", "inputs": {"image": comfy_image}}
        from .comfy.client import ComfyError
        try:
            result = self.app.comfy.submit(graph, client_id=f"atelier-describe-{uuid.uuid4().hex[:8]}")
        except ComfyError as exc:
            if not legacy and comfy_image and ("images" in exc.message or "TextGenerateV2" in exc.message):
                return self.describe(comfy_image, model=model, instruction=instruction, max_length=max_length,
                                     seed=seed, legacy=True)
            raise DescribeError(exc.message) from exc
        pid = result["prompt_id"]
        deadline = time.monotonic() + 600
        polls = missing = 0
        while time.monotonic() < deadline:
            time.sleep(0.8)
            polls += 1
            try:
                entry = self.app.comfy.history(pid)
                if not entry:
                    if polls % 4 == 0:            # taken out of the queue? Then nothing will ever come back.
                        q = self.app.comfy.queue()
                        waiting = [i[1] for k in ("queue_running", "queue_pending") for i in q.get(k) or []]
                        missing = 0 if pid in waiting else missing + 1
                        if missing >= 2:
                            raise DescribeError("The description was cancelled.", "cancelled")
                    continue
            except ComfyError as exc:
                raise DescribeError(f"Lost contact with ComfyUI: {exc.message}") from exc
            status = entry.get("status") or {}
            if any(m and m[0] == "execution_interrupted" for m in status.get("messages") or []):
                raise DescribeError("The description was cancelled.", "cancelled")
            if status.get("status_str") == "error":
                msgs = [m[1] for m in status.get("messages", []) if m and m[0] == "execution_error"]
                msg = (msgs[0].get("exception_message") if msgs else "") or "ComfyUI reported an error"
                raise DescribeError(f"Description failed: {msg.strip()}")
            texts = ((entry.get("outputs") or {}).get("4") or {}).get("text") or []
            if texts:
                return {"text": str(texts[0]).strip(), "model": model}
            if status.get("completed"):
                raise DescribeError("The model returned no text.")
        raise DescribeError("Description timed out.")

    def close(self) -> None:
        with self._lock:
            self._stop()
