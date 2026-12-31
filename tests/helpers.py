"""Shared fixtures: a fake ComfyUI folder with realistic model headers."""

from __future__ import annotations

import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]], metadata: dict | None = None,
                      payload: bytes = b"\0" * 16) -> None:
    header: dict = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset]}
    if metadata:
        header["__metadata__"] = {k: (v if isinstance(v, str) else json.dumps(v)) for k, v in metadata.items()}
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def link(src: Path | str, dst: Path) -> None:
    """A symlink, or on Windows without the symlink privilege a junction (folders) or a stub (files)."""
    try:
        os.symlink(src, dst)
    except OSError:
        if os.name != "nt":
            raise
        if Path(src).is_dir():
            import _winapi
            _winapi.CreateJunction(str(src), str(dst))
        else:
            Path(dst).write_bytes(b"")


def remove_tree(root: Path) -> None:
    """Delete a test folder without following junctions into the repository."""
    for base in (root / "Atelier" / "atelier", root / "Atelier" / "web"):
        try:
            os.rmdir(base) if os.name == "nt" and not base.is_symlink() else base.unlink()
        except OSError:
            pass
    shutil.rmtree(root, ignore_errors=True)


def make_comfy_tree(root: Path) -> Path:
    comfy = root / "ComfyUI"
    (comfy / "comfy").mkdir(parents=True)
    (comfy / "main.py").write_text("# fake\n")
    (comfy / "venv" / "bin").mkdir(parents=True)
    link(shutil.which("python3") or sys.executable, comfy / "venv" / "bin" / "python")
    m = comfy / "models"
    write_safetensors(m / "checkpoints" / "noobAI-XL-vpred-1.0.safetensors", {
        "conditioner.embedders.1.model.ln_final.weight": ("F16", [1280]),
        "model.diffusion_model.input_blocks.0.0.weight": ("F16", [320, 4, 3, 3]),
        "v_pred": ("F32", []), "ztsnr": ("F32", [])}, payload=b"vpred-model")
    write_safetensors(m / "checkpoints" / "wai-illustrious-SDXL.safetensors", {
        "conditioner.embedders.0.transformer.text_model.embeddings.position_ids": ("I64", [1, 77]),
        "conditioner.embedders.1.model.ln_final.weight": ("F16", [1280])}, payload=b"wai-model")
    write_safetensors(m / "checkpoints" / "Checkpoint.safetensors", {
        "cond_stage_model.transformer.text_model.embeddings.position_ids": ("I64", [1, 77]),
        "model.diffusion_model.input_blocks.0.0.weight": ("F32", [320, 4, 3, 3])}, payload=b"sd15-model")
    write_safetensors(m / "diffusion_models" / "z_image_turbo_bf16.safetensors", {
        "cap_embedder.1.weight": ("BF16", [3840, 2560]),
        "noise_refiner.0.attention.k_norm.weight": ("BF16", [128]),
        "layers.0.attention.qkv.weight": ("BF16", [11520, 3840])}, payload=b"zimage")
    write_safetensors(m / "loras" / "add-detail-xl.safetensors", {
        "lora_te1_text_model_encoder_layers_0_mlp_fc1.alpha": ("F16", []),
        "lora_te2_text_model_encoder_layers_0_mlp_fc1.alpha": ("F16", []),
        "lora_unet_input_blocks_4_1_proj_in.lora_down.weight": ("F16", [16, 640])},
        metadata={"ss_base_model_version": "sdxl_base_v0-9", "ss_output_name": "add-detail-xl",
                  "ss_tag_frequency": {"ds": {"1girl": 40, "detailed": 12, "TPLV1": 30}}}, payload=b"lora-a")
    write_safetensors(m / "loras" / "sd15-style.safetensors", {
        "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": ("F16", [8, 768]),
        "lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight": ("F16", [8, 320])},
        metadata={"ss_base_model_version": "sd_v1"}, payload=b"lora-b")
    write_safetensors(m / "text_encoders" / "qwen_3_4b.safetensors", {
        "model.layers.0.self_attn.q_proj.weight": ("BF16", [4096, 2560])}, payload=b"qwen")
    write_safetensors(m / "vae" / "ae.safetensors", {"decoder.conv_in.weight": ("F32", [512, 16, 3, 3]),
                                                      "encoder.conv_in.weight": ("F32", [128, 3, 3, 3])},
                      payload=b"vae")
    (m / "upscale_models").mkdir(parents=True, exist_ok=True)
    (m / "upscale_models" / "4x_NMKD-Superscale-SP_178000_G.pth").write_bytes(b"PK\x03\x04fake")
    (m / "upscale_models" / "OmniSR_X2_DIV2K.safetensors").write_bytes(b"\x02\0\0\0\0\0\0\0{}")
    (m / "inpaint").mkdir(parents=True, exist_ok=True)
    write_safetensors(m / "inpaint" / "MAT_Places512_G_fp16.safetensors", {"x": ("F16", [1])})
    (m / "vae_approx").mkdir(parents=True, exist_ok=True)
    (comfy / "output").mkdir(parents=True)
    (comfy / "input").mkdir(parents=True)
    (comfy / "user").mkdir(parents=True)
    upstream = REPO / "tests" / "fixtures" / "model_management_upstream.py"
    if upstream.exists():
        shutil.copy(upstream, comfy / "comfy" / "model_management.py")
    return comfy


def make_atelier_root(root: Path) -> Path:
    app_root = root / "Atelier"
    app_root.mkdir()
    link(REPO / "atelier", app_root / "atelier")
    link(REPO / "web", app_root / "web")
    return app_root


class Env:
    """Temp ComfyUI + Atelier root + mock ComfyUI server + running App."""

    def __init__(self, with_server: bool = True, step_delay: float = 0.005) -> None:
        from tests.mock_comfy import MockComfy

        self.tmp = Path(tempfile.mkdtemp(prefix="atelier-test-"))
        os.environ["APPDATA"] = str(self.tmp / "AppData" / "Roaming")
        os.environ["LOCALAPPDATA"] = str(self.tmp / "AppData" / "Local")
        self.comfy_root = make_comfy_tree(self.tmp)
        self.app_root = make_atelier_root(self.tmp)
        self.mock = MockComfy(self.comfy_root, step_delay=step_delay).start() if with_server else None
        data = self.app_root / "data"
        data.mkdir()
        (data / "settings.json").write_text(json.dumps({
            "comfy_dir": str(self.comfy_root), "comfy_port": self.mock.port if self.mock else 1,
            "comfy_autostart": False, "open_on_launch": "none", "download_previews": False}))
        from atelier.app import App

        self.app = App(self.app_root, port=0)
        self.app.downloads.allow_insecure_localhost = True
        self.app.start()
        self.port = self.app.port
        self.thread = threading.Thread(target=self.app.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.port}"

    def wait_online(self, timeout: float = 10) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.app.monitor.online:
                return
            time.sleep(0.05)
        raise TimeoutError("monitor never came online")

    def request(self, method: str, path: str, body=None, headers: dict | None = None, raw: bytes | None = None):
        h = {"X-Atelier": "1"} if method != "GET" else {}
        h.update(headers or {})
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else
                                            (b"{}" if method != "GET" else None))
        if data is not None and "Content-Type" not in h:
            h["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                ctype = resp.headers.get("Content-Type", "")
                content = resp.read()
                return resp.status, (json.loads(content) if "json" in ctype and content else content)
        except urllib.error.HTTPError as exc:
            content = exc.read()
            try:
                return exc.code, json.loads(content)
            except ValueError:
                return exc.code, content

    def get(self, path: str):
        return self.request("GET", path)

    def post(self, path: str, body=None):
        return self.request("POST", path, body or {})

    def close(self) -> None:
        try:
            self.app.request_shutdown()
            self.thread.join(timeout=5)
        finally:
            if self.mock:
                self.mock.stop()
            remove_tree(self.tmp)
