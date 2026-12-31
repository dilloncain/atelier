"""A small fake ComfyUI used by the integration and UI tests.

Implements the HTTP endpoints Atelier uses plus a WebSocket that streams
execution events and binary preview frames, and writes real PNG files (with
``prompt``/``atelier`` text chunks) into an output folder.
"""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
import threading
import time
import urllib.parse
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def make_png(path: Path, width: int = 64, height: int = 64, text: dict[str, str] | None = None,
             color=(180, 120, 200)) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes(color) * width for _ in range(height))
    parts = [b"\x89PNG\r\n\x1a\n", chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))]
    for k, v in (text or {}).items():
        parts.append(chunk(b"tEXt", k.encode("latin-1") + b"\0" + v.encode("latin-1", "replace")))
    parts += [chunk(b"IDAT", zlib.compress(raw)), chunk(b"IEND", b"")]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(parts))


def make_glb(path: Path, prompt: dict, faces: int = 2) -> None:
    """A tiny but valid .glb as SaveGLB writes it: a textured quad, with the graph in asset.extras."""
    png = path.with_suffix(".tmp.png")
    make_png(png, 8, 8)
    picture = png.read_bytes()
    png.unlink()
    pos = struct.pack("<12f", -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0)
    nor, uv = struct.pack("<12f", *(0, 0, 1) * 4), struct.pack("<8f", 0, 1, 1, 1, 1, 0, 0, 0)
    idx = struct.pack(f"<{faces * 3}I", *((0, 1, 2, 0, 2, 3) * faces)[:faces * 3])
    blob, views = b"", []
    for part in (pos, nor, uv, idx, picture):
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(part)})
        blob += part + b"\0" * (-len(part) % 4)
    doc = {"asset": {"version": "2.0", "generator": "ComfyUI", "extras": {"prompt": json.dumps(prompt)}},
           "buffers": [{"byteLength": len(blob)}], "bufferViews": views,
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0]},
                         {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                         {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
                         {"bufferView": 3, "componentType": 5125, "count": faces * 3, "type": "SCALAR"}],
           "images": [{"bufferView": 4, "mimeType": "image/png"}], "textures": [{"source": 0}],
           "materials": [{"doubleSided": True, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0}}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0, "mode": 4}]}],
           "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0}
    head = json.dumps(doc).encode()
    head += b" " * (-len(head) % 4)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(head) + len(blob)) + struct.pack("<II", len(head), 0x4E4F534A)
                     + head + struct.pack("<II", len(blob), 0x004E4942) + blob)


# the nodes of ComfyUI 0.34 and later that Image to 3D uses, with the required inputs newer versions added
NODES_3D: dict[str, dict] = {n: {} for n in (
    "Pixal3DConditioning", "Trellis2Conditioning", "EmptyTrellis2LatentStructure", "Trellis2ShapeStage",
    "Trellis2UpsampleStage", "Trellis2TextureStage", "VaeDecodeStructureTrellis2", "VaeDecodeShapeTrellis",
    "VaeDecodeTextureTrellis", "LoadMoGeModel", "MoGeGeometryToFOV", "LoadBackgroundRemovalModel", "RemoveBackground",
    "ImageCropToMask", "CFGOverride", "DecimateMesh", "MeshSmoothNormals", "UnwrapMesh", "BakeTextureFromVoxel",
    "BakeNormalMapFromMesh", "BakeAmbientOcclusion", "ApplyTextureToMesh", "RenderMesh", "SaveGLB")}
NODES_3D["MoGeInference"] = {"refine_steps": ["INT", {"default": 2}]}
NODES_3D["RemeshMesh"] = {"sign_mode": ["COMFY_DYNAMICCOMBO_V3", {"options": [
    {"key": "udf", "inputs": {"required": {"qef": ["BOOLEAN", {"default": True}]}}},
    {"key": "solid", "inputs": {"required": {"fill": ["FLOAT", {"default": 0.25}]}}}]}]}


TINY_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////"
    "////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA=")


class MockComfy:
    def __init__(self, root: Path, step_delay: float = 0.01) -> None:
        self.root = root
        self.output = root / "output"
        self.models = root / "models"
        self.step_delay = step_delay
        self.prompts: dict[str, dict] = {}
        self.history: dict[str, dict] = {}
        self.queue: list[str] = []
        self.running: str | None = None
        self.clients: dict[str, "WSConn"] = {}
        self.lock = threading.Lock()
        self.counter = 0
        self.interrupted: set[str] = set()
        self.submitted: list[dict] = []
        self.fail_next = False
        self.tile_transform = None   # tests: callable(input_png, output_png) for Texture tiles; default copies the tile
        self.fail_tiles: set[str] = set()   # tile file names whose job should fail
        self.version = "0.47.0"
        self.nodes_3d = dict(NODES_3D)      # tests: remove some for an older ComfyUI
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.worker = threading.Thread(target=self._work, daemon=True)
        self._stop = threading.Event()

    def start(self) -> "MockComfy":
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.worker.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self.server.shutdown()
        self.server.server_close()
        for c in list(self.clients.values()):
            c.close()

    # -- model lists ---------------------------------------------------------------
    def _list(self, folder: str) -> list[str]:
        base = self.models / folder
        if not base.is_dir():
            return []
        return sorted(str(p.relative_to(base)) for p in base.rglob("*") if p.is_file()
                      and p.suffix in (".safetensors", ".pth", ".gguf", ".ckpt"))

    def object_info(self, node: str) -> dict:
        lists = {
            "KSampler": {"sampler_name": [["euler", "euler_ancestral", "dpmpp_2m", "res_multistep"]],
                         "scheduler": [["normal", "karras", "simple", "exponential"]]},
            "CheckpointLoaderSimple": {"ckpt_name": [self._list("checkpoints")]},
            "LoraLoader": {"lora_name": [self._list("loras")]},
            "UNETLoader": {"unet_name": [self._list("diffusion_models")]},
            "CLIPLoader": {"clip_name": [self._list("text_encoders")], "type": [["lumina2", "sd3", "flux"]]},
            "VAELoader": {"vae_name": [self._list("vae")]},
            "UpscaleModelLoader": {"model_name": [self._list("upscale_models")]},
            "ControlNetLoader": {"control_net_name": [self._list("controlnet")]},
        }
        known_extra = {"Wan22ImageToVideoLatent", "WanImageToVideo", "CreateVideo", "SaveVideo",
                       "IPAdapterModelLoader", "IPAdapter", "InpaintPreprocessor", "DepthAnythingV2Preprocessor",
                       "ETN_LoadImageCache", "ETN_SaveImageCache", "ETN_Translate", "INPAINT_LoadFooocusInpaint",
                       "INPAINT_ShrinkMask", "INPAINT_StabilizeMask", "INPAINT_ColorMatch"}
        if node in lists:
            return {node: {"input": {"required": lists[node]}}}
        if node in known_extra:
            return {node: {"input": {"required": {}}}}
        if node in self.nodes_3d:
            return {node: {"input": {"required": self.nodes_3d[node]}}}
        return {}

    # -- execution ------------------------------------------------------------------
    def _broadcast(self, client_id: str | None, message: dict | bytes) -> None:
        conns = [self.clients[client_id]] if client_id in self.clients else list(self.clients.values())
        for c in conns:
            try:
                c.send(message)
            except OSError:
                pass

    def _work(self) -> None:
        while not self._stop.is_set():
            with self.lock:
                pid = self.queue.pop(0) if self.queue else None
                self.running = pid
            if not pid:
                time.sleep(0.02)
                continue
            p = self.prompts[pid]
            cid = p["client_id"]
            graph = p["prompt"]
            self._broadcast(cid, {"type": "execution_start", "data": {"prompt_id": pid}})
            outputs = {}
            ok = True
            for nid, node in graph.items():
                if pid in self.interrupted:
                    break
                self._broadcast(cid, {"type": "executing", "data": {"node": nid, "prompt_id": pid}})
                if node["class_type"] == "KSampler":
                    steps = int(node["inputs"]["steps"])
                    for s in range(1, steps + 1):
                        if pid in self.interrupted:
                            break
                        time.sleep(self.step_delay)
                        self._broadcast(cid, {"type": "progress", "data": {"value": s, "max": steps,
                                                                              "prompt_id": pid, "node": nid}})
                        self._broadcast(cid, struct.pack(">II", 1, 1) + TINY_JPEG)
                if node["class_type"] == "PreviewAny":
                    out = {"text": ["a mountain lake at sunrise, soft light, watercolor"]}
                    outputs[nid] = out
                    self._broadcast(cid, {"type": "executed", "data": {"node": nid, "output": out, "prompt_id": pid}})
                if node["class_type"] == "SaveGLB":
                    sub, _, base = node["inputs"]["filename_prefix"].rpartition("/")
                    self.counter += 1
                    fname = f"{base}_{self.counter:05d}_.glb"
                    (self.output / sub).mkdir(parents=True, exist_ok=True)
                    make_glb(self.output / sub / fname, graph)
                    out = {"3d": [{"filename": fname, "subfolder": sub, "type": "output"}]}
                    outputs[nid] = out
                    self._broadcast(cid, {"type": "executed", "data": {"node": nid, "output": out, "prompt_id": pid}})
                if node["class_type"] == "SaveVideo":
                    sub, _, base = node["inputs"]["filename_prefix"].rpartition("/")
                    self.counter += 1
                    fname = f"{base}_{self.counter:05d}_.mp4"
                    (self.output / sub).mkdir(parents=True, exist_ok=True)
                    (self.output / sub / fname).write_bytes(b"\0\0\0\x18ftypmp42" + b"\0" * 64)
                    out = {"images": [{"filename": fname, "subfolder": sub, "type": "output"}], "animated": [True]}
                    outputs[nid] = out
                    self._broadcast(cid, {"type": "executed", "data": {"node": nid, "output": out, "prompt_id": pid}})
                if node["class_type"] == "SaveImage":
                    if self.fail_next:
                        self.fail_next = False
                        self._broadcast(cid, {"type": "execution_error", "data": {
                            "prompt_id": pid, "node_type": "SaveImage", "exception_message": "disk full"}})
                        ok = False
                        break
                    prefix = node["inputs"]["filename_prefix"].replace("%date:yyyy-MM-dd%", "2026-12-07")
                    sub, _, base = prefix.rpartition("/")
                    self.counter += 1
                    fname = f"{base}_{self.counter:05d}_.png"
                    extra = (p.get("extra_data") or {}).get("extra_pnginfo") or {}
                    text = {"prompt": json.dumps(graph)}
                    for k, v in extra.items():
                        text[k] = json.dumps(v)
                    tile = next((n_["inputs"]["image"] for n_ in graph.values() if n_["class_type"] == "LoadImage"
                                 and (n_.get("_meta") or {}).get("title") == "Tile"), None)
                    (self.output / sub).mkdir(parents=True, exist_ok=True)
                    if tile and Path(tile).name in self.fail_tiles:
                        self._broadcast(cid, {"type": "execution_error", "data": {
                            "prompt_id": pid, "node_type": "KSampler", "exception_message": "out of memory"}})
                        ok = False
                        break
                    if tile:   # Texture tile: the "AI result" is the tile itself, or the test's transform of it
                        src = self.output.parent / "input" / tile
                        if self.tile_transform:
                            self.tile_transform(src, self.output / sub / fname)
                        else:
                            (self.output / sub / fname).write_bytes(src.read_bytes())
                    else:
                        make_png(self.output / sub / fname, text=text)
                    out = {"images": [{"filename": fname, "subfolder": sub, "type": "output"}]}
                    outputs[nid] = out
                    self._broadcast(cid, {"type": "executed", "data": {"node": nid, "output": out, "prompt_id": pid}})
            if pid in self.interrupted:
                self._broadcast(cid, {"type": "execution_interrupted", "data": {"prompt_id": pid}})
                status = {"status_str": "error", "completed": False, "messages": []}
            elif ok:
                self._broadcast(cid, {"type": "execution_success", "data": {"prompt_id": pid}})
                status = {"status_str": "success", "completed": True, "messages": []}
            else:
                status = {"status_str": "error", "completed": False,
                          "messages": [["execution_error", {"node_type": "SaveImage", "exception_message": "disk full"}]]}
            self._broadcast(cid, {"type": "executing", "data": {"node": None, "prompt_id": pid}})
            with self.lock:
                self.history[pid] = {"outputs": outputs, "status": status, "prompt": [0, pid, graph, {}, []]}
                self.running = None
            self._broadcast(None, {"type": "status", "data": {"status": {"exec_info": {"queue_remaining": len(self.queue)}}}})

    # -- HTTP --------------------------------------------------------------------------
    def _handler(self):
        mock = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, data, status=200):
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_HEAD(self):
                self.do_GET()

            def do_GET(self):
                u = urllib.parse.urlsplit(self.path)
                q = dict(urllib.parse.parse_qsl(u.query))
                if u.path == "/ws":
                    return self._websocket(q.get("clientId", uuid.uuid4().hex))
                if u.path == "/system_stats":
                    return self._json({"system": {"os": "posix", "comfyui_version": mock.version, "python_version": "3.15.0",
                                                  "pytorch_version": "2.15.0+cu134", "argv": ["main.py"],
                                                  "ram_total": 64 * 2**30, "ram_free": 30 * 2**30},
                                       "devices": [{"name": "cuda:0 NVIDIA GeForce RTX 5090 : cudaMallocAsync",
                                                    "vram_total": 32 * 2**30, "vram_free": 20 * 2**30}]})
                if u.path.startswith("/object_info/"):
                    return self._json(mock.object_info(urllib.parse.unquote(u.path.split("/", 2)[2])))
                if u.path == "/queue":
                    with mock.lock:
                        return self._json({"queue_running": [[0, mock.running]] if mock.running else [],
                                           "queue_pending": [[i + 1, pid] for i, pid in enumerate(mock.queue)]})
                if u.path.startswith("/history/"):
                    pid = u.path.rsplit("/", 1)[1]
                    with mock.lock:
                        return self._json({pid: mock.history[pid]} if pid in mock.history else {})
                if u.path == "/view":
                    path = mock.output / q.get("subfolder", "") / q["filename"]
                    if not path.exists():
                        return self._json({"error": "nf"}, 404)
                    data = path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._json({"error": "not found"}, 404)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else b""
                u = urllib.parse.urlsplit(self.path)
                if u.path == "/prompt":
                    data = json.loads(body)
                    graph = data["prompt"]
                    known = {"CheckpointLoaderSimple", "UNETLoader", "CLIPLoader", "VAELoader", "LoraLoader",
                             "LoraLoaderModelOnly", "ModelSamplingAuraFlow", "CLIPTextEncode", "EmptyLatentImage",
                             "EmptySD3LatentImage", "KSampler", "VAEDecode", "VAEEncode", "SaveImage", "LoadImage",
                             "ImageScale", "ImageScaleBy", "UpscaleModelLoader", "ImageUpscaleWithModel",
                             "LatentUpscale", "CLIPSetLastLayer", "RepeatImageBatch", "TextGenerateV2", "PreviewAny",
                             "ModelSamplingSD3", "Wan22ImageToVideoLatent", "WanImageToVideo", "EmptyHunyuanLatentVideo",
                             "KSamplerAdvanced", "CreateVideo", "SaveVideo", "ControlNetLoader", "ControlNetApplyAdvanced",
                             "VAEEncodeTiled", "VAEDecodeTiled", "CLIPVisionLoader", "RescaleCFG", "InvertMask", *mock.nodes_3d}
                    errors = {nid: {"class_type": n_["class_type"], "errors": [{"message": "Unknown node"}]}
                              for nid, n_ in graph.items() if n_["class_type"] not in known}
                    for nid, n_ in graph.items():  # validate links
                        for v in n_["inputs"].values():
                            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in graph:
                                errors[nid] = {"class_type": n_["class_type"],
                                               "errors": [{"message": "Bad link", "details": str(v)}]}
                    if errors:
                        return self._json({"error": {"message": "Prompt outputs failed validation"},
                                           "node_errors": errors}, 400)
                    pid = str(uuid.uuid4())
                    with mock.lock:
                        mock.prompts[pid] = data
                        mock.queue.append(pid)
                        mock.submitted.append(data)
                    return self._json({"prompt_id": pid, "number": len(mock.prompts), "node_errors": {}})
                if u.path == "/interrupt":
                    data = json.loads(body or b"{}")
                    target = data.get("prompt_id") or mock.running
                    if target:
                        mock.interrupted.add(target)
                    return self._json({})
                if u.path == "/queue":
                    data = json.loads(body or b"{}")
                    with mock.lock:
                        mock.queue = [p for p in mock.queue if p not in set(data.get("delete") or [])]
                    return self._json({})
                if u.path == "/free":
                    return self._json({})
                self._json({"error": "not found"}, 404)

            def _websocket(self, client_id: str):
                key = self.headers["Sec-WebSocket-Key"]
                accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
                self.send_response(101)
                self.send_header("Upgrade", "websocket")
                self.send_header("Connection", "Upgrade")
                self.send_header("Sec-WebSocket-Accept", accept)
                self.end_headers()
                conn = WSConn(self.connection)
                mock.clients[client_id] = conn
                conn.send({"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 0}}, "sid": client_id}})
                try:
                    while not mock._stop.is_set():
                        if not conn.read_one():
                            break
                except OSError:
                    pass
                finally:
                    mock.clients.pop(client_id, None)
                    self.close_connection = True

        return H


class WSConn:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.lock = threading.Lock()

    def send(self, message) -> None:
        if isinstance(message, (dict, list)):
            payload, op = json.dumps(message).encode(), 1
        else:
            payload, op = message, 2
        header = bytearray([0x80 | op])
        n = len(payload)
        if n < 126:
            header.append(n)
        elif n < 65536:
            header.append(126)
            header += struct.pack("!H", n)
        else:
            header.append(127)
            header += struct.pack("!Q", n)
        with self.lock:
            self.sock.sendall(bytes(header) + payload)

    def read_one(self) -> bool:
        head = self._recv(2)
        if not head:
            return False
        op = head[0] & 0x0F
        length = head[1] & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv(8))[0]
        mask = self._recv(4) if head[1] & 0x80 else b""
        payload = self._recv(length) if length else b""
        if mask:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        if op == 8:
            return False
        if op == 9:  # ping -> pong
            with self.lock:
                self.sock.sendall(bytes([0x8A, len(payload)]) + payload)
        return True

    def _recv(self, n: int) -> bytes:
        data = b""
        while len(data) < n:
            chunk = self.sock.recv(n - len(data))
            if not chunk:
                return b""
            data += chunk
        return data

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass
