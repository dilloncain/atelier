"""Focused unit tests for the pure parts of Atelier."""

from __future__ import annotations

import importlib.util
import json
import random
import shutil
import socket
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from atelier import prompts
from atelier.comfy import workflows
from atelier.comfy.client import format_prompt_error
from atelier.comfy.patching import load_builtin_patches
from atelier.comfy.ws import WebSocketClient, WebSocketClosed, accept_key
from atelier.config import coerce_settings
from atelier.httpd import ApiError, Router, SecurityPolicy
from atelier.krita import find_model, read_ini_value, set_ini_value
from atelier.models.civitai import parse_ref, small_image
from atelier.models.huggingface import parse_hf_url
from atelier.models.inspect import compatible, inspect_file
from atelier.pnginfo import image_size, parse_a1111, read_generation_info, summarize_comfy_graph
from atelier.secrets import SecretStore
from atelier.tags import TagIndex
from atelier.util import safe_join, sanitize_filename
from atelier.winutil import parse_netstat_pid
from tests.helpers import REPO, write_safetensors
from tests.mock_comfy import make_png

FIXTURE = REPO / "tests" / "fixtures" / "model_management_upstream.py"


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class PatchTests(TempDirTest):
    def test_patch_roundtrip_on_real_upstream_file(self):
        if not FIXTURE.exists():
            self.skipTest("fixture missing")
        patch = load_builtin_patches(REPO / "atelier" / "comfy" / "patches")[0]
        root = self.tmp / "ComfyUI"
        (root / "comfy").mkdir(parents=True)
        target = root / "comfy" / "model_management.py"
        target.write_bytes(FIXTURE.read_text().replace("\n", "\r\n").encode())  # Windows checkout
        self.assertEqual(patch.status(root), "applicable")
        backup = patch.apply(root)
        self.assertTrue(backup.exists())
        text = target.read_bytes().decode()
        self.assertIn("\r\n", text)
        self.assertNotIn("\n\n\r", text)
        self.assertEqual(patch.status(root), "applied")
        with self.assertRaises(ValueError):
            patch.apply(root)

    def test_diverged_code_is_left_alone(self):
        patch = load_builtin_patches(REPO / "atelier" / "comfy" / "patches")[0]
        root = self.tmp / "C"
        (root / "comfy").mkdir(parents=True)
        (root / "comfy" / "model_management.py").write_text("def free_memory():\n    pass\n")
        self.assertEqual(patch.status(root), "diverged")


class PromptTests(unittest.TestCase):
    def test_variants_counts_weights_and_joiners(self):
        rng = random.Random(1)
        out = prompts.resolve_random("{2$$ and $$a|b|c}", rng)
        self.assertEqual(len(out.split(" and ")), 2)
        out = prompts.resolve_random("{0::never|1::always}", random.Random(5))
        self.assertEqual(out, "always")
        out = prompts.resolve_random("{1-3$$x|y|z}", random.Random(2))
        self.assertTrue(1 <= len(out.split(", ")) <= 3)
        self.assertEqual(prompts.resolve_random("{no pipe here}", rng), "{no pipe here}")

    def test_nested_and_seeded(self):
        a = prompts.resolve_random("{red|{light|dark} blue} hair", random.Random(9))
        b = prompts.resolve_random("{red|{light|dark} blue} hair", random.Random(9))
        self.assertEqual(a, b)
        self.assertNotIn("{", a)

    def test_disabled_and_tidy(self):
        self.assertEqual(prompts.tidy(prompts.strip_disabled("a, #b, (c, #d:1.2), e,, ")), "a, (c, #d:1.2), e")

    def test_safety_negative_and_cfg1(self):
        r = prompts.resolve("x", "lowres", prompts.ResolveContext(seed=1))
        self.assertIn("loli", r.negative)
        r = prompts.resolve("x", "lowres", prompts.ResolveContext(seed=1, use_negative=False))
        self.assertNotIn("loli", r.negative)
        self.assertTrue(r.notes)

    def test_snippet_recursion_guard(self):
        notes: list[str] = []
        out = prompts.expand_snippets("@a", {"a": "@b", "b": "@a"}, notes)
        self.assertIn("@", out)
        self.assertTrue(notes)

    def test_merge_unique_and_escape(self):
        self.assertEqual(prompts.merge_unique("a, b", ["b, c"]), "a, b, c")
        self.assertEqual(prompts.escape_tag("yoruichi_(bleach)"), "yoruichi \\(bleach\\)")


class WorkflowTests(unittest.TestCase):
    def test_normalize_clamps(self):
        r = workflows.normalize({"model": "m.safetensors", "width": 99999, "height": 10, "steps": 9999,
                                 "cfg": -3, "batch": 50})
        self.assertEqual((r.width, r.height, r.steps, r.cfg, r.batch), (4096, 256, 200, 0.0, 16))

    def test_graph_links_are_valid(self):
        for mode, extra in (("txt2img", {}), ("img2img", {"source_image": "a.png", "batch": 2}),
                            ("upscale", {"source_image": "a.png", "upscale": {"upscaler": "u.pth", "refine": True}})):
            req = workflows.normalize({"mode": mode, "model": "m.safetensors", "loras": [{"name": "l.safetensors"}],
                                       "hires": {"enabled": True, "method": "latent"}, "clip_skip": 2, **extra})
            built = workflows.build(req, "pos", "neg", seed=1, source_size=(100, 100))
            g = built.graph
            for nid, node in g.items():
                for v in node["inputs"].values():
                    if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                        self.assertIn(v[0], g, f"{mode}: node {nid} links to missing {v[0]}")
            self.assertTrue(any(n["class_type"] == "SaveImage" for n in g.values()))

    def test_hires_fix_only_applies_to_text_to_image(self):
        def samplers(mode, **extra):
            req = workflows.normalize({"mode": mode, "model": "m.safetensors", "source_image": "a.png",
                                       "hires": {"enabled": True, "method": "latent"}, **extra})
            g = workflows.build(req, "pos", "neg", seed=1, source_size=(100, 100)).graph
            return sum(n["class_type"].startswith("KSampler") for n in g.values()), req.hires.enabled
        self.assertEqual(samplers("txt2img"), (2, True))
        self.assertEqual(samplers("img2img"), (1, False))

    def test_overrides_whitelist(self):
        out = workflows.apply_overrides({"cfg": 5, "loras": [{"name": "a", "strength": 1}]},
                                        {"cfg": 7, "lora_strength": {"index": 0, "value": 0.5}})
        self.assertEqual(out["cfg"], 7)
        self.assertEqual(out["loras"][0]["strength"], 0.5)
        with self.assertRaises(workflows.ValidationError):
            workflows.apply_overrides({}, {"__class__": 1})

    def test_prompt_error_formatting(self):
        msg = format_prompt_error({"error": {"message": "Prompt outputs failed validation"},
                                   "node_errors": {"3": {"class_type": "KSampler", "errors": [
                                       {"message": "Value not in list", "details": "sampler_name: 'x'"}]}}})
        self.assertIn("KSampler: Value not in list", msg)


class InspectTests(TempDirTest):
    def test_lora_zimage_by_shape(self):
        p = self.tmp / "z.safetensors"
        write_safetensors(p, {"diffusion_model.layers.0.attention.qkv.lora_A.weight": ("BF16", [16, 3840]),
                              "diffusion_model.layers.0.attention.qkv.lora_B.weight": ("BF16", [11520, 16])})
        self.assertEqual(inspect_file(p, "loras").arch, "zimage")

    def test_wan_video_model_detected(self):
        p = self.tmp / "animegen_i2v_A14B_low_noise_bf16.safetensors"
        write_safetensors(p, {"patch_embedding.weight": ("BF16", [5120, 36, 1, 2, 2]),
                              "blocks.0.cross_attn.k.weight": ("BF16", [5120, 5120]),
                              "head.modulation": ("BF16", [1, 2, 5120])})
        info = inspect_file(p, "diffusion_models")
        self.assertEqual((info.role, info.arch, info.variant), ("diffusion", "wan", "i2v"))
        for ch, variant in ((16, "t2v"), (48, "ti2v")):
            q = self.tmp / f"w{ch}.safetensors"
            write_safetensors(q, {"patch_embedding.weight": ("BF16", [3072, ch, 1, 2, 2]),
                                  "blocks.0.cross_attn.k.weight": ("BF16", [3072, 3072])})
            self.assertEqual(inspect_file(q, "diffusion_models").variant, variant)

    def test_lora_wan_and_qwen_image(self):
        p = self.tmp / "w.safetensors"
        write_safetensors(p, {"diffusion_model.blocks.0.cross_attn.k.lora_down.weight": ("BF16", [64, 5120]),
                              "diffusion_model.blocks.0.self_attn.q.lora_down.weight": ("BF16", [64, 5120]),
                              "diffusion_model.blocks.0.ffn.0.lora_down.weight": ("BF16", [64, 5120])})
        self.assertEqual(inspect_file(p, "loras").arch, "wan")
        q = self.tmp / "q.safetensors"
        write_safetensors(q, {"transformer_blocks.0.img_mlp.net.0.proj.lora_A.weight": ("BF16", [16, 3072])})
        self.assertEqual(inspect_file(q, "loras").arch, "qwen_image")
        self.assertFalse(compatible("wan", "sdxl"))

    def test_vae_channels_and_garbage(self):
        p = self.tmp / "v.safetensors"
        write_safetensors(p, {"decoder.conv_in.weight": ("F32", [512, 4, 3, 3])})
        info = inspect_file(p, "vae")
        self.assertEqual((info.role, info.latent_channels), ("vae", 4))
        bad = self.tmp / "bad.safetensors"
        bad.write_bytes(b"\xff" * 64)
        self.assertIsNotNone(inspect_file(bad, "checkpoints").error)
        pk = self.tmp / "u.pth"
        pk.write_bytes(b"PK")
        self.assertEqual(inspect_file(pk, "upscale_models").format, "pickle")

    def test_compatibility(self):
        self.assertTrue(compatible("sdxl", "sdxl_vpred"))
        self.assertFalse(compatible("sd15", "sdxl"))
        self.assertIsNone(compatible("unknown", "sdxl"))


class ParsingTests(TempDirTest):
    def test_civitai_refs(self):
        self.assertEqual(parse_ref("https://civitai.com/models/122359/detail-tweaker-xl?modelVersionId=135867"),
                         {"model_id": 122359, "version_id": 135867})
        self.assertEqual(parse_ref("https://civitai.com/api/download/models/135867"),
                         {"model_id": None, "version_id": 135867})
        self.assertEqual(parse_ref("urn:air:sdxl:lora:civitai:122359@135867"),
                         {"model_id": 122359, "version_id": 135867})
        self.assertEqual(parse_ref("122359"), {"model_id": 122359, "version_id": None})
        with self.assertRaises(ValueError):
            parse_ref("hello")
        self.assertIn("/width=450/", small_image("https://image.civitai.com/abc/uuid/original=true/x.jpeg"))

    def test_hf_urls(self):
        f = parse_hf_url("https://huggingface.co/h94/IP-Adapter/blob/main/models/image_encoder/model.safetensors")
        self.assertEqual((f.repo, f.revision, f.path), ("h94/IP-Adapter", "main", "models/image_encoder/model.safetensors"))
        self.assertTrue(f.url.startswith("https://huggingface.co/h94/IP-Adapter/resolve/main/"))
        self.assertIsNone(parse_hf_url("https://example.com/x"))

    def test_png_metadata_and_sizes(self):
        p = self.tmp / "a.png"
        graph = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
                 "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat", "clip": ["1", 1]}},
                 "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad", "clip": ["1", 1]}},
                 "4": {"class_type": "KSampler", "inputs": {"seed": 5, "steps": 20, "cfg": 6, "sampler_name": "euler",
                                                            "scheduler": "normal", "positive": ["2", 0],
                                                            "negative": ["3", 0]}}}
        make_png(p, 30, 20, text={"prompt": json.dumps(graph)})
        info = read_generation_info(p)
        self.assertEqual((info["positive"], info["negative"], info["seed"], info["model"]),
                         ("a cat", "bad", 5, "m.safetensors"))
        self.assertEqual(image_size(p), (30, 20))
        a = parse_a1111("1girl, smile\nNegative prompt: lowres\nSteps: 28, Sampler: Euler a, CFG scale: 7, Seed: 9, "
                        "Size: 832x1216, Model: wai")
        self.assertEqual((a["steps"], a["cfg"], a["seed"], a["width"], a["model"]), (28, 7, 9, 832, "wai"))
        self.assertEqual(summarize_comfy_graph({})["loras"], [])

    def test_netstat(self):
        out = ("  Proto  Local Address          Foreign Address        State           PID\n"
               "  TCP    127.0.0.1:8188         0.0.0.0:0              LISTENING       4242\n"
               "  TCP    127.0.0.1:81880        0.0.0.0:0              LISTENING       1\n")
        self.assertEqual(parse_netstat_pid(out, 8188), 4242)
        self.assertIsNone(parse_netstat_pid(out, 9999))


class KritaTests(unittest.TestCase):
    def test_ini_editing_preserves_other_lines(self):
        text = "[General]\nfoo=1\n\n[python]\nenable_other=true\n\n[Theme]\nx=y\n"
        out = set_ini_value(text, "python", "enable_ai_diffusion", "true")
        self.assertEqual(read_ini_value(out, "python", "enable_ai_diffusion"), "true")
        self.assertEqual(read_ini_value(out, "python", "enable_other"), "true")
        self.assertEqual(read_ini_value(out, "Theme", "x"), "y")
        out2 = set_ini_value(out, "python", "enable_ai_diffusion", "false")
        self.assertEqual(out2.count("enable_ai_diffusion"), 1)
        fresh = set_ini_value("[General]\r\na=1\r\n", "python", "enable_ai_diffusion", "true")
        self.assertIn("\r\n[python]\r\nenable_ai_diffusion=true", fresh)

    def test_plugin_matching_rule(self):
        files = ["clip-vision_vit-h.safetensors", "SD1.5\\model.safetensors", "qwen_3_4b.safetensors"]
        self.assertEqual(find_model(files, ["sd1.5/model.safetensors"]), "SD1.5\\model.safetensors")
        self.assertEqual(find_model(files, ["qwen_3", "qwen3"]), "qwen_3_4b.safetensors")
        self.assertIsNone(find_model(files, ["ip-adapter_sdxl_vit-h"]))


class InfraTests(TempDirTest):
    def test_settings_coercion(self):
        s, errors = coerce_settings({"port": "9000", "comfy_autostart": "false", "preview_method": "x",
                                     "port_bogus": 1, "max_parallel_downloads": 99})
        self.assertEqual(s.port, 9000)
        self.assertFalse(s.comfy_autostart)
        self.assertEqual(len(errors), 2)

    def test_router_and_security(self):
        r = Router()
        r.add("GET", "/api/a/{x}", lambda req: req)
        r.add("GET", "/api/f/{rest:path}", lambda req: req)
        h, params, _ = r.resolve("GET", "/api/a/42")
        self.assertEqual(params, {"x": "42"})
        _, params, _ = r.resolve("GET", "/api/f/a/b/c.png")
        self.assertEqual(params["rest"], "a/b/c.png")
        with self.assertRaises(ApiError) as e:
            r.resolve("POST", "/api/a/1")
        self.assertEqual(e.exception.status, 405)
        sec = SecurityPolicy(8190)
        self.assertIsNone(sec.check("GET", {"Host": "127.0.0.1:8190"}))
        self.assertIsNotNone(sec.check("POST", {"Host": "127.0.0.1:8190"}))
        self.assertIsNone(sec.check("POST", {"Host": "localhost:8190", "X-Atelier": "1",
                                             "Origin": "http://localhost:8190"}))
        self.assertIsNotNone(sec.check("GET", {"Host": "attacker.com:8190"}))

    def test_safe_join_and_filenames(self):
        with self.assertRaises(ValueError):
            safe_join(self.tmp, "../x")
        self.assertEqual(sanitize_filename('a<b>:c?.safetensors'), "a_b__c_.safetensors")
        self.assertEqual(sanitize_filename("CON.txt"), "_CON.txt")

    def test_secret_store_never_plaintext(self):
        store = SecretStore(self.tmp / "s.json", use_dpapi=False)
        store.set("civitai", "abcdef1234567890")
        self.assertEqual(store.get("civitai"), "abcdef1234567890")
        self.assertNotIn("abcdef1234567890", (self.tmp / "s.json").read_text())
        self.assertEqual(store.masked("civitai"), "abcd…7890")
        store.set("civitai", "")
        self.assertIsNone(store.get("civitai"))

    def test_tag_search_and_blocklist(self):
        csv_path = self.tmp / "tags.csv"
        csv_path.write_text("tag,type,count,aliases\n1girl,0,100,1girls\nlong_hair,0,90,\nloli,0,80,\n"
                            "long_sleeves,0,70,\nkill_la_kill_(series),3,60,klk\n")
        idx = TagIndex(lambda: [csv_path])
        names = [t["tag"] for t in idx.search("lo")]
        self.assertEqual(names, ["long_hair", "long_sleeves"])
        self.assertEqual(idx.search("klk")[0]["insert"], "kill la kill \\(series\\)")
        self.assertEqual(idx.search("l"), [])


class WebSocketTests(unittest.TestCase):
    def test_fragmented_messages_ping_and_close(self):
        import base64
        import hashlib

        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        received_pong = threading.Event()

        def serve():
            conn, _ = srv.accept()
            data = b""
            while b"\r\n\r\n" not in data:
                data += conn.recv(1024)
            key = [l.split(b": ")[1] for l in data.split(b"\r\n") if l.lower().startswith(b"sec-websocket-key")][0]
            accept = base64.b64encode(hashlib.sha1(key + b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest())
            conn.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                         b"Sec-WebSocket-Accept: " + accept + b"\r\n\r\n"
                         + bytes([0x01, 3]) + b"hel"       # text, not final
                         + bytes([0x89, 1]) + b"!"         # ping in between
                         + bytes([0x80, 2]) + b"lo")       # continuation, final
            head = conn.recv(2)
            if head and head[0] & 0x0F == 0xA:
                received_pong.set()
                rest = 4 + (head[1] & 0x7F)        # client frames are masked
                while rest > 0:
                    rest -= len(conn.recv(rest))
            big = b"x" * 70000
            conn.sendall(bytes([0x82, 127]) + struct.pack("!Q", len(big)) + big)
            conn.sendall(bytes([0x88, 2]) + struct.pack("!H", 1000))
            conn.settimeout(2)
            try:
                conn.recv(64)                      # the client's close reply
            except OSError:
                pass
            conn.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        ws = WebSocketClient("127.0.0.1", port, "/ws")
        ws.connect()
        op, msg = ws.recv()
        self.assertEqual((op, msg), (1, b"hello"))
        op, msg = ws.recv()
        self.assertEqual((op, len(msg)), (2, 70000))
        with self.assertRaises(WebSocketClosed):
            ws.recv()
        ws.close()
        srv.close()
        self.assertTrue(received_pong.wait(2))
        self.assertEqual(accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")


if __name__ == "__main__":
    unittest.main()


def test_expand_prefix_dates():
    import time as _t

    from atelier.comfy.workflows import expand_prefix
    ts = _t.mktime((2026, 12, 7, 9, 5, 3, 0, 0, -1))
    assert expand_prefix("atelier/%date:yyyy-MM-dd%/atelier", ts) == "atelier/2026-12-07/atelier"
    assert expand_prefix("x/%date:hhmmss%", ts) == "x/090503"
    assert expand_prefix("plain/name", ts) == "plain/name"
    assert "%" not in expand_prefix("a/%date:yyyy%/b") and ":" not in expand_prefix("a/b:c")


def test_lora_strength_override_number_and_index():
    from atelier.comfy.workflows import apply_overrides
    raw = {"loras": [{"name": "a", "strength": 1}, {"name": "b", "strength": 1, "enabled": False}]}
    out = apply_overrides(raw, {"lora_strength": 0.5})
    assert [l["strength"] for l in out["loras"]] == [0.5, 1]
    out = apply_overrides(raw, {"lora_strength": {"index": 1, "value": 0.3}})
    assert out["loras"][1]["strength"] == 0.3 and raw["loras"][1]["strength"] == 1


def test_prompt_lora_tags_become_loras():
    from pathlib import Path
    from types import SimpleNamespace

    from atelier.api.generate import _prompt_loras
    entries = [SimpleNamespace(path=Path("C:/m/loras/Cabyss-Heavy.safetensors"), name="Cabyss-Heavy.safetensors", civitai=None),
               SimpleNamespace(path=Path("C:/m/loras/MGE_V70_IL_-_Final_-_R4.safetensors"),
                               name="MGE_V70_IL_-_Final_-_R4.safetensors",
                               civitai={"model_name": "MGE Monster Girls", "version_name": "V7.0 - Illustrious"})]
    app = SimpleNamespace(library=SimpleNamespace(entries=lambda kind: entries))
    notes = []
    prompt = "<lora:Cabyss - Heavy:0.8> cabstl, <lora:missing:.5>, 1girl, <lora:mge-monster-girls:0.5>"
    out = _prompt_loras(app, {"positive": prompt, "loras": []}, notes)
    assert out["positive"] == "cabstl, 1girl"
    assert out["loras"] == [{"name": "Cabyss-Heavy.safetensors", "strength": 0.8, "enabled": True, "triggers": []},
                            {"name": "MGE_V70_IL_-_Final_-_R4.safetensors", "strength": 0.5, "enabled": True, "triggers": []}]
    assert len(notes) == 1 and "missing" in notes[0]


def test_extra_model_paths_roundtrip(tmp_path):
    from atelier import locate
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    web = (tmp_path / "webui").as_posix()
    (comfy / "extra_model_paths.yaml").write_text(
        f"a111:\n    base_path: {web}/\n    checkpoints: models/Stable-diffusion\n"
        "    loras: |\n         models/Lora\n         models/LyCORIS\n    unet: models/unet\n", "utf-8")
    dirs = locate.extra_dirs(comfy)
    assert [p.as_posix() for p in dirs["loras"]] == [f"{web}/models/Lora", f"{web}/models/LyCORIS"]
    assert "diffusion_models" in dirs
    lora_dir = tmp_path / "sm" / "Lora"
    lora_dir.mkdir(parents=True)
    vaes = [str(tmp_path / "v1"), str(tmp_path / "v2")]
    locate.link_folders(comfy, "Stability Matrix", {"loras": [str(lora_dir)], "vae": vaes})
    data = locate.read_extra_paths(comfy)
    assert "a111" in data and "atelier_stability_matrix" in data
    assert len(data["atelier_stability_matrix"]["vae"]) == 2
    locate.link_folders(comfy, "Stability Matrix", {"loras": [str(lora_dir)]})   # replaces, not duplicates
    assert list(locate.read_extra_paths(comfy)).count("atelier_stability_matrix") == 1
    locate.unlink_section(comfy, "atelier_stability_matrix")
    assert "atelier_stability_matrix" not in locate.read_extra_paths(comfy)


def test_find_installs_and_model_folders(tmp_path, monkeypatch):
    from atelier import locate
    comfy = tmp_path / "AI" / "ComfyUI"
    (comfy / "comfy").mkdir(parents=True)
    (comfy / "main.py").write_text("")
    (comfy / "folder_paths.py").write_text("")
    (comfy / "comfyui_version.py").write_text('__version__ = "0.47.0"\n')
    webui = tmp_path / "stable-diffusion-webui-forge"
    (webui / "models" / "Stable-diffusion").mkdir(parents=True)
    (webui / "models" / "Lora").mkdir(parents=True)
    (webui / "webui.py").write_text("")
    (webui / "models" / "Stable-diffusion" / "a.safetensors").write_bytes(b"0" * 100)
    (webui / "models" / "Lora" / "b.safetensors").write_bytes(b"0" * 10)
    monkeypatch.setattr(locate, "_roots", lambda: [tmp_path])
    installs = locate.find_comfyui(time_limit=5)
    assert installs[0]["path"] == str(comfy.resolve()) and installs[0]["version"] == "0.47.0"
    folders = locate.find_model_folders(exclude=comfy, time_limit=5)
    assert folders[0]["kind"] == "a1111" and folders[0]["model_count"] == 2
    assert set(folders[0]["folders"]) == {"checkpoints", "loras"}


def test_comfy_from_any_pasted_path(tmp_path):
    from atelier import locate
    root = tmp_path / "ComfyUI_windows_portable"
    comfy = root / "ComfyUI"
    (comfy / "comfy").mkdir(parents=True)
    (comfy / "main.py").write_text("")
    (comfy / "folder_paths.py").write_text("")
    (comfy / "models" / "checkpoints").mkdir(parents=True)
    model = comfy / "models" / "checkpoints" / "m.safetensors"
    model.write_bytes(b"0")
    (root / "run_nvidia_gpu.bat").write_text("")
    for p in (comfy, comfy / "main.py", root, root / "run_nvidia_gpu.bat", model):
        assert locate.comfy_from_path(p) == comfy.resolve(), p
    assert locate.comfy_from_path(tmp_path / "nope") is None


class UpdaterUnitTest(unittest.TestCase):
    def test_versions(self):
        from atelier.updater import is_newer, parse_version
        self.assertEqual(parse_version("v1.10.2"), (1, 10, 2))
        self.assertTrue(is_newer("1.10.0", "1.9.9"))
        self.assertTrue(is_newer("v1.2", "1.1.9"))
        self.assertFalse(is_newer("1.2.0", "1.2"))
        self.assertFalse(is_newer("", "1.0.0"))

    def test_apply_keeps_data_and_rejects_traversal(self):
        import io
        import tempfile
        import zipfile
        from types import SimpleNamespace

        from atelier.updater import UpdateError, Updater
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "data" / "settings.json").write_text("mine")
            (root / "run_atelier.py").write_text("old")
            app = SimpleNamespace(paths=SimpleNamespace(root=root, data=root / "data"))
            up = Updater(app)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("Atelier/run_atelier.py", "new")
                zf.writestr("Atelier/atelier/x.py", "x")
                zf.writestr("Atelier/data/settings.json", "theirs")
            arc = root / "u.zip"
            arc.write_bytes(buf.getvalue())
            backup = up._apply(arc, "9.9.9")
            self.assertEqual((root / "run_atelier.py").read_text(), "new")
            self.assertEqual((root / "data" / "settings.json").read_text(), "mine")
            self.assertEqual((backup / "run_atelier.py").read_text(), "old")
            bad = io.BytesIO()
            with zipfile.ZipFile(bad, "w") as zf:
                zf.writestr("run_atelier.py", "x")
                zf.writestr("../evil.txt", "x")
            arc.write_bytes(bad.getvalue())
            with self.assertRaises(UpdateError):
                up._apply(arc, "9.9.9")


class CivArchiveTest(unittest.TestCase):
    SHA = "704f6d660ecb66dab04d6d3729bcc9626b195172b733193ea7ab2395675758fe"

    def sample(self, deleted=None, platform="civitai"):
        return {"platform": platform, "model": {
            "id": 1, "name": "Hanako", "type": "LORA", "deletedAt": deleted, "civitai_model_id": 1,
            "civitai_model_version_id": 2, "trigger": ["1girl,Blue Archive (/Hanako/),Hair Pink,Hair Long,Green eyes,Halo"],
            "images": [{"image_url": "https://example.com/a.webp", "type": "image"}],
            "version": {"id": 2, "modelId": 1, "name": "v3", "baseModel": "Illustrious",
                        "files": [{"name": "a.safetensors", "sha256": self.SHA}]}}}

    def test_record_maps_to_civitai_shape(self):
        from atelier.models.civitai import civarchive_record
        from atelier.models.library import civitai_summary
        s = civitai_summary(civarchive_record(self.sample(), self.SHA))
        self.assertEqual((s["model_name"], s["base_model"], s["source_label"]), ("Hanako", "Illustrious", "Civitai"))
        self.assertIn("Green eyes", s["trained_words"])
        self.assertTrue(s["url"].startswith("https://civitai.com/models/1"))

    def test_deleted_or_other_site_links_to_civarchive(self):
        from atelier.models.civitai import civarchive_record
        from atelier.models.library import civitai_summary
        s = civitai_summary(civarchive_record(self.sample(deleted="2026-01-01"), self.SHA))
        self.assertEqual(s["source_label"], "CivArchive")
        self.assertIn("civarchive.com/sha256/", s["url"])
        s = civitai_summary(civarchive_record(self.sample(platform="tensorart"), self.SHA))
        self.assertEqual(s["source_label"], "Tensor.Art")
        self.assertIsNone(civarchive_record({"status": "error"}, self.SHA))


class TagSortTest(unittest.TestCase):
    CATS = {"hatsune_miku": "character", "vocaloid": "copyright", "wlop": "artist", "long_hair": "general",
            "smile": "general", "school_uniform": "general", "outdoors": "general", "sword": "general",
            "absurdres": "meta", "1girl": "general", "solo": "general"}

    def sort(self, text, style="booru"):
        from atelier.tagsort import sort_prompt
        return sort_prompt(text, self.CATS.get, style)

    def test_booru_order_keeps_syntax(self):
        r = self.sort("outdoors, (smile:1.2), sword, vocaloid, <lora:x:0.8>, hatsune miku, school_uniform, "
                      "1girl, masterpiece, best quality, long hair, solo, wlop, embedding:EasyNegative")
        self.assertEqual(r["text"], "masterpiece, best quality, 1girl, solo, hatsune miku, vocaloid, wlop, long hair, "
                                    "school_uniform, (smile:1.2), sword, outdoors, <lora:x:0.8>, embedding:EasyNegative")
        self.assertEqual(r["groups"][0]["group"], "quality")

    def test_pony_scores_first_and_break_segments(self):
        r = self.sort("1girl, rating_safe, score_9, score_8_up, source_anime, smile", "pony")
        self.assertTrue(r["text"].startswith("score_9, score_8_up, source_anime, rating_safe, 1girl"))
        r = self.sort("smile, 1girl BREAK outdoors, masterpiece")
        self.assertEqual(r["text"], "1girl, smile\nBREAK\nmasterpiece, outdoors")

    def test_detect_style(self):
        from atelier.tagsort import detect_style
        self.assertEqual(detect_style("ponyDiffusionV6XL.safetensors"), "pony")
        self.assertEqual(detect_style("wai-illustrious.safetensors", "masterpiece, best quality"), "booru")


class UpdaterRollbackTest(unittest.TestCase):
    def test_failure_restores_files_and_skips_identical(self):
        import io
        import tempfile
        import zipfile
        from types import SimpleNamespace
        from unittest import mock

        from atelier import updater
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "run_atelier.py").write_text("same")
            (root / "a.py").write_text("old a")
            (root / "b.py").write_text("old b")
            up = updater.Updater(SimpleNamespace(paths=SimpleNamespace(root=root, data=root / "data")))
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("Atelier/run_atelier.py", "same")
                zf.writestr("Atelier/a.py", "new a")
                zf.writestr("Atelier/b.py", "new b")
            arc = root / "u.zip"
            arc.write_bytes(buf.getvalue())
            real = updater._replace

            def flaky(src, dst):
                if dst.name == "b.py":
                    raise PermissionError(5, "Access is denied", str(dst))
                real(src, dst)
            with mock.patch.object(updater, "_replace", flaky):
                with self.assertRaises(updater.UpdateError):
                    up._apply(arc, "9.9.9")
            self.assertEqual((root / "a.py").read_text(), "old a")
            self.assertEqual((root / "b.py").read_text(), "old b")
            self.assertFalse(list(root.glob("*.atelier-new")))
            backup = up._apply(arc, "9.9.9")
            self.assertEqual((root / "a.py").read_text(), "new a")
            self.assertFalse((backup / "run_atelier.py").exists())  # unchanged files aren't touched


class UpdaterCleanupRestoreTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        from types import SimpleNamespace

        from atelier import updater
        self.updater = updater
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dir = self.root / "data" / "updates"
        self.dir.mkdir(parents=True)
        self.settings = SimpleNamespace(update_mode="auto", update_repo="a/b")
        store = SimpleNamespace(current=self.settings, update=lambda c: self.settings.__dict__.update(c))
        self.events = []
        self.up = updater.Updater(SimpleNamespace(
            paths=SimpleNamespace(root=self.root, data=self.root / "data"), settings=store,
            bus=SimpleNamespace(publish=lambda _k, v: self.events.append(v))))

    def zip(self, version, files):
        import zipfile
        arc = self.dir / f"Atelier-{version}.zip"
        with zipfile.ZipFile(arc, "w") as zf:
            for name, text in {"run_atelier.py": "run", **files}.items():
                zf.writestr("Atelier/" + name, text)
        return arc

    def backup(self, old, new, stamp, complete=True):
        d = self.dir / f"backup-{old}-{stamp}"
        d.mkdir()
        (d / "a.py").write_text(old)
        if complete:
            (d / "VERSION").write_text(f"{old} -> {new}\n")
        return d

    def names(self):
        return sorted(p.name for p in self.dir.iterdir())

    def fill(self):
        for v in ("1.8.0", "1.9.0", "1.10.0", "1.11.0"):
            self.zip(v, {})
        # 1.10.0 sorts before 1.9.0 as text; the dates decide
        self.backup("1.8.0", "1.9.0", "20260101-000000")
        self.backup("1.9.0", "1.10.0", "20260102-000000")
        self.backup("1.10.0", "1.11.0", "20260103-000000")
        for other in ("notes.txt", "Atelier-mine.zip", "backup-mine.txt"):
            (self.dir / other).write_text("x")
        (self.dir / "backup-mine").mkdir()

    OTHERS = ["Atelier-mine.zip", "backup-mine", "backup-mine.txt", "notes.txt"]

    def test_prune_keeps_two_newest_and_other_files(self):
        self.fill()
        self.up._prune()
        self.assertEqual(len(self.names()), 11)        # no update has worked yet: nothing goes
        self.up.state["last_installed"] = {"version": "1.11.0", "backup": str(self.dir / "backup-1.10.0-20260103-000000")}
        self.up._prune()
        self.assertEqual(self.names(), sorted(self.OTHERS + [
            "Atelier-1.10.0.zip", "Atelier-1.11.0.zip",
            "backup-1.9.0-20260102-000000", "backup-1.10.0-20260103-000000"]))

    def test_prune_never_removes_the_last_update(self):
        self.fill()
        self.up.state["last_installed"] = {"version": "1.8.0", "backup": str(self.dir / "backup-1.8.0-20260101-000000")}
        self.up._prune()
        self.assertIn("Atelier-1.8.0.zip", self.names())
        self.assertIn("backup-1.8.0-20260101-000000", self.names())

    def test_unfinished_backups_dont_push_out_whole_ones(self):
        self.fill()
        self.backup("1.10.0", "", "20260102-120000", complete=False)
        self.backup("1.11.0", "", "20260104-000000", complete=False)
        self.up.state["last_installed"] = {"version": "1.11.0"}
        self.up._prune()
        self.assertEqual([n for n in self.names() if n.startswith("backup-1")], [
            "backup-1.10.0-20260103-000000", "backup-1.11.0-20260104-000000", "backup-1.9.0-20260102-000000"])

    def test_locked_file_is_logged_and_the_rest_goes(self):
        from unittest import mock
        self.fill()
        self.up.state["last_installed"] = {"version": "1.11.0"}
        real = self.updater._remove

        def locked(path):
            if path.name == "Atelier-1.9.0.zip":
                raise PermissionError(13, "in use", str(path))
            real(path)
        with mock.patch.object(self.updater, "_remove", locked), self.assertLogs(self.updater.log, "WARNING"):
            self.up._prune()
        self.assertIn("Atelier-1.9.0.zip", self.names())
        self.assertNotIn("Atelier-1.8.0.zip", self.names())

    def update(self, old, new, files):
        from unittest import mock
        with mock.patch.object(self.updater, "__version__", old):
            return self.up._apply(self.zip(new, files), new)

    def test_restore_puts_back_exactly_the_previous_version(self):
        from unittest import mock
        (self.root / "run_atelier.py").write_text("run")
        (self.root / "a.py").write_text("a1")
        (self.root / "data" / "settings.json").write_text("mine")
        self.update("1.11.0", "1.12.0", {"a.py": "a2", "sub/new.py": "n"})
        self.assertEqual((self.root / "sub" / "new.py").read_text(), "n")
        with mock.patch.object(self.updater, "__version__", "1.12.0"):
            self.assertEqual(self.up.public()["previous"], "1.11.0")
            self.assertEqual(self.up.restore(restart=False)["version"], "1.11.0")
        self.assertEqual((self.root / "a.py").read_text(), "a1")
        self.assertFalse((self.root / "sub" / "new.py").exists())
        self.assertFalse((self.root / "VERSION").exists())
        self.assertEqual((self.root / "data" / "settings.json").read_text(), "mine")
        self.assertEqual(self.settings.update_mode, "notify")
        self.assertEqual(self.events[-1]["target"], "1.11.0")
        self.assertTrue((Path(self.up.state["last_installed"]["backup"]) / "sub" / "new.py").is_file())
        with mock.patch.object(self.updater, "__version__", "1.11.0"):
            self.assertIsNone(self.up.public()["previous"])    # the newer version isn't a "previous" one

    def test_backup_of_another_version_is_not_offered(self):
        from unittest import mock
        self.backup("1.8.0", "1.8.1", "20260101-000000")
        with mock.patch.object(self.updater, "__version__", "1.11.0"):
            self.assertIsNone(self.up.public()["previous"])
            with self.assertRaises(self.updater.UpdateError):
                self.up.restore(restart=False)

    def test_failed_restore_changes_nothing(self):
        from unittest import mock
        for n in ("a.py", "b.py"):
            (self.root / n).write_text("1")
        self.update("1.11.0", "1.12.0", {"a.py": "2", "b.py": "2", "new.py": "2"})
        real = self.updater._replace

        def flaky(src, dst):
            if dst.name == "b.py":
                raise PermissionError(13, "in use", str(dst))
            real(src, dst)
        with mock.patch.object(self.updater, "__version__", "1.12.0"), \
                mock.patch.object(self.updater, "_replace", flaky), self.assertRaises(self.updater.UpdateError):
            self.up.restore(restart=False)
        self.assertEqual([(self.root / n).read_text() for n in ("a.py", "b.py", "new.py")], ["2", "2", "2"])
        self.assertEqual(self.settings.update_mode, "auto")
        self.assertFalse(self.up.installing)


class ReleaseZipTest(unittest.TestCase):
    def test_release_includes_every_app_file(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("make_release", REPO / "tools" / "make_release.py")
        mr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mr)
        names = {p.relative_to(mr.ROOT).as_posix() for p in mr.files()}
        for required in mr.REQUIRED:
            self.assertIn(required, names)
        self.assertFalse(any(n.startswith(("data/", "logs/", "tests/", "tools/", "dist/")) for n in names))
        app = {p.relative_to(REPO).as_posix() for d in ("atelier", "web") for p in (REPO / d).rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
        self.assertEqual(app - names, set())


class CloseWatcherTests(unittest.TestCase):
    def make(self, subs=0, jobs=(), krita=False, enabled=True):
        from types import SimpleNamespace

        from atelier.closewatch import CloseWatcher
        self.now = 0.0
        self.quit = []
        app = SimpleNamespace(
            settings=SimpleNamespace(current=SimpleNamespace(quit_when_closed=enabled)),
            bus=SimpleNamespace(subscriber_count=subs),
            jobs=SimpleNamespace(active=lambda: list(jobs)),
            downloads=SimpleNamespace(list=lambda: []),
            krita=SimpleNamespace(running=lambda: krita),
            stop_comfy_on_exit=False,
            request_shutdown=lambda: self.quit.append(True))
        return app, CloseWatcher(app, clock=lambda: self.now)

    def test_quits_after_last_window_closes(self):
        app, w = self.make(subs=1)
        self.assertFalse(w.tick())
        app.bus.subscriber_count = 0
        self.assertFalse(w.tick())
        self.now = 10
        self.assertFalse(w.tick())          # a reload reconnects well within the grace period
        self.now = 25
        self.assertTrue(w.tick())
        self.assertEqual(self.quit, [True])
        self.assertTrue(app.stop_comfy_on_exit)

    def test_reload_resets_the_timer(self):
        app, w = self.make(subs=1)
        w.tick()
        app.bus.subscriber_count = 0
        w.tick()
        self.now = 15
        app.bus.subscriber_count = 1
        w.tick()
        app.bus.subscriber_count = 0
        self.now = 30
        self.assertFalse(w.tick())
        self.assertEqual(self.quit, [])

    def test_waits_while_busy_and_never_without_a_window_or_setting(self):
        app, w = self.make(subs=1, krita=True)
        w.tick()
        app.bus.subscriber_count = 0
        w.tick()
        self.now = 100
        self.assertFalse(w.tick())          # Krita still needs ComfyUI
        app.krita.running = lambda: False
        self.assertTrue(w.tick())
        _, never_opened = self.make(subs=0)
        self.now = 1000
        self.assertFalse(never_opened.tick())
        app2, off = self.make(subs=1, enabled=False)
        off.tick()
        app2.bus.subscriber_count = 0
        self.now = 5000
        self.assertFalse(off.tick())


class IdleUnloaderTests(unittest.TestCase):
    def test_unloads_once_after_idle_minutes(self):
        from types import SimpleNamespace

        from atelier.idleunload import IdleUnloader
        self.now = 0.0
        freed, toasts = [], []
        app = SimpleNamespace(
            settings=SimpleNamespace(current=SimpleNamespace(free_vram_after=10)),
            monitor=SimpleNamespace(online=True, queue_counts={"running": 1, "pending": 0}),
            jobs=SimpleNamespace(active=lambda: []),
            comfy=SimpleNamespace(free=lambda: freed.append(self.now)),
            bus=SimpleNamespace(publish=lambda k, d: toasts.append(d)))
        u = IdleUnloader(app, clock=lambda: self.now)
        self.assertFalse(u.tick())                       # Krita or Atelier is generating
        app.monitor.queue_counts = {"running": 0, "pending": 0}
        self.now = 9 * 60
        self.assertFalse(u.tick())
        self.now = 10 * 60 + 1
        self.assertTrue(u.tick())
        self.now = 60 * 60
        self.assertFalse(u.tick())                       # already unloaded; don't repeat
        self.assertEqual(len(freed), 1)
        app.monitor.queue_counts = {"running": 0, "pending": 1}
        u.tick()
        app.monitor.queue_counts = {"running": 0, "pending": 0}
        app.settings.current.free_vram_after = 0         # "Never"
        self.now = 10 ** 6
        self.assertFalse(u.tick())
        app.monitor.online = False                       # restarted ComfyUI has nothing loaded
        app.settings.current.free_vram_after = 10
        self.assertFalse(u.tick())
        app.monitor.online = True
        self.now += 11 * 60
        self.assertFalse(u.tick())
        self.assertEqual(len(freed), 1)
        self.assertIn("Freed VRAM", toasts[0]["message"])


class VersionTests(unittest.TestCase):
    def test_pyproject_matches_package_version(self):
        import re as _re

        import atelier
        text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
        self.assertEqual(_re.search(r'^version = "([^"]+)"', text, _re.M).group(1), atelier.__version__)


class ControlNetAndTiledVaeTests(unittest.TestCase):
    def base(self, **kw):
        return {"model": "m.safetensors", "arch": "sdxl", "positive": "x", **kw}

    def test_normalize_controlnets_and_tiled_vae(self):
        from atelier.comfy import workflows as wf
        r = wf.normalize(self.base(mode="img2img", source_image="a.png", tiled_vae=True, width=8192, height=6000,
                                   controlnets=[{"name": "tile.safetensors", "strength": 0.7, "end": 0.8},
                                                {"name": "off.safetensors", "enabled": False}]))
        self.assertTrue(r.tiled_vae)
        self.assertEqual((r.width, r.height), (8192, 6000))
        self.assertEqual([(c.name, c.strength, c.start, c.end) for c in r.controlnets], [("tile.safetensors", 0.7, 0.0, 0.8)])
        plain = wf.normalize(self.base(mode="img2img", source_image="a.png", width=8192))
        self.assertEqual(plain.width, 4096)                                # the clamp rises only with the tiled VAE
        self.assertFalse(wf.normalize(self.base(tiled_vae=True)).tiled_vae)    # Text to image never needs it
        for bad, field_name in [(self.base(controlnets=[{"name": "c"}]), "controlnets"),          # txt2img needs a guide image
                                (self.base(mode="img2img", source_image="a", controlnets=[{"name": "c", "start": .5, "end": .5}]),
                                 "controlnets"),
                                (self.base(mode="texture_tile"), "source_image")]:
            with self.assertRaises(wf.ValidationError) as ctx:
                wf.normalize(bad)
            self.assertEqual(ctx.exception.field, field_name)

    def test_graphs_wire_controlnets_and_tiled_vae(self):
        from atelier.comfy import workflows as wf
        req = wf.normalize(self.base(mode="img2img", source_image="a.png", tiled_vae=True,
                                     controlnets=[{"name": "tile.safetensors", "strength": 0.6}]))
        g = wf.build(req, "p", "n", seed=1).graph
        by = {n["class_type"]: (k, n) for k, n in g.items()}
        self.assertIn("VAEEncodeTiled", by)
        self.assertIn("VAEDecodeTiled", by)
        self.assertNotIn("VAEEncode", by)
        _, apply = by["ControlNetApplyAdvanced"]
        ks_id, ks = by["KSampler"]
        apply_id = by["ControlNetApplyAdvanced"][0]
        self.assertEqual((ks["inputs"]["positive"], ks["inputs"]["negative"]), ([apply_id, 0], [apply_id, 1]))
        self.assertEqual(apply["inputs"]["image"], [by["ImageScale"][0], 0])       # guided by the fitted source
        self.assertEqual(by["VAEDecodeTiled"][1]["inputs"]["tile_size"], 512)
        problems = wf.check_against_comfy(req, lambda node, field: ["other.safetensors"] if node == "ControlNetLoader" else [])
        self.assertTrue(any("ControlNet" in p for p in problems))

    def test_texture_tile_graph_matches_island_pass(self):
        """Nodes 1–10 of Sildar's island_pass.py, with SaveImage instead of PreviewImage."""
        from atelier.comfy import workflows as wf
        from atelier.texture import DEFAULTS, gen_request, normalize_params
        p = normalize_params(DEFAULTS)
        req = wf.normalize(gen_request(p, "sdxl", "atelier/texture/r/t07.png", 1024, "atelier/texture_tmp/r/t07", 12345))
        self.assertEqual((req.quality, req.negative_preset, req.clip_skip), (False, False, 1))
        g = wf.build(req, p["positive"], p["negative"], seed=12345).graph
        self.assertEqual([n["class_type"] for n in g.values()],
                         ["CheckpointLoaderSimple", "CLIPTextEncode", "CLIPTextEncode", "LoadImage", "ControlNetLoader",
                          "ControlNetApplyAdvanced", "VAEEncode", "KSampler", "VAEDecode", "SaveImage"])
        ks = next(n["inputs"] for n in g.values() if n["class_type"] == "KSampler")
        self.assertEqual((ks["sampler_name"], ks["scheduler"], ks["steps"], ks["cfg"], ks["denoise"], ks["seed"]),
                         ("euler_ancestral", "normal", 25, 5.5, 0.25, 12345))
        cn = next(n["inputs"] for n in g.values() if n["class_type"] == "ControlNetApplyAdvanced")
        self.assertEqual((cn["strength"], cn["start_percent"], cn["end_percent"]), (0.7, 0.0, 0.8))
        self.assertNotIn("ImageScale", [n["class_type"] for n in g.values()])     # tiles are never resized or cropped
        texts = [n["inputs"]["text"] for n in g.values() if n["class_type"] == "CLIPTextEncode"]
        self.assertEqual(texts[0], "smooth skin texture, soft subtle color variation, flat lighting, albedo, "
                                   "masterpiece, best quality, amazing quality, absurdres")
        self.assertTrue(texts[1].startswith("bad quality, worst quality") and texts[1].endswith("embedding:lazywet"))


class TextureTests(unittest.TestCase):
    def test_normalize_params(self):
        from atelier.texture import TextureError, normalize_params
        p = normalize_params({"model": "m", "controlnet": "c"})
        self.assertEqual((p["denoise"], p["cn_strength"], p["seed"], p["tile"], p["overlap"], p["min_cover"]),
                         (0.25, 0.7, 12345, 1024, 256, 0.02))
        p = normalize_params({"model": "m", "controlnet": "c", "tile": 1000, "overlap": 900, "denoise": 3, "seed": -5})
        self.assertEqual((p["tile"], p["overlap"], p["denoise"], p["seed"]), (960, 480, 0.75, 0))
        for bad in ({"controlnet": "c"}, {"model": "m"}, {"model": "m", "controlnet": "c", "cn_start": 0.9, "cn_end": 0.5}):
            with self.assertRaises(TextureError):
                normalize_params(bad)

    def test_next_version_never_overwrites(self):
        from atelier.texture import next_version
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            a = next_version(d, "body_albedo")
            self.assertEqual(a.name, "body_albedo_v01.png")
            (d / "body_albedo_v02.json").write_text("{}")                  # a stray sidecar also blocks its number
            self.assertEqual(next_version(d, "body_albedo").name, "body_albedo_v03.png")
            self.assertEqual(next_version(d, "body_albedo_v03").name, "body_albedo_v04.png")   # versions of a version

    def test_lora_arch_from_shapes_not_names(self):
        from atelier.models.inspect import _lora_arch
        from atelier.models.library import civitai_arch

        def t(width, blocks=1, prefix="lora_unet_down_blocks_1_attentions_0_transformer_blocks_"):
            out = {}
            for b in range(blocks):
                out[f"{prefix}{b}_attn2_to_k.lora_down.weight"] = {"shape": [16, width]}
                out[f"{prefix}{b}_attn2_to_k.lora_up.weight"] = {"shape": [640, 16]}
            return out
        sd15, sdxl = t(768), t(2048, blocks=2)          # an SDXL slider with diffusers-style names
        self.assertEqual(_lora_arch(list(sd15), {}, sd15), "sd15")
        self.assertEqual(_lora_arch(list(sdxl), {}, sdxl), "sdxl")
        self.assertEqual(_lora_arch(list(t(1024)), {}, t(1024)), "sd2")
        peft = {"unet.down_blocks.2.attentions.1.transformer_blocks.0.attn2.to_v.lora_A.weight": {"shape": [8, 2048]}}
        self.assertEqual(_lora_arch(list(peft), {}, peft), "sdxl")
        nameonly = {"lora_unet_down_blocks_1_attentions_0_proj_in.lora_down.weight": {"shape": [4, 640]}}
        self.assertEqual(_lora_arch(list(nameonly), {}, nameonly), "unknown")      # no longer guessed as SD 1.5
        self.assertEqual(_lora_arch(list(sdxl), {"ss_base_model_version": "sd_v1"}, sdxl), "sd15")  # metadata first
        self.assertEqual(civitai_arch("Illustrious"), "sdxl")
        self.assertEqual(civitai_arch("SD 1.5"), "sd15")
        self.assertEqual(civitai_arch("Pony"), "sdxl")
        self.assertIsNone(civitai_arch("Other"))

    def test_next_free_and_unity_note(self):
        from atelier.texture import MAP_PRESETS, next_free, next_free_dir, unity_note
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertEqual(next_free(d, "face_skinmask").name, "face_skinmask_v01.png")
            self.assertEqual(next_free(d, "face_skinmask").name, "face_skinmask_v02.png")
            self.assertEqual(next_free_dir(d, "face_maps").name, "face_maps_v01")
            self.assertEqual(next_free_dir(d, "face_maps").name, "face_maps_v02")
        files = {"normal": "x/face_normal.png", "albedo": "x/face_albedo.png"}
        note = unity_note("face", MAP_PRESETS["poiyomi-body-2k"], files, 0.4)
        self.assertIn("Texture Type: Normal map", note)
        self.assertIn("Detail Normal", note)
        self.assertIn("sRGB (Color Texture): on", note)
        lil = unity_note("face", MAP_PRESETS["liltoon-body-2k"], {"normal": "x/n.png"}, 0.4)
        self.assertIn("Normal Map 2nd", lil)


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("scipy"), "needs numpy + scipy")
class TextureWorkerMathTests(unittest.TestCase):
    """The helper's maths, against Sildar's island_pass.py (copied here as the reference)."""

    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atelier" / "tools"))
        import textureworker
        self.tw = textureworker

    def tearDown(self):
        sys.path.pop(0)

    def test_color_mask_keeps_eyes_out(self):
        import numpy as np
        tw = self.tw
        a = np.zeros((128, 128, 4), np.uint8)
        a[...] = (200, 150, 120, 255)
        a[40:60, 40:60, :3] = (20, 20, 30)          # an "eye" inside the skin
        a[:, 100:, :3] = (200, 150, 120)
        a[:, 96:100, :3] = (10, 10, 10)             # a dark line cutting off a second skin area
        m = tw.color_mask(a, [[10, 10]], 10, connected=True)
        self.assertTrue(m[10, 10] and not m[50, 50])
        self.assertFalse(m[10, 110])                 # not connected to the click
        self.assertTrue(tw.color_mask(a, [[10, 10]], 10, connected=False)[10, 110])
        self.assertTrue(tw.color_mask(a, [[10, 10]], 10, holes=500)[50, 50])      # small hole filled
        grown = tw.color_mask(a, [[10, 10]], 10, grow=3)
        self.assertTrue(grown[50, 42] and not grown[50, 50])

    def test_normal_map_convention(self):
        import numpy as np
        tw = self.tw
        yy, xx = np.mgrid[:65, :65]
        bump = np.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / 80).astype(np.float32)
        n = tw.normal_from_height(bump, 1.0).astype(int)
        self.assertGreater(n[32, 40, 0], 140)        # right side of a bump faces right (red up)
        self.assertLess(n[32, 24, 0], 116)
        self.assertGreater(n[24, 32, 1], 140)        # top side faces up: green up (OpenGL / Unity)
        self.assertLess(n[40, 32, 1], 116)
        self.assertEqual(tuple(tw.normal_from_height(np.zeros((8, 8), np.float32), 1.0)[4, 4]), (128, 128, 255))

    def test_lab_round_trip(self):
        import numpy as np
        rgb = np.random.default_rng(0).integers(0, 256, (64, 3)).astype(np.uint8)
        back = self.tw.lab_to_rgb(self.tw.lab(rgb[None]))[0].astype(int)
        self.assertLessEqual(int(np.abs(back - rgb).max()), 1)

    def test_soft_mask_edge(self):
        import numpy as np
        tw = self.tw
        arr = np.full((64, 4096, 4), 100, np.uint8)
        new = arr.copy()
        new[..., :3] = 200
        isl = np.zeros((64, 4096), bool)
        isl[:, 100:300] = True
        tw.soften_mask_edge(arr, new, isl)
        self.assertLess(int(new[10, 101, 0]), 140)   # 1-2 px inside the edge: mostly the original
        self.assertEqual(int(new[10, 200, 0]), 200)  # deep inside: the full change

    def test_tile_starts_and_ramp(self):
        tw = self.tw
        self.assertEqual(tw.tile_starts(4096, 1024, 256), [0, 768, 1536, 2304, 3072])     # divides: same as island_pass.py
        self.assertEqual(tw.tile_starts(4000, 1024, 256), [0, 744, 1488, 2232, 2976])     # evenly spread to the edge
        self.assertEqual(tw.tile_starts(1024, 1024, 256), [0])
        for size, tile, overlap in ((4096, 768, 192), (4096, 512, 128), (2048, 768, 192), (4096, 1536, 384), (3000, 1024, 256)):
            st = tw.tile_starts(size, tile, overlap)
            steps = [b - a for a, b in zip(st, st[1:], strict=False)]
            self.assertEqual((st[0], st[-1] + tile), (0, size))
            self.assertLessEqual(max(steps) - min(steps), 8, (size, tile, steps))        # even: no bunched last tile
            self.assertLessEqual(max(steps), tile - overlap, (size, tile))                 # overlap never shrinks
        self.assertEqual(tw.effective_tile(1024, 700, 900), 696)
        r = tw.ramp(1024, 256)
        self.assertAlmostEqual(float(r[512, 512]), 1.0)
        self.assertAlmostEqual(float(r[512, 0]), 0.5 / 256, places=6)
        # in an overlap the two neighbours' weights add up to 1 (the original gets none)
        step = 1024 - 256
        self.assertTrue(abs((r[512, step:] + r[512, :256]) - 1).max() < 1e-6)

    def test_grid_numbering_matches_reference(self):
        import numpy as np
        tw = self.tw
        rng = np.random.default_rng(5)
        isl = rng.random((3000, 2600)) > 0.995
        isl[200:900, 300:1700] = True
        ref = []
        for y in tw.tile_starts(3000, 1024, 256):
            for x in tw.tile_starts(2600, 1024, 256):
                cov = isl[y:y + 1024, x:x + 1024].mean()
                if cov >= 0.02:
                    ref.append((len(ref), y, x))
        self.assertEqual([tuple(t[:3]) for t in tw.grid(isl, 1024, 256, 0.02)], ref)

    def test_strip_blend_equals_whole_image_and_keeps_alpha(self):
        import numpy as np
        from scipy import ndimage
        tw = self.tw
        rng = np.random.default_rng(1)
        h, w, t, o = 520, 610, 256, 64
        arr = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        yy, xx = np.mgrid[:h, :w]
        isl = ((yy - 260) ** 2 + (xx - 300) ** 2) < 200 ** 2
        arr[..., 3] = np.where(isl, 255, 0)
        idx = ndimage.distance_transform_edt(~isl, return_distances=False, return_indices=True)
        filled = arr[..., :3][idx[0], idx[1]]
        tiles = tw.grid(isl, t, o, 0.02)
        results = [(y, x, rng.integers(0, 256, (t, t, 3), dtype=np.uint8)) for _, y, x, _ in tiles[::2]]
        for sigma in (0.0, 3.0):
            acc = np.zeros((h, w, 3), np.float32)
            wsum = np.zeros((h, w), np.float32)
            win = tw.ramp(t, o)
            for y, x, res in results:
                acc[y:y + t, x:x + t] += res * win[..., None]
                wsum[y:y + t, x:x + t] += win
            orig = filled.astype(np.float32)
            keep = np.clip(1 - wsum, 0, 1)
            has = wsum > 0
            bl = orig.copy()
            bl[has] = (acc[has] + orig[has] * keep[has, None]) / (wsum[has] + keep[has])[:, None]
            if sigma:
                for c in range(3):
                    g_bl, g_or = ndimage.gaussian_filter(bl[..., c], sigma), ndimage.gaussian_filter(orig[..., c], sigma)
                    bl[..., c] = bl[..., c] - g_bl + g_or
            ref = arr.copy()
            m = isl & has
            ref[..., :3][m] = np.clip(np.round(bl[m]), 0, 255).astype(np.uint8)
            got = tw.blend_into(arr, filled, isl, results, t, o, sigma, strip=96)
            self.assertTrue((got == ref).all(), f"sigma {sigma}")
            self.assertTrue((got[..., 3] == arr[..., 3]).all())
            self.assertTrue((got[~isl] == arr[~isl]).all())
        keep_mask = np.zeros_like(isl)
        got = tw.blend_into(arr, filled, isl, results, t, o, 0.0, keep_mask)   # every island skipped: nothing changes
        self.assertTrue((got == arr).all())


class TextureFeedbackTests(unittest.TestCase):
    """Sildar's 1.7.0 feedback: ControlNet names, specks."""

    def test_duplicate_controlnet_labels_show_the_file_name(self):
        from atelier.models.library import controlnet_labels
        items = controlnet_labels([{"name": "cnxl/noob-sdxl-controlnet-tile.fp16.safetensors", "label": "ControlNetXL (CNXL)"},
                                   {"name": "cnxl/noob-sdxl-controlnet-depth.fp16.safetensors", "label": "ControlNetXL (CNXL)"},
                                   {"name": "union.safetensors", "label": "Union Pro"}])
        self.assertEqual([i["label"] for i in items],
                         ["noob-sdxl-controlnet-tile.fp16", "noob-sdxl-controlnet-depth.fp16", "Union Pro"])

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("scipy"), "needs numpy + scipy")
    def test_specks_go_back_to_the_source_but_real_changes_stay(self):
        import numpy as np
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atelier" / "tools"))
        try:
            import textureworker as tw
        finally:
            sys.path.pop(0)
        arr = np.full((512, 512, 4), (230, 190, 175, 255), np.uint8)
        new = arr.copy()
        new[100:104, 100:104, :3] = (255, 255, 255)          # a white speck (16 px)
        new[300:303, 50:52, :3] = (255, 250, 250)            # another
        new[200:320, 200:320, :3] = (200, 160, 150)          # a big real change (14400 px): stays
        new[10:12, 400:402, :3] = (232, 191, 176)            # a tiny change below the ΔE threshold: stays
        res = tw.remove_specks(arr, new, threshold=15, max_area=150)
        self.assertEqual(res["count"], 2)
        self.assertTrue((new[100:104, 100:104] == arr[100:104, 100:104]).all())
        self.assertTrue((new[300:303, 50:52] == arr[300:303, 50:52]).all())
        self.assertTrue((new[210:310, 210:310, :3] == (200, 160, 150)).all())
        self.assertTrue((new[10:12, 400:402, :3] == (232, 191, 176)).all())
        self.assertEqual(tw.speck_area(4096, 4096), 150)
        self.assertEqual(tw.speck_area(8192, 8192), 600)
