"""End-to-end: Atelier against a mock ComfyUI over real HTTP + WebSocket."""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from tests.helpers import Env, write_safetensors


def wait_for(fn, timeout=10.0, interval=0.05):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = fn()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"timed out; last value: {last!r}")


class IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = Env()
        cls.env.wait_online()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def wait_job(self, job_id, states=("done", "error", "interrupted", "lost")):
        def check():
            st, data = self.env.get("/api/jobs")
            job = next((j for j in data["jobs"] if j["id"] == job_id), None)
            return job if job and job["state"] in states else None
        return wait_for(check, 15)

    # -- basics -------------------------------------------------------------------------
    def test_health_and_state(self):
        st, data = self.env.get("/api/health")
        self.assertEqual(st, 200)
        self.assertEqual(data["app"], "atelier")
        st, state = self.env.get("/api/state")
        self.assertTrue(state["comfy"]["online"])
        self.assertEqual(state["comfy"]["gpu"], "NVIDIA GeForce RTX 5090")

    def test_model_options_detect_architectures(self):
        st, data = self.env.get("/api/models/options")
        self.assertEqual(st, 200)
        archs = {m["name"]: m["arch"] for m in data["models"]}
        self.assertEqual(archs["noobAI-XL-vpred-1.0.safetensors"], "sdxl_vpred")
        self.assertEqual(archs["wai-illustrious-SDXL.safetensors"], "sdxl")
        self.assertEqual(archs["Checkpoint.safetensors"], "sd15")
        self.assertEqual(archs["z_image_turbo_bf16.safetensors"], "zimage")
        loras = {l["name"]: l for l in data["loras"]}
        self.assertEqual(loras["add-detail-xl.safetensors"]["arch"], "sdxl")
        self.assertEqual(loras["sd15-style.safetensors"]["arch"], "sd15")
        self.assertIn("TPLV1", loras["add-detail-xl.safetensors"]["training_tags"])
        self.assertIn("res_multistep", data["samplers"])
        self.assertTrue(data["live"])

    # -- security ----------------------------------------------------------------------------
    def test_post_without_csrf_header_is_rejected(self):
        req = urllib.request.Request(self.env.base + "/api/models/refresh", data=b"{}", method="POST",
                                     headers={"Content-Type": "text/plain"})
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 403)

    def test_foreign_origin_and_host_are_rejected(self):
        st, _ = self.env.request("POST", "/api/models/refresh", {}, headers={"Origin": "https://evil.example"})
        self.assertEqual(st, 403)
        sock = socket.create_connection(("127.0.0.1", self.env.port), timeout=5)
        sock.sendall(b"GET /api/health HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n")
        reply = sock.recv(200)
        sock.close()
        self.assertIn(b" 403 ", reply)

    def test_path_traversal_blocked(self):
        st, _ = self.env.get("/api/gallery/file?id=../../etc/passwd")
        self.assertEqual(st, 404)
        st, _ = self.env.get("/%2e%2e/%2e%2e/etc/passwd")
        self.assertIn(st, (404, 403))

    # -- generation -------------------------------------------------------------------------
    def test_generate_sdxl_with_lora_hires_and_metadata(self):
        req = {"model": "noobAI-XL-vpred-1.0.safetensors", "arch": "sdxl_vpred",
               "positive": "1girl, {red|blue} hair, #disabled tag", "negative": "lowres",
               "loras": [{"name": "add-detail-xl.safetensors", "strength": 0.8, "triggers": ["TPLV1"]}],
               "steps": 6, "cfg": 5.5, "sampler": "euler", "scheduler": "normal", "width": 832, "height": 1216,
               "seed": 1234, "styles": ["builtin-4"],
               "hires": {"enabled": True, "method": "model", "upscaler": "4x_NMKD-Superscale-SP_178000_G.pth",
                         "scale": 1.5, "denoise": 0.4, "steps": 4}}
        st, data = self.env.post("/api/generate", {"request": req})
        self.assertEqual(st, 200, data)
        job_id = data["jobs"][0]["id"]
        job = self.wait_job(job_id)
        self.assertEqual(job["state"], "done", job)
        self.assertEqual(job["progress"], 1.0)
        graph = self.env.mock.submitted[-1]["prompt"]
        classes = [n["class_type"] for n in graph.values()]
        self.assertIn("LoraLoader", classes)
        self.assertIn("ImageUpscaleWithModel", classes)
        self.assertEqual(classes.count("KSampler"), 2)
        positive = next(n["inputs"]["text"] for n in graph.values() if n.get("_meta", {}).get("title") == "Positive")
        self.assertIn("TPLV1", positive)
        self.assertNotIn("disabled tag", positive)
        self.assertTrue("red hair" in positive or "blue hair" in positive)
        self.assertIn("cinematic lighting", positive)  # style applied
        self.assertIn("masterpiece", positive)          # quality tags from the profile
        negative = next(n["inputs"]["text"] for n in graph.values() if n.get("_meta", {}).get("title") == "Negative")
        self.assertIn("loli", negative)                 # safety negatives always added
        extra = self.env.mock.submitted[-1]["extra_data"]
        self.assertEqual(extra["extra_pnginfo"]["atelier"]["seed"], 1234)
        self.assertIn(extra.get("preview_method"), ("latent2rgb", "taesd"))

        def gallery_has():
            st, g = self.env.get("/api/gallery?limit=5")
            return g["items"] if g["total"] else None
        items = wait_for(gallery_has)
        st, details = self.env.get("/api/gallery/details?id=" + items[0]["id"])
        self.assertEqual(details["info"]["source"], "atelier")
        self.assertEqual(details["info"]["seed"], 1234)
        st, thumb = self.env.get(f"/api/gallery/thumb?id={items[0]['id']}&w=256")
        self.assertEqual(st, 200)
        self.assertTrue(thumb[:4] in (b"RIFF", b"\x89PNG"))
        st, hist = self.env.get("/api/prompt/history")
        self.assertTrue(any("{red|blue}" in h["positive"] for h in hist["items"]))

    def test_generate_zimage_graph(self):
        req = {"model": "z_image_turbo_bf16.safetensors", "model_kind": "diffusion", "positive": "a fox",
               "steps": 3, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple", "seed": 7,
               "width": 1000, "height": 1000}
        st, data = self.env.post("/api/generate", {"request": req})
        self.assertEqual(st, 200, data)
        self.assertEqual(self.wait_job(data["jobs"][0]["id"])["state"], "done")
        graph = self.env.mock.submitted[-1]["prompt"]
        by_class = {n["class_type"]: n for n in graph.values()}
        self.assertEqual(by_class["CLIPLoader"]["inputs"]["clip_name"], "qwen_3_4b.safetensors")
        self.assertEqual(by_class["CLIPLoader"]["inputs"]["type"], "lumina2")
        self.assertEqual(by_class["VAELoader"]["inputs"]["vae_name"], "ae.safetensors")
        self.assertEqual(by_class["EmptySD3LatentImage"]["inputs"]["width"], 1008)  # rounded to /16
        self.assertIn("ModelSamplingAuraFlow", by_class)
        neg = next(n["inputs"]["text"] for n in graph.values() if n.get("_meta", {}).get("title") == "Negative")
        self.assertEqual(neg, "")  # CFG 1: no negative / safety terms needed

    def test_count_and_compare_grid(self):
        base = {"model": "wai-illustrious-SDXL.safetensors", "positive": "a cat", "steps": 2, "seed": 50,
                "sampler": "euler", "scheduler": "normal"}
        st, data = self.env.post("/api/generate", {"request": base, "count": 3, "seed_mode": "increment"})
        self.assertEqual(st, 200, data)
        seeds = [j["summary"]["seed"] for j in data["jobs"]]
        self.assertEqual(seeds, [50, 51, 52])
        variants = [{"label": {"x": f"cfg {c}"}, "overrides": {"cfg": c}} for c in (4, 6)]
        st, data = self.env.post("/api/generate", {"request": base, "variants": variants})
        self.assertEqual(st, 200, data)
        self.assertEqual(len(data["jobs"]), 2)
        self.assertEqual(data["jobs"][0]["variant"], {"x": "cfg 4"})
        for j in data["jobs"]:
            self.wait_job(j["id"])

    def test_incompatible_lora_warning(self):
        req = {"model": "noobAI-XL-vpred-1.0.safetensors", "positive": "x", "steps": 2,
               "loras": [{"name": "sd15-style.safetensors", "strength": 1}], "scheduler": "karras"}
        st, data = self.env.post("/api/generate", {"request": req})
        self.assertEqual(st, 200, data)
        self.assertTrue(any("won't work" in n for n in data["notes"]), data["notes"])
        self.assertTrue(any("karras" in n for n in data["notes"]), data["notes"])
        self.wait_job(data["jobs"][0]["id"])

    def test_validation_errors(self):
        st, data = self.env.post("/api/generate", {"request": {"positive": "x"}})
        self.assertEqual(st, 400)
        self.assertEqual(data["detail"]["field"], "model")
        st, data = self.env.post("/api/generate", {"request": {"model": "noobAI-XL-vpred-1.0.safetensors",
                                                               "sampler": "nonsense"}})
        self.assertEqual(st, 400)
        self.assertIn("Sampler", data["error"])

    def test_cancel_running_job(self):
        self.env.mock.step_delay = 0.05
        try:
            st, data = self.env.post("/api/generate", {"request": {
                "model": "wai-illustrious-SDXL.safetensors", "positive": "x", "steps": 80}})
            job_id = data["jobs"][0]["id"]
            wait_for(lambda: (self.env.get("/api/jobs")[1]["jobs"][0]["state"] == "running") or None)
            st, _ = self.env.post(f"/api/jobs/{job_id}/cancel")
            self.assertEqual(st, 200)
            self.assertEqual(self.wait_job(job_id)["state"], "interrupted")
        finally:
            self.env.mock.step_delay = 0.005

    def test_execution_error_is_reported(self):
        self.env.mock.fail_next = True
        st, data = self.env.post("/api/generate", {"request": {
            "model": "wai-illustrious-SDXL.safetensors", "positive": "x", "steps": 2}})
        job = self.wait_job(data["jobs"][0]["id"])
        self.assertEqual(job["state"], "error")
        self.assertIn("disk full", job["error"])

    def test_live_preview_available(self):
        st, data = self.env.post("/api/generate", {"request": {
            "model": "wai-illustrious-SDXL.safetensors", "positive": "x", "steps": 3}})
        self.wait_job(data["jobs"][0]["id"])
        st, body = self.env.get("/api/preview")
        self.assertEqual(st, 200)
        self.assertTrue(body.startswith(b"\xff\xd8"))

    def test_sse_stream_sends_hello_and_jobs(self):
        req = urllib.request.Request(self.env.base + "/api/events")
        resp = urllib.request.urlopen(req, timeout=10)
        try:
            first = b""
            while b"\n\n" not in first:
                first += resp.read1(4096) if hasattr(resp, "read1") else resp.read(1)
            buf = first
            self.env.post("/api/generate", {"request": {"model": "wai-illustrious-SDXL.safetensors",
                                                        "positive": "x", "steps": 2}})
            deadline = time.time() + 10
            while b"event: job" not in buf and time.time() < deadline:
                buf += resp.read1(65536)
            self.assertIn(b"event: hello", buf)
            self.assertIn(b"event: job", buf)
        finally:
            resp.close()

    # -- prompt tools ---------------------------------------------------------------------
    def test_prompt_preview_and_snippets(self):
        st, snip = self.env.post("/api/prompt/snippets", {"name": "mylook", "text": "silver hair, {calm|smug} face"})
        self.assertEqual(st, 200, snip)
        st, data = self.env.post("/api/prompt/preview", {"request": {
            "model": "wai-illustrious-SDXL.safetensors", "positive": "@mylook, 1girl", "negative": "",
            "seed": 3, "cfg": 6, "quality": False}})
        self.assertEqual(st, 200)
        self.assertTrue(data["positive"].startswith("silver hair"))
        self.assertNotIn("{", data["positive"])
        st, bad = self.env.post("/api/prompt/snippets", {"name": "1bad name", "text": "x"})
        self.assertEqual(st, 400)

    def test_wildcards_crud(self):
        st, data = self.env.post("/api/prompt/wildcards/file", {"name": "hair/colour", "text": "red\nblue\n"})
        self.assertEqual(st, 200)
        self.assertTrue(any(i["name"] == "hair/colour" and i["count"] == 2 for i in data["items"]))
        st, data = self.env.post("/api/prompt/wildcards/file", {"name": "../escape", "text": "x"})
        self.assertEqual(st, 400)

    def test_favorites_and_recipes(self):
        st, data = self.env.post("/api/prompt/favorites/tag", {"tag": "rim light"})
        self.assertTrue(data["favorite"])
        st, data = self.env.post("/api/prompt/favorites/tag", {"tag": "rim light"})
        self.assertFalse(data["favorite"])
        st, recipes = self.env.get("/api/recipes")
        self.assertEqual(recipes["items"], [])            # new installs start without profiles

    def test_prompt_from_another_program(self):
        # No window open: the prompt waits in the inbox (open=False so the test doesn't launch a browser)
        code, r = self.env.post("/api/prompt/send", {"positive": "1girl, rain", "negative": "lowres",
                                                     "from": "PromptSmith<script>", "open": False})
        self.assertEqual((code, r["delivered"]), (200, "waiting"))
        _, box = self.env.get("/api/prompt/inbox")
        got = box["item"]
        self.assertEqual((got["positive"], got["negative"], got["target"]), ("1girl, rain", "lowres", "create"))
        self.assertEqual(box["item"]["from"], "PromptSmithscript")
        self.assertIsNone(self.env.get("/api/prompt/inbox")[1]["item"])       # taken once
        # A window is listening: it's pushed straight to it as a live event
        sub = self.env.app.bus.subscribe()
        try:
            code, r = self.env.post("/api/prompt/send", {"prompt": "a fox", "target": "t2v", "append": True})
            self.assertEqual(r["delivered"], "window")
            ev = sub.get(timeout=2)
            while ev and ev[0] != "prompt_inbox":
                ev = sub.get(timeout=2)
            self.assertEqual((ev[1]["positive"], ev[1]["target"], ev[1]["append"]), ("a fox", "t2v", True))
        finally:
            self.env.app.bus.unsubscribe(sub)
        for bad in ({}, {"positive": "  "}, {"positive": 5}, {"positive": "x", "target": "nope"}):
            self.assertEqual(self.env.post("/api/prompt/send", {**bad, "open": False})[0], 400, bad)
        # Other websites can't do it: requests without the X-Atelier header are refused
        code, _ = self.env.request("POST", "/api/prompt/send", {"positive": "x"}, headers={"X-Atelier": ""})
        self.assertEqual(code, 403)

    def test_profiles_save_import_and_validate(self):
        code, p = self.env.post("/api/recipes", {"name": " Anime fast ", "kind": "video", "include_prompt": False,
                                                 "request": {"model": "wan22_14b", "fast": True}, "junk": 1})
        self.assertEqual(code, 200, p)
        self.assertEqual((p["name"], p["kind"], p["include_prompt"]), ("Anime fast", "video", False))
        self.assertNotIn("junk", p)
        code, _ = self.env.post("/api/recipes", {"name": "x", "kind": "image"})
        self.assertEqual(code, 400)
        code, r = self.env.post("/api/recipes/import", {"items": [
            {"id": p["id"], "name": "Shared", "kind": "image", "request": {"model": "a.safetensors"}},
            {"name": ""}, "nonsense"]})
        self.assertEqual((code, r["added"]), (200, 1))
        self.assertNotEqual(r["items"][0]["id"], p["id"])  # imports never overwrite an existing profile
        self.assertTrue(r["items"][0]["include_prompt"])
        code, _ = self.env.post("/api/recipes/import", {"items": [{"name": "no settings"}]})
        self.assertEqual(code, 400)
        _, all_ = self.env.get("/api/recipes")
        self.assertEqual(sorted(x["name"] for x in all_["items"]), ["Anime fast", "Shared"])

    # -- other services ---------------------------------------------------------------------
    def test_doctor_detects_and_applies_patch(self):
        st, data = self.env.get("/api/doctor")
        patch = next(c for c in data["checks"] if c["id"].startswith("patch:"))
        self.assertEqual(patch["status"], "error")
        st, res = self.env.post("/api/doctor/fix", {"action": patch["action"]["id"]})
        self.assertEqual(st, 200, res)
        st, data = self.env.get("/api/doctor")
        patch = next(c for c in data["checks"] if c["id"].startswith("patch:"))
        self.assertEqual(patch["status"], "ok")
        previews = next(c for c in data["checks"] if c["id"] == "previews")
        self.assertEqual(previews["status"], "warn")

    def test_krita_status_runs(self):
        st, data = self.env.get("/api/krita")
        self.assertEqual(st, 200, data)
        groups = {g["id"]: g for g in data["models"]}
        self.assertTrue(groups["zimage"]["ready"])          # ae + qwen_3_4b present
        self.assertTrue(groups["illu"]["ready"])            # only the "all" requirements
        self.assertFalse(groups["sdxl"]["ready"])           # clip vision, IP-Adapter, ... missing
        missing = {i["name"] for i in groups["sdxl"]["items"] if not i["found"]}
        self.assertIn("CLIP Vision", missing)
        nodes = next(c for c in data["checks"] if c["id"] == "nodes")
        self.assertTrue(nodes["ok"])

    def test_settings_roundtrip_and_validation(self):
        st, data = self.env.post("/api/settings", {"max_parallel_downloads": 3, "preview_method": "bogus"})
        self.assertEqual(st, 200)
        self.assertEqual(data["settings"]["max_parallel_downloads"], 3)
        self.assertTrue(any("preview_method" in e for e in data["errors"]))
        st, data = self.env.post("/api/settings/secret", {"name": "huggingface", "value": "hf_secret_value_123"})
        self.assertTrue(data["secrets"]["huggingface"]["set"])
        self.assertNotIn("secret_value", json.dumps(data))

    def test_upload_and_gallery_source(self):
        from tests.mock_comfy import make_png
        tmp = self.env.tmp / "src.png"
        make_png(tmp, 96, 64)
        st, data = self.env.request("POST", "/api/upload?name=sketch.png", raw=tmp.read_bytes(),
                                    headers={"Content-Type": "image/png"})
        self.assertEqual(st, 200, data)
        self.assertTrue(data["name"].startswith("atelier/sketch-"))
        self.assertEqual((data["width"], data["height"]), (96, 64))
        st, bad = self.env.request("POST", "/api/upload?name=x.png", raw=b"not an image",
                                   headers={"Content-Type": "image/png"})
        self.assertEqual(st, 400)
        req = {"mode": "img2img", "model": "wai-illustrious-SDXL.safetensors", "positive": "x", "steps": 2,
               "source_image": data["name"], "denoise": 0.5}
        st, gen = self.env.post("/api/generate", {"request": req})
        self.assertEqual(st, 200, gen)
        self.wait_job(gen["jobs"][0]["id"])
        graph = self.env.mock.submitted[-1]["prompt"]
        self.assertIn("VAEEncode", [n["class_type"] for n in graph.values()])

    def test_upscale_mode(self):
        from tests.mock_comfy import make_png
        make_png(self.env.comfy_root / "input" / "atelier" / "up.png", 100, 50)
        req = {"mode": "upscale", "source_image": "atelier/up.png",
               "upscale": {"upscaler": "4x_NMKD-Superscale-SP_178000_G.pth", "scale": 2}}
        st, gen = self.env.post("/api/generate", {"request": req})
        self.assertEqual(st, 200, gen)
        self.wait_job(gen["jobs"][0]["id"])
        graph = self.env.mock.submitted[-1]["prompt"]
        scale = next(n for n in graph.values() if n["class_type"] == "ImageScale")
        self.assertEqual((scale["inputs"]["width"], scale["inputs"]["height"]), (200, 104))

    def test_gallery_favorites_boards_delete(self):
        st, gen = self.env.post("/api/generate", {"request": {"model": "wai-illustrious-SDXL.safetensors",
                                                              "positive": "board test", "steps": 2}})
        self.wait_job(gen["jobs"][0]["id"])
        st, g = wait_for(lambda: (lambda r: r if r[1]["total"] else None)(self.env.get("/api/gallery?q=board")))
        item = g["items"][0]["id"]
        self.env.post("/api/gallery/favorite", {"id": item, "value": True})
        st, favs = self.env.get("/api/gallery?favorites=1")
        self.assertIn(item, [i["id"] for i in favs["items"]])
        st, board = self.env.post("/api/gallery/boards", {"name": "Keepers"})
        self.env.post(f"/api/gallery/boards/{board['id']}", {"add": [item]})
        st, inboard = self.env.get(f"/api/gallery?board={board['id']}")
        self.assertEqual([i["id"] for i in inboard["items"]], [item])
        st, res = self.env.post("/api/gallery/delete", {"ids": [item]})
        self.assertEqual(res["removed"], [item])
        st, after = self.env.get("/api/gallery?favorites=1")
        self.assertNotIn(item, [i["id"] for i in after["items"]])

    def test_reused_file_name_is_never_served_from_cache(self):
        import os
        import urllib.request
        st, gen = self.env.post("/api/generate", {"request": {"model": "wai-illustrious-SDXL.safetensors",
                                                              "positive": "etag test", "steps": 2}})
        self.wait_job(gen["jobs"][0]["id"])
        st, g = wait_for(lambda: (lambda r: r if r[1]["total"] else None)(self.env.get("/api/gallery?q=etag")))
        item = g["items"][0]["id"]
        url = self.env.base + "/api/gallery/file?id=" + urllib.parse.quote(item)
        with urllib.request.urlopen(url) as r:
            etag, cache = r.headers["ETag"], r.headers["Cache-Control"]
        self.assertIn("no-cache", cache)
        req = urllib.request.Request(url, headers={"If-None-Match": etag})
        with self.assertRaises(urllib.error.HTTPError) as cm:   # urllib reports 304 as an error
            urllib.request.urlopen(req)
        self.assertEqual(cm.exception.code, 304)
        path = self.env.comfy_root / "output" / item     # same name, new picture
        path.write_bytes(path.read_bytes() + b"\0")
        os.utime(path, None)
        with urllib.request.urlopen(req) as r:
            self.assertEqual(r.status, 200)
            self.assertNotEqual(r.headers["ETag"], etag)


if __name__ == "__main__":
    unittest.main()


class DescribeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = Env()
        cls.env.wait_online()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_status_and_setup_requirements(self):
        st, data = self.env.get("/api/describe/status")
        self.assertEqual(st, 200)
        self.assertFalse(data["tagger"]["model"])
        self.assertEqual(len(data["vlm"]["downloads"]), 3)
        st, data = self.env.post("/api/describe/text", {"image": "missing.png", "model": "x", "instruction": "hi"})
        self.assertEqual(st, 404)

    def test_description_runs_through_comfyui(self):
        from tests.mock_comfy import make_png
        te = self.env.comfy_root / "models" / "text_encoders"
        te.mkdir(parents=True, exist_ok=True)
        from tests.helpers import write_safetensors
        write_safetensors(te / "qwen3.5_2b_bf16.safetensors", {"model.embed_tokens.weight": (8, 4)})
        self.env.post("/api/models/refresh", {})
        inp = self.env.comfy_root / "input" / "atelier"
        inp.mkdir(parents=True, exist_ok=True)
        make_png(inp / "src.png", 32, 32)
        st, data = self.env.get("/api/describe/status")
        self.assertIn("qwen3.5_2b_bf16.safetensors", data["vlm"]["models"])
        st, data = self.env.post("/api/describe/text", {"image": "atelier/src.png", "model": "qwen3.5_2b_bf16.safetensors",
                                                         "instruction": "Describe it."})
        self.assertEqual(st, 200, data)
        self.assertIn("mountain lake", data["text"])
        graph = list(self.env.mock.prompts.values())[-1]["prompt"]
        self.assertEqual(graph["3"]["class_type"], "TextGenerateV2")
        self.assertEqual(graph["3"]["inputs"]["images.image1"], ["1", 0])
        self.assertEqual(graph["2"]["inputs"]["clip_name"], "qwen3.5_2b_bf16.safetensors")

    def test_tagger_without_model_asks_for_setup(self):
        from tests.mock_comfy import make_png
        inp = self.env.comfy_root / "input" / "atelier"
        inp.mkdir(parents=True, exist_ok=True)
        make_png(inp / "t.png", 32, 32)
        st, data = self.env.post("/api/describe/tags", {"image": "atelier/t.png"})
        self.assertEqual(st, 409)
        self.assertEqual(data.get("code"), "setup")


class VideoTest(unittest.TestCase):
    def setUp(self):
        self.env = Env(step_delay=0.01)
        self.env.wait_online()

    def tearDown(self):
        self.env.close()

    def test_status_build_and_generate(self):
        from atelier.video import FILES, VideoRequest, build
        _, st = self.env.get("/api/video/status")
        self.assertFalse(st["models"]["wan22_5b"]["modes"]["t2v"]["ready"])
        code, r = self.env.post("/api/video/generate", {"mode": "t2v", "model": "wan22_5b", "positive": "a cat"})
        self.assertEqual(code, 409)
        self.assertIn("Download", r["error"])
        m = self.env.comfy_root / "models"
        for k in ("ti2v5b", "vae22", "umt5"):
            f = FILES[k]
            (m / f.kind).mkdir(parents=True, exist_ok=True)
            write_safetensors(m / f.kind / f.name, {"x": ("F16", [1])})
        self.env.post("/api/models/refresh", {})
        self.assertTrue(self.env.get("/api/video/status")[1]["models"]["wan22_5b"]["modes"]["t2v"]["ready"])
        code, res = self.env.post("/api/video/generate", {"mode": "t2v", "model": "wan22_5b", "positive": "a cat", "seconds": 2})
        self.assertEqual(code, 200, res)
        self.assertEqual(res["frames"], 49)
        deadline = time.time() + 20
        items = []
        while time.time() < deadline and not items:
            items = self.env.get("/api/video/list")[1]["items"]
            time.sleep(0.2)
        self.assertTrue(items and items[0]["id"].endswith(".mp4"))
        self.assertEqual(items[0]["meta"]["mode"], "t2v")
        self.assertEqual(self.env.get(f"/api/video/file?id={items[0]['id']}")[1][:4], b"\0\0\0\x18")
        # 14B i2v graph: two experts, 4-step LoRAs, WanImageToVideo feeding the conditioning
        g, stages = build(VideoRequest(mode="i2v", model="wan22_14b", positive="x", image="a.png", steps=4, cfg=1,
                                       shift=5, fast=True, seconds=5, fps=16), 1, "atelier/video/x")
        types = [n["class_type"] for n in g.values()]
        self.assertEqual(types.count("KSamplerAdvanced"), 2)
        self.assertEqual(types.count("LoraLoaderModelOnly"), 2)
        self.assertIn("WanImageToVideo", types)
        self.assertTrue(all(k.isdigit() for k in g))
        self.assertEqual(len(stages), 3)

    def test_loras_anime_model_and_atelier_downloads(self):
        from atelier.video import FILES, VideoError, VideoRequest, build, normalize
        m = self.env.comfy_root / "models"
        for k in ("anime_high", "anime_low", "vae21", "umt5", "i2v_fast_high", "i2v_fast_low"):
            f = FILES[k]
            (m / f.kind).mkdir(parents=True, exist_ok=True)
            write_safetensors(m / f.kind / f.name, {"x": ("F16", [1])})
        wan = {"diffusion_model.blocks.0.cross_attn.k.lora_down.weight": ("F16", [4, 8]),
               "diffusion_model.blocks.0.self_attn.q.lora_down.weight": ("F16", [4, 8])}
        write_safetensors(m / "loras" / "anime_style_high_noise.safetensors", wan)
        write_safetensors(m / "loras" / "anime_style_low_noise.safetensors", wan)
        write_safetensors(m / "loras" / "sdxl_thing.safetensors", {"lora_unet_input_blocks_0.lora_down.weight": ("F16", [4, 8])})
        self.env.post("/api/models/refresh", {})
        _, opts = self.env.get("/api/models/options")
        self.assertFalse([x for x in opts["models"] if "animegen" in x["name"] or "wan2" in x["name"]])  # not image models
        _, st = self.env.get("/api/video/status")
        self.assertFalse(st["models"]["wan22_14b_anime"]["modes"]["t2v"]["ready"])
        self.assertTrue(st["models"]["wan22_14b_anime"]["modes"]["i2v"]["ready"])
        names = {x["file"]: x for x in st["loras"]}
        self.assertEqual(set(names), {"anime_style_high_noise.safetensors", "anime_style_low_noise.safetensors"})
        self.assertEqual(names["anime_style_high_noise.safetensors"]["expert"], "high")
        with self.assertRaises(VideoError):
            normalize({"mode": "t2v", "model": "nope", "positive": "x"})
        t2v = normalize({"mode": "t2v", "model": "wan22_14b_anime", "positive": "x"})
        gt, _ = build(t2v, 1, "p")
        self.assertIn(FILES["anime_t2v_high"].name, [n["inputs"].get("unet_name") for n in gt.values()])
        # LoRAs land on the right expert; the anime model loads as fp8 and gets its style prefix
        req = normalize({"mode": "i2v", "model": "wan22_14b_anime", "positive": "she waves", "image": "a.png",
                         "loras": [{"name": "anime_style_high_noise.safetensors"},
                                   {"name": "anime_style_low_noise.safetensors", "strength": 0.8},
                                   {"name": FILES["i2v_fast_high"].name}]})
        self.assertEqual([x["expert"] for x in req.loras], ["high", "low"])
        g, _ = build(req, 1, "atelier/video/x")
        loras = [n["inputs"]["lora_name"] for n in g.values() if n["class_type"] == "LoraLoaderModelOnly"]
        self.assertEqual(len(loras), 4)
        self.assertTrue(all(n["inputs"]["weight_dtype"] == "fp8_e4m3fn" for n in g.values() if n["class_type"] == "UNETLoader"))
        texts = [n["inputs"]["text"] for n in g.values() if n["class_type"] == "CLIPTextEncode"]
        self.assertIn("Japanese anime style, she waves", texts)
        g5, _ = build(VideoRequest(mode="t2v", model="wan22_5b", positive="x", loras=req.loras), 1, "p")
        self.assertEqual(sum(n["class_type"] == "LoraLoaderModelOnly" for n in g5.values()), 2)
        code, res = self.env.post("/api/video/generate", {"mode": "i2v", "model": "wan22_14b_anime", "positive": "x",
                                                          "image": "a.png", "loras": [{"name": "gone.safetensors"}]})
        self.assertEqual(code, 400)
        self.assertIn("LoRA not found", res["error"])
        # Atelier's downloads: grouped by feature, shared files flagged, only those files can be deleted
        _, data = self.env.get("/api/models/atelier")
        anime = next(x for x in data["groups"] if x["id"] == "video:wan22_14b_anime:i2v")
        umt5 = next(f for f in anime["files"] if f["file"] == FILES["umt5"].name)
        self.assertTrue(umt5["installed"])
        self.assertIn("Wan 2.2 5B: text to video and image to video", umt5["shared_with"])
        code, res = self.env.post("/api/models/atelier/delete", {"items": [{"kind": "loras", "name": "sdxl_thing.safetensors"}]})
        self.assertEqual(code, 400)
        high = next(f for f in anime["files"] if f["file"] == FILES["anime_high"].name)
        code, res = self.env.post("/api/models/atelier/delete", {"items": [{"kind": high["kind"], "name": high["name"]}]})
        self.assertEqual(code, 200, res)
        self.assertFalse((m / "diffusion_models" / FILES["anime_high"].name).exists())
        self.assertFalse(self.env.get("/api/video/status")[1]["models"]["wan22_14b_anime"]["modes"]["i2v"]["ready"])


class VideoOptionsTest(unittest.TestCase):
    """Your own Wan models, sampling settings, per-part LoRA strength, end frame and smoother motion."""

    @classmethod
    def setUpClass(cls):
        cls.env = Env()
        cls.env.wait_online()
        m = cls.env.comfy_root / "models"
        from atelier.video import FILES
        for k in ("umt5", "vae21", "vae22", "rife"):
            f = FILES[k]
            (m / f.kind).mkdir(parents=True, exist_ok=True)
            write_safetensors(m / f.kind / f.name, {"x": ("F16", [1])})

        def wan(name, ch):
            write_safetensors(m / "diffusion_models" / name, {"patch_embedding.weight": ("BF16", [64, ch, 1, 2, 2]),
                                                              "blocks.0.cross_attn.k.weight": ("BF16", [64, 64])})
        (m / "diffusion_models").mkdir(parents=True, exist_ok=True)
        wan("myMerge_i2v_HIGH.safetensors", 36)
        wan("myMerge_i2v_LOW.safetensors", 36)
        wan("myMerge_t2v_high.safetensors", 16)
        wan("tiny5b.safetensors", 48)
        cls.env.post("/api/models/refresh", {})

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_status_lists_your_wan_models(self):
        _, st = self.env.get("/api/video/status")
        got = {x["file"]: (x["variant"], x["expert"]) for x in st["custom"]["models"]}
        self.assertEqual(got["myMerge_i2v_HIGH.safetensors"], ("i2v", "high"))
        self.assertEqual(got["tiny5b.safetensors"], ("ti2v", "both"))
        self.assertTrue(st["interp"]["ready"])
        self.assertTrue(st["models"]["custom"]["modes"]["t2v"]["ready"])
        _, opts = self.env.get("/api/models/options")
        self.assertFalse([x for x in opts["models"] if "myMerge" in x["name"] or "tiny5b" in x["name"]])

    def test_custom_14b_graph_with_every_option(self):
        from atelier.video import FILES, build, normalize
        req = normalize({"mode": "i2v", "model": "custom", "positive": "she turns", "image": "a.png", "end_image": "b.png",
                         "custom": {"high": "myMerge_i2v_HIGH.safetensors", "low": "myMerge_i2v_LOW.safetensors"},
                         "steps": 10, "split": 3, "sampler": "dpmpp_2m", "scheduler": "beta", "fast": False, "interp": 2,
                         "loras": [{"name": "style_high.safetensors", "expert": "both", "strength": 0.9, "strength_low": 0.4}]})
        self.env.app.video.resolve_custom(req)
        g, stages = build(req, 7, "p")
        by = {}
        for n in g.values():
            by.setdefault(n["class_type"], []).append(n["inputs"])
        self.assertEqual(sorted(x["unet_name"] for x in by["UNETLoader"]),
                         ["myMerge_i2v_HIGH.safetensors", "myMerge_i2v_LOW.safetensors"])
        self.assertIn("WanFirstLastFrameToVideo", by)
        ks = by["KSamplerAdvanced"]
        self.assertEqual([(k["start_at_step"], k["end_at_step"]) for k in ks], [(0, 3), (3, 10000)])
        self.assertTrue(all(k["sampler_name"] == "dpmpp_2m" and k["scheduler"] == "beta" for k in ks))
        self.assertEqual(sorted(x["strength_model"] for x in by["LoraLoaderModelOnly"]), [0.4, 0.9])
        self.assertEqual(by["FrameInterpolate"][0]["multiplier"], 2)
        self.assertEqual(by["FrameInterpolationModelLoader"][0]["model_name"], FILES["rife"].name)
        self.assertEqual(by["CreateVideo"][0]["fps"], 32.0)
        self.assertEqual(by["CLIPLoader"][0]["clip_name"], FILES["umt5"].name)
        self.assertEqual(by["VAELoader"][0]["vae_name"], FILES["vae21"].name)
        self.assertIn("Smoothing motion", [st.label for st in stages])

    def test_custom_5b_and_mistakes(self):
        from atelier.video import FILES, VideoError, build, normalize
        req = normalize({"mode": "t2v", "model": "custom", "positive": "x", "custom": {"high": "tiny5b.safetensors"}})
        self.env.app.video.resolve_custom(req)
        g, _ = build(req, 1, "p")
        types = [n["class_type"] for n in g.values()]
        self.assertIn("Wan22ImageToVideoLatent", types)
        self.assertEqual(types.count("UNETLoader"), 1)
        self.assertIn(FILES["vae22"].name, [n["inputs"].get("vae_name") for n in g.values()])
        pair = {"high": "myMerge_i2v_HIGH.safetensors", "low": "myMerge_i2v_LOW.safetensors"}
        bad = [({"mode": "t2v", "custom": pair}, "other tab"),
               ({"mode": "i2v", "image": "a.png", "custom": {"high": "myMerge_i2v_HIGH.safetensors"}}, "low-noise"),
               ({"mode": "t2v", "custom": {"high": "gone.safetensors", "low": "x"}}, "isn't in your Library"),
               ({"mode": "i2v", "image": "a.png", "custom": {**pair, "te": "nope.safetensors"}}, "nope")]
        for body, words in bad:
            req = normalize({"model": "custom", "positive": "x", **body})
            with self.assertRaises(VideoError) as cm:
                self.env.app.video.resolve_custom(req)
            self.assertIn(words, str(cm.exception), body)
        code, res = self.env.post("/api/video/generate", {"mode": "t2v", "model": "custom", "positive": "x",
                                                          "custom": {"high": "tiny5b.safetensors"},
                                                          "sampler": "not_a_sampler"})
        self.assertEqual(code, 400)
        self.assertIn("no sampler", res["error"])


class GGUFTest(unittest.TestCase):
    def test_gguf_models_use_the_addon_loader_and_ask_for_it(self):
        from atelier.video import FILES, VideoRequest, build, uses_gguf
        req = VideoRequest(mode="i2v", model="wan22_14b_small", positive="x", image="a.png")
        self.assertTrue(uses_gguf(req))
        g, _ = build(req, 1, "p")
        loaders = [n for n in g.values() if n["class_type"] == "UnetLoaderGGUF"]
        self.assertEqual(sorted(n["inputs"]["unet_name"] for n in loaders),
                         sorted([FILES["i2v_q4_high"].name, FILES["i2v_q4_low"].name]))
        custom = VideoRequest(mode="t2v", model="custom", positive="x",
                              custom={"high": "a.safetensors", "low": "b.safetensors", "te": "umt5-Q5_K_M.gguf", "family": "14b"})
        g, _ = build(custom, 1, "p")
        self.assertIn("CLIPLoaderGGUF", [n["class_type"] for n in g.values()])
        env = Env()
        try:
            env.wait_online()
            m = env.comfy_root / "models"
            for k in ("i2v_q4_high", "i2v_q4_low", "vae21", "umt5"):
                f = FILES[k]
                (m / f.kind).mkdir(parents=True, exist_ok=True)
                (m / f.kind / f.name).write_bytes(b"GGUF" + b"\0" * 64 if f.name.endswith(".gguf") else b"")
                if not f.name.endswith(".gguf"):
                    write_safetensors(m / f.kind / f.name, {"x": ("F16", [1])})
            env.post("/api/models/refresh", {})
            _, st = env.get("/api/video/status")
            self.assertEqual(st["models"]["wan22_14b_small"]["requires"], "gguf")
            self.assertFalse(st["gguf"]["installed"])
            names = {x["file"]: x["variant"] for x in st["custom"]["models"]}
            self.assertEqual(names.get(FILES["i2v_q4_high"].name), "i2v")      # GGUF Wan files are offered too
            code, res = env.post("/api/video/generate", {"mode": "i2v", "model": "wan22_14b_small", "positive": "x",
                                                         "image": "a.png", "fast": False})
            self.assertEqual((code, res.get("code")), (400, "gguf"), res)
            self.assertIn("install GGUF support", res["error"])
        finally:
            env.close()

    def test_addon_zip_extraction_is_safe(self):
        import io as _io
        import tempfile
        import zipfile

        from atelier.addons import AddonError, extract_top_folder

        def make(files):
            buf = _io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                for name, data in files.items():
                    zf.writestr(name, data)
            return buf.getvalue()
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "ComfyUI-GGUF"
            extract_top_folder(make({"ComfyUI-GGUF-main/nodes.py": "x", "ComfyUI-GGUF-main/tools/a.py": "y"}), dest,
                               required="nodes.py")
            self.assertTrue((dest / "tools" / "a.py").is_file())
            for bad in ({"a/nodes.py": "x", "b/x.py": "y"}, {"a/x.py": "x"}, {"a/nodes.py": "x", "a/../../evil.py": "y"}):
                with self.assertRaises(AddonError):
                    extract_top_folder(make(bad), Path(d) / f"t{len(str(bad))}", required="nodes.py")


class EnhanceTest(unittest.TestCase):
    def setUp(self):
        self.env = Env(step_delay=0.01)
        self.env.wait_online()

    def tearDown(self):
        self.env.close()

    def test_needs_model_then_rewrites_without_image(self):
        code, r = self.env.post("/api/describe/enhance", {"prompt": "a fox in snow", "target": "t2v"})
        self.assertEqual((code, r.get("code")), (409, "setup"))
        te = self.env.comfy_root / "models" / "text_encoders"
        te.mkdir(parents=True, exist_ok=True)
        write_safetensors(te / "qwen3.5_2b_bf16.safetensors", {"x": ("F16", [1])})
        self.env.post("/api/models/refresh", {})
        code, r = self.env.post("/api/describe/enhance", {"prompt": "a fox in snow", "target": "t2v"})
        self.assertEqual(code, 200, r)
        self.assertTrue(r["prompt"])
        graph = list(self.env.mock.prompts.values())[-1]["prompt"]
        self.assertNotIn("1", graph)  # no LoadImage for text-only
        self.assertIn("a fox in snow", graph["3"]["inputs"]["prompt"])


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("scipy"), "needs numpy + scipy")
class TextureTest(unittest.TestCase):
    """The Texture page end to end: the helper runs with the test ComfyUI's Python, the mock returns each tile."""

    @classmethod
    def setUpClass(cls):
        import numpy as np
        from PIL import Image
        cls.np, cls.Image = np, Image
        cls.env = Env(step_delay=0.0)
        cls.env.wait_online()
        cls.env.app.texture._python = lambda: sys.executable    # the fake ComfyUI has no working Python on Windows
        m = cls.env.comfy_root / "models"
        write_safetensors(m / "checkpoints" / "prefect_illustrious_v8.fp16.safetensors", {
            "conditioner.embedders.0.transformer.text_model.embeddings.position_ids": ("I64", [1, 77]),
            "conditioner.embedders.1.model.ln_final.weight": ("F16", [1280])}, payload=b"prefect")
        write_safetensors(m / "controlnet" / "noob-sdxl-controlnet-tile.fp16.safetensors", {"x": ("F16", [1])})
        cls.env.post("/api/models/refresh", {})

        def brighten(src, dst):          # stands in for the AI: visibly changes each tile
            im = np.asarray(Image.open(src).convert("RGB")).astype(np.int16)
            Image.fromarray(np.clip(im + 25, 0, 255).astype(np.uint8)).save(dst)
        cls.env.mock.tile_transform = brighten
        cls.folder = cls.env.tmp / "albedo"
        cls.folder.mkdir()
        size = 1536
        yy, xx = np.mgrid[:size, :size]
        a = np.zeros((size, size, 4), np.uint8)
        a[..., 0], a[..., 1], a[..., 2] = 200, (150 + yy % 40), (130 + xx % 30)
        isl = (((yy - 500) ** 2 + (xx - 600) ** 2) < 420 ** 2) | ((xx > 1150) & (yy > 900))
        isl |= ((xx - 200) ** 2 + (yy - 1350) ** 2) < 40 ** 2             # a small island ("a nail")
        a[..., 3] = np.where(isl, 255, 0)
        cls.src = cls.folder / "body_albedo.png"
        Image.fromarray(a, "RGBA").save(cls.src)
        cls.arr, cls.isl = a, isl
        cls.settings = {"model": "prefect_illustrious_v8.fp16.safetensors",
                        "controlnet": "noob-sdxl-controlnet-tile.fp16.safetensors", "tile": 512, "overlap": 128}

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def wait(self):
        for _ in range(400):
            _, st = self.env.get("/api/texture/status")
            if st["run"] and st["run"]["state"] in ("done", "error", "cancelled"):
                return st["run"]
            time.sleep(0.05)
        self.fail("texture run didn't finish")

    def open(self):
        code, info = self.env.post("/api/texture/open", {"path": str(self.src)})
        self.assertEqual(code, 200, info)
        return info

    def test_1_open_grid_and_errors(self):
        info = self.open()
        self.assertEqual((info["width"], info["height"], info["islands"]), (1536, 1536, 3))
        self.assertEqual(info["save_folder"], str(self.folder))
        code, g = self.env.post("/api/texture/grid", {"source": info["key"], "tile": 512, "overlap": 128, "min_cover": 0.02})
        self.assertEqual((code, g["tile"]), (200, 512))
        self.assertEqual([t[0] for t in g["tiles"]], list(range(len(g["tiles"]))))
        for body, word in [({"path": str(self.folder / "missing.png")}, "can't find"),
                           ({"path": str(self.folder / "x.jpg")}, "PNG"), ({}, "Choose")]:
            code, res = self.env.post("/api/texture/open", body)
            self.assertEqual(code, 400)
            self.assertIn(word, res["error"])

    def test_2_pass_changes_only_chosen_tiles_inside_islands(self):
        np, Image = self.np, self.Image
        info = self.open()
        _, g = self.env.post("/api/texture/grid", {"source": info["key"], "tile": 512, "overlap": 128, "min_cover": 0.02})
        chosen = [t for t in g["tiles"] if t[0] in (1, 2)]
        code, run = self.env.post("/api/texture/run", {"source": info["key"], "settings": self.settings, "tiles": [1, 2]})
        self.assertEqual(code, 200, run)
        run = self.wait()
        self.assertEqual(run["state"], "done", run)
        out = np.asarray(Image.open(run["version"]))
        self.assertEqual(Path(run["version"]).name, "body_albedo_v01.png")
        cover = np.zeros(self.isl.shape, bool)
        for _, y, x, _ in chosen:
            cover[y:y + 512, x:x + 512] = True
        self.assertTrue((out[..., 3] == self.arr[..., 3]).all())                 # alpha pixel for pixel
        self.assertTrue((out[~self.isl] == self.arr[~self.isl]).all())          # outside the islands
        self.assertTrue((out[~cover] == self.arr[~cover]).all())                # outside the chosen tiles
        self.assertGreater(int((out[cover & self.isl] != self.arr[cover & self.isl]).any(-1).sum()), 1000)
        side = json.loads(Path(run["version"]).with_suffix(".json").read_text())
        for k in ("model", "loras", "sampler", "scheduler", "steps", "cfg", "denoise", "controlnet", "seed", "tile", "overlap",
                  "tiles_run", "source_name"):
            self.assertIn(k, side)
        self.assertEqual((side["tiles_run"], side["seed"], side["controlnet"]["strength"]), ([1, 2], 12345, 0.7))
        self.assertTrue(Path(run["version"]).with_name("body_albedo_v01_check.md").is_file())
        self.assertTrue(Path(run["version"]).with_name("body_albedo_v01_before_after.png").is_file())
        self.assertEqual(list((self.env.comfy_root / "output" / "atelier").rglob("*.png")), [])   # temp tiles removed
        _, gal = self.env.get("/api/gallery?limit=50")
        self.assertEqual(gal.get("items") or [], [])                             # tiles never reach the Gallery
        # a second run is a new version; the first stays untouched
        self.env.post("/api/texture/run", {"source": info["key"], "settings": {**self.settings, "detail_sigma": 3,
                                                                                "min_island": 20000}, "tiles": []})
        run2 = self.wait()
        self.assertEqual((run2["state"], Path(run2["version"]).name), ("done", "body_albedo_v02.png"))
        self.assertTrue((np.asarray(Image.open(run["version"])) == out).all())
        out2 = np.asarray(Image.open(run2["version"]))
        nail = ((np.mgrid[:1536, :1536][1] - 200) ** 2 + (np.mgrid[:1536, :1536][0] - 1350) ** 2) < 40 ** 2
        self.assertTrue((out2[nail] == self.arr[nail]).all())                    # small islands skipped
        self.assertEqual(run2["stats"]["changed_islands"], [2, 3])
        skipped = run2["stats"]["skipped_islands"]
        self.assertEqual(len(skipped), 1)                                       # the nail, with where it is
        self.assertLess(abs(skipped[0]["x"] - 200) + abs(skipped[0]["y"] - 1350), 60)
        sheet = Path(run2["version"]).with_name("body_albedo_v02_check.md").read_text(encoding="utf-8")
        self.assertIn("Skipped because they are smaller than min-island", sheet)
        self.assertIn("Specks cleaned", sheet)
        self.assertIn("skipped_islands", json.loads(Path(run2["version"]).with_suffix(".json").read_text())["check"])
        _, st = self.env.get("/api/texture/status")
        reopened = self.open()
        self.assertEqual([v["name"] for v in reopened["versions"]], ["body_albedo_v02.png", "body_albedo_v01.png"])
        code, _ = self.env.request("GET", f"/api/texture/image?t={reopened['versions'][0]['token']}")
        self.assertEqual(code, 200)

    def test_3_failed_tile_stays_original_and_seed_check(self):
        np, Image = self.np, self.Image
        info = self.open()
        self.env.mock.fail_tiles = {"t03.png"}
        try:
            self.env.post("/api/texture/run", {"source": info["key"], "settings": self.settings, "tiles": [3, 4]})
            run = self.wait()
        finally:
            self.env.mock.fail_tiles = set()
        self.assertEqual(run["state"], "done", run)
        self.assertIn("3", run["failed"])
        self.assertIn("stayed as they were", run["message"])
        out = np.asarray(Image.open(run["version"]))
        self.assertTrue((out[..., 3] == self.arr[..., 3]).all())
        code, sc = self.env.post("/api/texture/seeds", {"source": info["key"], "settings": self.settings,
                                                        "box": [400, 300, 512], "count": 3})
        self.assertEqual(code, 200, sc)
        sc = self.wait()
        self.assertEqual((sc["state"], sc["seeds"]), ("done", [12345, 20264, 28183]))
        self.assertEqual(sorted(sc["images"]), ["crop", "seed0", "seed1", "seed2"])
        code, _ = self.env.request("GET", f"/api/texture/image?t={sc['images']['seed1']}&w=256")
        self.assertEqual(code, 200)
        code, res = self.env.request("GET", "/api/texture/image?t=../../etc/passwd")
        self.assertEqual(code, 404)

    def test_5_empty_settings_use_the_tested_defaults_and_prompts_can_be_sent_here(self):
        info = self.open()
        _, st = self.env.get("/api/texture/status")
        self.assertEqual((st["default_model"], st["default_controlnet"]),
                         ("prefect_illustrious_v8.fp16.safetensors", "noob-sdxl-controlnet-tile.fp16.safetensors"))
        code, run = self.env.post("/api/texture/run", {"source": info["key"], "settings": {"model": "", "tile": 512,
                                                                                          "overlap": 128}, "tiles": [0]})
        self.assertEqual(code, 200, run)
        run = self.wait()
        self.assertEqual((run["state"], run["params"]["model"]), ("done", "prefect_illustrious_v8.fp16.safetensors"))
        code, res = self.env.post("/api/prompt/send", {"positive": "skin texture", "target": "texture", "open": False})
        self.assertEqual(code, 200, res)
        _, inbox = self.env.get("/api/prompt/inbox")
        self.assertEqual((inbox["item"]["target"], inbox["item"]["positive"]), ("texture", "skin texture"))

    def test_4_upload_saves_where_the_gallery_sees_it_and_one_run_at_a_time(self):
        data = self.src.read_bytes()
        code, up = self.env.request("POST", "/api/upload?name=uploaded_albedo.png", raw=data,
                                    headers={"Content-Type": "application/octet-stream"})
        self.assertEqual(code, 200, up)
        code, info = self.env.post("/api/texture/open", {"upload": up["name"]})
        self.assertEqual(code, 200, info)
        self.assertTrue(info["save_folder"].replace("\\", "/").endswith("output/atelier/textures"))
        self.env.mock.step_delay = 0.02
        try:
            self.env.post("/api/texture/run", {"source": info["key"], "settings": self.settings, "tiles": [0]})
            code, res = self.env.post("/api/texture/run", {"source": info["key"], "settings": self.settings, "tiles": [0]})
            self.assertEqual((code, res.get("code")), (409, "busy"))
            run = self.wait()
        finally:
            self.env.mock.step_delay = 0.0
        self.assertEqual(run["state"], "done", run)
        self.env.app.gallery.invalidate()
        _, gal = self.env.get("/api/gallery?limit=50")
        ids = [i["id"] for i in gal.get("items") or []]
        self.assertTrue(any(i.startswith("atelier/textures/") and i.endswith("_v01.png") for i in ids), ids)
