"""Image to 3D: the graph, reading .glb files, downloads, and a run from picture to Gallery against the mock ComfyUI."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from atelier import model3d
from atelier.glb import read_glb
from atelier.model3d import FILES, MODELS, NODES, PRESETS, Model3DError, build, complete, comfy_version, normalize
from tests.helpers import Env
from tests.mock_comfy import NODES_3D, make_glb, make_png
from tests.test_integration import wait_for


def nodes(graph, kind):
    return [n["inputs"] for n in graph.values() if n["class_type"] == kind]


class GraphTest(unittest.TestCase):
    def make(self, solid=True, **body):
        return build(normalize({"image": "a.png", **body}), 7, "atelier/3d/x/a", "atelier/3d/.thumbs/a", solid=solid)

    def test_links_and_nodes(self):
        for model in MODELS:
            for background in ("remove", "alpha"):
                graph, stages = self.make(model=model, background=background)
                for n in graph.values():
                    for v in n["inputs"].values():
                        if isinstance(v, list):
                            self.assertIn(v[0], graph)
                custom = {n["class_type"] for n in graph.values()} & set(NODES_3D)
                self.assertLessEqual(custom, set(NODES))                 # support() checks every node the graph uses
                self.assertTrue(stages)
        self.assertEqual(set(NODES), set(NODES_3D))

    def test_each_model_uses_only_its_files(self):
        for model, m in MODELS.items():
            graph, _ = self.make(model=model)
            text = str(graph)
            for key, f in FILES.items():
                self.assertEqual(f.name in text, key in m["needs"], (model, key))

    def test_settings_reach_the_graph(self):
        graph, _ = self.make(detail=1536, faces=5000, texture=4096)
        self.assertEqual(nodes(graph, "DecimateMesh")[0]["target_face_count"], 5000)
        self.assertEqual(nodes(graph, "Trellis2UpsampleStage")[0]["target_resolution"], 1536)
        self.assertEqual(nodes(graph, "BakeTextureFromVoxel")[0]["texture_size"], 4096)
        self.assertTrue(all(k["seed"] == 7 for k in nodes(graph, "KSampler")))

    def test_transparent_picture_skips_background_removal(self):
        graph, _ = self.make(background="alpha")
        self.assertFalse(nodes(graph, "RemoveBackground"))
        self.assertTrue(nodes(graph, "InvertMask"))                       # LoadImage's mask is 1 where it's transparent

    def test_complete_fills_new_inputs(self):
        info = lambda n: {"input": {"required": NODES_3D.get(n, {})}}     # noqa: E731
        graph, _ = self.make()
        complete(graph, info)
        self.assertEqual(nodes(graph, "MoGeInference")[0]["refine_steps"], 2)
        self.assertEqual(nodes(graph, "RemeshMesh")[0]["sign_mode.fill"], 0.25)
        graph, _ = self.make(solid=False)
        complete(graph, info)
        remesh = nodes(graph, "RemeshMesh")[0]
        self.assertIs(remesh["sign_mode.qef"], False)                     # a value the graph sets stays
        self.assertNotIn("sign_mode.fill", remesh)

    def test_normalize(self):
        r = normalize({"image": "a.png", "faces": 3, "detail": 1300, "texture": "junk", "seed": "x"})
        self.assertEqual((r.model, r.faces, r.detail, r.texture, r.seed), ("pixal3d", model3d.MIN_FACES, 1280, 2048, -1))
        self.assertEqual(normalize({"image": "a.png", "faces": 1e12}).faces, model3d.MAX_FACES)
        for bad in ({}, {"image": " "}, {"image": "a.png", "model": "nope"}):
            with self.assertRaises(Model3DError):
                normalize(bad)
        for p in PRESETS.values():
            r = normalize({"image": "a.png", **p})
            self.assertEqual((r.detail, r.faces, r.texture), (p["detail"], p["faces"], p["texture"]))

    def test_versions(self):
        self.assertEqual(comfy_version("0.49.2"), (0, 49))
        self.assertEqual(comfy_version("v1.2"), (1, 2))
        self.assertIsNone(comfy_version("nightly"))
        self.assertLess(comfy_version("0.9.1"), model3d.MIN_COMFY)


class GlbTest(unittest.TestCase):
    def test_reads_facts(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.glb"
            graph, _ = build(normalize({"image": "cat.png"}), 11, "x/a", "x/t")
            make_glb(p, graph)
            info = read_glb(p)
            self.assertEqual((info["faces"], info["vertices"], info["texture"], info["rigged"]), (2, 4, 8, False))
            self.assertEqual((info["seed"], info["image"], info["model"]), (11, "cat.png", FILES["pixal3d"].name))

    def test_damaged_files_are_harmless(self):
        with tempfile.TemporaryDirectory() as d:
            good = Path(d) / "a.glb"
            make_glb(good, {})
            data = good.read_bytes()
            for i, bad in enumerate((b"", b"glTF", data[:40], b"PK\x03\x04" + data[4:], data[:12] + struct.pack("<I", 2**31) + data[16:],
                                     data[:20] + b"[1,2]" + data[25:])):
                p = Path(d) / f"{i}.glb"
                p.write_bytes(bad)
                self.assertIsInstance(read_glb(p), dict)
            self.assertIsInstance(read_glb(Path(d) / "gone.glb"), dict)


class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = Env()
        cls.env.wait_online()
        make_png(cls.env.comfy_root / "input" / "cat-0123456789ab.png")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def files(self, model):
        for k in MODELS[model]["needs"]:
            p = self.env.comfy_root / "models" / FILES[k].kind / FILES[k].name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(struct.pack("<Q", 2) + b"{}")
        self.env.post("/api/models/refresh")

    def make(self, **body):
        st, r = self.env.post("/api/model3d/generate", {"image": "cat-0123456789ab.png", **body})
        self.assertEqual(st, 200, r)
        job = r["job"]["id"]

        def done():
            j = next((x for x in self.env.get("/api/jobs")[1]["jobs"] if x["id"] == job), None)
            return j if j and j["state"] in ("done", "error") else None
        self.assertEqual(wait_for(done, 20)["state"], "done")
        return r, wait_for(lambda: next((x for x in self.env.get("/api/gallery?type=model")[1]["items"] if x["seed"] == r["seed"] and x["thumb"]), None))

    def test_1_setup_lists_and_downloads_only_what_is_missing(self):
        st, s = self.env.get("/api/model3d/status")
        self.assertTrue(s["support"]["ok"], s)
        self.assertFalse(s["models"]["pixal3d"]["ready"])
        self.assertEqual({f["file"] for f in s["models"]["trellis2"]["missing"]}, {FILES[k].name for k in MODELS["trellis2"]["needs"]})
        st, r = self.env.post("/api/model3d/generate", {"image": "cat-0123456789ab.png"})
        self.assertEqual((st, r["code"]), (409, "setup"))
        self.files("trellis2")
        queued = []

        class Fake:
            def public(self):
                return {}
        with mock.patch.object(self.env.app.downloads, "enqueue_url", lambda url, **kw: queued.append((url, kw)) or Fake()):
            st, r = self.env.post("/api/model3d/download", {"model": "pixal3d"})
        self.assertEqual(st, 200, r)
        self.assertEqual({kw["filename"] for _, kw in queued}, {FILES["pixal3d"].name, FILES["moge"].name})
        self.assertTrue(all(url.startswith("https://huggingface.co/Comfy-Org/") and kw["expected_size"] > 0 for url, kw in queued))
        # with a checksum a half-finished file is continued after a restart; force: a renamed copy can't be loaded
        self.assertTrue(all(len(kw["expected_sha256"]) == 64 and kw["force"] for _, kw in queued))
        self.assertEqual(self.env.post("/api/model3d/download", {"model": "x"})[0], 400)

    def test_2_picture_to_gallery_and_delete(self):
        self.files("trellis2")
        self.files("pixal3d")
        r, item = self.make(faces=5000, name="My cat!.png")
        self.assertEqual((item["kind"], item["faces"], item["thumb"]), ("model", 2, True))
        self.assertRegex(item["id"], r"^atelier/3d/\d{4}-\d\d-\d\d/My_cat_\d+_\.glb$")
        q = "?id=" + item["id"]
        self.assertEqual(self.env.get("/api/gallery/file" + q)[1][:4], b"glTF")
        self.assertEqual(self.env.get("/api/gallery/thumb" + q + "&w=256")[0], 200)
        d = self.env.get("/api/gallery/details" + q)[1]
        self.assertEqual((d["model3d"]["request"]["faces"], d["model3d"]["request"]["seed"]), (5000, r["seed"]))
        # pictures and models stay apart: other pages ask for images, and image tools refuse a model
        self.assertFalse([x for x in self.env.get("/api/gallery")[1]["items"] if x["kind"] != "image" or "3d" in x["id"]])
        self.assertIn(item["id"], [x["id"] for x in self.env.get("/api/gallery?type=all")[1]["items"]])
        self.assertGreaterEqual(self.env.post("/api/gallery/source", {"id": item["id"]})[0], 400)
        self.assertFalse(list((self.env.comfy_root / "output" / "atelier" / "3d" / ".thumbs").glob("*.png")))
        thumb = self.env.app.model3d._thumb_path(item["id"])
        self.assertTrue(thumb.is_file())
        with mock.patch("atelier.winutil.recycle", lambda paths, fallback_dir=None: [p for p in paths if not p.unlink()]):
            st, gone = self.env.post("/api/gallery/delete", {"ids": [item["id"]]})
        self.assertEqual(gone["removed"], [item["id"]])
        self.assertFalse(thumb.exists())
        self.assertEqual(self.env.app.model3d.details(item["id"]), {})

    def test_3_uploads_lose_their_hash_and_both_models_run(self):
        self.files("trellis2")
        _, item = self.make(model="trellis2", background="alpha")
        self.assertRegex(item["name"], r"^cat_\d+_\.glb$")

    def test_4_blender(self):
        self.files("pixal3d")
        _, item = self.make()
        with mock.patch.object(self.env.app.materials, "find_blender", lambda: None):
            st, r = self.env.post("/api/model3d/blender", {"id": item["id"]})
            self.assertEqual((st, r["code"]), (409, "setup"))
        with mock.patch.object(self.env.app.materials, "find_blender", lambda: "blender.exe"), \
                mock.patch("atelier.model3d.subprocess.Popen") as popen:
            self.assertEqual(self.env.post("/api/model3d/blender", {"id": item["id"]})[0], 200)
            args = popen.call_args[0][0]
            self.assertEqual(args[0], "blender.exe")
            self.assertTrue(Path(args[2]).is_file() and args[-1].endswith(".glb"))
        for bad in ("../../secret.glb", "nope.glb", "", "atelier"):
            self.assertEqual(self.env.post("/api/model3d/blender", {"id": bad})[0], 404)

    def test_5_old_comfyui_is_explained(self):
        monitor = self.env.app.monitor
        real = monitor.status
        with mock.patch.object(monitor, "status", lambda: {**real(), "version": "0.33.1"}):
            s = self.env.get("/api/model3d/status")[1]["support"]
            self.assertFalse(s["ok"])
            self.assertIn("0.33.1", s["message"])
            st, r = self.env.post("/api/model3d/generate", {"image": "cat-0123456789ab.png"})
            self.assertEqual((st, r["code"]), (400, "comfy_old"))
        with mock.patch.object(monitor, "has_nodes", lambda names: {n: n != "SaveGLB" for n in names}):
            s = self.env.get("/api/model3d/status")[1]["support"]
            self.assertFalse(s["ok"])
            self.assertIn("SaveGLB", s["message"])


if __name__ == "__main__":
    unittest.main()
