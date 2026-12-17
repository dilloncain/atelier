"""Studio graphs, timing maths and the cloud request shapes (no ComfyUI needed)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from atelier import cloud, engines


def links_ok(graph: dict) -> list[str]:
    bad = []
    for nid, node in graph.items():
        for k, v in node["inputs"].items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in graph:
                bad.append(f"{nid}.{k} -> {v[0]}")
    return bad


def by_class(graph: dict, cls: str) -> list[dict]:
    return [n for n in graph.values() if n["class_type"] == cls]


class EngineGraphs(unittest.TestCase):
    common = dict(prompt="Aoi runs", negative="", seed=7, prefix="atelier/studio/x")

    def test_ltx_two_stage_and_draft(self):
        full, stages = engines.build_ltx(width=1280, height=704, seconds=5, first="a.png", **self.common)
        self.assertEqual(links_ok(full), [])
        self.assertEqual(len(by_class(full, "SamplerCustomAdvanced")), 2)
        self.assertEqual(by_class(full, "EmptyLTXVLatentVideo")[0]["inputs"]["width"], 640)
        self.assertEqual(by_class(full, "EmptyLTXVLatentVideo")[0]["inputs"]["length"], 121)
        draft, _ = engines.build_ltx(width=1280, height=704, seconds=5, first="a.png", draft=True, **self.common)
        self.assertEqual(len(by_class(draft, "SamplerCustomAdvanced")), 1)
        self.assertFalse(by_class(draft, "LTXVLatentUpsampler"))
        # the draft's first pass is the finished take's first pass: same seed, size and sigmas
        self.assertEqual(by_class(draft, "RandomNoise")[0]["inputs"], by_class(full, "RandomNoise")[0]["inputs"])
        self.assertEqual([s.label for s in stages], ["Filming a draft", "Adding full-size detail", "Decoding"])

    def test_ltx_keyframes(self):
        g, _ = engines.build_ltx(width=1280, height=704, seconds=4, first="a.png", last="b.png", **self.common)
        self.assertEqual(links_ok(g), [])
        guides = by_class(g, "LTXVAddGuide")
        self.assertEqual([x["inputs"]["frame_idx"] for x in guides], [0, -1])
        self.assertEqual(len(by_class(g, "LTXVCropGuides")), 1)

    def test_talk_windows_cover_the_audio(self):
        for total in (20, 60, 81, 82, 225, 250, 1500):
            w = engines.talk_windows(total)
            covered = w[0] + sum(n - engines.TALK_MOTION for n in w[1:])
            self.assertGreaterEqual(covered, total)
            self.assertLess(covered - total, 17)
            self.assertTrue(all(n <= engines.TALK_WINDOW and (n - 1) % 4 == 0 for n in w))
        g, stages = engines.build_talk(prompt="p", image="a.png", audio="a.mp3", audio_seconds=9, width=832, height=480,
                                       seed=1, prefix="x")
        self.assertEqual(links_ok(g), [])
        self.assertEqual(len(by_class(g, "WanInfiniteTalkToVideo")), 3)
        self.assertEqual(len(stages), 3)

    def test_other_engines_link_up(self):
        for g, _ in (
            engines.build_animate(prompt="p", motion="", negative="", reference="a.png", driving="v.mp4", width=832,
                                  height=480, frames=161, seed=1, prefix="x"),
            engines.build_music(tags="j-rock", lyrics="", seconds=30, seed=1, prefix="x"),
            engines.build_upscale(video="v.mp4 [output]", scale=2, seed=1, prefix="x"),
            engines.build_keyframe(instruction="i", references=["a.png", "b.png"], width=1280, height=720, seed=1,
                                   prefix="x"),
        ):
            self.assertEqual(links_ok(g), [])
        anim, _ = engines.build_animate(prompt="p", motion="", negative="", reference="a.png", driving="v.mp4",
                                        width=832, height=480, frames=161, seed=1, prefix="x")
        self.assertTrue(by_class(anim, "ContextWindowsManual"))     # long clips use sliding windows
        key, _ = engines.build_keyframe(instruction="i", references=["a.png", "b.png"], width=1280, height=720,
                                        seed=1, prefix="x")
        self.assertEqual(len(by_class(key, "ReferenceLatent")), 4)   # each reference on positive and negative

    def test_every_engine_file_is_known(self):
        for e in engines.ENGINES.values():
            for k in e.files:
                self.assertIn(k, engines.FILES)
                self.assertTrue(engines.FILES[k].url.startswith("https://huggingface.co/"))


class Cloud(unittest.TestCase):
    def test_estimate(self):
        self.assertEqual(cloud.estimate("seedance25", "480p", 5), 1.1)
        self.assertEqual(cloud.estimate("kling4", "1080p", 2), round(0.235 * 3, 2))   # minimum length

    def test_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            img = Path(d) / "a.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\nxx")
            ep, body = cloud.build_input("seedance25", prompt="p", seconds=6, resolution="720p", first=img, last=None,
                                         references=[], audio=True, seed=None)
            self.assertEqual(ep, "bytedance/seedance-2.5/image-to-video")
            self.assertTrue(body["image_url"].startswith("data:image/png;base64,"))
            self.assertEqual(body["duration"], "6")
            ep, body = cloud.build_input("seedance25", prompt="p", seconds=6, resolution="480p", first=None, last=None,
                                         references=[img, img], audio=False, seed=3)
            self.assertEqual(ep, "bytedance/seedance-2.5/reference-to-video")
            self.assertEqual(len(body["image_urls"]), 2)
            ep, body = cloud.build_input("kling4", prompt="p", seconds=40, resolution="4k", first=img, last=img,
                                         references=[], audio=True, seed=None)
            self.assertEqual((body["duration"], body["resolution"]), (15, "720p"))
            self.assertIn("end_image_url", body)
            with self.assertRaises(cloud.CloudError):
                cloud.build_input("kling4", prompt="p", seconds=5, resolution="720p", first=None, last=None,
                                  references=[img], audio=True, seed=None)


if __name__ == "__main__":
    unittest.main()
