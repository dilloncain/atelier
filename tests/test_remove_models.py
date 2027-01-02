"""Removing the models Atelier downloaded: what goes, what other features keep, and files that are in use."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from atelier import engines, materials, model3d, video, winutil
from atelier.models import recommended
from tests.helpers import Env, write_safetensors

URL = "/api/models/atelier/delete"


def fake_recycle(paths, fallback_dir=None):
    """The real thing would put test files in the Recycle Bin of whoever runs the tests."""
    gone = [Path(p) for p in paths if Path(p).exists()]
    for p in gone:
        p.unlink()
    return gone


class RemoveModelsTest(unittest.TestCase):
    def setUp(self):
        self.env = Env()
        self.addCleanup(self.env.close)
        self.env.wait_online()
        patcher = mock.patch.object(winutil, "recycle", side_effect=fake_recycle)
        self.recycle = patcher.start()
        self.addCleanup(patcher.stop)
        self.models = self.env.comfy_root / "models"

    def put(self, files, *keys, tensors=None):
        for k in keys:
            write_safetensors(self.models / files[k].kind / files[k].name, tensors or {"x": ("F16", [1])})
        self.env.app.library.invalidate()

    def here(self, files, key):
        return (self.models / files[key].kind / files[key].name).exists()

    def plan(self, *groups):
        code, res = self.env.post(URL, {"groups": list(groups), "dry_run": True})
        self.assertEqual(code, 200, res)
        return {f["file"] for f in res["remove"]}, {f["file"]: f["needed_by"] for f in res["keep"]}

    def test_shared_files_stay_until_the_last_feature_goes(self):
        F = model3d.FILES
        self.put(F, *F)
        remove, keep = self.plan("model3d:pixal3d")
        self.assertEqual(remove, {F["pixal3d"].name, F["moge"].name})
        self.assertEqual(keep[F["dino"].name], ["Image to 3D: TRELLIS.2"])
        self.assertTrue(self.here(F, "pixal3d"))                       # a dry run removes nothing
        code, res = self.env.post(URL, {"groups": ["model3d:pixal3d"]})
        self.assertEqual((code, res["files"], res["errors"]), (200, 2, []))
        self.assertFalse(self.here(F, "pixal3d"))
        self.assertTrue(all(self.here(F, k) for k in model3d.MODELS["trellis2"]["needs"]))
        code, res = self.env.post(URL, {"groups": ["model3d:trellis2"]})
        self.assertEqual(code, 200, res)
        self.assertFalse(any(self.here(F, k) for k in F))

    def test_features_that_are_not_set_up_keep_nothing(self):
        F = video.FILES
        self.put(F, "ti2v5b", "vae22", "umt5")
        remove, keep = self.plan("video:wan22_5b:t2v+i2v")
        self.assertEqual((remove, keep), ({F[k].name for k in ("ti2v5b", "vae22", "umt5")}, {}))
        self.put(engines.FILES, "anim_unet")                           # Wan-Animate shares the text encoder
        remove, keep = self.plan("video:wan22_5b:t2v+i2v")
        self.assertEqual(keep, {F["umt5"].name: ["Studio: Wan-Animate-2"]})

    def test_own_wan_models_keep_the_helpers(self):
        F = video.FILES
        self.put(F, "ti2v5b", "vae22", "umt5")
        with mock.patch.object(self.env.app.video, "custom_choices", return_value={"models": [{"file": "MyMerge.safetensors"}]}):
            remove, keep = self.plan("video:wan22_5b:t2v+i2v")
        self.assertEqual(remove, {F["ti2v5b"].name})
        self.assertEqual(set(keep), {F["vae22"].name, F["umt5"].name})
        ours = [{"file": F["ti2v5b"].name}, {"file": engines.FILES["anim_unet"].name}]
        with mock.patch.object(self.env.app.video, "custom_choices", return_value={"models": ours}):
            self.assertFalse(self.plan("video:wan22_5b:t2v+i2v")[1])    # Atelier's own Wan files aren't "yours"

    def test_every_download_is_listed(self):
        listed = {f["file"] for g in recommended.groups(self.env.app) for f in g["files"]}
        for files in (video.FILES, model3d.FILES, engines.FILES, materials.FILES):
            self.assertLessEqual({f.name for f in files.values()}, listed)

    def test_only_known_groups(self):
        code, res = self.env.post(URL, {"groups": ["../../x"]})
        self.assertEqual((code, res["files"]), (200, 0))
        self.recycle.assert_not_called()

    def test_waits_for_work_and_downloads(self):
        F = model3d.FILES
        self.put(F, "pixal3d")
        with mock.patch.object(self.env.app.jobs, "active", return_value=[object()]):
            self.assertEqual(self.env.post(URL, {"groups": ["model3d:pixal3d"]})[0], 409)
        with mock.patch.object(self.env.app.downloads, "list", return_value=[{"filename": F["pixal3d"].name, "state": "downloading"}]):
            self.assertEqual(self.env.post(URL, {"groups": ["model3d:pixal3d"]})[0], 409)
        self.assertTrue(self.here(F, "pixal3d"))

    def test_unloads_first_and_tries_again(self):
        F = model3d.FILES
        self.put(F, "pixal3d")
        calls = []

        def locked_once(paths, fallback_dir=None):
            calls.append(1)
            if len(calls) == 1:
                raise OSError("in use")
            return fake_recycle(paths)
        self.recycle.side_effect = locked_once
        with mock.patch.object(self.env.app.comfy, "free") as free:
            code, res = self.env.post(URL, {"groups": ["model3d:pixal3d"]})
        free.assert_called_once()
        self.assertEqual((code, res["files"], len(calls)), (200, 1, 2))

    def test_a_file_that_stays_is_an_error(self):
        self.put(model3d.FILES, "pixal3d")
        self.recycle.side_effect = lambda paths, fallback_dir=None: []
        with mock.patch.object(recommended, "RELEASE_WAIT", 0):
            code, res = self.env.post(URL, {"groups": ["model3d:pixal3d"]})
        self.assertEqual(code, 400)
        self.assertIn("in use", res["error"])


@unittest.skipUnless(os.name == "nt", "Windows file locks")
class LockedFileTest(unittest.TestCase):
    def test_a_locked_file_is_never_copied(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, trash = Path(tmp) / "atelier-locked-test.safetensors", Path(tmp) / ".trash"
            p.write_bytes(b"x" * 1000)
            with open(p, "rb"), self.assertRaises(OSError):
                winutil.recycle([p], trash)
            self.assertTrue(p.exists())
            self.assertFalse(trash.exists())


if __name__ == "__main__":
    unittest.main()
