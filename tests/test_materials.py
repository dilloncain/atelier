"""Materials page: graph builders and the Unity/Blender files (no ComfyUI or models needed)."""

from __future__ import annotations

import unittest

from atelier import materials as M


def classes(graph: dict) -> list[str]:
    return [n["class_type"] for n in graph.values()]


class TatamiGraphTests(unittest.TestCase):
    def test_all_maps_share_one_model_and_save_each_map(self):
        g, _ = M.build_tatami(image="a.png", maps=list(M.MAPS), tile=True, prefix="atelier/materials_raw/x")
        c = classes(g)
        self.assertEqual(c.count("UNETLoader"), 1)
        self.assertEqual(c.count("LoraLoaderModelOnly"), len(M.MAPS))
        self.assertEqual(c.count("SaveImageAdvanced"), len(M.MAPS))
        self.assertIn("SeamlessTiling", c)
        self.assertIn("SeamlessTilingVAE", c)
        # three Marigold tasks: albedo, depth, normals -> one VAE each
        self.assertEqual(c.count("VAELoader"), 3)
        prefixes = sorted(n["inputs"]["filename_prefix"] for n in g.values() if n["class_type"] == "SaveImageAdvanced")
        self.assertEqual(prefixes, sorted(f"atelier/materials_raw/x/{m}" for m in M.MAPS))

    def test_no_tiling_and_subset(self):
        g, _ = M.build_tatami(image="a.png", maps=["normal"], tile=False, prefix="p")
        c = classes(g)
        self.assertNotIn("SeamlessTiling", c)
        self.assertEqual(c.count("LoraLoaderModelOnly"), 1)
        self.assertEqual(c.count("VAELoader"), 1)

    def test_texture_and_heal_graphs(self):
        g, _ = M.build_texture(prompt="moss", size=2048, seed=1, count=2, tile=True, prefix="p")
        self.assertIn("SeamlessTiling", classes(g))
        g, _ = M.build_heal(image="a.png", mask="m.png", prompt=M.HEAL_PROMPT, seed=1, denoise=0.6, prefix="p")
        self.assertIn("SetLatentNoiseMask", classes(g))
        self.assertIn("ImageOffset", classes(g))


class UnityFileTests(unittest.TestCase):
    def test_size(self):
        self.assertEqual(M._unity_size(2000), 2048)
        self.assertEqual(M._unity_size(2048), 2048)
        self.assertEqual(M._unity_size(10), 32)
        self.assertEqual(M._unity_size(99999), 8192)

    def test_meta_flags(self):
        n = M.unity_texture_meta("a" * 32, normal=True)
        self.assertIn("textureType: 1", n)
        self.assertIn("sRGBTexture: 0", n)
        d = M.unity_texture_meta("a" * 32, srgb=False)
        self.assertIn("textureType: 0", d)
        self.assertIn("sRGBTexture: 0", d)

    def test_standard_material(self):
        g = {k: M.new_guid(k) for k in ("albedo", "normal", "metallic_smoothness", "occlusion", "height")}
        mat = M.unity_material("m", "unity", g)
        self.assertIn("guid: 0000000000000000f000000000000000", mat)
        for kw in ("_NORMALMAP", "_METALLICGLOSSMAP", "_PARALLAXMAP"):
            self.assertIn(kw, mat)
        self.assertIn(f"guid: {g['normal']}", mat)
        urp = M.unity_material("m", "urp", g)
        self.assertIn("933532a4fcc9baf4fa0491de14d08ed7", urp)
        self.assertIn("_BaseMap", urp)

    def test_blender_script_compiles(self):
        src = M.blender_script("m", {"basecolor": "m_basecolor.png", "normal_gl": "m_normal_gl.png"})
        compile(src, "make_blender_material.py", "exec")


if __name__ == "__main__":
    unittest.main()
