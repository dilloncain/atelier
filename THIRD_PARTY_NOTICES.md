# Third-party notices

Atelier itself is MIT-licensed (see `LICENSE`). It bundles a few small third-party pieces, and it downloads or works with other software that keeps its own license.

## Bundled with Atelier

| Component | Where | License |
|---|---|---|
| Lucide icons | `web/js/icon-data.js` | ISC, Copyright (c) Lucide Contributors. https://lucide.dev/license |
| Zen Kaku Gothic New font | `web/fonts/` | SIL Open Font License 1.1, Copyright 2022 The Zen Project Authors |
| Shippori Mincho font | `web/fonts/` | SIL Open Font License 1.1, Copyright the Shippori Mincho Project Authors |

The full font license text is in `web/fonts/LICENSES.txt`.

`atelier/comfy/patches/*.patch` contains a few lines of ComfyUI source as diff context. It patches ComfyUI (GPL-3.0) and is provided under GPL-3.0.

ISC License (Lucide):

> Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted, provided that the above copyright notice and this permission notice appear in all copies. THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

## Not bundled: used or downloaded separately

Atelier doesn't include any of these. It talks to them, or downloads them only when you choose to. Each keeps its own license:

- **ComfyUI** (GPL-3.0). Atelier controls it over its local HTTP API. Setup can download the official portable build from ComfyUI's GitHub releases.
- **Krita AI Diffusion nodes** (GPL-3.0). Setup can install them into ComfyUI.
- **WD EVA02-Large Tagger v3** by SmilingWolf (Apache-2.0), downloaded from Hugging Face for "Image to prompt".
- **timm** (Apache-2.0) and **PyTorch** (BSD-style), installed into ComfyUI's Python for the tagger.
- **Qwen3.5 models** (Apache-2.0), Comfy-Org repacks downloaded from Hugging Face.
- **Wan 2.2 and Wan 2.1 video models** (Apache-2.0) by Alibaba's Wan team, Comfy-Org repacks downloaded from Hugging Face, and the **LightX2V** 4-step LoRAs (Apache-2.0).
- **AnimeGen T2V and AnimeGen I2V** (Apache-2.0, copyright 2026 AIdeaLab, Inc.), downloaded from Hugging Face (aidealab/AnimeGen-T2V, aidealab/AnimeGen-I2V) when you set up Wan 2.2 14B Anime.
- **Wan 2.2 14B GGUF conversions** by QuantStack (Apache-2.0, as the original weights), downloaded from Hugging Face (QuantStack/Wan2.2-T2V-A14B-GGUF, QuantStack/Wan2.2-I2V-A14B-GGUF) when you set up Wan 2.2 14B (smaller).
- **ComfyUI-GGUF** by city96 (Apache-2.0), downloaded from GitHub into ComfyUI's `custom_nodes` folder only when you press *Install GGUF support*, together with the `gguf` Python package (MIT). Atelier doesn't include its code.
- **RIFE** frame interpolation model (MIT, hzwer/Practical-RIFE), the Comfy-Org repack downloaded from Hugging Face (Comfy-Org/frame_interpolation) when you turn on Smoother motion.
- **The Texture page's island pass** (`atelier/texture.py`, `atelier/tools/textureworker.py`) is a port of Sildar's `island_pass.py`, written for and contributed to Atelier. It uses numpy, Pillow and SciPy (BSD-style and HPND licenses) from ComfyUI's own Python; Atelier doesn't bundle them.
- **Tile ControlNets** such as `noob-sdxl-controlnet-tile` and checkpoints such as Prefect Illustrious are downloaded by you; each keeps its creator's license.
- **Comfy Tatami** (Apache-2.0) by Comfy-Org: the five material LoRAs, Marigold V2 conditionings and VAEs, and the int8 Qwen-Image-Edit-2509 repack, downloaded from Hugging Face (Comfy-Org/Comfy-Tatami) when you set up the Materials page. Built on **Qwen-Image-Edit-2509** (Apache-2.0, Alibaba Qwen team) and **Marigold** (Apache-2.0, PRS-ETH).
- **Pixal3D** (MIT, TencentARC), **TRELLIS.2** (MIT, Microsoft), **MoGe-2** (MIT, Microsoft) and **BiRefNet** (MIT, Peng Zheng and co-authors), the Comfy-Org repacks downloaded from Hugging Face (Comfy-Org/Pixal3D, Comfy-Org/TRELLIS.2, Comfy-Org/MoGe, Comfy-Org/BiRefNet) when you set up the Image to 3D page.
- **DINOv3** (Meta), the picture encoder both 3D models use, downloaded in the same step. It is under the DINOv3 License: https://ai.meta.com/resources/models-and-libraries/dinov3-license/. The same file contains the **NAF** upsampler (Apache-2.0, valeo.ai). Built with DINOv3.
- **Z-Image Turbo** (Apache-2.0, Tongyi-MAI), the Comfy-Org repack downloaded from Hugging Face (Comfy-Org/z_image_turbo) for the Materials page's textures from a prompt.
- **Hex tiling** in the Atelier/Anti-Tiling Standard shader, the 3D preview and the Blender script follows the method in Morten S. Mikkelsen, "Practical Real-Time Hex-Tiling", JCGT 11(2), 2022; Atelier's code is its own.
- **Poiyomi Toon** (Poiyomi, MIT) and **lilToon** (lilxyzw, MIT) are not included: Atelier writes materials that reference their shaders by GUID, for projects that already have them.
- **Models from Civitai or Hugging Face.** Each model has its own license and usage terms, set by its creator. You're responsible for following them.
