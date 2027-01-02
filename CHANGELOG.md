# Changelog

## 1.14.0 — 2027-01-02

From Sildar's requests: remove models you don't use, and quit from the status menu.

### New
- **Uninstall models**: a button on the Image to 3D, Video, Materials and Image to prompt pages, on each ready engine in the Studio, and under *Atelier's downloads* in the Library. It shows the files and their size before anything happens, and keeps files that another feature on your PC, or a Wan model of your own, still needs. Files go to the Recycle Bin; empty it to get the disk space back.
- *Atelier's downloads* also lists the Studio's and Materials' models.
- **Quit Atelier** in the ComfyUI status menu at the top right.

### Fixed
- Removing a model that ComfyUI still had loaded failed, and could leave a second full copy of it in `models\.trash`. Atelier now unloads the models first, and never copies a file that is in use. If you removed models before, look in `ComfyUI\models\.trash` for copies you can delete.

## 1.13.0 — 2026-12-31

Pictures to 3D models, from Sildar's request.

### New
- **Image to 3D** (the *3D* page): turns one picture into a textured `.glb` model with Pixal3D or TRELLIS.2, on your own GPU. One-click downloads, quality presets from 20,000 to 700,000 triangles, a 3D viewer, **Open in Blender**, and **Image to 3D** on pictures in the Gallery and in Create. Needs ComfyUI 0.34 or newer.
  - Models have no skeleton, and sides the picture doesn't show are guessed. Faces are softer than in the picture, and fingers often merge.
  - The first download is about 10 GB. It is checked against its published checksum and continues where it stopped, also after Atelier was closed.
  - Tested on an RTX 5090 only. Cards with 8 GB are untested; start with *Light*.
- The Gallery shows `.glb` models from ComfyUI's output folder, with a filter for images or 3D models.

## 1.12.1 — 2026-12-31

From Sildar's feedback: batches that got stuck, previews that didn't refresh, and an audit of the whole app.

### Fixed
- **Stopping a batch one image at a time** no longer leaves images generating, counted as "in queue" or stuck on "running". Atelier now checks ComfyUI's real queue when you press Stop and every few seconds while anything is waiting, and it recovers by itself if the connection to ComfyUI drops.
- **Deleting images in Explorer** updates Create, the Gallery and the video list by themselves. A cancelled image no longer leaves its preview behind.
- Compare grid: every cell is checked before anything is queued, and a grid that is stopped shows which cells won't come.
- Studio: text typed just before leaving a page, filming or an update from ComfyUI is no longer lost, and the cursor stays put. Cancelling a cloud take, music or an upscale isn't shown as an error.
- Texture: Cancel works while the tiles are still being cut, and a pass that fails to start no longer leaves tiles queued.
- Downloads: an unexpected error can't stop later downloads from starting, Cancel works while waiting to retry, a finished but unchecked file is kept after a restart, and two files with the same name no longer mix.
- Settings and keys: a file locked for a moment (antivirus, OneDrive) is read again instead of being set aside as damaged.
- Prompts: a missing wildcard no longer stops the ones after it, and `{5$$a|b}` with too few options works.
- Library: opens while a file is being identified, quick filter changes don't mix search results, and a rename can change only capitals.
- Buttons in Settings, Video and Image to prompt can be pressed again after an error, without reloading.
- Image to prompt stops waiting when its job is removed from ComfyUI's queue.

## 1.12.0 — 2026-12-27

From Sildar's feedback.

### New
- **Restore previous version** in Settings → Updates: puts back the files the last update replaced, removes the ones it added, and restarts Atelier. Your data stays. Automatic updates change to *Tell me*, so the version you left isn't installed again straight away.

### Changed
- The updater cleans up after itself: once an update has worked, only the two newest downloads and the two newest backups stay in `data\updates`. A file that is in use is left for next time.

## 1.11.0 — 2026-12-17

Materials that look lived in, and that don't show their repeat. Plus Poiyomi and lilToon for VRChat avatars.

### New
- **Realism** panel on the Materials page:
  - **Wear and grime**, baked into the maps and still seamless: dirt in the crevices (from the height and AO), worn and chipped edges, big stains, and moss in patches. Dirt colour, patch size and a new random pattern with one click. A `grime` mask is exported too.
  - **Hide the repeat** in Unity and Blender. *Hex tiling* (Mikkelsen 2022: random turned and shifted hexagons, blended) for ground, rock, grass and plaster; *macro variation* (soft light and dark areas and a large blurred copy) for bricks, tiles, planks and cobbles, whose joints hex tiling would cut. *Auto* picks by the name. Unity gets `<name>_antitile.mat` with the new **Atelier/Anti-Tiling Standard** shader (Built-in pipeline), which can also darken walls near the ground (world height). The Blender script builds the same hex tiling and macro variation in nodes.
  - **Variations**: Z-Image Turbo repaints the texture 1–4 times (still seamless) and Tatami makes each one a material. The first one is mixed into the anti-tiling material in big patches; pick another under *Mix in Unity with*.
- **Poiyomi Toon** and **lilToon** exports for VRChat avatars: a ready `.mat` for each with the maps in their slots. Poiyomi: normal, Reflections & Specular with the packed map (R metallic, G smoothness, B reflection mask, A specular mask), AO in Light Data's AO Maps, and Poiyomi's own Hextile stochastic sampling on tiling materials. lilToon: normal, reflection with smoothness and metallic maps, AO in the shadow's AO map. Checked against Poiyomi 10 and lilToon 1.x.
- The 3D preview shows the anti-tiling (Plain, Macro, Hex) and repeats up to 12 times.

### Fixed
- *Copy into Unity project* puts each Unity flavour (URP, HDRP, Poiyomi, lilToon) in its own subfolder, so same-named textures no longer overwrite each other's import settings.

## 1.10.0 — 2026-12-16

The **Materials** page: PBR materials for Unity, Blender, Unreal and glTF, with Comfy Tatami.

### New
- **Materials** page (after Texture). Give it one flat picture (a photo, a generated texture, or a UV atlas) and **Comfy Tatami** (Comfy-Org, Apache-2.0: five LoRAs on Qwen-Image-Edit-2509 with Marigold V2) makes its **base colour** (lighting and shadows removed), **normal**, **height**, **roughness** and **ambient occlusion**, in one ComfyUI job, at up to 4096 px (2048 is what it was trained at).
- **From a prompt**: Z-Image Turbo paints a seamless tiling texture (stone, wood, leather, fabric, metal…), up to four variations at once, and can go straight on to the material.
- **Tiling**: Atelier measures whether the picture tiles (a seam score), shows it repeated 3 × 3, and *Make it tile* heals the seams with an inpaint across the wrap-around edges. Tatami runs with ComfyUI's seamless tiling so the maps tile too.
- **Avatar and model atlases**: a picture with transparent parts is treated as a UV atlas. No tiling, the size is kept, the islands are padded so mipmaps don't bleed, alpha is kept on the base colour, and the normal is flat outside the islands. The Texture page's Maps tab and the Gallery have *Open in Materials* / *Make a material*.
- **3D preview**: a WebGL PBR viewer (sphere, cube or floor) with parallax from the height map, a movable light, tiling 1–8 ×, and each map on its own.
- **Adjust without re-running the AI**: normal strength, height and roughness contrast, AO strength, base colour saturation and brightness, or the original picture's colours as the base colour.
- **Metalness** (Tatami makes none): none, all metal, or **pick the metal parts** by clicking their colour (or load a painted mask, white = metal).
- **Exports** for **Unity Built-in** (Standard `.mat` with textures wired, `.meta` import settings: normal map type, sRGB off for data maps, metallic-smoothness packed), **URP** (Lit `.mat`), **HDRP** (mask map), **Unreal** (ORM, DirectX normal), **Blender** (a script that builds the Principled BSDF material, plus OpenGL normal) and **glTF** (ORM). 16-bit height. *Copy into Unity project*, *Open in Blender* (a preview scene), a README and `material.json` with every setting.
- **Engines** panel with one-click downloads: Tatami (about 30 GB) and Z-Image Turbo (about 21 GB, shared with Create).

### Changed
- Needs ComfyUI 0.49 or newer for the Tatami nodes (`SeamlessTiling`, `MarigoldV2PostProcess`, `SaveImageAdvanced`); this PC is on 0.49.2.
- Settings has a Materials folder (default `<ComfyUI>\output\atelier\materials`).
- The Gallery skips Atelier's material working folders.

## 1.9.0 — 2026-12-15

The **Studio**: make anime episodes shot by shot, on your own GPU.

### New
- **Studio** page (between Video and Texture). An episode is a list of shots with a shared style, shape (16:9, 9:16, 1:1, 4:3) and music. Drag shots to reorder; duplicate one to try a variation.
- **Characters**: a name, a look that goes into every shot they're in, reference pictures (a turnaround sheet works best), an optional Wan LoRA with its trigger words, and an optional voice clip.
- **Reference slots on each shot**: characters, up to six props, a place, a first and a last frame, a driving video and a voice clip. *Compose first frame from references* puts them into one picture with FLUX.2 Klein 4B. *Start from the end of the previous shot* uses the last frame of the shot before, for continuous cuts.
- **Five ways to film a shot**, each a take you can keep or throw away:
  - **LTX-2.5** (Lightricks): video *with sound*, voices included. Write a line of dialogue and who says it. From text, a first frame, or first and last key frames, up to 20 s. *Film a draft* renders at half size in about a third of the time; *Finish* films the draft you like again at full size with the same seed.
  - **Wan anime**: Wan 2.2 14B AnimeGen from the Video page, with the characters' LoRAs.
  - **From your video**: Wan-Animate-2 makes your character act out a clip you filmed (re-timed to 16 fps, up to 20 s), keeping its sound.
  - **Lip sync**: InfiniteTalk makes a picture speak a voice clip of any length (up to 60 s per shot).
  - **Cloud** (optional): Seedance 2.5 or Kling 4.0 through your own fal.ai key, saved in Settings. Atelier shows the price and asks before every request.
- **Takes**: choose one per shot, trim it (or set in and out at the player's playhead), set its volume, upscale it 2× with SeedVR2, reuse its seed, or grab its last frame.
- **Timeline**: the chosen takes to scale, a music lane, *Play episode* (a preview with the trims and music) and **Export**: the shots joined at the episode's size with their sound, the music mixed under them (fades, and lowered while shots have sound of their own), as one H.264/AAC MP4. *Export and upscale* then runs SeedVR2 over the whole episode.
- **Compose music** with ACE-Step 1.5: style tags, optional lyrics, length and tempo. Or drop in your own track.
- **Engines** panel: what each engine does, its licence, and a one-click download of only the files you're missing. LTX-2.5 is gated: accept its licence on Hugging Face and add a token in Settings first.

### Changed
- Jobs now collect audio outputs from ComfyUI (ACE-Step saves MP3s).
- New Library kinds: latent upscalers and audio encoders.
- Settings has a third key, fal.ai, for the Studio's cloud option.

## 1.8.1 — 2026-12-11

From Sildar's feedback.

### Fixed
- **SDXL LoRAs marked "SD 1.5" by mistake.** LoRAs without base-model information in the file (many sliders made with ai-toolkit or LECO) use the same internal names as SD 1.5 ones, and Atelier went by the names. It now reads the type from the file's cross-attention size (768 = SD 1.5, 1024 = SD 2, 2048 = SDXL), and uses Civitai's base model when the file doesn't tell. Every LoRA is checked again on the next start.
- **Folded LoRA list**: a row with the amber "doesn't match" edge sat further left than the others.

## 1.8.0 — 2026-12-11

Skin maps, from Sildar's skin-maps review: opaque face atlases, detail normals and masks for Unity.

### New
- **Skin mask** on the Texture page. Many avatar faces are one opaque picture (skin, eyes, mouth and hair together); before, the whole picture counted and the AI redrew the eyes too. Click the skin a few times, check the preview, then *Save and use*: only the mask's white parts change, and changes fade out over a few pixels at its edge so eyes, lips and painted lines get no seam. Masks are saved as `<atlas>_skinmask_v01.png`; a mask painted in Krita or Photoshop (white = change) works too.
- **Maps** tab: a detail **normal map** (OpenGL / Unity) and a 16-bit **height** from the albedo's own fine detail, with no AI, so the same every run. Painted lines (whiskers, eyelids, outlines) and smooth airbrushed skin stay flat. Presets for Poiyomi and lilToon (face or body, 1K–4K) set the sizes and strength; faces get no normal map by default. An optional seam mask fades the normal to flat towards the neck. Each run saves an `<atlas>_maps_v01` folder with `unity_import.md`: texture type, sRGB, size, compression and the shader slot for each file.
- **Pack masks into one texture**: up to four grey masks into one RGBA texture, with sRGB-off import notes.
- **Match colour across a seam**: paint a strip along the seam on both atlases; Atelier shifts this atlas's colour so the strips match, fading out with distance, and saves a new version with the seam ΔE before and after.

### Changed
- The guide's screenshots are JPEGs now, so the PDF is a third of its old size.

## 1.7.2 — 2026-12-11

More of Sildar's feedback.

### New
- **Fold the LoRA list**: the arrow next to *LoRAs* in Create shows just each LoRA's switch and name, for long lists. Remembered between visits.
- **Find (and replace) in the prompt**: Ctrl+F in a prompt box, or the new search button, highlights every match; Enter / Shift+Enter move between them.
- **Edit the final prompt**: the eye button's window is now editable, and **Use as my prompt** puts the final text in the prompt boxes (switching off quality tags, standard negative, styles and trigger words, which the text already holds).

### Fixed
- **Texture tiles were uneven at 512 and 768 px**: the last row and column bunched up against the edge. Tiles are now spread evenly, and every overlap is at least the one set. At sizes that divide the atlas (1024 on 4096) nothing changes.

## 1.7.1 — 2026-12-11

From Sildar's tests of the Texture page on a 4096 px atlas. Thanks!

### Fixed
- **All and None on the tile grid did the same thing.** Every tile now starts chosen; *All* chooses every tile, *None* clears the choice, and Run says "Choose at least one tile" until you pick some.
- **The ControlNet list showed the same name for different models** (Tile, Depth, Lineart and Normal from one Civitai page all read "ControlNetXL (CNXL)"). When a name isn't unique the file name is shown, in Create and on the Texture page.
- **A Texture run from a script failed with "Choose a model first"** when `model` was empty. An empty model or ControlNet now uses the tested default. The defaults are also found when they sit in a subfolder of `checkpoints` or `controlnet`, which could leave another model selected.
- **Show in folder opened Explorer behind the browser.** Atelier now brings the Explorer window to the front.

### New
- **Reset buttons**: the ↺ on a section puts just that section back to its defaults, with Undo. In Create: Size, Upscale, ControlNet, Sampling, Hi-res fix and Compare grid (to the model's recommended values or your saved defaults). On Video: Advanced, and Text encoder and VAE. On Texture: prompt, strength and seed, advanced, and tile size.
- **Texture**: tile size buttons (512, 768, 1024, 1536; the overlap follows as a quarter), **Clean up specks** (on by default: tiny isolated spots the AI changed a lot get the source pixels back), and `_check.md` now lists the islands skipped by *Skip islands under* with where they are, counts the specks, and flags tiles with a colour shift above 3. Prompt and Negative now come first in the panel.
- Other programs can send a prompt to the Texture page: `POST /api/prompt/send` with `"target": "texture"` (PromptSmith already does). The README now documents the Texture routes for scripts and the `X-Atelier: 1` header.

## 1.7.0 — 2026-12-11

### New
- **Texture page**: an AI detail pass over a UV albedo atlas, tile by tile, only inside the UV islands. It is Sildar's tested `island_pass.py` on Atelier's queue. Open an RGBA atlas by file or path (8192 px works). Pick tiles on the grid or run them all. Each tile runs as Image to image with a Tile ControlNet, and the tiles are feathered back in inside the islands only: alpha, everything outside the islands and every tile you didn't run stay pixel-identical. Results are saved as `<atlas>_v01.png`, `_v02.png`… (never overwriting), with a `.json` of every setting, a colour-shift check sheet and a before/after picture. The **Seed check** runs a few seeds on one crop so you can pick a seed cheaply first. Options: keep fine detail only (high pass) and skip small islands. Tested defaults: Prefect Illustrious, Tile 0.7 (0–0.8), strength 0.25, Euler A / normal, 25 steps, CFG 5.5, seed 12345. Thanks to Sildar for the design, the defaults and the reference script.
- **ControlNet in Create**: up to four ControlNets in Image to image and in Upscale with *Refine*, each with strength, start and end, guided by the source image. A warning shows when a ControlNet doesn't match the model.
- **Tiled VAE** switch for Image to image and Upscale with *Refine*: encodes and decodes in 512 px pieces so 6000–8000 px images fit in graphics memory. Image to image then allows sizes up to 8192.
- Settings: **Where texture versions are saved**.

### Fixed
- Warnings outside LoRA rows (for example GGUF setup errors on the Video page) now have proper spacing, and the Video page's *Add a last frame* button has its icon.

## 1.6.1 — 2026-12-09

### Fixed
- **Clicking on the Video page made the view jump up.** Switching Fast mode, a camera move, a model or most other options redrew the settings panel and threw the page back toward the top. The page now stays where you were, and the control you used keeps the keyboard focus. Thanks to Sildar.

## 1.6.0 — 2026-12-09

### New
- **Your own Wan models on the Video page.** The new *Your models* choice runs any Wan 2.2 model in your Library, such as a merge or fine-tune from Civitai. Pick the high-noise part and Atelier finds the low-noise partner; a 5B model is one file. Atelier reads each file to tell text-to-video, image-to-video and 5B models apart and only offers the right ones on each tab. You can also choose the text encoder and VAE. Wan models downloaded from Civitai are moved to `diffusion_models` by themselves. Thanks to Sildar for the idea.
- **GGUF models** (compressed copies that need less graphics memory): one click installs city96's ComfyUI-GGUF add-on (Apache-2.0) and restarts ComfyUI. *Your models* then accepts `.gguf` files, and there's a new built-in **Wan 2.2 14B (smaller)**, QuantStack's 4-bit conversion at about 9.7 GB per part.
- **Smoother motion**: 2×, 3× or 4× the frames with RIFE (ComfyUI's built-in frame interpolation), so 16 fps clips play at up to 64 fps.
- **Last frame** for Image to video on the 14B models: the clip ends on a second picture you choose, for transitions and loops.
- **More control**: sampler, scheduler, shift and the step where the 14B's two parts swap are in *Advanced*, and a LoRA used on both parts gets separate *High* and *Low* strengths.

### Fixed
- **The "doesn't match" badge counted LoRAs that were switched off.** A mismatched LoRA that's off is harmless, so it no longer counts, and its warning is shown greyed out. Thanks to Sildar.

## 1.5.3 — 2026-12-08

### Fixed
- **Wan video models showed up in Create's model list** (they share ComfyUI's diffusion models folder), so you could pick one and get "unknown models aren't supported". Atelier now recognises Wan 2.x video models and only offers them on the Video page. If Create had one selected, it switches to an image model with a note.

## 1.5.2 — 2026-12-08

### New
- **Prompts from other programs.** A desktop app on your PC can send a prompt into Create's or Video's prompt box with one request (`POST /api/prompt/send`, see *Sending a prompt to Atelier* in the README). It replaces or adds to the prompt, leaves your other settings alone and doesn't generate until you press Generate. If no Atelier window is open, one opens with the prompt waiting. Websites can't use it. Thanks to Sildar's friend for asking.

### Fixed
- `pyproject.toml` showed an old version number; a test now keeps it in step with the app's version.

## 1.5.1 — 2026-12-08

### Fixed
- **The Video page could stretch far past the right edge of the window** while a clip was rendering, because the progress card showed the whole prompt on one line. The prompt is now cut off with "…" (hover to read it all), and every page layout in Atelier was changed so a long line can never push a column wider than the window.

### Improved
- **Pages fit the window better.** Library, Video, Gallery, Image to prompt and System grow on wide monitors instead of staying in a narrow column, and Settings and Krita stay at a comfortable reading width, centred. Create keeps the canvas beside the settings down to about 860 pixels wide (it used to stack below 1100), and its mode buttons no longer wrap on smaller windows. Each page was checked at 820, 1024, 1280, 1440, 1920 and 2560 pixels wide.

## 1.5.0 — 2026-12-08

### New
- **Profiles** on Create and Video: a button at the top of the panel switches the model, LoRAs, sampler, size and every other setting at once. Leave the prompt out and switching keeps what you've written, or tick *Include the prompt*. An amber dot shows unsaved changes, the save icon updates the profile, and *Export* / *Import* share profiles with a friend. They replace Recipes; your recipes are now Create profiles.
- **Anime text to video**: Wan 2.2 14B Anime now covers both tabs, adding AIdeaLab's AnimeGen T2V (Apache-2.0) next to AnimeGen I2V.
- **Find Wan LoRAs**: the Video page's **Find** button opens the Library's Civitai search filtered to LoRAs for the model and tab you're on. The Civitai search has Wan 2.2 filters too.
- **Free VRAM when idle** (Settings, 15 minutes by default): once nothing has run for that long, Krita included, Atelier unloads ComfyUI's models so the graphics card's memory is free for other apps. ComfyUI keeps running. Thanks to Sildar for raising it.
- **Continue a clip**: makes the next clip from the last frame of the current one, with the same settings, for longer scenes. A frame button saves the frame on screen or the last frame as PNG, or sends it to Image to image or Image to video.
- **Camera chips** on the Video page add moves Wan follows well (push in, pull back, pan, tilt, orbit, tracking, handheld, crane) to the prompt.
- **Tell me when it's done** (Settings): a Windows notification and a short chime when the queue finishes while Atelier isn't the window in front.

### Changed
- New installs start with no profiles, instead of a few example recipes.

## 1.4.0 — 2026-12-08

### New
- **LoRAs for video.** The Video page has a LoRAs list like Create's, for any Wan 2.2 LoRA in your Library: styles, characters, kinds of motion. Wan 2.2 14B LoRAs come as a High noise and a Low noise file; Atelier puts each on the right part of the model, and adding one half adds its partner. Trigger words are one click away. For anime, the page points to anime-style Wan 2.2 LoRAs on Civitai.
- **Wan 2.2 14B Anime**: a one-click Image to video model, AIdeaLab's AnimeGen I2V (Apache-2.0), retrained on Japanese anime motion and line art. It's loaded in fp8 to fit in VRAM, and Atelier adds "Japanese anime style" to the prompt and "3d, cg, photo" to the negative for you. About 66 GB.
- **Atelier's downloads** (Library, and *Manage video models* on the Video page): every model Atelier fetched for its own features, grouped by feature (each video model, Image to prompt, Krita), with sizes. Tick what you don't need and move it to the Recycle Bin. Files shared by two features, like Wan's text encoder, say so. Models you downloaded yourself aren't listed.

Thanks to Sildar for both ideas.

## 1.3.9 — 2026-12-08

### New
- **Quit when the window is closed** (Settings → Atelier). About half a minute after the last Atelier window closes, Atelier stops, and so does ComfyUI if Atelier started it, so nothing is left running in the background by mistake. A page reload doesn't count. It waits while something is generating or downloading, or while Krita is open, because Krita uses ComfyUI too. Off by default. Thanks to Sildar for the idea.

### Changed
- **Embeddings: you choose where each one goes.** Every row has a **+** button (prompt) and a **−** button (negative prompt), and Atelier no longer guesses from the name. The Civitai model name moved into the tooltip, so the list is just the words. The Library shows *Prompt* and *Negative* buttons the same way.

## 1.3.8 — 2026-12-08

### Fixed
- **Image to image ran Hi-res fix if it was switched on in Text to image.** The setting was shared between the tabs, so Image to image quietly made a second, larger pass and changed the picture more than the Denoise slider said. Hi-res fix now only applies to Text to image, and a test checks this. Thanks to Sildar for spotting it.
- The LoRAs heading now says "1 doesn't match" instead of "1 don't match".

## 1.3.7 — 2026-12-08

### Improved
- **Embeddings list is easier to read and pick from.** Each entry now leads with the short word it adds (for example `lazypos`), with the Civitai page name in small text underneath on one line. Before, files from one Civitai page all showed the same long title, so you couldn't tell them apart. The list is sorted by word, each row is a bigger click target, and embeddings made for a different kind of model get an amber tag. Whether an embedding goes in the negative prompt is now decided by its file name first, so `lazypos` is no longer marked negative just because its Civitai page also offers LazyNegative.
- **LoRAs that don't match the checkpoint now stand out.** The row gets an amber edge and a short note, such as "Made for SD 1.5, so it won't work with this Illustrious model", with a **Turn off** button. The LoRAs heading shows how many don't match. Wan video and Qwen-Image LoRAs are now recognised too, instead of showing as Unknown, so adding one to an image model is flagged as well. Thanks to Sildar for the suggestions.

## 1.3.6 — 2026-12-08

### Fixed
- **Create and Gallery could show old, deleted pictures instead of new ones.** After you deleted your newest images, ComfyUI reused their file names, and the browser kept showing its saved copies of the deleted pictures for up to a day. Images, thumbnails, videos and model previews now carry an ETag that changes whenever the file does. The browser checks it every time, and an unchanged picture still loads instantly. Copies saved by older versions are left behind too. Thanks to Sildar for finding the cause.

## 1.3.5 — 2026-12-08

### Fixed
- **Atelier wouldn't start from a fresh download.** The release zips since 1.2.0 left out `atelier\data\` and `atelier\tools\`, because the build skipped every folder named `data` or `tools` instead of only the top-level ones. Fresh installs crashed at start with "No such file … krita_requirements.json", and the image tagger and thumbnails were missing too. Installs that were updated in the app weren't affected. Thanks to Sildar for tracking it down.
- The release build now refuses to make a zip that's missing any app file, and a test checks this.

## 1.3.4 — 2026-12-08

### Fixed
- The "Krita is open" notice showed a huge info icon. It's now a small notice bar, and every icon has a sensible default size so this can't happen elsewhere.

- If Atelier's files are replaced while it's running (for example by extracting a new zip over it), the pages now say to restart Atelier, instead of showing "No API route for …".

### Docs
- The user guide (`Atelier Guide.pdf`) and the README cover everything up to this version: Video, Sort tags, Improve, Embeddings, size controls, wider Identify, Updates, and new troubleshooting tips. New screenshots throughout.

## 1.3.3 — 2026-12-08

### Changed
- **The top bar fits smaller windows.** Text to video and Image to video are now one **Video** page with two tabs, and menu labels never wrap. On narrow windows the bar tightens up: the Atelier name and the ComfyUI status text hide, and the status dot stays.

## 1.3.2 — 2026-12-08

### Fixed
- **Safer in-app updates.** Only files that actually change are replaced, and read-only files are handled. If any file can't be replaced, the ones already replaced are restored, so an update never leaves a half-updated install.
- Settings → Updates refreshes by itself when a check finds a new version.

## 1.3.1 — 2026-12-08

### New
- **Improve prompt.** Write a short idea and press *Improve* (the wand in Create's prompt toolbar, or the button above the video prompt). Your local Qwen3.5 model expands it into a full prompt: comma-separated detail for images, a cinematic paragraph for video. For Image to video it also looks at the starting frame. Undo puts your words back. It uses the same model as Image to prompt, so nothing is sent online.
- **Sort tags.** The list button in Create's prompt toolbar puts your tags in the order the model was trained on. For Illustrious and NoobAI that's quality, then who (1girl, solo), character, series, artist, appearance, clothing, pose, other details, framing, setting, lighting and style. For Pony it's score tags first, then source and rating. You see the groups before you apply them. LoRA tags, embeddings and sentences stay at the end, weights like `(smile:1.2)` are kept, and each `BREAK` section is sorted on its own. Undo restores the original order.

## 1.3.0 — 2026-12-08

### New
- **Text to video** and **Image to video** pages, powered by Wan 2.2 and ComfyUI's own video nodes.
  - *Wan 2.2 5B*: one model for both modes, 1280×704 at 24 fps, about 17 GB to download.
  - *Wan 2.2 14B*: the best quality and motion, 832×480 or 720p at 16 fps. *Fast mode* uses the LightX2V 4-step LoRAs, so a clip takes about a minute.
  - One-click download of the exact files from Comfy-Org's official repacks, with progress.
  - Pick a size and length (2–10 s), or match the starting image's shape. Clips play right away and can be saved, reused or recycled. They're stored in ComfyUI's `output\atelier\video` folder.
  - *Image to video* is in the Gallery menu, the image viewer and Create's results too.
- **Size controls in every mode.** Image to image now has the Size panel (presets, width and height, swap) plus a button to match the source image's shape, and it tells you when the source will be cropped. Upscale has 1.5×, 2×, 3× and 4× buttons that show the final pixel size.
- **Identify finds more models.** When Civitai doesn't know a file, Atelier asks CivArchive, which also covers Tensor.Art, Hugging Face and models that were deleted from Civitai. The badge and link show where the match came from.

### Fixed
- The Update badge now also appears while Atelier is open, not only after a reload.

## 1.2.1 — 2026-12-08

### New
- **Embeddings are easy to use.** Create has an Embeddings button in the prompt toolbar that lists your embeddings. Click one to add `embedding:name` to the prompt, or to the negative prompt for negative embeddings like EasyNegative. Typing `emb…` in a prompt suggests them too. In the Library, each embedding has *Add to prompt* or *Add to negative*.

## 1.2.0 — 2026-12-08

### New
- **Updates from GitHub.** Atelier checks its GitHub Releases twice a day and shows an Update badge in the top bar when a new version is out. Settings → Updates has *Tell me* (default), *Install it automatically* (waits until nothing is generating or downloading) and *Don't check*, plus Check now and Install.
  - It downloads only from the configured GitHub repository and checks the SHA-256 before changing anything. Your settings, keys, gallery and logs (`data\`, `logs\`) and a ComfyUI inside the Atelier folder are never touched.
  - Every replaced file is backed up in `data\updates\`. Atelier restarts itself and the window reloads.
- Released under the MIT License. Third-party pieces are listed in `THIRD_PARTY_NOTICES.md`.

## 1.1.1 — 2026-12-08

### Changed
- `<lora:name:…>` tags in a prompt also match a LoRA by its Civitai name, so `<lora:mge-monster-girls:0.5>` finds `MGE_V70_IL_-_Final_-_R4.safetensors`. Spaces, dashes and underscores don't matter.
- Finding ComfyUI: paste any path in or around it — its folder, `main.py`, `run_nvidia_gpu.bat`, its `python.exe`, even a model file — in Find ComfyUI, the Settings field, or setup. Quotes from Explorer's "Copy as path" are fine.

## 1.1.0 — 2026-12-07

### New
- **Image to prompt** page: read a prompt back out of any picture.
  - *Tags*: Danbooru tags from the WD EVA02-Large tagger v3, with confidence scores, adjustable thresholds and click-to-exclude.
  - *Description*: a written prompt or description from a vision model (Qwen3.5, Qwen3-VL or Gemma), run by ComfyUI's built-in Generate Text node.
  - Send the result to Create, add it to the current prompt, or remix the image with it. Also available from the Gallery and from any result.
- **Clear buttons** on the prompt and negative prompt, with Undo.
- **Find ComfyUI**: Settings → Locate ComfyUI searches your drives and lists every install it finds (version, type, model count). Setup does the same search before asking for a folder.
- **Use models from other apps**: Library finds model folders from Automatic1111, Forge, Stability Matrix, SwarmUI, Fooocus, InvokeAI and other ComfyUI installs, and links them through ComfyUI's `extra_model_paths.yaml` — no copying. Atelier's library also reads that file now.
- Civitai: versions in **Early Access** are marked, cards default to the newest public version, and a refused download says why and offers the Civitai page. Generic file names like `LoRA.safetensors` are renamed after the model so they can't collide.
- A1111-style `<lora:name:0.8>` tags in a pasted prompt now load the LoRA (if installed) instead of being sent as text. Missing LoRAs and `embedding:` files are reported.

### Fixed
- After loading settings (history, recipes, Reuse settings), typing in the prompt box didn't reach the generator, so it used the previously loaded prompt.
- The compare grid failed when varying LoRA strength.

## 1.0.1 — 2026-12-07

### New
- **Setup Atelier.bat**: first-time setup that either points Atelier at a ComfyUI you already have (folder picker) or downloads the official ComfyUI Windows portable build for your GPU, optionally with the nodes the Krita plugin needs.
- Works with ComfyUI portable's embedded Python, so a PC without its own Python install can run Atelier.
- A PDF user guide (`Atelier Guide.pdf`).

### Fixed
- Images failed to save with "The directory name is invalid": the `%date:…%` folder name is now filled in by Atelier, since ComfyUI's server doesn't expand it.
- Atelier's calls to ComfyUI on this PC no longer go through a system proxy, if one is set.

## 1.0.0 — 2026-12-07

First release of Atelier. It replaces Comfy Companion.

### New
- **ComfyUI management**:
  - Atelier starts, stops and restarts ComfyUI, and adopts one that is already running.
  - It restarts ComfyUI after a crash and shows the live log.
  - A health check covers patches, preview decoders, custom-node import failures, disk space, the Civitai key, git state and Krita.
- **Automatic repair**: ComfyUI issue #14365 broke generation after the first image. Atelier keeps its fix as a patch and re-applies it, with a backup, when a ComfyUI update overwrites it.
- **Create**:
  - Recommended per-model settings (v-pred, SDXL, SD 1.5, Z-Image), with Undo.
  - LoRA compatibility checks and trigger-word chips.
  - Image to image and upscale modes.
  - Hi-res fix.
  - X/Y compare grids.
  - Live previews inside a progress frame.
  - A session strip.
- **Prompt tools**:
  - Tag autocomplete.
  - Chip view: switch tags off, re-weight and reorder them.
  - Weight shortcuts.
  - Favourite tags and prompts, stackable styles, `@snippets`, `__wildcards__`, inline random choices.
  - Starred history, recipes, and a preview of the final prompt.
- **Library**:
  - Identifies models by SHA-256 against Civitai.
  - Civitai search and download, with links from Civitai, Hugging Face or any https URL.
  - Downloads resume and are verified.
  - Exact-duplicate detection, plus rename and delete (to the Recycle Bin).
- **Gallery**:
  - Indexed output folder with search, favourites, boards and multi-select.
  - A viewer with full metadata (Atelier, ComfyUI and A1111 formats).
- **Krita**:
  - Checks and one-click fixes for the AI Diffusion plugin: install, enable, point at ComfyUI, and download missing models with verification.
  - Opens a Gallery image in Krita.

### Fixed (compared with Comfy Companion)
- Civitai search now sends your search text. It was being dropped.
- Duplicate detection uses file hashes instead of "same size within 2 MB", which flagged different LoRAs.
- The ComfyUI proxy no longer bypasses ComfyUI's cross-site protection.
- The gallery no longer disappears when ComfyUI restarts. It reads the output folder, not ComfyUI's memory.
- Krita plugin settings are written where the plugin actually reads them (`%APPDATA%\krita\ai_diffusion\settings.json`).
