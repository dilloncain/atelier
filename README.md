# Atelier

![Atelier's Create page](docs/create.jpg)

Atelier is an all-in-one studio for ComfyUI on Windows. It:

- starts and watches ComfyUI,
- keeps your models organised and downloads new ones from Civitai and Hugging Face,
- generates images from a calm, focused screen, and short videos with Wan 2.2,
- adds AI detail to UV albedo textures, inside the islands or a skin mask only, and makes detail normal maps and packed masks for Unity (for VRChat avatars and other models),
- turns a picture into a textured 3D model with Pixal3D or TRELLIS.2,
- reads a prompt back out of any picture,
- keeps every image in a searchable gallery,
- sets up the Krita AI Diffusion plugin so Krita uses the same ComfyUI and models,
- updates itself from this page's Releases.

ComfyUI stays the engine. Atelier is the studio around it. You can still open ComfyUI's own node editor whenever you want, and Krita connects to that same server.

## Download

Get **`Atelier-x.y.z.zip`** from the [latest release](https://github.com/dilloncain/atelier/releases/latest). Right-click the zip, choose **Properties → Unblock → OK**, then extract it anywhere (for example `C:\AI\Atelier`).

You need Windows 10 or 11, an NVIDIA GPU is best, and Chrome or Edge for the app window. If you don't have ComfyUI yet, setup can install it. The full user guide is `Atelier Guide.pdf` in the zip.

| | |
|---|---|
| ![Video](docs/video.jpg) | ![Image to prompt](docs/describe.jpg) |
| ![Library](docs/library.jpg) | ![Gallery](docs/gallery.jpg) |

## First-time setup

**If Windows blocks the launchers** (Smart App Control or "Windows protected your PC"): that happens because the zip came from the internet and the `.bat` files aren't code-signed. Right-click the downloaded zip, choose **Properties**, tick **Unblock**, press OK, then extract it again. See `START HERE.txt`.


Run **`Setup Atelier.bat`** once. It asks how you want to connect ComfyUI:

1. **I already have ComfyUI**: setup searches your drives and lists what it finds. If yours isn't listed, paste its path (any file or folder inside it works) or use the folder picker. Choose the folder that contains ComfyUI's `main.py` (for the portable build, the `ComfyUI_windows_portable` folder also works). Atelier uses that ComfyUI and its Python.
2. **Install ComfyUI for me**: setup downloads the official ComfyUI Windows portable build for your GPU (about 2 GB; it includes Python and PyTorch) into this folder. It can also add the extra nodes the Krita plugin needs.
3. **Skip**: you can set it later in **Settings → Locate ComfyUI → Find it for me**.

You can run setup again at any time to switch to a different ComfyUI.

You'll also need at least one model. Use **Library → Find on Civitai** to get one.

## Starting it

Double-click **`Atelier.bat`**. Atelier starts quietly in the background and opens in its own window (an app window from Chrome or Edge, with no tabs or address bar). If ComfyUI isn't running, Atelier starts it for you.

- To put a shortcut on your desktop, go to **System → Desktop shortcut**.
- By default, closing the window doesn't stop anything. Double-click the shortcut again to reopen it instantly.
- To shut Atelier down, use **Quit Atelier** in the status menu at the top right (also on the System page) or run `Stop Atelier.bat`. ComfyUI keeps running unless you turn on **Settings → Stop ComfyUI when Atelier quits**. To have closing the window shut everything down, turn on **Settings → Quit when the window is closed**: about half a minute after the last Atelier window closes, Atelier stops, and so does the ComfyUI it started. It waits while something is generating or downloading, or while Krita is open.
- `Atelier (console).bat` runs Atelier with its log visible in a console window. Use it if something goes wrong.

Atelier lives at <http://127.0.0.1:8190>. It only listens on your own PC.

## Create

- **Profile** (top of the panel): save the way you like to work (model, LoRAs, sampler, size, hi-res fix and the rest) under a name, and switch between profiles in one click. Leave the prompt out, and switching keeps whatever you've written; tick *Include the prompt* to keep it with the profile. A dot shows when you've changed something since saving, and the save icon updates the profile. *Export* writes your profiles to a file a friend can *Import*. Video has its own profiles.
- **Model**: pick a checkpoint or a Z-Image model (video models are only offered on the Video page). Atelier then applies the right sampler, scheduler, steps, CFG and size for it. Press *Undo* in the toast to keep your old values. The bookmark icon saves your current settings as that model's defaults.
- **LoRAs**: matching LoRAs are listed first. One made for a different kind of model (say an SD 1.5 LoRA on an Illustrious checkpoint) gets an amber edge, a short note and a **Turn off** button. If Atelier knows a LoRA's trigger words, they appear as chips: click a chip to add or remove that word. Have a lot of LoRAs? The arrow next to *LoRAs* folds the list to just each LoRA's switch and name; click it again for strengths and trigger words.
- **Prompt**:
  - Type and get Danbooru tag suggestions.
  - **Ctrl+↑ / Ctrl+↓** changes the weight of the tag under the cursor.
  - The **Tags** view shows every tag as a chip:
    - Click a chip to switch it off. It stays in the prompt as `#tag`.
    - Scroll over it, or press +/−, to change its weight.
    - Drag chips to reorder them.
    - Right-click a chip to add it to your favourites.
  - The toolbar holds:
    - **Favourite tags and prompts**
    - **Styles**: they stack, and `{prompt}` marks where your text goes
    - **Snippets**: type `@name`
    - **Wildcards**: `__name__` picks a random line from a text file
    - **History**: every generation is kept, and you can star entries
    - **Embeddings**: your textual inversions, one click to add
    - **Find** (or **Ctrl+F**): search the prompt box and replace text (below)
    - **Final prompt** (the eye): see and edit the exact prompt that will be sent (below)
    - **Sort tags** and **Improve** (below)
  - Inline random choices: `{red|blue}`, `{2$$a|b|c}`, `{1-3$$a|b|c|d}`, and weighted `{3::often|1::rarely}`.
  - The **×** in the corner of each prompt box clears it (with Undo).
  - **Sort tags** (the list button) reorders tags the way the model expects: quality, who, character, series, artist, appearance, clothing, pose, framing, setting, lighting, style for Illustrious and NoobAI, or score tags first for Pony.
  - **Improve** (the wand) expands a short idea into a full prompt with your local Qwen3.5 model (download one on the Image to prompt page).
  - *Quality tags* and *Standard negative* add each model's recommended prefix and negative. Switch them off to write your own.
- **Embeddings**: the tag button in the prompt toolbar lists your embeddings (textual inversions) by the word they add. Hover a name to see which Civitai model it came from. Press **+** to add it to the prompt or **−** to add it to the negative prompt, as `embedding:name`. You can also type `emb…` for suggestions, or use *Prompt* and *Negative* in the Library.
- **Size**: presets, exact width and height, and swap, in Text to image and Image to image. In Image to image, the crop button matches the source image's shape, and Atelier tells you when the source will be cropped to fit.
- **Image to image / Upscale**: drop, paste or choose an image. You can also send any Gallery image here. Upscale has 1.5×, 2×, 3× and 4× buttons that show the final size.
- **Hi-res fix**: renders, then upscales and refines, using an upscale model or a fast latent upscale.
- **ControlNet** (Image to image, and Upscale with *Refine*): add up to four ControlNet models (when several share one Civitai title, the list shows their file names), each with a strength and the part of the steps it guides (*Start* and *End*). They're guided by the source image (for Upscale, by the upscaled picture). A Tile ControlNet keeps the picture's layout while the model adds detail. A ControlNet made for SDXL on an SD 1.5 model, or the other way round, gets a warning. ControlNet models go in ComfyUI's `models\controlnet` folder; the Library finds them (search "controlnet tile").
- **Tiled VAE** (Image to image, and Upscale with *Refine*): encodes and decodes the picture in 512 px pieces, so 6000–8000 px images fit in graphics memory. With it on, Image to image allows sizes up to 8192.
- **Compare grid**: tries several values of CFG, steps, sampler, LoRA strength and more side by side, all with the same seed.
- **Find in the prompt**: **Ctrl+F** in a prompt box (or the search button) highlights every match; Enter jumps to the next, and *Replace* / *All* swap the text.
- **Final prompt**: the eye button shows exactly what will be sent (after snippets, wildcards, styles, quality tags and trigger words). You can edit it there and press **Use as my prompt**: it goes into the prompt boxes, and quality tags, standard negative, styles and trigger words switch off so nothing is added twice (Undo puts it all back).
- **Reset**: the ↺ button on Size, Upscale, ControlNet, Sampling, Hi-res fix and Compare grid puts that section back to the model's recommended values (or your saved defaults for that model), with Undo. Video's *Advanced* and *Text encoder and VAE* sections have one too.
- **Generate** with **Ctrl+Enter**. **Esc** stops the current image. The gilt frame around the canvas fills as the image renders. Results collect in the strip below, and each one offers *Reuse settings*, *Vary*, *Image to image*, *Upscale*, *Image to video*, *Image to prompt*, *Krita* and *Lock seed*.

**Prompts from other programs**: a prompt-writing app on your PC can send a prompt straight into Create's (or Video's, or Texture's) prompt box, so you can check it before generating. See [Sending a prompt to Atelier](#sending-a-prompt-to-atelier).

Every image Atelier makes carries its full settings inside the PNG. *Reuse settings* also reads images made in ComfyUI and A1111-style tools.

## Video

The **Video** page (with *Text to video* and *Image to video* tabs) makes short clips with **Wan 2.2**, using ComfyUI's built-in video nodes.

- Choose **Wan 2.2 5B** (one model for both pages, about 17 GB) or **Wan 2.2 14B** (best quality, separate text and image models). The first time, **Download** fetches the exact files from Comfy-Org's official repacks.
- With the 14B, **Fast mode** uses 4-step LoRAs, so a 5-second clip takes about a minute on a fast GPU.
- **Wan 2.2 14B Anime** is AIdeaLab's [AnimeGen T2V](https://huggingface.co/aidealab/AnimeGen-T2V) and [AnimeGen I2V](https://huggingface.co/aidealab/AnimeGen-I2V) (Apache-2.0), the 14B retrained for anime motion and line art, on both tabs (about 66 GB each). It's loaded in fp8 to fit in VRAM, and Atelier adds "Japanese anime style" to the prompt for you.
- **Wan 2.2 14B (smaller)** is the 14B compressed to 4 bits ([QuantStack's GGUF conversions](https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF), about 9.7 GB per part) for graphics cards with less memory, at a small cost in detail. ComfyUI needs the free [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) add-on (Apache-2.0) to read GGUF files: the Video page offers **Install GGUF support**, which downloads it into ComfyUI's `custom_nodes` folder, adds its Python package and restarts ComfyUI.
- **Your models** runs any Wan 2.2 model in your Library: a merge or fine-tune from Civitai, as `.safetensors` or `.gguf`. Choose the *High-noise part* and Atelier picks the matching *Low-noise part* by name (a 5B model is a single file). Atelier reads each file to tell text-to-video, image-to-video and 5B models apart, and only offers the ones that suit the tab. Under *Text encoder and VAE* you can swap those too; the defaults are Wan's own, and **Download them** fetches them if they're missing. Full-precision 14B files (about 28 GB a part) are read in fp8 so they fit the card. Wan models downloaded through the Library go to `diffusion_models` by themselves, and **Find them on Civitai** searches for them.
- **Smoother motion** (2×, 3× or 4× frames) adds in-between frames with RIFE after filming, so a 16 fps clip plays at 32, 48 or 64 fps. The length stays the same. It uses ComfyUI's built-in frame interpolation and a 23 MB model Atelier downloads the first time.
- **Last frame** (Image to video, 14B models): add a second picture and the clip ends on it. Good for transitions between two images, or a loop (use the same image twice).
- **LoRAs**: add any Wan 2.2 LoRA from the Library for a style, character or kind of motion. 14B LoRAs usually come as a *High noise* and a *Low noise* file; Atelier puts each on the right part of the model, and adding one adds its partner. A LoRA set to *Both* gets two sliders, *High* (motion) and *Low* (detail), for different strengths on each part. **Find** opens the Library's Civitai search already filtered to LoRAs for the model and tab you're on.
- **Advanced** has steps, CFG, seed, **shift**, **Switch at** (the step where the high-noise part hands over to the low-noise part; empty means halfway), and the **sampler** and **scheduler**. Empty boxes use the model's defaults.
- **Camera** chips add moves Wan follows well (push in, pan, orbit, tracking, handheld…) to the prompt; click again to take one out.
- **Continue** makes the next clip: it opens Image to video with the last frame of the clip as the starting picture and the same settings, so you can chain clips into a longer scene. The picture button saves the frame on screen (or the last one) as a PNG, or sends it to Image to image or Image to video.
- **Profiles** work here too, separately from Create's.
- **Uninstall models** shows which video files are on your PC and removes the ones you choose.
- Describe the subject, the motion and the camera in full sentences, or write a short idea and press **Improve**. For *Image to video*, drop a starting image or use **Image to video** on any Gallery picture.
- Clips are saved in `<ComfyUI>\output\atelier\video\<date>\`.

## Studio

The **Studio** page makes anime episodes shot by shot. Everything runs on your GPU through ComfyUI's built-in nodes, except the optional cloud engine.

- **Characters**: a name, a *look* (added to every shot they're in), reference pictures (the first is the main one; a turnaround sheet works best), an optional Wan LoRA with trigger words, and an optional voice clip.
- **Episodes** have a style line that starts every prompt, a shape (16:9, 9:16, 1:1 or 4:3) and a list of shots you can drag to reorder or duplicate.
- **Each shot** has reference slots: characters, props, a place, first and last frames, a driving video and a voice clip. **Compose first frame from references** puts the characters, props and place into one picture with FLUX.2 Klein 4B. **Start from the end of the previous shot** uses the last frame of the shot before for a continuous cut.
- **Engines** (download them under *Studio → Engines*; each lists its size and licence):
  - **LTX-2.5** (Lightricks, about 37 GB): video with sound, including a line of dialogue spoken by the character you choose. From text, a first frame, or first and last frames, up to 20 s. **Film a draft** renders at half size in about a third of the time; **Finish** films the draft you like again at full size with the same seed. LTX-2.5 is gated: accept its licence at [huggingface.co/Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) and add a Hugging Face read token in Settings before downloading. Its licence is free for personal use and companies under $10M a year.
  - **Wan anime**: Wan 2.2 14B Anime from the Video page (set it up there), with the characters' LoRAs. Silent.
  - **From your video**: Wan-Animate-2 (about 17 GB): your character acts out a clip you filmed, keeping its sound. Atelier re-times the clip to 16 fps and uses up to 20 s.
  - **Lip sync**: InfiniteTalk on Wan 2.1 (about 21 GB): a picture speaks a voice clip, up to 60 s.
  - **Cloud**: Seedance 2.5 or Kling 4.0 through your own [fal.ai](https://fal.ai) key (Settings). Atelier shows the price and asks before every request; fal bills your account.
- **Takes**: every run of a shot is a take. Choose one, trim it (type the in and out points or set them at the player's playhead), set its volume, **Upscale 2×** with SeedVR2 (about 4 GB), reuse its seed, or grab its last frame.
- **Timeline**: the chosen takes to scale and the music lane. **Play episode** previews it with the trims and music. **Export** joins the shots at the episode's size with their sound and mixes the music under them (fading in and out, and lowered while shots have sound of their own) into one MP4. **Export and upscale** then runs SeedVR2 over the whole episode.
- **Music**: drop in your own track, or **Compose music** with ACE-Step 1.5 (about 19 GB) from style tags, optional lyrics, a length and a tempo.
- A good routine: draft every shot, pick the best takes, finish or upscale only those, trim, then export.
- Files: uploads go to `<ComfyUI>\input\atelier\studio\`, takes and exports to `<ComfyUI>\output\atelier\studio\<episode>\`.

## Texture

![The Texture page with an atlas's tile grid](docs/texture.jpg)

An AI detail pass over a UV **albedo atlas** (a colour texture with a transparent background around the UV islands), for VRChat avatars and other models. It is Sildar's tested island pass, on Atelier's queue:

1. **Open** the atlas: choose it, drop it, or paste its path (use the path for files over 90 MB, such as large 8192 px atlases). Islands are the parts with alpha above 0. The first time, an 8192 px atlas takes about half a minute to read.
2. The **Tiles** view shows the tile grid: 1024 px tiles overlapping by 256, counting only tiles that islands cover by at least 2 %. On a 4096 px atlas this is exactly `island_pass.py`'s grid; on other sizes the tiles are spread evenly instead of bunching up at the far edge, so their positions can differ from the script's. Every tile starts chosen: click a tile to leave it out, **None** to clear the choice and pick a few, **All** to choose them all again. The **512 / 768 / 1024 / 1536** buttons change the tile size (the overlap follows as a quarter); the tile numbers change with it. Every overlap is at least the one you set. Nothing runs until you press **Run**.
3. Each tile runs as Image to image with a Tile ControlNet. The empty background is filled with the nearest island colour first, so the AI never sees black edges.
4. The tiles are blended back with feathered edges, **only inside the islands**. Alpha, everything outside the islands and every tile you didn't run stay exactly as they were, pixel for pixel. A tile that fails stays as it was, and the page says which.
5. The result is saved as a **new version**: `<atlas>_v01.png`, `_v02.png`… It never overwrites anything, and never touches the source. Next to it go a `.json` with every setting and the seed, a `_check.md` with the colour shift (ΔE) overall, per island and per tile, and a `_before_after.png`. The **Result** view has a before/after slider and the same numbers; *Versions of this atlas* lists earlier versions.

**Seed check**: drag a square onto a typical patch of skin, run 2–8 seeds on just that crop, and click the one you like. The full pass then uses it on every tile.

The tested defaults: `prefect_illustrious_v8.fp16` with `noob-sdxl-controlnet-tile.fp16` at 0.7 (from 0 to 0.8 of the steps), strength (denoise) 0.25, Euler A / normal, 25 steps, CFG 5.5, seed 12345, and the skin-albedo prompt and negative. Above 0.40 strength a note warns that the AI starts inventing shapes. *Advanced* has the sampler, steps, CFG, LoRAs, **Keep fine detail only** (a high pass: at 3, only AI detail smaller than about 9 px is kept; colour and soft shading stay from the original) and **Skip islands under** (for example 1000000 px on an 8192 atlas leaves hands, feet and nails alone). *Back to the tested defaults* restores them all; the ↺ button on a section (prompt, strength and seed, advanced, tile size) resets just that section, with Undo. **Clean up specks** (on by default) puts the source pixels back on tiny isolated spots the AI changed a lot, such as white dots on skin; `_check.md` counts them, lists the islands skipped by *Skip islands under* with where they are, and flags tiles whose colour shift is above 3. The Texture page has its own profiles, and other programs can send it a prompt (`"target": "texture"`, see below).

Versions are saved next to the atlas, or in the folder set under **Settings → Generation → Where texture versions are saved**. An uploaded atlas saves to `<ComfyUI>\output\atelier\textures\`, where the Gallery shows it. The pixel work runs in a helper using ComfyUI's own Python (numpy, Pillow and scipy come with ComfyUI); nothing extra is installed.

**Skin mask**: many avatar faces are one opaque picture (skin, eyes, mouth and hair together, no transparency). Without a mask the whole picture counts and the AI redraws the eyes too. On **Skin mask**, click the skin in a few places (lit, shaded, blush), press **Preview mask** (dark red = kept as it is), adjust *Tolerance*, *Grow / shrink* and *Fill holes*, then **Save and use**. It's saved as `<atlas>_skinmask_v01.png`; a mask painted in Krita or Photoshop (white = change, black = keep) can be loaded on the left instead. Only the white parts change, and changes fade out over a few pixels at the mask edge, so eyes, lips and painted lines get no seam.

**Maps**:
- **Maps for Unity**: from the atlas or any saved version, a detail **normal map** (OpenGL, as Unity expects) and a 16-bit **height**, made from the albedo's own fine detail without AI (the same every run). Painted lines (whiskers, eyelids, outlines) and smooth airbrushed skin stay flat, so they don't turn into ridges. A **preset** (Poiyomi or lilToon, face or body, 1K–4K) sets the sizes and strength; faces get no normal map by default, because anime face shading gets dirty with one. An optional **seam mask** (the neck edge in white) fades the normal to flat towards it. Each run saves a new `<atlas>_maps_v01` folder with `unity_import.md`: texture type, sRGB, max size, compression and the shader slot for each file.
- **Pack masks into one texture**: up to four grey masks (shadow strength, matcap, rim, smoothness…) in one RGBA texture, instead of four 4K textures. Saved as `<atlas>_masks_v01.png` with import notes (sRGB off).
- **Match colour across a seam**: paint a white strip along the seam on a black picture, once per atlas. Atelier shifts this atlas's colour so its strip matches the other atlas's, fading out with distance from the seam (*Fade out over*, 0 = the whole skin), and saves a new version with the seam ΔE before and after (under 1.5 is invisible).

AO and big shapes (collarbones, muscles) are better baked from the mesh in Blender. In Unity, keep every mask and normal map at sRGB off, and don't crunch normal maps.

## Materials

![The Materials page with a cobblestone material on the 3D sphere](docs/materials.jpg)

PBR materials from one flat picture, or from a prompt, with **Comfy Tatami** (Comfy-Org, Apache-2.0). Made for world and prop surfaces (stone, wood, metal, fabric, leather, ground) and for the parts of an avatar or model that aren't skin.

- **From a picture**: drop a photo, a texture or a UV atlas. Atelier says whether it tiles (seam score under about 1.8) and *Make it tile* heals the seams. Choose the maps (base colour, normal, height, roughness, AO), the work size (2048 is best) and the exports, then *Make material*. All five maps take about a minute on the 5090.
- **From a prompt**: Z-Image Turbo paints a seamless texture; tick *Make the material right after* to go straight on.
- **Atlases**: a PNG with transparent parts is kept at its size, untiled, with the islands padded and alpha kept. Open one from the Texture page's Maps tab (*Open in Materials*) or from the Gallery (*Make a material*).
- **Adjust** changes the exported maps without running the AI again: normal strength, height, roughness, AO, base colour. **Metal**: Tatami makes no metalness map, so choose none, all, or click the metal parts' colour.
- **Exports**, in `<ComfyUI>\output\atelier\materials\<name>_vNN\` (or the folder in Settings):

| Folder | For | What's in it |
| --- | --- | --- |
| `maps` | Blender, anything | base colour, normal (OpenGL and DirectX), 16-bit height, roughness, AO, metallic, and `make_blender_material.py` |
| `unity_builtin` | Unity Standard | albedo, normal, metallic-smoothness (R metal, A smoothness), occlusion, height, a wired `.mat` and `.meta` import settings |
| `unity_urp` | URP Lit | the same, with a URP Lit `.mat` |
| `unity_poiyomi` | Poiyomi Toon (VRChat avatars) | albedo, normal, packed metallic-smoothness (R metal, G smooth, B reflection, A specular), AO, a wired `.mat` |
| `unity_liltoon` | lilToon (VRChat avatars) | albedo, normal, smoothness, metallic, AO (shadow AO map), a wired `.mat` |
| `unity_hdrp` | HDRP Lit | base colour, normal, mask map (R metal, G AO, A smoothness), height |
| `unreal` | Unreal | BaseColor, Normal (DirectX), ORM, Height |
| `gltf` | glTF / Godot / three.js | baseColor, normal, occlusionRoughnessMetallic |

- **Realism**: *Wear and grime* bakes dirt in the crevices, worn edges, stains and moss into the maps (still seamless). *Hide the repeat* exports a Unity material with the Atelier/Anti-Tiling Standard shader (hex tiling for ground, rock and plaster; macro variation only for bricks, tiles and planks) and builds the same in the Blender script. *Variations* repaints the texture a few times and mixes one in by big patches.

*Copy into Unity project* puts the Unity files under `Assets/Atelier Materials/<name>`. *Open in Blender* opens Blender with a preview scene. Normal maps: Unity and Blender use OpenGL (Y+), Unreal and Tatami's own output DirectX (Y−).

## Image to 3D

The **3D** page turns one picture into a textured 3D model (`.glb`), using ComfyUI's built-in nodes. It needs ComfyUI 0.34 or newer; the page tells you if yours is too old.

- **Pixal3D** (default, about 10 GB) follows the picture pixel by pixel, so the front matches best. It also keeps the picture's camera angle, so a picture taken from above gives a model that leans: turn it upright in Blender. **TRELLIS.2** (about 9 GB) uses the picture more loosely and stands its models up. They share most files, so adding the second one is about 5 to 6 GB. **Download** fetches only what the chosen model needs, from Comfy-Org's repacks.
- Drop or paste a picture, or use **Image to 3D** on any picture in the Gallery or in Create. One whole object in even light, seen slightly from the side, works best. The background is removed for you, or choose *Already transparent*.
- **Quality** sets the triangle count, the shape detail and the texture size together, or set each yourself (1,000 to 1,000,000 triangles, 1024 to 4096 px textures).
- The viewer shows the textures, the plain shape or the triangles. **Open in Blender** opens the model in a new Blender window.
- Models are saved in `<ComfyUI>\output\atelier\3d\<date>\` and appear in the Gallery with a *3D* badge.
- **Characters** keep their overall shape and colours, but faces come out softer than in the picture and fingers often merge. Thin hair and cloth can show dark specks in ray-traced renders such as Blender's Cycles. TRELLIS.2 sometimes makes skin too red, or gives a character a metal surface that looks almost black. Pixal3D was the better one in our two character tests.
- **What it doesn't do:** there is no skeleton and there are no blend shapes, and sides the picture doesn't show are guessed. It suits props and scenery; it doesn't make a ready VRChat avatar. Unity doesn't import `.glb` by itself: add a glTF importer such as Unity's glTFast package, or export an FBX from Blender.

Measured on an RTX 5090 (32 GB) with one picture, ComfyUI 0.49.2: time, and peak graphics memory on top of what the desktop used. ComfyUI uses more memory when it has it, so these peaks aren't the minimum. With PyTorch held to 8 GB on the same card, *Light* with Pixal3D still finished (28 s, 7.6 GB). Real smaller cards, 8 GB ones included, are untested; start with *Light*.

| Quality | Pixal3D | TRELLIS.2 |
|---|---|---|
| Light (20,000 triangles, 1024 px) | 26 s, 12.2 GB | – |
| Balanced (100,000 triangles, 2048 px) | 35 s, 12.2 GB | 65 s, 13.6 GB |
| High (300,000 triangles, 4096 px) | 76 s, 12.3 GB | – |
| Maximum (700,000 triangles, 4096 px) | 80 s, 12.4 GB | 223 s, 17.6 GB |

These are for a simple object. A detailed character took up to 47 s with Pixal3D and 83 s with TRELLIS.2 at *Balanced*, and 324 s and 21.7 GB with TRELLIS.2 at *High*.

Built with DINOv3.

## Image to prompt

Drop or paste a picture (or use **Image to prompt** on any Gallery image) and press **Read prompt**.

- **Tags** lists Danbooru tags with how confident the tagger is. The sliders set how many tags you keep, and clicking a tag leaves it out. The first time, **Set up tagger** downloads the WD EVA02-Large tagger (1.3 GB) and adds the small `timm` package to ComfyUI's Python.
- **Description** writes a prompt or a description with a vision model that ComfyUI runs itself. Download one of the listed Qwen3.5 models the first time. ComfyUI must be running.
- **Use in Create** replaces your prompt, **Add to Create prompt** appends to it, and **Remix this image** opens it in Image to image with the new prompt.

## Library

- Lists every model folder ComfyUI uses.
- **Identify** hashes a file and looks up its exact match on Civitai, then on CivArchive (which also covers Tensor.Art, Hugging Face and models deleted from Civitai). It fetches the real name, base model, trigger words and a preview.
- **Find on Civitai** searches and downloads. Files you already have show *In library*.
- **Paste a link** accepts:
  - a Civitai model link,
  - a Hugging Face file link,
  - any direct https link.
- Downloads resume after interruptions and are verified against their published SHA-256. Duplicates are caught before and after downloading.
- **Use models from other apps** finds model folders from Automatic1111, Forge, Stability Matrix, SwarmUI, Fooocus or another ComfyUI and links them, without copying, through ComfyUI's `extra_model_paths.yaml` (so ComfyUI and Krita see them too).
- Civitai versions in **Early Access** are marked; they need unlocking on Civitai before they can be downloaded.
- **Atelier's downloads** lists the models Atelier fetched for its own features (video, Image to 3D, Studio, Materials, Image to prompt, Krita support models), grouped by feature with their sizes. **Remove** takes away a feature's files but keeps the ones another feature still needs; you can also tick single files. They go to the Recycle Bin.
- **Duplicates** lists identical files, with *Delete this copy* buttons. Everything you delete goes to the Recycle Bin.

## Gallery

Everything in ComfyUI's output folder appears here: images from Atelier, ComfyUI and Krita.

- Search by prompt, model or LoRA.
- Mark favourites (press **F** in the viewer).
- Group images into boards.
- Multi-select with **Ctrl/Shift-click**.
- Use the arrow keys in the viewer.

## Krita

This page checks and fixes, one click each:

- Krita is installed.
- The AI Diffusion plugin is in the right folder and switched on.
- The plugin points at Atelier's ComfyUI.
- The custom nodes it needs are loaded.
- Which models each architecture still needs. Missing ones download from their official sources.

Close Krita before applying fixes: Krita rewrites its settings when it exits.

## System and Settings

- **System** shows:
  - ComfyUI's state, VRAM and RAM,
  - a health check (with one-click fixes),
  - the live log.
- **Settings**:
  - Your Civitai and Hugging Face keys are encrypted with your Windows account (DPAPI).
  - **Locate ComfyUI**: find it automatically or paste its path. **Models from other apps** links model folders from Automatic1111, Forge and others.
  - **Updates**: how Atelier handles new versions (see below).
  - ComfyUI options: auto-start, auto-restart after crashes, and re-applying Atelier's fix for ComfyUI issue #14365 after updates.
  - Live preview quality, output folder, tag suggestions and download behaviour.
  - **Free VRAM when idle** (15 minutes by default): once nothing has run for that long, Krita included, Atelier unloads ComfyUI's models so games and other apps get the graphics memory back. ComfyUI keeps running, and the next job takes a few seconds longer to start. The status pill's **Free VRAM** does it right away.
  - **Tell me when it's done**: a Windows notification and a short chime when the queue finishes while Atelier isn't the window in front.

## Updates

Atelier checks this repository's Releases twice a day. When a new version is out, an **Update** badge appears in the top bar. **Settings → Updates** lets you choose:

- **Tell me** (the default)
- **Install it automatically**: waits until nothing is generating or downloading
- **Don't check**

If you update by extracting a new zip instead, first use **System → Stop ComfyUI**, then **Quit Atelier**. Extract over the folder and choose *Replace*. If Windows says `logs` is in use, choose *Skip*; the zip has no logs folder. Then start Atelier again.

Updates only come from this GitHub repository over HTTPS. Each zip's SHA-256 is checked before anything changes. Your `data\` folder (settings, keys, history, boards), `logs\` and a ComfyUI installed inside the Atelier folder are never touched. Replaced files are backed up in `data\updates\`; after an update that worked, Atelier keeps the two newest downloads and the two newest backups there and removes older ones.

**Restore previous version** (in **Settings → Updates**, after an update) puts the backed-up files back and restarts Atelier. Your settings, pictures and models stay. If updates were automatic, the setting changes to *Tell me*, so the newer version isn't installed again straight away.

## Where things live

| What | Where |
| --- | --- |
| Atelier settings, history, styles, snippets, profiles, favourites, boards | `data\` inside the Atelier folder |
| Wildcards (one option per line) | `data\wildcards\*.txt` |
| Atelier and ComfyUI logs | `logs\` |
| Generated images | `<ComfyUI>\output\atelier\<date>\` |
| Videos | `<ComfyUI>\output\atelier\video\<date>\` |
| Texture versions, skin masks, maps | next to the source atlas (or the folder in Settings); uploaded atlases: `<ComfyUI>\output\atelier\textures\` |
| Materials (maps, engine exports, README, `material.json`) | `<ComfyUI>\output\atelier\materials\` (or the folder in Settings); prompt textures in `output\atelier\material_textures\` |
| Texture page cache (prepared atlases, about 270 MB for 8192 px; the last three are kept) | `data\texture\` |
| Files replaced by updates (backups) | `data\updates\` |
| Model info and previews | next to each model, as `<name>.civitai.info` and `<name>.preview.jpg` |

## Sending a prompt to Atelier

Another program on the same PC can put a prompt into Atelier for you to review. It lands in the prompt box with your other settings untouched; nothing is generated until you press Generate.

```
POST http://127.0.0.1:8190/api/prompt/send
X-Atelier: 1
Content-Type: application/json

{"positive": "1girl, umbrella, rain, night city", "negative": "lowres, bad hands", "from": "PromptSmith"}
```

| Field | Meaning |
|---|---|
| `positive` (or `prompt`) | The prompt. Required unless `negative` is given. |
| `negative` | The negative prompt. Leave it out to keep the current one. |
| `target` | `create` (default), `t2v` (Text to video), `i2v` (Image to video) or `texture` (the Texture page's Prompt and Negative). |
| `append` | `true` adds to what's already there instead of replacing it. |
| `from` | Your app's name, shown in the "Prompt received" message. |
| `open` | If no Atelier window is open, it opens one and the prompt waits there (default `true`). `false` just leaves the prompt waiting for the next time a window opens (for up to 10 minutes). |

The reply is `{"ok": true, "delivered": "window"}` (shown in an open window), `"opening"` or `"waiting"`. A wrong field gives a 400 with an `error` message. The `X-Atelier: 1` header is required: Atelier refuses requests without it, which keeps websites from sending prompts. Atelier only listens on your own PC, on the port set in Settings (8190 unless changed).

Python example:

```python
import json, urllib.request
req = urllib.request.Request("http://127.0.0.1:8190/api/prompt/send", method="POST",
    data=json.dumps({"positive": "1girl, umbrella, rain", "from": "PromptSmith"}).encode(),
    headers={"Content-Type": "application/json", "X-Atelier": "1"})
print(urllib.request.urlopen(req).read().decode())
```

### Running the Texture page from a script

The Texture page's routes work from scripts too. Every request that changes something (every `POST`) needs the `X-Atelier: 1` header; without it Atelier answers 403 "Missing X-Atelier header".

| Route | Body | Reply |
|---|---|---|
| `POST /api/texture/open` | `{"path": "D:\\Avatar\\body_albedo.png"}` | `key`, `width`, `height`, `cover`, `islands`, `save_folder` |
| `POST /api/texture/grid` | `{"source": key, "tile": 1024, "overlap": 256, "min_cover": 0.02}` | `tiles`: `[number, y, x, cover]` |
| `POST /api/texture/run` | `{"source": key, "settings": {...}, "tiles": [7, 8]}` | the run; an empty `tiles` list runs every tile |
| `POST /api/texture/seeds` | `{"source": key, "settings": {...}, "box": [x, y, size], "count": 4}` | the seed check |
| `GET /api/texture/status` | | `defaults`, `default_model`, `default_controlnet`, `map_presets`, and `run` (`state`, `version`, `stats`) |
| `POST /api/texture/open` with a mask | `{"path": "...face.png", "mask": "...face_skinmask_v01.png"}` | as above, with `masked: true` |
| `POST /api/texture/maps` | `{"source": key, "preset": "poiyomi-body-2k", "from": "...face_v03.png"}` | `folder`, `files`, `note` (the Unity import notes) |
| `POST /api/texture/pack` | `{"source": key, "channels": [{"path": "..."}, {"fill": "0"}, {}, {}]}` | `path` |
| `POST /api/texture/seam` | `{"source": key, "ref": "...", "band": "...", "ref_band": "...", "reach": 256}` | `path`, `stats` (`band_de_before`, `band_de_after`) |

`settings` can be empty or partial: anything left out uses the tested defaults, and an empty `model` or `controlnet` uses `default_model` / `default_controlnet` (found by file name, also in subfolders). Poll `/api/texture/status` until `run.state` is `done` or `error`.

C# example:

```csharp
using var http = new HttpClient();
http.DefaultRequestHeaders.Add("X-Atelier", "1");
var body = new StringContent("{\"positive\": \"1girl, umbrella, rain\", \"from\": \"PromptSmith\"}", Encoding.UTF8, "application/json");
var reply = await http.PostAsync("http://127.0.0.1:8190/api/prompt/send", body);
```

To generate straight away instead, without review, `POST /api/generate` takes `{"request": {"positive": "...", "negative": "...", "model": "file.safetensors"}, "count": 1}` with the same header; anything left out uses defaults.

## For developers

- **Code**: standard-library Python 3.10+, no dependencies. The UI is plain ES modules with no build step.
- **Releasing**: bump `__version__` in `atelier/__init__.py` and `pyproject.toml`, add a CHANGELOG entry, run `python tools/make_release.py`, then create a GitHub Release tagged `v<version>` with `dist/Atelier-<version>.zip` and `dist/SHA256SUMS.txt` attached.
- **Tests**:
  - `python -m pytest`: unit and integration tests against a mock ComfyUI.
  - `python -m tests.ui.smoke`: browser smoke test. Needs Playwright.
- **Layout**:
  - `atelier/app.py` wires the services.
  - `atelier/api/` holds the HTTP routes.
  - `atelier/comfy/` is the ComfyUI client, monitor, supervisor, workflow builder, doctor and patches.
  - `atelier/models/` covers the library, hashing, Civitai, Hugging Face and downloads.
  - `web/` is the UI.
- **Security**:
  - Atelier binds to 127.0.0.1 and checks the Host header.
  - Every state-changing request needs an `X-Atelier` header, and requests from foreign origins are rejected. This stops websites from driving it.
  - Secrets never leave the machine.

## License

Atelier is released under the [MIT License](LICENSE).

Icons are from [Lucide](https://lucide.dev) (ISC). The fonts are Zen Kaku Gothic New and Shippori Mincho (SIL OFL); see `web/fonts/LICENSES.txt`. ComfyUI, the Krita plugin, the tagger and any models you download keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Atelier isn't affiliated with ComfyUI, Krita, Civitai or Hugging Face.
