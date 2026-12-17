"""The Studio's engines: local models that ComfyUI runs with its own built-in nodes.

Every graph follows ComfyUI's official workflow template for that model (``comfyui-workflow-templates``
0.11.126, exported to API format and checked node by node), with Atelier's choices filled in:

* **ltx** — LTX-2.5 22B distilled (Lightricks, LTX-2.x Community Licence): video *with sound* from text, from a
  first frame, or between key frames. Two stages: half-size, then a 2x latent upscale. A *draft* stops after the
  first stage, so the same seed later "finishes" into the same shot at full size (Fain's low-res-first habit).
* **animate** — Wan-Animate-2 distilled (int8): a character picture acts out a driving video (you, filmed on a
  phone), keeping the video's sound.
* **talk** — InfiniteTalk on Wan 2.1 I2V 14B: a picture speaks a voice clip, any length, in 81-frame windows.
* **music** — ACE-Step 1.5 XL turbo: songs or instrumentals from tags and lyrics.
* **upscale** — SeedVR2 3B (int8): video upscaling, chunked over time so long clips fit in VRAM.
* **keyframe** — FLUX.2 Klein 4B (Apache-2.0): one picture from several references (character sheet, props,
  place), the "ingredients" of a shot, to start it from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .graph import Graph, Ref
from .video import FILES as VIDEO_FILES
from .video import NEGATIVE_DEFAULT, VFile

LTX = "https://huggingface.co/Lightricks/LTX-2.5/resolve/main"
ANIM = "https://huggingface.co/Comfy-Org/Wan-Animate-2/resolve/main"
W21 = "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files"
ACE = "https://huggingface.co/Comfy-Org/ace_step_1.5_ComfyUI_files/resolve/main/split_files"
SVR = "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main"

FILES: dict[str, VFile] = {
    "umt5": VIDEO_FILES["umt5"],
    "vae21": VIDEO_FILES["vae21"],
    # LTX-2.5 (gated on Hugging Face: accept the licence once, then a token in Settings)
    "ltx_unet": VFile("diffusion_models", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
                      f"{LTX}/diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
                      21_504_034_224),
    "ltx_te": VFile("text_encoders", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
                    f"{LTX}/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", 15_372_969_374),
    "ltx_vae": VFile("vae", "ltx-2.5-video-vae-bf16.safetensors", f"{LTX}/vae/ltx-2.5-video-vae-bf16.safetensors",
                     1_472_223_346),
    "ltx_avae": VFile("vae", "ltx-2.5-audio-vae-bf16.safetensors", f"{LTX}/vae/ltx-2.5-audio-vae-bf16.safetensors",
                      364_866_540),
    "ltx_up": VFile("latent_upscale_models", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
                    f"{LTX}/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", 995_778_752),
    # Wan-Animate-2 (distilled, int8)
    "anim_unet": VFile("diffusion_models", "wan_animate_2_distill_int8_convrot.safetensors",
                       f"{ANIM}/diffusion_models/wan_animate_2_distill_int8_convrot.safetensors", 16_653_175_528),
    "clip_vision_h": VFile("clip_vision", "clip_vision_h.safetensors", f"{ANIM}/clip_vision/clip_vision_h.safetensors",
                           1_264_219_396),
    # InfiniteTalk (Wan 2.1 I2V 14B 480p + audio patch)
    "talk_unet": VFile("diffusion_models", "Wan2_1-I2V-14B-480p_fp8_e4m3fn_scaled_KJ.safetensors",
                       "https://huggingface.co/Kijai/WanVideo_comfy_fp8_scaled/resolve/main/I2V/"
                       "Wan2_1-I2V-14B-480p_fp8_e4m3fn_scaled_KJ.safetensors", 16_643_349_018),
    "talk_patch": VFile("model_patches", "wan2.1_infiniteTalk_single_fp16.safetensors",
                        f"{W21}/model_patches/wan2.1_infiniteTalk_single_fp16.safetensors", 5_125_258_232),
    "wav2vec": VFile("audio_encoders", "wav2vec2-chinese-base_fp16.safetensors",
                     "https://huggingface.co/Kijai/wav2vec2_safetensors/resolve/main/wav2vec2-chinese-base_fp16.safetensors",
                     190_115_368),
    "talk_lora": VFile("loras", "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
                       f"{ANIM}/loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors", 738_005_744),
    # ACE-Step 1.5 XL turbo
    "ace_unet": VFile("diffusion_models", "acestep_v1.5_xl_turbo_bf16.safetensors",
                      f"{ACE}/diffusion_models/acestep_v1.5_xl_turbo_bf16.safetensors", 9_974_719_892),
    "ace_vae": VFile("vae", "ace_1.5_vae.safetensors", f"{ACE}/vae/ace_1.5_vae.safetensors", 337_431_732),
    "ace_te1": VFile("text_encoders", "qwen_0.6b_ace15.safetensors", f"{ACE}/text_encoders/qwen_0.6b_ace15.safetensors",
                     1_191_588_248),
    "ace_te2": VFile("text_encoders", "qwen_4b_ace15.safetensors", f"{ACE}/text_encoders/qwen_4b_ace15.safetensors",
                     8_379_154_232),
    # SeedVR2 3B
    "svr_unet": VFile("diffusion_models", "seedvr2_3b_int8_convrot.safetensors",
                      f"{SVR}/diffusion_models/seedvr2_3b_int8_convrot.safetensors", 3_458_259_704),
    "svr_vae": VFile("vae", "seedvr2_ema_vae_fp16.safetensors", f"{SVR}/vae/seedvr2_ema_vae_fp16.safetensors",
                     501_324_814),
    # FLUX.2 Klein 4B (Apache-2.0); its text encoder is the same Qwen3 4B as Z-Image's
    "klein_unet": VFile("diffusion_models", "flux-2-klein-4b-fp8.safetensors",
                        "https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/resolve/main/flux-2-klein-4b-fp8.safetensors",
                        4_070_624_520),
    "klein_te": VFile("text_encoders", "qwen_3_4b.safetensors",
                      "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors",
                      8_044_982_048),
    "klein_vae": VFile("vae", "flux2-vae.safetensors",
                       "https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors",
                       336_213_556),
}


@dataclass(frozen=True)
class Engine:
    key: str
    label: str
    blurb: str
    files: tuple[str, ...]
    nodes: tuple[str, ...]          # ComfyUI nodes it needs (checked against /object_info)
    licence: str
    source: str
    gated: bool = False


ENGINES: dict[str, Engine] = {e.key: e for e in (
    Engine("ltx", "LTX-2.5", "Video with sound (voices, effects, music) from text, a first frame or key frames. "
           "Up to 20 s a shot. Drafts at half size, then finish the take you like.",
           ("ltx_unet", "ltx_te", "ltx_vae", "ltx_avae", "ltx_up"),
           ("EmptyLTXVLatentVideo", "LTXVImgToVideoInplace", "LTXVAddGuide", "LTXVLatentUpsampler", "LTXVAudioVAEDecode"),
           "LTX-2.x Community Licence (free under $10M a year)", "Lightricks on Hugging Face", gated=True),
    Engine("animate", "Wan-Animate-2", "Motion from your own video: your character acts out what you filmed, "
           "with the clip's sound.", ("anim_unet", "clip_vision_h", "umt5", "vae21"),
           ("WanAnimate2ToVideo", "WanAnimate2Cache", "LoadVideo"), "Apache-2.0", "Comfy-Org on Hugging Face"),
    Engine("talk", "InfiniteTalk", "Lip sync: a character picture speaks a voice clip of any length.",
           ("talk_unet", "talk_patch", "wav2vec", "talk_lora", "umt5", "vae21"),
           ("WanInfiniteTalkToVideo", "AudioEncoderLoader", "ModelPatchLoader", "LoadAudio"), "Apache-2.0",
           "Kijai and Comfy-Org on Hugging Face"),
    Engine("music", "ACE-Step 1.5", "Music for the episode: songs with lyrics, or instrumentals, from a few style tags.",
           ("ace_unet", "ace_vae", "ace_te1", "ace_te2"), ("TextEncodeAceStepAudio1.5", "EmptyAceStep1.5LatentAudio"),
           "MIT", "Comfy-Org on Hugging Face"),
    Engine("upscale", "SeedVR2", "Sharpens and upscales a finished shot or the whole episode, 2x by default.",
           ("svr_unet", "svr_vae"), ("SeedVR2Preprocess", "SeedVR2Conditioning", "SeedVR2TemporalChunk"),
           "Apache-2.0", "Comfy-Org on Hugging Face"),
    Engine("keyframe", "FLUX.2 Klein 4B", "Makes a shot's first frame from its references: the character sheet, "
           "props and place, described in one sentence.", ("klein_unet", "klein_te", "klein_vae"),
           ("ReferenceLatent", "EmptyFlux2LatentImage", "Flux2Scheduler"), "Apache-2.0", "Black Forest Labs"),
)}

LTX_NEGATIVE = ("blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, "
                "grainy texture, distorted faces, deformed hands, flickering, jittery motion, text, watermark")
LTX_SIGMAS_1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
LTX_SIGMAS_2 = "0.85, 0.7250, 0.4219, 0.0"
LTX_FPS = 24
ANIM_FPS = 16
TALK_FPS = 25
TALK_WINDOW = 81
TALK_MOTION = 9
ANIME_STYLE = "Japanese anime style, cel shading, clean line art"


def fname(key: str) -> str:
    return FILES[key].name


def ltx_frames(seconds: float) -> int:
    """LTX wants 8n+1 frames."""
    n = max(9, int(round(seconds * LTX_FPS)))
    return int(round((n - 1) / 8)) * 8 + 1


def wan_frames(seconds: float, fps: int) -> int:
    n = max(5, int(round(seconds * fps)))
    return (n - 1) // 4 * 4 + 1


def _video_out(g: Graph, images: Ref, fps: float, prefix: str, audio: Ref | None = None) -> Ref:
    v = g.add("CreateVideo", images=images, audio=audio, fps=float(fps), bit_depth=8, color_space="sRGB",
              chroma_subsampling="auto", codec="none")
    return g.add("SaveVideo", video=v, filename_prefix=prefix, format="auto", codec="auto", **{"format.codec": "auto"})


def _load_image(g: Graph, name: str) -> Ref:
    return g.add("LoadImage", image=name)


# --------------------------------------------------------------------------------------------- LTX-2.5
def build_ltx(*, prompt: str, negative: str, width: int, height: int, seconds: float, seed: int, prefix: str,
              first: str | None = None, last: str | None = None, draft: bool = False,
              guide_strength: float = 0.7) -> tuple[dict[str, Any], list]:
    """Text to video, first frame to video, or first/last key frames to video, all with sound.

    Full quality renders half-size and doubles it with the latent upscaler (as Lightricks' template does).
    ``draft`` stops after the half-size pass, so a draft and its finished version share the first pass exactly.
    With a last frame the template's single-pass key-frame graph is used instead (LTXVAddGuide at 0 and -1).
    """
    g = Graph()
    frames = ltx_frames(seconds)
    unet = g.add("UNETLoader", unet_name=fname("ltx_unet"), weight_dtype="default")
    vae = g.add("VAELoader", vae_name=fname("ltx_vae"))
    avae = g.add("VAELoader", vae_name=fname("ltx_avae"))
    clip = g.add("CLIPLoader", clip_name=fname("ltx_te"), type="ltxv", device="default")
    pos = g.add("CLIPTextEncode", text=prompt, clip=clip)
    neg = g.add("CLIPTextEncode", text=negative or LTX_NEGATIVE, clip=clip)
    cond = g.add("LTXVConditioning", positive=pos, negative=neg, frame_rate=float(LTX_FPS))

    def prep(name: str, w: int, h: int) -> Ref:
        img = _load_image(g, name)
        img = g.add("ResizeImageMaskNode", input=img, scale_method="lanczos", **{
            "resize_type": "scale dimensions", "resize_type.width": w, "resize_type.height": h,
            "resize_type.crop": "center"})
        return g.add("LTXVPreprocess", image=img, img_compression=18)

    def sample(guider_pos: Ref, guider_neg: Ref, latent: Ref, sigmas: str, noise_seed: int, ancestral_node: bool) -> Ref:
        guider = g.add("LTXVDualCFGGuider", model=unet, positive=guider_pos, negative=guider_neg, video_cfg=1.0,
                       audio_cfg=1.0)
        sampler = (g.add("SamplerEulerAncestral", eta=0.0, s_noise=1.0) if ancestral_node
                   else g.add("KSamplerSelect", sampler_name="euler_ancestral"))
        return g.add("SamplerCustomAdvanced", noise=g.add("RandomNoise", noise_seed=noise_seed), guider=guider,
                     sampler=sampler, sigmas=g.add("ManualSigmas", sigmas=sigmas), latent_image=latent)

    alat = g.add("LTXVEmptyLatentAudio", frames_number=frames, frame_rate=LTX_FPS, batch_size=1, audio_vae=avae)
    if last:
        # key frames: one pass at full size, guides at the first and last frame
        lat = g.add("EmptyLTXVLatentVideo", width=width, height=height, length=frames, batch_size=1)
        p, n = cond, cond.o(1)
        if first:
            gd = g.add("LTXVAddGuide", positive=p, negative=n, vae=vae, latent=lat, image=prep(first, width, height),
                       frame_idx=0, strength=guide_strength)
            p, n, lat = gd, gd.o(1), gd.o(2)
        gd = g.add("LTXVAddGuide", positive=p, negative=n, vae=vae, latent=lat, image=prep(last, width, height),
                   frame_idx=-1, strength=guide_strength)
        av = g.add("LTXVConcatAVLatent", video_latent=gd.o(2), audio_latent=alat)
        s = sample(gd, gd.o(1), av, LTX_SIGMAS_1, seed, True)
        g.stage(s, "Filming with sound", 10)
        sep = g.add("LTXVSeparateAVLatent", av_latent=s.o(1))
        crop = g.add("LTXVCropGuides", positive=gd, negative=gd.o(1), latent=sep)
        video_latent, audio_latent = crop.o(2), sep.o(1)
    else:
        lat = g.add("EmptyLTXVLatentVideo", width=width // 2, height=height // 2, length=frames, batch_size=1)
        img = prep(first, width, height) if first else None
        if img is not None:
            lat = g.add("LTXVImgToVideoInplace", vae=vae, image=img, latent=lat, strength=guide_strength, bypass=False)
        av = g.add("LTXVConcatAVLatent", video_latent=lat, audio_latent=alat)
        s1 = sample(cond, cond.o(1), av, LTX_SIGMAS_1, seed, False)
        g.stage(s1, "Filming with sound" if draft else "Filming a draft", 10 if draft else 6)
        sep = g.add("LTXVSeparateAVLatent", av_latent=s1)
        if draft:
            video_latent, audio_latent = sep, sep.o(1)
        else:
            up = g.add("LTXVLatentUpsampler", samples=sep, vae=vae,
                       upscale_model=g.add("LatentUpscaleModelLoader", model_name=fname("ltx_up")))
            if img is not None:
                up = g.add("LTXVImgToVideoInplace", vae=vae, image=img, latent=up, strength=1.0, bypass=False)
            av2 = g.add("LTXVConcatAVLatent", video_latent=up, audio_latent=sep.o(1))
            s2 = sample(cond, cond.o(1), av2, LTX_SIGMAS_2, seed + 1, False)
            g.stage(s2, "Adding full-size detail", 4)
            sep2 = g.add("LTXVSeparateAVLatent", av_latent=s2)
            video_latent, audio_latent = sep2, sep2.o(1)
    dec = g.add("VAEDecodeTiled", samples=video_latent, vae=vae, tile_size=512, overlap=64, temporal_size=64,
                temporal_overlap=16)
    g.stage(dec, "Decoding", 1)
    aud = g.add("LTXVAudioVAEDecode", samples=audio_latent, audio_vae=avae)
    _video_out(g, dec, LTX_FPS, prefix, aud)
    return g.result()


# --------------------------------------------------------------------------------------------- Wan-Animate-2
def build_animate(*, prompt: str, motion: str, negative: str, reference: str, driving: str, width: int, height: int,
                  frames: int, seed: int, prefix: str, pose_strength: float = 1.0,
                  steps: int = 10) -> tuple[dict[str, Any], list]:
    """The character in ``reference`` performs ``driving`` (a 16 fps video Atelier prepared), keeping its sound."""
    g = Graph()
    unet = g.add("UNETLoader", unet_name=fname("anim_unet"), weight_dtype="default")
    model = unet
    if frames > 81:      # longer clips: sliding context windows, as the template's switch does
        model = g.add("ContextWindowsManual", model=unet, context_length=21, context_overlap=8,
                      context_schedule="standard_static", context_stride=1, closed_loop=False, fuse_method="pyramid",
                      dim=2, freenoise=True, cond_retain_index_list="0", split_conds_to_windows=False,
                      latent_retain_index_list="", causal_window_fix=True)
    cache = g.add("WanAnimate2Cache", model=model, device="gpu", dtype="int8")
    shifted = g.add("ModelSamplingSD3", model=cache, shift=5.0)
    clip = g.add("CLIPLoader", clip_name=fname("umt5"), type="wan", device="default")
    vae = g.add("VAELoader", vae_name=fname("vae21"))
    cv = g.add("CLIPVisionLoader", clip_name=fname("clip_vision_h"))
    video = g.add("LoadVideo", file=driving)
    comps = g.add("GetVideoComponents", video=video)
    pose = g.add("ResizeImageMaskNode", input=comps, scale_method="area", **{
        "resize_type": "scale dimensions", "resize_type.width": width, "resize_type.height": height,
        "resize_type.crop": "center"})
    ref = g.add("ResizeImageMaskNode", input=_load_image(g, reference), scale_method="area", **{
        "resize_type": "scale dimensions", "resize_type.width": width, "resize_type.height": height,
        "resize_type.crop": "center"})
    cve_ref = g.add("CLIPVisionEncode", clip_vision=cv, image=ref, crop="none")
    cve_pose = g.add("CLIPVisionEncode", clip_vision=cv, image=g.add("ImageFromBatch", image=pose, batch_index=0,
                                                                     length=1), crop="none")
    pos = g.add("CLIPTextEncode", text=prompt, clip=clip)
    neg = g.add("CLIPTextEncode", text=negative or NEGATIVE_DEFAULT, clip=clip)
    pos_pose = g.add("CLIPTextEncode", text=motion or "a reference video of a person moving", clip=clip)
    anim = g.add("WanAnimate2ToVideo", positive=pos, negative=neg, vae=vae, reference_image=ref, pose_video=pose,
                 clip_vision_output=cve_ref, positive_pose=pos_pose, clip_vision_output_pose=cve_pose,
                 width=width, height=height, length=frames, batch_size=1, video_frame_offset=0,
                 pose_strength=pose_strength, pose_start_percent=0.0, pose_end_percent=1.0,
                 reference_image_strength=1.0)
    sched = g.add("BasicScheduler", model=cache, scheduler="simple", steps=steps, denoise=1.0)
    s = g.add("SamplerCustom", model=shifted, add_noise=True, noise_seed=seed, cfg=1.0, positive=anim,
              negative=anim.o(1), sampler=g.add("KSamplerSelect", sampler_name="lcm"), sigmas=sched,
              latent_image=anim.o(2))
    g.stage(s, "Acting out your video", 10)
    trim = g.add("TrimVideoLatent", samples=s, trim_amount=anim.o(3))
    dec = g.add("VAEDecode", samples=trim, vae=vae)
    g.stage(dec, "Decoding", 1)
    _video_out(g, dec, ANIM_FPS, prefix, comps.o(1))
    return g.result()


# --------------------------------------------------------------------------------------------- InfiniteTalk
def talk_windows(total: int) -> list[int]:
    """Frame counts of each 81-frame window so the joined clip covers ``total`` frames (9 frames overlap)."""
    total = max(5, total)
    first = min(TALK_WINDOW, -(-(total - 1) // 4) * 4 + 1)
    out, have = [first], first
    while have < total:
        need = total - have + TALK_MOTION
        n = min(TALK_WINDOW, max(13, -(-(need - 1) // 4) * 4 + 1))
        out.append(n)
        have += n - TALK_MOTION
    return out


def build_talk(*, prompt: str, image: str, audio: str, audio_seconds: float, width: int, height: int, seed: int,
               prefix: str, audio_scale: float = 1.0, steps: int = 6, max_seconds: float = 60.0) -> tuple[dict[str, Any], list]:
    g = Graph()
    total = int(min(audio_seconds, max_seconds) * TALK_FPS)
    unet = g.add("UNETLoader", unet_name=fname("talk_unet"), weight_dtype="default")
    model = g.add("LoraLoaderModelOnly", model=unet, lora_name=fname("talk_lora"), strength_model=1.0)
    patch = g.add("ModelPatchLoader", name=fname("talk_patch"))
    clip = g.add("CLIPLoader", clip_name=fname("umt5"), type="wan", device="default")
    vae = g.add("VAELoader", vae_name=fname("vae21"))
    pos = g.add("CLIPTextEncode", text=prompt, clip=clip)
    neg = g.add("ConditioningZeroOut", conditioning=pos)
    sound = g.add("LoadAudio", audio=audio)
    enc = g.add("AudioEncoderEncode", audio_encoder=g.add("AudioEncoderLoader", audio_encoder_name=fname("wav2vec")),
                audio=sound)
    img = _load_image(g, image)
    all_frames: Ref | None = None
    windows = talk_windows(total)
    for i, length in enumerate(windows):
        it = g.add("WanInfiniteTalkToVideo", model=model, model_patch=patch, positive=pos, negative=neg, vae=vae,
                   width=width, height=height, length=length, start_image=img, audio_encoder_output_1=enc,
                   motion_frame_count=TALK_MOTION, audio_scale=audio_scale, previous_frames=all_frames,
                   mode="single_speaker")
        guider = g.add("CFGGuider", model=it, positive=it.o(1), negative=it.o(2), cfg=1.0)
        sched = g.add("BasicScheduler", model=it, scheduler="normal", steps=steps, denoise=1.0)
        s = g.add("SamplerCustomAdvanced", noise=g.add("RandomNoise", noise_seed=seed + i), guider=guider,
                  sampler=g.add("KSamplerSelect", sampler_name="euler"), sigmas=sched, latent_image=it.o(3))
        g.stage(s, f"Lip sync, part {i + 1} of {len(windows)}" if len(windows) > 1 else "Lip sync", 10)
        dec = g.add("VAEDecode", samples=s, vae=vae)
        if all_frames is None:
            all_frames = dec
        else:
            new = g.add("ImageFromBatch", image=dec, batch_index=it.o(4), length=4096)
            all_frames = g.add("BatchImagesNode", **{"images.image0": all_frames, "images.image1": new})
    assert all_frames is not None
    _video_out(g, all_frames, TALK_FPS, prefix, sound)
    return g.result()


# --------------------------------------------------------------------------------------------- ACE-Step
def build_music(*, tags: str, lyrics: str, seconds: float, seed: int, prefix: str, bpm: int = 120,
                keyscale: str = "C major", language: str = "en", steps: int = 8) -> tuple[dict[str, Any], list]:
    g = Graph()
    seconds = float(max(5, min(300, round(seconds))))
    unet = g.add("UNETLoader", unet_name=fname("ace_unet"), weight_dtype="default")
    model = g.add("ModelSamplingAuraFlow", model=unet, shift=3.0, sampling="flow")
    clip = g.add("DualCLIPLoader", clip_name1=fname("ace_te1"), clip_name2=fname("ace_te2"), type="ace",
                 device="default")
    vae = g.add("VAELoader", vae_name=fname("ace_vae"))
    pos = g.add("TextEncodeAceStepAudio1.5", clip=clip, tags=tags, lyrics=lyrics or "[Instrumental]", seed=seed,
                bpm=bpm, duration=seconds, timesignature="4", language=language, keyscale=keyscale,
                generate_audio_codes=True, cfg_scale=2.0, temperature=0.85, top_p=0.9, top_k=0, min_p=0.0)
    neg = g.add("ConditioningZeroOut", conditioning=pos)
    lat = g.add("EmptyAceStep1.5LatentAudio", seconds=seconds, batch_size=1)
    ks = g.add("KSampler", model=model, positive=pos, negative=neg, latent_image=lat, seed=seed, steps=steps, cfg=1.0,
               sampler_name="euler", scheduler="simple", denoise=1.0)
    g.stage(ks, "Composing", 10)
    dec = g.add("VAEDecodeAudio", samples=ks, vae=vae)
    g.add("SaveAudioAdvanced", audio=dec, filename_prefix=prefix, format="mp3", **{"format.quality": "V0"})
    return g.result()


# --------------------------------------------------------------------------------------------- SeedVR2
def build_upscale(*, video: str, scale: float, seed: int, prefix: str) -> tuple[dict[str, Any], list]:
    g = Graph()
    vae = g.add("VAELoader", vae_name=fname("svr_vae"))
    unet = g.add("UNETLoader", unet_name=fname("svr_unet"), weight_dtype="default")
    comps = g.add("GetVideoComponents", video=g.add("LoadVideo", file=video))
    big = g.add("ResizeImageMaskNode", input=comps, scale_method="lanczos",
                **{"resize_type": "scale by multiplier", "resize_type.multiplier": float(scale)})
    pre = g.add("SeedVR2Preprocess", resized_images=big)
    lat = g.add("VAEEncode", pixels=pre, vae=vae)
    chunk = g.add("SeedVR2TemporalChunk", latent=lat, temporal_overlap=0, chunking_mode="auto")
    cond = g.add("SeedVR2Conditioning", model=unet, vae_conditioning=chunk)
    ks = g.add("KSampler", model=unet, positive=cond, negative=cond.o(1), latent_image=chunk, seed=seed, steps=1,
               cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0)
    g.stage(ks, "Upscaling", 10)
    merged = g.add("SeedVR2TemporalMerge", latents=ks, temporal_overlap=chunk.o(1))
    dec = g.add("VAEDecode", samples=merged, vae=vae)
    g.stage(dec, "Decoding", 2)
    post = g.add("SeedVR2PostProcessing", images=dec, original_resized_images=big, color_correction_method="lab")
    v = g.add("CreateVideo", images=post, audio=comps.o(1), fps=comps.o(2), bit_depth=8, color_space="sRGB",
              chroma_subsampling="auto", codec="none")
    g.add("SaveVideo", video=v, filename_prefix=prefix, format="auto", codec="auto", **{"format.codec": "auto"})
    return g.result()


# --------------------------------------------------------------------------------------------- FLUX.2 Klein
def build_keyframe(*, instruction: str, references: list[str], width: int, height: int, seed: int, prefix: str,
                   steps: int = 4) -> tuple[dict[str, Any], list]:
    """One picture from up to six reference pictures, following ``instruction`` (they are Figure 1, 2, ... in it)."""
    g = Graph()
    unet = g.add("UNETLoader", unet_name=fname("klein_unet"), weight_dtype="default")
    clip = g.add("CLIPLoader", clip_name=fname("klein_te"), type="flux2", device="default")
    vae = g.add("VAELoader", vae_name=fname("klein_vae"))
    pos = g.add("CLIPTextEncode", text=instruction, clip=clip)
    neg = g.add("ConditioningZeroOut", conditioning=pos)
    for name in references[:6]:
        img = g.add("ImageScaleToTotalPixels", image=_load_image(g, name), upscale_method="lanczos", megapixels=1.0,
                    resolution_steps=1)
        lat = g.add("VAEEncode", pixels=img, vae=vae)
        pos = g.add("ReferenceLatent", conditioning=pos, latent=lat)
        neg = g.add("ReferenceLatent", conditioning=neg, latent=lat)
    w, h = width // 16 * 16, height // 16 * 16
    s = g.add("SamplerCustomAdvanced", noise=g.add("RandomNoise", noise_seed=seed),
              guider=g.add("CFGGuider", model=unet, positive=pos, negative=neg, cfg=1.0),
              sampler=g.add("KSamplerSelect", sampler_name="euler"),
              sigmas=g.add("Flux2Scheduler", steps=steps, width=w, height=h),
              latent_image=g.add("EmptyFlux2LatentImage", width=w, height=h, batch_size=1))
    g.stage(s, "Composing the frame", 10)
    dec = g.add("VAEDecode", samples=s, vae=vae)
    g.add("SaveImage", images=dec, filename_prefix=prefix)
    return g.result()
