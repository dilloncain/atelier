"""Media helper for the Studio: runs inside ComfyUI's Python, which ships PyAV (FFmpeg), Pillow and numpy.

Atelier's server is standard library only, so every video and audio operation happens here.
Usage: ``python -I mediaworker.py <command>`` with a JSON request on stdin; the last line of stdout is the JSON
answer: {"ok": true, ...} or {"ok": false, "error": "..."}.

Commands
  probe    duration, size, frame rate, frame count and whether there is sound, for a video or audio file
  frame    one frame of a video as PNG ("first", "last" or a time in seconds)
  prepare  a driving video for Wan-Animate-2: trimmed, re-timed to a fixed frame rate, longest side capped, sound kept
  export   the episode: clips (each trimmed) re-timed and fitted to one size, joined, with their sound and an
           optional music bed mixed under it (fades and ducking), H.264 + AAC in an MP4
"""

from __future__ import annotations

import json
import math
import os
import sys
from fractions import Fraction

try:
    import av
    import numpy as np
    from PIL import Image
except Exception as exc:  # pragma: no cover - environment dependent
    print(json.dumps({"ok": False, "fatal": True,
                      "error": f"ComfyUI's Python is missing a package the Studio needs ({exc})"}))
    sys.exit(0)

RATE = 48000


class Fail(Exception):
    pass


def _open(path: str):
    if not path or not os.path.isfile(path):
        raise Fail(f"File not found: {os.path.basename(path or '')}")
    try:
        return av.open(path)
    except Exception as exc:
        raise Fail(f"Couldn't open {os.path.basename(path)} ({exc}).") from exc


def probe(req: dict) -> dict:
    with _open(req["path"]) as c:
        out: dict = {"duration": float(c.duration / av.time_base) if c.duration else None}
        vs = c.streams.video[0] if c.streams.video else None
        aus = c.streams.audio[0] if c.streams.audio else None
        if vs is not None:
            fps = float(vs.average_rate or vs.guessed_rate or 0) or None
            frames = vs.frames or None
            dur = float(vs.duration * vs.time_base) if vs.duration else out["duration"]
            if not frames and dur and fps:
                frames = int(round(dur * fps))
            out.update(video=True, width=vs.codec_context.width, height=vs.codec_context.height, fps=fps,
                       frames=frames, video_duration=dur)
        else:
            out["video"] = False
        out["audio"] = aus is not None
        if aus is not None:
            out["audio_duration"] = float(aus.duration * aus.time_base) if aus.duration else out["duration"]
        if not out["duration"]:
            out["duration"] = out.get("video_duration") or out.get("audio_duration")
    return out


def frame(req: dict) -> dict:
    where = req.get("at", "first")
    with _open(req["path"]) as c:
        if not c.streams.video:
            raise Fail("That file has no picture.")
        vs = c.streams.video[0]
        target = None if where in ("first", "last") else float(where)
        if target and target > 0.5:
            c.seek(int(max(0.0, target - 1.0) / vs.time_base), stream=vs)
        pick = None
        for f in c.decode(vs):
            if where == "first":
                pick = f
                break
            pick = f
            if target is not None and f.time is not None and f.time >= target:
                break
        if pick is None:
            raise Fail("Couldn't read a frame from that video.")
        img = pick.to_image()
    img.save(req["out"], "PNG")
    return {"out": req["out"], "width": img.width, "height": img.height}


def _fit(img: Image.Image, w: int, h: int, mode: str = "cover") -> Image.Image:
    if img.size == (w, h):
        return img
    if mode == "contain":
        s = min(w / img.width, h / img.height)
        im = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
        canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
        return canvas
    s = max(w / img.width, h / img.height)
    im = img.resize((max(w, round(img.width * s)), max(h, round(img.height * s))), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((x, y, x + w, y + h))


def _frames(path: str, t0: float, t1: float | None, fps: float):
    """Frames of ``path`` between t0 and t1 seconds, re-timed to ``fps`` (repeat or drop the nearest frame)."""
    with _open(path) as c:
        if not c.streams.video:
            return
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        if t0 > 0.5:
            c.seek(int(max(0.0, t0 - 1.0) / vs.time_base), stream=vs)
        n = 0
        prev = None
        for f in c.decode(vs):
            t = f.time if f.time is not None else 0.0
            img = f.to_image()
            if prev is None:
                prev = img
            # every output slot before this frame's time shows the frame before it (sample and hold)
            while t0 + n / fps < t - 1e-4:
                if t1 is not None and t0 + n / fps >= t1 - 1e-6:
                    return
                yield prev
                n += 1
            prev = img
        if prev is None:
            return
        if t1 is None:
            yield prev
            return
        while t0 + n / fps < t1 - 1e-6:          # the end: hold the last frame
            yield prev
            n += 1


def _audio(path: str, t0: float, seconds: float) -> np.ndarray:
    """Stereo float32 at 48 kHz, ``seconds`` long (silence where the file has none)."""
    want = max(0, int(round(seconds * RATE)))
    buf = np.zeros((2, want), dtype=np.float32)
    try:
        c = av.open(path)
    except Exception:
        return buf
    with c:
        if not c.streams.audio:
            return buf
        st = c.streams.audio[0]
        if t0 > 0.5:
            c.seek(int(max(0.0, t0 - 1.0) / st.time_base), stream=st)
        rs = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
        pos = None
        for f in c.decode(st):
            ft = f.time if f.time is not None else 0.0
            for g in rs.resample(f):
                arr = g.to_ndarray().astype(np.float32)
                if pos is None:
                    pos = int(round((ft - t0) * RATE))
                start = pos
                pos += arr.shape[1]
                if pos <= 0:
                    continue
                a0 = max(0, -start)
                s0 = max(0, start)
                n = min(arr.shape[1] - a0, want - s0)
                if n > 0:
                    buf[:, s0:s0 + n] = arr[:2, a0:a0 + n] if arr.shape[0] >= 2 else np.repeat(arr[:1, a0:a0 + n], 2, 0)
                if pos >= want:
                    return buf
    return buf


def _write(out: str, w: int, h: int, fps: float, frames, audio: np.ndarray | None, crf: int = 18) -> dict:
    tmp = out + ".part.mp4"
    c = av.open(tmp, "w")
    try:
        vs = c.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        vs.width, vs.height, vs.pix_fmt = w, h, "yuv420p"
        vs.options = {"crf": str(crf), "preset": "medium"}
        ast = None
        if audio is not None:
            ast = c.add_stream("aac", rate=RATE)
            ast.layout = "stereo"
            ast.bit_rate = 192000
        n = 0
        for img in frames:
            vf = av.VideoFrame.from_image(img.convert("RGB"))
            for p in vs.encode(vf):
                c.mux(p)
            n += 1
        for p in vs.encode():
            c.mux(p)
        if ast is not None and audio is not None and audio.shape[1]:
            chunk = 1024
            data = np.clip(audio, -1.0, 1.0).astype(np.float32)
            for i in range(0, data.shape[1], chunk):
                part = np.ascontiguousarray(data[:, i:i + chunk])
                af = av.AudioFrame.from_ndarray(part, format="fltp", layout="stereo")
                af.sample_rate = RATE
                af.pts = i
                for p in ast.encode(af):
                    c.mux(p)
            for p in ast.encode():
                c.mux(p)
    finally:
        c.close()
    os.replace(tmp, out)
    return {"out": out, "frames": n, "seconds": round(n / fps, 3), "width": w, "height": h, "fps": fps}


def prepare(req: dict) -> dict:
    """A driving video at a fixed frame rate (Wan-Animate-2 works at 16 fps), trimmed and capped."""
    info = probe({"path": req["path"]})
    if not info.get("video"):
        raise Fail("That file has no picture to copy the motion from.")
    fps = float(req.get("fps") or 16)
    t0 = max(0.0, float(req.get("start") or 0))
    end = req.get("end")
    dur = info.get("video_duration") or info["duration"] or 0
    t1 = min(dur, float(end)) if end else dur
    t1 = min(t1, t0 + float(req.get("max_seconds") or 30))
    if t1 - t0 < 0.3:
        raise Fail("That part of the video is too short.")
    longest = int(req.get("longest") or 1280)
    w, h = info["width"], info["height"]
    s = min(1.0, longest / max(w, h))
    w, h = max(16, int(w * s) // 16 * 16), max(16, int(h * s) // 16 * 16)
    frames = (_fit(im, w, h) for im in _frames(req["path"], t0, t1, fps))
    audio = _audio(req["path"], t0, t1 - t0) if info.get("audio") else None
    out = _write(req["out"], w, h, fps, frames, audio)
    return out


def _fade(n: int, rate: int, fade_in: float, fade_out: float) -> np.ndarray:
    env = np.ones(n, dtype=np.float32)
    a, b = min(n, int(fade_in * rate)), min(n, int(fade_out * rate))
    if a:
        env[:a] = np.linspace(0, 1, a, dtype=np.float32)
    if b:
        env[n - b:] *= np.linspace(1, 0, b, dtype=np.float32)
    return env


def export(req: dict) -> dict:
    clips = req.get("clips") or []
    if not clips:
        raise Fail("There are no shots to put together.")
    w, h = int(req.get("width") or 0), int(req.get("height") or 0)
    fps = float(req.get("fps") or 24)
    infos = [probe({"path": c["path"]}) for c in clips]
    if not w or not h:
        w, h = max(i["width"] for i in infos), max(i["height"] for i in infos)
    w, h = w // 2 * 2, h // 2 * 2
    fit = req.get("fit") or "cover"
    spans = []
    for c, i in zip(clips, infos):
        dur = i.get("video_duration") or i["duration"] or 0
        t0 = max(0.0, float(c.get("in") or 0))
        t1 = float(c["out"]) if c.get("out") else dur
        t1 = min(max(t0 + 1 / fps, t1), dur or t1)
        spans.append((c["path"], t0, t1, i))
    total = sum(round((t1 - t0) * fps) for _, t0, t1, _ in spans)
    seconds = total / fps

    def gen():
        for path, t0, t1, _i in spans:
            want = round((t1 - t0) * fps)
            got = 0
            last = None
            for im in _frames(path, t0, t1, fps):
                if got >= want:
                    break
                last = _fit(im, w, h, fit)
                yield last
                got += 1
            while got < want and last is not None:
                yield last
                got += 1

    # sound: each clip's own track (with its volume), then the music bed under it
    mix = np.zeros((2, int(round(seconds * RATE))), dtype=np.float32)
    pos = 0
    for (path, t0, t1, info), c in zip(spans, clips):
        n = round((t1 - t0) * fps)
        length = n / fps
        start = int(round(pos * RATE))
        vol = float(c.get("volume", 1.0))
        if info.get("audio") and vol > 0:
            a = _audio(path, t0, length) * vol
            a *= _fade(a.shape[1], RATE, 0.02, 0.02)          # no clicks at cuts
            mix[:, start:start + a.shape[1]] += a[:, :mix.shape[1] - start]
        pos += length
    voice = np.abs(mix).max(axis=0) if mix.size else None
    music = req.get("music")
    if music and music.get("path"):
        offset = float(music.get("start") or 0)
        mlen = max(0.0, seconds - offset)
        m = _audio(music["path"], float(music.get("in") or 0), mlen) * float(music.get("volume", 0.35))
        m *= _fade(m.shape[1], RATE, float(music.get("fade_in", 1.0)), float(music.get("fade_out", 2.0)))
        s0 = int(round(offset * RATE))
        if music.get("duck", True) and voice is not None:
            # lower the music while clips have sound of their own (a smoothed envelope, ~0.3 s attack/release)
            seg = voice[s0:s0 + m.shape[1]]
            hop = 2400
            env = np.array([seg[i:i + hop].max() if seg[i:i + hop].size else 0 for i in range(0, seg.size, hop)])
            gate = (env > 0.02).astype(np.float32)
            k = np.ones(3, dtype=np.float32) / 3
            gate = np.convolve(gate, k, mode="same")
            gain = 1.0 - 0.6 * np.repeat(gate, hop)[:m.shape[1]]
            if gain.size < m.shape[1]:
                gain = np.pad(gain, (0, m.shape[1] - gain.size), constant_values=1.0)
            m *= gain
        mix[:, s0:s0 + m.shape[1]] += m[:, :mix.shape[1] - s0]
    peak = float(np.abs(mix).max()) if mix.size else 0.0
    if peak > 0.98:
        mix *= 0.98 / peak
    out = _write(req["out"], w, h, fps, gen(), mix)
    out["clips"] = len(clips)
    return out


COMMANDS = {"probe": probe, "frame": frame, "prepare": prepare, "export": export}


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        req = json.loads(sys.stdin.read() or "{}")
        fn = COMMANDS.get(cmd)
        if fn is None:
            raise Fail(f"Unknown command {cmd!r}")
        out = fn(req)
        print(json.dumps({"ok": True, **out}))
    except Fail as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
    except Exception as exc:  # pragma: no cover
        import traceback
        traceback.print_exc()
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))


if __name__ == "__main__":
    main()
