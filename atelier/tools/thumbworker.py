"""Thumbnail helper — runs inside ComfyUI's Python, which ships Pillow.

Reads one JSON request per line on stdin: {"src": path, "dst": path, "w": width}
and answers one JSON line: {"ok": true} or {"ok": false, "error": "..."}.
"""

import json
import os
import sys

try:
    from PIL import Image, ImageOps
except Exception as exc:  # pragma: no cover - environment dependent
    sys.stdout.write(json.dumps({"ok": False, "fatal": True, "error": f"Pillow unavailable: {exc}"}) + "\n")
    sys.stdout.flush()
    sys.exit(1)


def make(src: str, dst: str, width: int) -> None:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        im.thumbnail((width, width * 4), Image.LANCZOS)
        if im.mode not in ("RGB", "RGBA"):
            im = im.convert("RGBA" if "A" in im.mode else "RGB")
        tmp = dst + ".tmp"
        im.save(tmp, "WEBP", quality=82, method=4)
    os.replace(tmp, dst)


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            make(req["src"], req["dst"], int(req.get("w", 384)))
            out = {"ok": True}
        except Exception as exc:  # report and keep serving
            out = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
