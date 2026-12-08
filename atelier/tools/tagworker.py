"""Danbooru tagger helper. Runs inside ComfyUI's Python (torch, Pillow, safetensors, timm).

Started as ``python tagworker.py <weights.safetensors> <tags.csv> <config.json>``.
Prints one JSON line when ready (or a fatal error), then answers one JSON
request per line on stdin: {"image": path} -> {"ok": true, "rating": {...},
"general": [[tag, score], ...], "character": [[tag, score], ...]}.

Preprocessing follows SmilingWolf's reference (neggles/wdv3-timm): pad to a
white square, resize to 448, normalise to [-1, 1], then RGB -> BGR.
"""

import csv
import json
import sys

_out = sys.stdout
sys.stdout = sys.stderr  # libraries that print must not corrupt the JSON channel


def send(obj):
    _out.write(json.dumps(obj) + "\n")
    _out.flush()


GENERAL_MIN, CHARACTER_MIN = 0.15, 0.30   # the UI filters further with its own sliders

try:
    import timm
    import torch
    from PIL import Image
    from safetensors.torch import load_file
except Exception as exc:  # pragma: no cover - environment dependent
    send({"ok": False, "fatal": True, "error": f"{type(exc).__name__}: {exc}"})
    sys.exit(1)


def load(weights, tags_csv, config_json):
    with open(config_json, encoding="utf-8") as f:
        cfg = json.load(f)
    args = dict(cfg.get("model_args") or {})
    if "ref_feat_shape" in args:
        args["ref_feat_shape"] = tuple(args["ref_feat_shape"])
    model = timm.create_model(cfg["architecture"], pretrained=False, num_classes=cfg["num_classes"], **args)
    state = load_file(weights)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if len(missing) > 4:
        raise RuntimeError(f"weights don't match {cfg['architecture']} ({len(missing)} missing)")
    names, cats = [], []
    with open(tags_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            names.append(row["name"])
            cats.append(int(row["category"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = model.eval().to(device=device, dtype=dtype)
    size = int((cfg.get("pretrained_cfg") or {}).get("input_size", [3, 448, 448])[-1])
    return model, names, cats, device, dtype, size


def prepare(path, size, device, dtype):
    with Image.open(path) as im:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
    w, h = im.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(im, ((side - w) // 2, (side - h) // 2))
    canvas = canvas.resize((size, size), Image.BICUBIC)
    data = torch.frombuffer(bytearray(canvas.tobytes()), dtype=torch.uint8).view(size, size, 3)
    x = data.permute(2, 0, 1).float().div(255.0).sub(0.5).div(0.5)
    x = x[[2, 1, 0]]  # RGB -> BGR, as the model was trained
    return x.unsqueeze(0).to(device=device, dtype=dtype)


def main():
    try:
        model, names, cats, device, dtype, size = load(*sys.argv[1:4])
    except Exception as exc:
        send({"ok": False, "fatal": True, "error": f"{type(exc).__name__}: {exc}"})
        return
    send({"ok": True, "ready": True, "device": device.type, "tags": len(names)})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            with torch.inference_mode():
                probs = torch.sigmoid(model(prepare(req["image"], size, device, dtype)).float())[0].cpu().tolist()
            rating, general, character = {}, [], []
            for name, cat, p in zip(names, cats, probs, strict=False):
                if cat == 9:
                    rating[name] = round(p, 4)
                elif cat == 4 and p >= CHARACTER_MIN:
                    character.append([name, round(p, 4)])
                elif cat == 0 and p >= GENERAL_MIN:
                    general.append([name, round(p, 4)])
            general.sort(key=lambda t: -t[1])
            character.sort(key=lambda t: -t[1])
            send({"ok": True, "rating": rating, "general": general, "character": character})
        except Exception as exc:
            send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
