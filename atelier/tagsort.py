"""Put a booru-style prompt's tags into a consistent, model-appropriate order.

Illustrious and NoobAI were trained on Danbooru captions, where earlier tags carry more weight.
NoobAI's model card gives the order ``<1girl/1boy/...>, <character>, <series>, <artists>, <special
tags>, <general tags>``, and Illustrious prompts conventionally open with the quality tags. Pony
expects its ``score_*`` tags first, then ``source_*`` and ``rating_*``. Within each group the user's
own order is kept, so nothing they wrote moves further than it needs to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

QUALITY = {"masterpiece", "best quality", "high quality", "amazing quality", "great quality", "good quality",
           "normal quality", "very aesthetic", "aesthetic", "displeasing", "very displeasing", "absurdres",
           "highres", "incredibly absurdres", "newest", "recent", "mid", "early", "old", "very awa",
           "ultra detailed", "ultra-detailed", "extremely detailed", "detailed", "8k", "4k", "hdr", "uhd",
           "best aesthetic", "safe", "sensitive", "nsfw", "general", "questionable", "explicit", "lowres"}
COUNT = re.compile(r"^(\d+\+?(girl|boy|other)s?|solo|solo focus|multiple (girls|boys|others)|no humans|"
                   r"everyone|couple|duo|trio|group)$")
GROUPS: list[tuple[str, re.Pattern[str]]] = [
    ("framing", re.compile(r"\b(shot|body|close-up|closeup|portrait|from (above|below|side|behind)|pov|dutch angle|"
                           r"wide shot|profile|full body|upper body|lower body|cowboy|feet out of frame|head out of frame|"
                           r"face focus|foreshortening|fisheye|panorama|straight-on|three-quarter view|zoom)\b")),
    ("expression and pose", re.compile(r"\b(smile|smiling|blush|grin|frown|crying|tears|open mouth|closed mouth|"
                                       r"closed eyes|looking|expression|angry|sad|happy|surprised|embarrassed|"
                                       r"wink|pout|smirk|laughing|standing|sitting|lying|kneeling|squatting|walking|"
                                       r"running|jumping|leaning|arms?|hands?|holding|pose|posing|spread|crossed|"
                                       r"reaching|pointing|waving|peace sign|v\b|hug|on back|on stomach|on side|"
                                       r"head tilt|tongue|teeth|fang)\b")),
    ("clothing", re.compile(r"\b(dress|shirt|skirt|pants|shorts|jacket|coat|hoodie|sweater|uniform|kimono|"
                            r"bikini|swimsuit|leotard|bodysuit|armor|cape|cloak|robe|apron|vest|suit|tie|necktie|"
                            r"bow|ribbon|hat|cap|helmet|hood|gloves|boots|shoes|sneakers|heels|sandals|socks|"
                            r"thighhighs|kneehighs|pantyhose|stockings|legwear|footwear|sleeves|collar|choker|"
                            r"necklace|earrings|jewelry|bracelet|ring|glasses|eyewear|mask|headband|hairband|"
                            r"hair ornament|hairclip|scarf|belt|bag|underwear|bra|panties|lingerie|clothes|"
                            r"outfit|costume|naked|nude|topless|bare shoulders|cleavage|neckline|frills|lace|"
                            r"serafuku|maid|nun|bunny|halo)\b")),
    ("appearance", re.compile(r"\b(hair|bangs|ponytail|twintails|braid|bun|ahoge|sidelocks|eyes|pupils|eyelashes|"
                              r"eyebrows|skin|breasts|chest|ears|tail|wings|horns|fang|freckles|mole|scar|tattoo|"
                              r"makeup|lips|lipstick|nail|abs|muscular|thighs|hips|waist|body|petite|tall|"
                              r"short|curvy|slim|plump|elf|demon|angel|catgirl|kemonomimi|animal ears|"
                              r"heterochromia|dark-skinned|pale|tan|mature|young)\b")),
    ("setting", re.compile(r"\b(background|outdoors|indoors|sky|cloud|clouds|room|bedroom|classroom|kitchen|"
                           r"bathroom|street|city|cityscape|building|house|forest|tree|trees|field|grass|flower|"
                           r"flowers|garden|beach|ocean|sea|water|lake|river|mountain|snow|rain|desert|cave|"
                           r"castle|church|temple|shrine|school|office|cafe|restaurant|library|train|car|night|"
                           r"day|sunset|sunrise|dusk|dawn|evening|morning|space|stars|moon|window|bed|chair|"
                           r"couch|table|scenery|landscape|nature|underwater|stage|alley|rooftop|park)\b")),
    ("lighting and effects", re.compile(r"\b(light|lighting|lights|shadow|shadows|backlighting|backlit|sunlight|"
                                        r"moonlight|glow|glowing|bloom|bokeh|depth of field|lens flare|"
                                        r"chromatic aberration|light rays|god rays|sparkle|particles|"
                                        r"film grain|blurry|motion blur|reflection|silhouette|rim light|"
                                        r"volumetric|caustics|light particles)\b")),
    ("style", re.compile(r"\b(style|coloring|watercolor|oil painting|painting|sketch|lineart|monochrome|"
                         r"greyscale|grayscale|realistic|photorealistic|3d|2d|anime|cel shading|flat color|"
                         r"pixel art|chibi|traditional media|ink|pastel|retro|vintage|official art|"
                         r"illustration|concept art|limited palette|colorful|vibrant)\b")),
]
ORDER_BOORU = ["quality", "count", "character", "series", "artist", "appearance", "clothing", "expression and pose",
               "details", "framing", "setting", "lighting and effects", "style", "meta", "other"]
ORDER_PONY = ["score", "source", "rating"] + [g for g in ORDER_BOORU if g != "quality"] + ["quality"]
LABELS = {"quality": "Quality", "count": "Who", "character": "Character", "series": "Series", "artist": "Artist",
          "appearance": "Appearance", "clothing": "Clothing", "expression and pose": "Expression and pose",
          "details": "Other details", "framing": "Framing", "setting": "Setting", "lighting and effects": "Lighting and effects",
          "style": "Style", "meta": "Meta", "other": "Other", "score": "Score tags",
          "source": "Source", "rating": "Rating"}


@dataclass
class Piece:
    raw: str          # exactly as the user wrote it
    core: str         # lower-case words for classification


def split_top(text: str) -> list[str]:
    """Split on commas and newlines that aren't inside () [] {} <>."""
    out, buf, depth = [], [], 0
    for ch in text:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth = max(0, depth - 1)
        if ch in ",\n" and depth == 0:
            out.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    out.append("".join(buf))
    return [p.strip() for p in out if p.strip()]


def _core(raw: str) -> str:
    s = raw.strip().lstrip("#")
    s = re.sub(r"^\((.*?)(:[\d.]+)?\)$", r"\1", s)        # (tag:1.2) -> tag
    s = s.strip("()[]{} ").replace("\\(", "(").replace("\\)", ")")
    return s.replace("_", " ").lower().strip()


def classify(core: str, raw: str, category_of: Callable[[str], str | None], style: str) -> str:
    if raw.startswith("<") or core.startswith("embedding:") or raw.lstrip("#").startswith(("@", "__")) or "{" in raw:
        return "other"
    if style == "pony":
        if core.startswith("score "):
            return "score"
        if core.startswith("source "):
            return "source"
        if core.startswith("rating "):
            return "rating"
    if core in QUALITY or core.startswith(("year ", "score ")) or core.endswith((" quality", " aesthetic")):
        return "quality"
    if COUNT.match(core):
        return "count"
    if core.startswith(("artist:", "by ")):
        return "artist"
    cat = category_of(core.replace(" ", "_"))
    if cat == "character":
        return "character"
    if cat == "copyright":
        return "series"
    if cat == "artist":
        return "artist"
    if cat == "meta":
        return "meta"
    for name, rx in GROUPS:
        if rx.search(core):
            return name
    if cat is None and len(core.split()) > 4:
        return "other"           # a natural-language phrase
    return "other" if cat is None else "details"


def detect_style(model: str = "", quality: str = "") -> str:
    q, m = (quality or "").lower(), (model or "").lower()
    if "score_9" in q or "pony" in m or "score_9" in m:
        return "pony"
    return "booru"


def sort_prompt(text: str, category_of: Callable[[str], str | None], style: str = "booru") -> dict:
    segments = re.split(r"(\bBREAK\b)", text)
    order = ORDER_PONY if style == "pony" else ORDER_BOORU
    out_segments, groups_all = [], {}
    for seg in segments:
        if seg == "BREAK":
            out_segments.append("BREAK")
            continue
        buckets: dict[str, list[str]] = {}
        for raw in split_top(seg):
            g = classify(_core(raw), raw, category_of, style)
            buckets.setdefault(g, []).append(raw)
        ordered = [t for g in order for t in buckets.get(g, [])]
        if ordered:
            out_segments.append(", ".join(ordered))
        for g, items in buckets.items():
            groups_all.setdefault(g, []).extend(items)
    groups = [{"group": g, "label": LABELS.get(g, g.title()), "tags": groups_all[g]} for g in order if groups_all.get(g)]
    return {"text": "\nBREAK\n".join(s for s in out_segments if s != "BREAK"), "groups": groups, "style": style}
