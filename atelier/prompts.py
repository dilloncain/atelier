"""Atelier's prompt language.

On top of ComfyUI's normal ``(tag:1.2)`` weighting, prompts may contain:

* ``#tag`` — a disabled entry. It stays in the prompt (the chip editor shows it
  dimmed) but is removed before generating. A whole line written as one
  ``# entry`` therefore works as a comment.
* ``@name`` — a saved snippet, expanded in place (snippets may nest).
* ``{a|b|c}`` — pick one option at random; ``{2$$a|b|c}`` picks two different
  ones, ``{1-3$$a|b|c}`` a random number, ``{2$$ and $$a|b|c}`` sets the joiner,
  ``{3::a|1::b}`` weights the choice. Braces without ``|`` are left alone.
* ``__name__`` — a random line from ``data/wildcards/name.txt`` (sub-folders
  allowed: ``__hair/colour__``).

Randomness is seeded from the image seed, so the same seed always resolves
to the same prompt. :func:`resolve` applies styles, quality tags, LoRA
trigger words and the safety negatives, and reports what it did.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

#: Always appended to the negative prompt for models that use one. Atelier is
#: meant for adult characters; these keep the model away from childlike output.
SAFETY_NEGATIVE = ("loli", "shota", "child", "toddler", "aged down", "underage")

_SNIPPET = re.compile(r"(?<![\w@])@([A-Za-z][\w\-]{0,63})")
_WILDCARD = re.compile(r"__([\w\-/ ]+?)__")
_MAX_DEPTH = 8


@dataclass
class Style:
    id: str
    name: str
    positive: str = ""
    negative: str = ""


@dataclass
class ResolveContext:
    seed: int
    snippets: Mapping[str, str] = field(default_factory=dict)
    wildcard_dir: Path | None = None
    styles: Sequence[Style] = ()
    quality_prefix: str = ""
    negative_preset: str = ""
    triggers: Sequence[str] = ()
    use_negative: bool = True            # False for CFG≈1 models where the negative is ignored
    safety: bool = True


@dataclass
class Resolved:
    positive: str
    negative: str
    notes: list[str] = field(default_factory=list)
    wildcards_used: dict[str, str] = field(default_factory=dict)


# -- splitting --------------------------------------------------------------
def split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split on ``sep`` outside (), [] and {} groups, honouring ``\\`` escapes.

    Angle brackets are deliberately *not* treated as groups: tags such as
    ``>_<`` are common and ComfyUI has no ``<lora:...>`` syntax.
    """
    parts, buf, depth, i = [], [], 0, 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            buf.append(text[i:i + 2])
            i += 2
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def strip_disabled(text: str) -> str:
    """Drop every comma-separated entry that starts with ``#``."""
    lines = []
    for line in text.replace("\r\n", "\n").split("\n"):
        entries = [e for e in split_top_level(line) if not e.strip().startswith("#")]
        lines.append(",".join(entries))
    return "\n".join(lines)


def tidy(text: str) -> str:
    """Normalise separators: no empty entries, single spaces after commas."""
    out_lines = []
    for line in text.replace("\r\n", "\n").split("\n"):
        entries = [e.strip() for e in split_top_level(line)]
        entries = [e for e in entries if e]
        if entries:
            out_lines.append(", ".join(entries))
    return ",\n".join(out_lines) if len(out_lines) > 1 else (out_lines[0] if out_lines else "")


def _entries(text: str) -> list[str]:
    return [e.strip().lower() for line in text.split("\n") for e in split_top_level(line) if e.strip()]


def merge_unique(base: str, additions: Iterable[str], prepend: bool = False) -> str:
    """Add comma-separated ``additions`` that aren't already present."""
    have = set(_entries(base))
    new = []
    for item in additions:
        for entry in split_top_level(item):
            e = entry.strip()
            if e and e.lower() not in have:
                have.add(e.lower())
                new.append(e)
    if not new:
        return base
    joined = ", ".join(new)
    if not base.strip():
        return joined
    return f"{joined}, {base}" if prepend else f"{base}, {joined}"


# -- snippets -------------------------------------------------------------------
def expand_snippets(text: str, snippets: Mapping[str, str], notes: list[str] | None = None,
                    _depth: int = 0) -> str:
    if not snippets or "@" not in text:
        return text
    lookup = {k.lower(): v for k, v in snippets.items()}

    def repl(m: re.Match[str]) -> str:
        body = lookup.get(m.group(1).lower())
        if body is None:
            return m.group(0)
        if _depth >= _MAX_DEPTH:
            if notes is not None:
                notes.append(f"Snippet @{m.group(1)} nests too deeply; left as is")
            return m.group(0)
        return expand_snippets(strip_disabled(body), snippets, notes, _depth + 1)

    return _SNIPPET.sub(repl, text)


# -- styles ---------------------------------------------------------------------
def apply_styles(positive: str, negative: str, styles: Sequence[Style]) -> tuple[str, str]:
    for style in styles:
        template = (style.positive or "").strip()
        if template:
            if "{prompt}" in template:
                positive = template.replace("{prompt}", positive.strip())
            else:
                positive = f"{positive.strip()}, {template}" if positive.strip() else template
        if (style.negative or "").strip():
            negative = merge_unique(negative, [style.negative])
    return positive, negative


# -- wildcards --------------------------------------------------------------------
def _find_variant(text: str) -> tuple[int, int] | None:
    """Locate the innermost ``{...}`` group that contains a top-level ``|``."""
    stack: list[int] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            start = stack.pop()
            inner = text[start + 1:i]
            if "{" not in inner and len(split_top_level(inner, "|")) > 1:
                return start, i
        i += 1
    return None


def _pick_variant(inner: str, rng: random.Random) -> str:
    count_lo = count_hi = 1
    joiner = ", "
    if "$$" in inner:
        head, _, rest = inner.partition("$$")
        if "$$" in rest:
            joiner, _, rest = rest.partition("$$")
        m = re.fullmatch(r"\s*(\d*)\s*(?:-\s*(\d*))?\s*", head)
        if m:
            lo = int(m.group(1)) if m.group(1) else 1
            hi = int(m.group(2)) if m.group(2) else (lo if m.group(2) is None else 99)
            count_lo, count_hi = max(0, lo), max(lo, hi)
            inner = rest
        else:
            inner = inner  # not a count prefix — treat literally
    options: list[str] = []
    weights: list[float] = []
    for opt in split_top_level(inner, "|"):
        m = re.match(r"^\s*(\d+(?:\.\d+)?)::(.*)$", opt, re.S)
        if m:
            weights.append(float(m.group(1)))
            options.append(m.group(2).strip())
        else:
            weights.append(1.0)
            options.append(opt.strip())
    count_lo = min(count_lo, len(options))           # {5$$a|b}: there are only two to choose from
    count = rng.randint(count_lo, max(count_lo, min(count_hi, len(options))))
    chosen: list[str] = []
    pool = list(zip(options, weights, strict=False))
    for _ in range(count):
        if not pool:
            break
        total = sum(w for _, w in pool) or 1.0
        r = rng.random() * total
        acc = 0.0
        for idx, (opt, w) in enumerate(pool):
            acc += w
            if r <= acc:
                chosen.append(opt)
                pool.pop(idx)
                break
    return joiner.join(c for c in chosen if c)


def _wildcard_lines(directory: Path, name: str) -> list[str] | None:
    name = name.strip().strip("/")
    if not name or ".." in name.split("/"):
        return None
    path = (directory / (name + ".txt"))
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError:
        return None
    if not path.is_file():
        return None
    lines = []
    for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def resolve_random(text: str, rng: random.Random, wildcard_dir: Path | None = None,
                   used: dict[str, str] | None = None, notes: list[str] | None = None) -> str:
    for _ in range(500):  # hard stop against pathological input
        changed = False
        if wildcard_dir is not None and "__" in text:
            for m in _WILDCARD.finditer(text):
                lines = _wildcard_lines(wildcard_dir, m.group(1))
                if lines is None:                    # leave it in place, but still fill in the ones after it
                    if notes is not None and f"__{m.group(1)}__" not in " ".join(notes):
                        notes.append(f"Wildcard __{m.group(1)}__ not found")
                    continue
                choice = rng.choice(lines) if lines else ""
                if lines and used is not None:
                    used.setdefault(m.group(1), choice)
                text, changed = text[:m.start()] + choice + text[m.end():], True
                break
        span = _find_variant(text)
        if span:
            start, end = span
            text = text[:start] + _pick_variant(text[start + 1:end], rng) + text[end + 1:]
            changed = True
        if not changed:
            break
    return text


# -- the whole pipeline --------------------------------------------------------------
def resolve(positive: str, negative: str, ctx: ResolveContext) -> Resolved:
    notes: list[str] = []
    used: dict[str, str] = {}
    rng = random.Random(ctx.seed)

    pos = expand_snippets(strip_disabled(positive or ""), ctx.snippets, notes)
    neg = expand_snippets(strip_disabled(negative or ""), ctx.snippets, notes)
    pos, neg = apply_styles(pos, neg, ctx.styles)
    if ctx.triggers:
        pos = merge_unique(pos, ctx.triggers, prepend=True)
    if ctx.quality_prefix.strip():
        pos = merge_unique(pos, [ctx.quality_prefix], prepend=True)
    if ctx.negative_preset.strip():
        neg = merge_unique(neg, [ctx.negative_preset])

    pos = resolve_random(pos, rng, ctx.wildcard_dir, used, notes)
    neg = resolve_random(neg, rng, ctx.wildcard_dir, used, notes)

    if ctx.use_negative and ctx.safety:
        neg = merge_unique(neg, [", ".join(SAFETY_NEGATIVE)])
    if not ctx.use_negative and neg.strip():
        notes.append("This model runs at CFG 1, so the negative prompt has no effect")
    return Resolved(tidy(pos), tidy(neg), notes, used)


def list_wildcards(directory: Path) -> list[dict[str, object]]:
    if not directory.is_dir():
        return []
    out = []
    for path in sorted(directory.rglob("*.txt")):
        rel = path.relative_to(directory).with_suffix("").as_posix()
        try:
            count = sum(1 for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
                        if line.strip() and not line.strip().startswith("#"))
        except OSError:
            count = 0
        out.append({"name": rel, "count": count})
    return out


def escape_tag(tag: str) -> str:
    """Danbooru tag -> prompt text: underscores become spaces, parentheses escaped."""
    t = tag.replace("_", " ") if not re.fullmatch(r"[\W_]+", tag) else tag
    return re.sub(r"(?<!\\)([()])", r"\\\1", t)


RandomFactory = Callable[[int], random.Random]
