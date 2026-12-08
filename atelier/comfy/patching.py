"""Apply small, known fixes to ComfyUI's source safely.

A fix is stored as a unified diff. Each hunk becomes an exact
``old block -> new block`` replacement that must match **exactly once**, so
a fix is never applied to code it wasn't written for. Line endings are
normalised for matching and the file's original style (CRLF on Windows
checkouts) is preserved when writing.
"""

from __future__ import annotations

import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")


@dataclass
class Hunk:
    old: str
    new: str


@dataclass
class Patch:
    id: str
    title: str
    description: str
    target: str                 # path relative to the ComfyUI root
    marker: str                 # text only present once the fix is applied
    hunks: list[Hunk] = field(default_factory=list)

    @classmethod
    def from_diff(cls, diff_text: str, **meta: str) -> "Patch":
        hunks: list[Hunk] = []
        old: list[str] = []
        new: list[str] = []
        in_hunk = False

        def flush() -> None:
            if old or new:
                hunks.append(Hunk("\n".join(old) + "\n", "\n".join(new) + "\n"))

        for raw in diff_text.replace("\r\n", "\n").split("\n"):
            if raw.startswith(("diff --git", "index ", "--- ", "+++ ")) and not in_hunk:
                continue
            if _HUNK.match(raw):
                flush()
                old, new = [], []
                in_hunk = True
                continue
            if not in_hunk:
                continue
            if raw.startswith("\\"):        # "\ No newline at end of file"
                continue
            if raw.startswith("+"):
                new.append(raw[1:])
            elif raw.startswith("-"):
                old.append(raw[1:])
            elif raw.startswith(" ") or raw == "":
                line = raw[1:] if raw.startswith(" ") else ""
                old.append(line)
                new.append(line)
        flush()
        # a trailing empty context line comes from the final newline of the diff
        cleaned = []
        for h in hunks:
            o, n = h.old, h.new
            while o.endswith("\n\n") and n.endswith("\n\n"):
                o, n = o[:-1], n[:-1]
            cleaned.append(Hunk(o, n))
        return cls(hunks=cleaned, **meta)

    # -- evaluation -----------------------------------------------------------
    def status_of_text(self, text: str) -> str:
        """``applied`` | ``applicable`` | ``diverged`` (upstream changed)."""
        norm = text.replace("\r\n", "\n")
        if all(norm.count(h.new) >= 1 for h in self.hunks) or (self.marker and self.marker in norm):
            return "applied"
        if all(norm.count(h.old) == 1 for h in self.hunks):
            return "applicable"
        return "diverged"

    def apply_to_text(self, text: str) -> str:
        crlf = "\r\n" in text
        norm = text.replace("\r\n", "\n")
        for i, h in enumerate(self.hunks):
            count = norm.count(h.old)
            if count != 1:
                raise ValueError(f"Hunk {i + 1} matches {count} places; refusing to patch")
            norm = norm.replace(h.old, h.new, 1)
        return norm.replace("\n", "\r\n") if crlf else norm

    # -- file operations ------------------------------------------------------
    def status(self, comfy_root: Path) -> str:
        path = comfy_root / self.target
        if not path.is_file():
            return "missing"
        return self.status_of_text(path.read_text(encoding="utf-8", errors="surrogateescape"))

    def apply(self, comfy_root: Path) -> Path:
        """Apply the fix and return the path of the backup that was made."""
        path = comfy_root / self.target
        text = path.read_bytes().decode("utf-8", errors="surrogateescape")
        if self.status_of_text(text) != "applicable":
            raise ValueError(f"{self.title}: not applicable to this ComfyUI version")
        patched = self.apply_to_text(text)
        backup = path.with_name(f"{path.name}.atelier-backup-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(path, backup)
        tmp = path.with_name(path.name + ".atelier-tmp")
        tmp.write_bytes(patched.encode("utf-8", errors="surrogateescape"))
        tmp.replace(path)
        return backup


def load_builtin_patches(patch_dir: Path) -> list[Patch]:
    patches = []
    diff = patch_dir / "comfyui-14365-model-management.patch"
    if diff.is_file():
        patches.append(Patch.from_diff(
            diff.read_text(encoding="utf-8"),
            id="comfyui-14365",
            title="Model-unload crash fix (ComfyUI #14365)",
            description=("ComfyUI 0.47 can crash on every generation after the first with "
                         "\"'NoneType' object has no attribute 'is_dynamic'\" (a weakref race in "
                         "free_memory()). This local fix pins references while unloading models."),
            target="comfy/model_management.py",
            marker="locally patched for ComfyUI issue #14365",
        ))
    return patches
