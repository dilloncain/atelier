"""Build a release: dist/Atelier-<version>.zip and dist/SHA256SUMS.txt.

    python tools/make_release.py

Upload both files to a GitHub Release tagged v<version>. Atelier's updater
installs only zips whose SHA-256 checks out against SHA256SUMS.txt (or GitHub's
own asset digest).
"""

from __future__ import annotations

import hashlib
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Folders left out only at the top level (atelier/data and atelier/tools are part of the app).
# docs/ holds the README's screenshots for the GitHub page; the app doesn't use them.
TOP_SKIP = {"data", "logs", "tests", "tools", "dist", "docs", ".git", ".github", ".pytest_cache", ".ruff_cache",
            "ComfyUI_windows_portable", "_deploy", "_to_delete"}
ANY_SKIP = {"__pycache__"}
# The app can't start without these, so a release that lacks one is refused.
REQUIRED = ["run_atelier.py", "atelier/__init__.py", "atelier/data/krita_requirements.json",
            "atelier/tools/tagworker.py", "atelier/tools/thumbworker.py", "atelier/tools/textureworker.py",
            "web/index.html", "scripts/setup.ps1"]
SKIP_FILES = {"HANDOFF.md", ".gitignore", ".gitattributes"}


def version() -> str:
    text = (ROOT / "atelier" / "__init__.py").read_text("utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    if not m:
        sys.exit("no __version__ found")
    return m.group(1)


def files() -> list[Path]:
    out = []
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if p.is_dir() or rel.parts[0] in TOP_SKIP or any(part in ANY_SKIP for part in rel.parts) or rel.name in SKIP_FILES:
            continue
        if p.suffix in (".pyc", ".pyo"):
            continue
        out.append(p)
    return out


def main() -> None:
    v = version()
    names = {p.relative_to(ROOT).as_posix() for p in files()}
    missing = [r for r in REQUIRED if r not in names]
    if missing:
        sys.exit("refusing to build: missing " + ", ".join(missing))
    app_files = {p.relative_to(ROOT).as_posix() for d in ("atelier", "web") for p in (ROOT / d).rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")}
    if app_files - names:
        sys.exit("refusing to build: would leave out " + ", ".join(sorted(app_files - names)))
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    zpath = dist / f"Atelier-{v}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in files():
            zf.write(p, "Atelier/" + p.relative_to(ROOT).as_posix())
    digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
    (dist / "SHA256SUMS.txt").write_text(f"{digest}  {zpath.name}\n", "utf-8")
    print(f"{zpath}  ({zpath.stat().st_size / 1e6:.1f} MB)\nsha256 {digest}")


if __name__ == "__main__":
    main()
