"""Start Atelier by file path.

Used by the .bat launchers instead of ``python -m atelier`` so it also works
with ComfyUI portable's embedded Python, which ignores the current folder and
PYTHONPATH when resolving ``-m``.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atelier.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
