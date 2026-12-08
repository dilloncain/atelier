"""Hugging Face file URLs: parsing and size/hash lookup without downloading."""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass
from typing import Callable

from .netutil import NetError, head_headers

_HF = re.compile(r"^https?://(?:www\.)?huggingface\.co/([^/]+/[^/]+)/(resolve|blob)/([^/]+)/(.+?)(?:\?.*)?$", re.I)


@dataclass
class HFFile:
    repo: str
    revision: str
    path: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{urllib.parse.quote(self.path)}"

    @property
    def filename(self) -> str:
        return self.path.rsplit("/", 1)[-1]


def parse_hf_url(url: str) -> HFFile | None:
    m = _HF.match((url or "").strip())
    if not m:
        return None
    return HFFile(repo=m.group(1), revision=m.group(3), path=urllib.parse.unquote(m.group(4)))


class HuggingFaceClient:
    def __init__(self, token: Callable[[], str | None]) -> None:
        self._token = token

    def head(self, f: HFFile) -> dict[str, object]:
        """Size and (for LFS files) SHA-256, read from the redirect headers."""
        try:
            _status, headers = head_headers(f.url, token=self._token())
        except NetError as exc:
            if exc.status in (401, 403):
                raise NetError("This Hugging Face file is gated — accept its licence on the website "
                               "and add a Hugging Face token in Settings", exc.status) from exc
            raise
        etag = (headers.get("x-linked-etag") or headers.get("etag") or "").replace("W/", "").strip('"').lower()
        size = headers.get("x-linked-size") or headers.get("content-length")
        sha = etag if re.fullmatch(r"[0-9a-f]{64}", etag or "") else None
        return {"size": int(size) if size and str(size).isdigit() else None, "sha256": sha,
                "filename": f.filename}
