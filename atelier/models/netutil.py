"""HTTP helpers for talking to Civitai, Hugging Face and GitHub."""

from __future__ import annotations

import json
import socket
import ssl
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .. import __version__

USER_AGENT = f"Atelier/{__version__} (+local ComfyUI studio)"


class NetError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


class AuthStrippingRedirect(urllib.request.HTTPRedirectHandler):
    """Drop ``Authorization`` whenever a redirect leaves the original host.

    Civitai and Hugging Face redirect downloads to signed CDN URLs; those CDNs
    reject requests that carry both a signature and an Authorization header,
    and the token must never be sent to a third-party host anyway.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_host = urllib.parse.urlsplit(req.full_url).hostname
            new_host = urllib.parse.urlsplit(newurl).hostname
            if old_host != new_host:
                for header in ("Authorization", "authorization"):
                    new.headers.pop(header, None)
                    new.unredirected_hdrs.pop(header, None)
        return new


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None  # surface the 3xx response itself


_opener = urllib.request.build_opener(AuthStrippingRedirect)
_head_opener = urllib.request.build_opener(_NoRedirect)


def head_headers(url: str, *, token: str | None = None, timeout: float = 20) -> tuple[int, dict[str, str]]:
    """HEAD without following redirects; returns (status, headers).

    Hugging Face puts the size and SHA-256 of LFS files on the redirect
    response itself (``X-Linked-Size`` / ``X-Linked-Etag``).
    """
    req = urllib.request.Request(url, method="HEAD")
    req.add_header("User-Agent", USER_AGENT)
    req.add_header("Accept-Encoding", "identity")
    if token:
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with _head_opener.open(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            return exc.code, {k.lower(): v for k, v in (exc.headers or {}).items()}
        raise NetError(_http_message(exc), exc.code) from exc
    except (urllib.error.URLError, socket.timeout, TimeoutError, ssl.SSLError, ConnectionError) as exc:
        raise NetError(f"Network error: {getattr(exc, 'reason', exc)}") from exc


def open_url(url: str, *, token: str | None = None, headers: dict[str, str] | None = None,
             timeout: float = 30, method: str = "GET"):
    req = urllib.request.Request(url, method=method)
    req.add_header("User-Agent", USER_AGENT)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    if token:
        # Set as an unredirected header too, so it never follows cross-host redirects
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        return _opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise NetError(_http_message(exc), exc.code) from exc
    except (urllib.error.URLError, socket.timeout, TimeoutError, ssl.SSLError, ConnectionError) as exc:
        reason = getattr(exc, "reason", exc)
        raise NetError(f"Network error: {reason}") from exc


def get_json(url: str, *, token: str | None = None, timeout: float = 30) -> Any:
    with open_url(url, token=token, timeout=timeout, headers={"Accept": "application/json"}) as resp:
        data = resp.read()
    try:
        return json.loads(data.decode("utf-8"))
    except ValueError as exc:
        raise NetError("The server sent an invalid response") from exc


def _http_message(exc: urllib.error.HTTPError) -> str:
    host = urllib.parse.urlsplit(exc.url or "").hostname or "server"
    body = ""
    try:
        body = exc.read(2048).decode("utf-8", "replace")
    except Exception:
        pass
    detail = ""
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            detail = str(parsed.get("error") or parsed.get("message") or "")
    except ValueError:
        pass
    if exc.code == 401:
        return f"{host} needs you to sign in — add an API key in Settings"
    if exc.code == 403:
        if "early access" in detail.lower():
            return ("This version is in Early Access on Civitai. Unlock it on its Civitai page (signed in "
                    "with the account your API key belongs to), or download an earlier version.")
        return f"{host} refused access ({detail or 'check your API key or account settings'})"
    if exc.code == 404:
        return f"Not found on {host}"
    if exc.code == 429:
        return f"{host} is rate-limiting requests — try again in a minute"
    if exc.code >= 500:
        return f"{host} had a server error ({exc.code}) — try again later"
    return f"{host} returned HTTP {exc.code}" + (f": {detail}" if detail else "")
