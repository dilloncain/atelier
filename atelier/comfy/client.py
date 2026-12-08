"""Thin REST client for ComfyUI's HTTP API."""

from __future__ import annotations

import json
import logging
import mimetypes
import secrets
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from ..util import LOCAL_OPENER

log = logging.getLogger(__name__)


class ComfyError(Exception):
    def __init__(self, message: str, *, status: int | None = None, details: Any = None,
                 offline: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.details = details
        self.offline = offline


def format_prompt_error(payload: Any) -> str:
    """Turn ComfyUI's ``/prompt`` validation error into one readable sentence."""
    if not isinstance(payload, dict):
        return str(payload)[:500]
    parts: list[str] = []
    err = payload.get("error")
    if isinstance(err, dict):
        msg = err.get("message") or err.get("type") or "Prompt rejected"
        details = err.get("details")
        parts.append(f"{msg}: {details}" if details else str(msg))
    elif err:
        parts.append(str(err))
    node_errors = payload.get("node_errors") or {}
    if isinstance(node_errors, dict):
        for node_id, info in list(node_errors.items())[:4]:
            cls = (info or {}).get("class_type", f"node {node_id}")
            for e in ((info or {}).get("errors") or [])[:2]:
                detail = str(e.get("details") or "")
                if len(detail) > 220:
                    detail = detail[:220] + "…"
                parts.append(f"{cls}: {e.get('message', 'error')}" + (f" — {detail}" if detail else ""))
    return "; ".join(p for p in parts if p) or "ComfyUI rejected the prompt"


class ComfyClient:
    """Stateless helper; host/port are read from a callable so settings changes apply live."""

    def __init__(self, address: Callable[[], tuple[str, int]]) -> None:
        self._address = address
        self._last_ping: tuple[float, bool] = (0.0, False)

    # -- basics -------------------------------------------------------------
    @property
    def host(self) -> str:
        return self._address()[0]

    @property
    def port(self) -> int:
        return self._address()[1]

    @property
    def base_url(self) -> str:
        host, port = self._address()
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{port}"

    def _request(self, method: str, path: str, *, body: bytes | None = None,
                 headers: dict[str, str] | None = None, timeout: float = 10) -> tuple[int, Any, bytes]:
        req = urllib.request.Request(self.base_url + path, data=body, method=method)
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            with LOCAL_OPENER.open(req, timeout=timeout) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as exc:
            data = exc.read()
            return exc.code, exc.headers, data
        except (urllib.error.URLError, ConnectionError, socket.timeout, TimeoutError) as exc:
            raise ComfyError("ComfyUI is not reachable", offline=True, details=str(exc)) from exc

    def get_json(self, path: str, timeout: float = 10) -> Any:
        status, _, data = self._request("GET", path, timeout=timeout)
        if status >= 400:
            raise ComfyError(f"ComfyUI returned HTTP {status} for {path}", status=status,
                             details=data[:500].decode("utf-8", "replace"))
        return json.loads(data.decode("utf-8") or "null")

    def post_json(self, path: str, payload: Any, timeout: float = 30) -> Any:
        body = json.dumps(payload).encode("utf-8")
        status, _, data = self._request("POST", path, body=body,
                                        headers={"Content-Type": "application/json"}, timeout=timeout)
        text = data.decode("utf-8", "replace")
        parsed: Any = None
        if text.strip():
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = text
        if status >= 400:
            message = format_prompt_error(parsed) if path.endswith("/prompt") else f"ComfyUI returned HTTP {status}"
            raise ComfyError(message, status=status, details=parsed)
        return parsed

    # -- endpoints ----------------------------------------------------------
    def ping(self, timeout: float = 1.5) -> bool:
        try:
            status, _, _ = self._request("GET", "/system_stats", timeout=timeout)
            ok = status == 200
        except ComfyError:
            ok = False
        self._last_ping = (time.monotonic(), ok)
        return ok

    def is_online(self, max_age: float = 2.0) -> bool:
        ts, ok = self._last_ping
        if time.monotonic() - ts < max_age:
            return ok
        return self.ping()

    def system_stats(self) -> dict:
        return self.get_json("/system_stats", timeout=5)

    def object_info(self, node_class: str | None = None, timeout: float = 30) -> dict:
        path = "/object_info" + (f"/{urllib.parse.quote(node_class)}" if node_class else "")
        return self.get_json(path, timeout=timeout)

    def queue(self) -> dict:
        return self.get_json("/queue", timeout=5)

    def history(self, prompt_id: str) -> dict | None:
        data = self.get_json(f"/history/{urllib.parse.quote(prompt_id)}", timeout=10)
        return (data or {}).get(prompt_id)

    def submit(self, graph: dict, *, client_id: str, extra_data: dict | None = None) -> dict:
        payload = {"prompt": graph, "client_id": client_id, "extra_data": extra_data or {}}
        result = self.post_json("/prompt", payload, timeout=60)
        if not isinstance(result, dict) or "prompt_id" not in result:
            raise ComfyError("ComfyUI did not return a prompt id", details=result)
        if result.get("node_errors"):
            raise ComfyError(format_prompt_error(result), details=result)
        return result

    def interrupt(self, prompt_id: str | None = None) -> None:
        self.post_json("/interrupt", {"prompt_id": prompt_id} if prompt_id else {}, timeout=10)

    def queue_delete(self, prompt_ids: list[str]) -> None:
        self.post_json("/queue", {"delete": prompt_ids}, timeout=10)

    def free(self, unload_models: bool = True, free_memory: bool = True) -> None:
        self.post_json("/free", {"unload_models": unload_models, "free_memory": free_memory}, timeout=30)

    def upload_image(self, data: bytes, filename: str, subfolder: str = "atelier",
                     overwrite: bool = False) -> dict:
        boundary = "----AtelierBoundary" + secrets.token_hex(12)
        ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        parts = [
            (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{filename}"\r\n'
             f"Content-Type: {ctype}\r\n\r\n").encode("utf-8") + data + b"\r\n",
            f'--{boundary}\r\nContent-Disposition: form-data; name="subfolder"\r\n\r\n{subfolder}\r\n'.encode(),
            f'--{boundary}\r\nContent-Disposition: form-data; name="type"\r\n\r\ninput\r\n'.encode(),
            f'--{boundary}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\n'
            f'{"true" if overwrite else "false"}\r\n'.encode(),
            f"--{boundary}--\r\n".encode(),
        ]
        status, _, body = self._request("POST", "/upload/image", body=b"".join(parts),
                                        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                                        timeout=60)
        if status >= 400:
            raise ComfyError(f"Upload failed (HTTP {status})", status=status,
                             details=body[:300].decode("utf-8", "replace"))
        return json.loads(body.decode("utf-8"))

    def view(self, filename: str, subfolder: str = "", type_: str = "output",
             preview: str | None = None, timeout: float = 20) -> tuple[bytes, str]:
        query = {"filename": filename, "subfolder": subfolder, "type": type_}
        if preview:
            query["preview"] = preview
        status, headers, body = self._request("GET", "/view?" + urllib.parse.urlencode(query), timeout=timeout)
        if status >= 400:
            raise ComfyError(f"Image not available (HTTP {status})", status=status)
        return body, headers.get("Content-Type", "application/octet-stream")
