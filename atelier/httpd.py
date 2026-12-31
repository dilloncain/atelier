"""A small, secure HTTP layer on top of :mod:`http.server`.

Security model (Atelier only ever listens on the loopback interface):

* **DNS rebinding** — requests whose ``Host`` header is not one of
  ``127.0.0.1:<port>``, ``localhost:<port>`` or ``[::1]:<port>`` are refused.
* **Cross-site request forgery** — every state-changing request (anything but
  GET/HEAD) must carry the ``X-Atelier: 1`` header. Browsers only let a page
  add custom headers to a cross-origin request after a CORS pre-flight, which
  Atelier never approves, so other websites cannot drive the API. A foreign
  ``Origin`` header is rejected outright.
* Request bodies are size-limited per route and file serving is confined to
  explicit roots with :func:`atelier.util.safe_join`.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
import socket
import time
import urllib.parse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Union

from . import __version__
from .util import safe_join

log = logging.getLogger(__name__)

CSRF_HEADER = "X-Atelier"
MAX_JSON_BODY = 4 * 1024 * 1024
MAX_UPLOAD_BODY = 96 * 1024 * 1024
_CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, socket.timeout)

for _ext, _type in {
    ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
    ".svg": "image/svg+xml", ".woff2": "font/woff2", ".webp": "image/webp",
    ".ico": "image/x-icon", ".json": "application/json", ".png": "image/png",
    ".glb": "model/gltf-binary",
}.items():
    mimetypes.add_type(_type, _ext)

INDEX_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob: https:; media-src 'self' https:; font-src 'self'; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)


class ApiError(Exception):
    """Raised by handlers to produce a JSON error response."""

    def __init__(self, status: int, message: str, *, code: str | None = None, detail: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.detail = detail

    def payload(self) -> dict[str, Any]:
        data: dict[str, Any] = {"error": self.message}
        if self.code:
            data["code"] = self.code
        if self.detail is not None:
            data["detail"] = self.detail
        return data


@dataclass
class Request:
    method: str
    path: str
    query: dict[str, str]
    headers: Any
    params: dict[str, str]
    body: bytes = b""
    remote: str = ""

    def json(self) -> Any:
        if not self.body:
            return {}
        try:
            return json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ApiError(400, f"Request body is not valid JSON: {exc}") from exc

    def json_object(self) -> dict[str, Any]:
        data = self.json()
        if not isinstance(data, dict):
            raise ApiError(400, "Expected a JSON object")
        return data

    def q(self, name: str, default: str | None = None) -> str | None:
        return self.query.get(name, default)

    def q_int(self, name: str, default: int, lo: int | None = None, hi: int | None = None) -> int:
        raw = self.query.get(name)
        if raw in (None, ""):
            return default
        try:
            value = int(raw)
        except ValueError as exc:
            raise ApiError(400, f"Query parameter '{name}' must be an integer") from exc
        if lo is not None:
            value = max(lo, value)
        if hi is not None:
            value = min(hi, value)
        return value

    def q_bool(self, name: str, default: bool = False) -> bool:
        raw = self.query.get(name)
        if raw is None:
            return default
        return raw.strip().lower() in {"1", "true", "yes", "on"}


StreamFn = Callable[[Callable[[bytes], None]], None]


@dataclass
class Response:
    status: int = 200
    body: bytes = b""
    content_type: str = "application/json; charset=utf-8"
    headers: dict[str, str] = field(default_factory=dict)
    file: Path | None = None
    stream: StreamFn | None = None

    @classmethod
    def json(cls, data: Any, status: int = 200, headers: dict[str, str] | None = None) -> "Response":
        body = json.dumps(data, separators=(",", ":"), default=str, ensure_ascii=False).encode("utf-8")
        return cls(status=status, body=body, headers=dict(headers or {}))

    @classmethod
    def data(cls, body: bytes, content_type: str, status: int = 200, cache: str = "no-store") -> "Response":
        return cls(status=status, body=body, content_type=content_type, headers={"Cache-Control": cache})

    @classmethod
    def send_file(cls, path: Path, content_type: str | None = None, cache: str = "no-cache",
                  download_name: str | None = None) -> "Response":
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        headers = {"Cache-Control": cache}
        if download_name:
            quoted = urllib.parse.quote(download_name)
            headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quoted}"
        return cls(status=200, content_type=ctype, file=Path(path), headers=headers)

    @classmethod
    def event_stream(cls, fn: StreamFn) -> "Response":
        return cls(status=200, content_type="text/event-stream; charset=utf-8", stream=fn)

    @classmethod
    def empty(cls, status: int = 204) -> "Response":
        return cls(status=status, content_type="text/plain")


HandlerFn = Callable[[Request], Union[Response, dict, list, None]]


@dataclass
class _Route:
    method: str
    regex: re.Pattern[str]
    handler: HandlerFn
    max_body: int


class Router:
    """Maps ``(method, path)`` to handlers. Patterns use ``{name}`` segments
    (one path segment) and ``{name:path}`` (the rest of the path)."""

    _PARAM = re.compile(r"\{(\w+)(?::(path))?\}")

    def __init__(self) -> None:
        self._routes: list[_Route] = []

    def add(self, method: str, pattern: str, handler: HandlerFn, *, max_body: int = MAX_JSON_BODY) -> None:
        regex = ""
        pos = 0
        for m in self._PARAM.finditer(pattern):
            regex += re.escape(pattern[pos:m.start()])
            regex += f"(?P<{m.group(1)}>.+)" if m.group(2) else f"(?P<{m.group(1)}>[^/]+)"
            pos = m.end()
        regex += re.escape(pattern[pos:])
        self._routes.append(_Route(method.upper(), re.compile(regex), handler, max_body))

    def get(self, pattern: str, **kw: Any) -> Callable[[HandlerFn], HandlerFn]:
        return self._decorator("GET", pattern, **kw)

    def post(self, pattern: str, **kw: Any) -> Callable[[HandlerFn], HandlerFn]:
        return self._decorator("POST", pattern, **kw)

    def _decorator(self, method: str, pattern: str, **kw: Any) -> Callable[[HandlerFn], HandlerFn]:
        def wrap(fn: HandlerFn) -> HandlerFn:
            self.add(method, pattern, fn, **kw)
            return fn
        return wrap

    def resolve(self, method: str, path: str) -> tuple[HandlerFn, dict[str, str], int]:
        path_matched = False
        for route in self._routes:
            match = route.regex.fullmatch(path)
            if not match:
                continue
            path_matched = True
            if route.method == method or (method == "HEAD" and route.method == "GET"):
                return route.handler, match.groupdict(), route.max_body
        if path_matched:
            raise ApiError(405, f"{method} is not allowed here")
        raise ApiError(404, "Atelier's files were updated while it was running. Restart it: run Stop Atelier, then Atelier.",
                       code="restart_needed", detail={"path": path})

    def routes(self) -> list[tuple[str, str]]:
        return [(r.method, r.regex.pattern) for r in self._routes]


class SecurityPolicy:
    def __init__(self, port: int, extra_hosts: tuple[str, ...] = ()) -> None:
        names = ("127.0.0.1", "localhost", "[::1]", *extra_hosts)
        self.allowed_hosts = {f"{h}:{port}".lower() for h in names}
        self.allowed_origins = {f"http://{h}" for h in self.allowed_hosts}

    def check(self, method: str, headers: Any) -> str | None:
        """Return a reason string if the request must be refused."""
        host = (headers.get("Host") or "").strip().lower()
        if host not in self.allowed_hosts:
            return "Unexpected Host header"
        origin = (headers.get("Origin") or "").strip().lower()
        if origin and origin not in self.allowed_origins:
            return "Cross-origin requests are not allowed"
        if method not in ("GET", "HEAD") and headers.get(CSRF_HEADER) != "1":
            return f"Missing {CSRF_HEADER} header"
        return None


class StaticFiles:
    """Serves the single-page UI with ETags; unknown routes fall back to index."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def serve(self, path: str, headers: Any) -> Response:
        rel = path.lstrip("/") or "index.html"
        try:
            fp = safe_join(self.root, rel)
        except ValueError as exc:
            raise ApiError(404, "Not found") from exc
        if fp.is_dir():
            fp = fp / "index.html"
        if not fp.is_file():
            if "." in Path(rel).name:
                raise ApiError(404, "Not found")
            fp = self.root / "index.html"  # client-side route
        st = fp.stat()
        etag = f'W/"{st.st_mtime_ns:x}-{st.st_size:x}"'
        if headers.get("If-None-Match") == etag:
            return Response(status=304, content_type="text/plain", headers={"ETag": etag, "Cache-Control": "no-cache"})
        resp = Response.send_file(fp, cache="no-cache")
        resp.headers["ETag"] = etag
        if fp.suffix == ".html":
            resp.content_type = "text/html; charset=utf-8"
            resp.headers.update({
                "Content-Security-Policy": INDEX_CSP,
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
            })
        return resp


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"Atelier/{__version__}"
    sys_version = ""
    timeout = 120  # idle keep-alive connections are closed after this many seconds
    server: "AtelierServer"

    # -- plumbing -------------------------------------------------------------
    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except _CLIENT_GONE:
            self.close_connection = True

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401 - stdlib signature
        log.debug("%s %s", self.address_string(), fmt % args)

    def log_error(self, fmt: str, *args: Any) -> None:
        log.debug("HTTP error: " + fmt, *args)

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def do_OPTIONS(self) -> None:
        self._dispatch("OPTIONS")

    # -- dispatch -------------------------------------------------------------
    def _dispatch(self, method: str) -> None:
        started = time.perf_counter()
        try:
            split = urllib.parse.urlsplit(self.path)
            path = urllib.parse.unquote(split.path)
            reason = self.server.security.check(method, self.headers)
            if reason:
                self._discard_body()
                raise ApiError(403, reason, code="forbidden")
            if method == "OPTIONS":
                self._discard_body()
                raise ApiError(405, "CORS is not supported")
            if path.startswith("/api/"):
                handler, params, max_body = self.server.router.resolve(method, path)
                body = self._read_body(max_body)
                query = {k: v[-1] for k, v in urllib.parse.parse_qs(split.query, keep_blank_values=True).items()}
                request = Request(method, path, query, self.headers, params, body, self.client_address[0])
                result = handler(request)
                response = result if isinstance(result, Response) else Response.json(
                    {"ok": True} if result is None else result)
            else:
                self._discard_body()
                if method not in ("GET", "HEAD"):
                    raise ApiError(405, "Only GET is allowed for static files")
                response = self.server.static.serve(path, self.headers)
        except ApiError as exc:
            response = Response.json(exc.payload(), exc.status)
        except _CLIENT_GONE:
            self.close_connection = True
            return
        except Exception:
            log.exception("Unhandled error for %s %s", method, self.path)
            response = Response.json({"error": "Internal error - details are in logs/atelier.log"}, 500)
        try:
            self._send(response, method)
        except _CLIENT_GONE:
            self.close_connection = True
        if log.isEnabledFor(logging.DEBUG):
            log.debug("%s %s -> %s (%.1f ms)", method, self.path, response.status,
                      (time.perf_counter() - started) * 1000)

    def _content_length(self) -> int:
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            self.close_connection = True
            raise ApiError(411, "Chunked request bodies are not supported")
        try:
            return max(0, int(self.headers.get("Content-Length") or 0))
        except ValueError as exc:
            self.close_connection = True
            raise ApiError(400, "Invalid Content-Length") from exc

    def _read_body(self, limit: int) -> bytes:
        length = self._content_length()
        if length > limit:
            self.close_connection = True  # the unread body would desync keep-alive
            raise ApiError(413, f"Request body too large (limit {limit // (1024 * 1024)} MB)")
        return self.rfile.read(length) if length else b""

    def _discard_body(self) -> None:
        try:
            length = self._content_length()
        except ApiError:
            return
        if length > MAX_JSON_BODY:
            self.close_connection = True
        elif length:
            self.rfile.read(length)

    # -- responses ------------------------------------------------------------
    def _common_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")

    def _send(self, resp: Response, method: str) -> None:
        if resp.stream is not None:
            self._send_stream(resp)
            return
        if resp.file is not None:
            self._send_file(resp, method)
            return
        body = resp.body if resp.status not in (204, 304) else b""
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.content_type)
        self.send_header("Content-Length", str(len(body)))
        self._common_headers()
        headers = dict(resp.headers)
        headers.setdefault("Cache-Control", "no-store")
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        if method != "HEAD" and body:
            self.wfile.write(body)

    def _send_file(self, resp: Response, method: str) -> None:
        assert resp.file is not None
        try:
            fh = open(resp.file, "rb")
        except OSError:
            self._send(Response.json({"error": "File not found"}, 404), method)
            return
        with fh:
            st = os.fstat(fh.fileno())
            size = st.st_size
            # The ETag changes whenever the file does, so a reused file name never shows an old picture.
            etag = f'"{st.st_size:x}-{st.st_mtime_ns:x}"'
            if resp.status == 200 and etag in (self.headers.get("If-None-Match") or ""):
                self.send_response(304)
                self.send_header("ETag", etag)
                self._common_headers()
                self.send_header("Cache-Control", resp.headers.get("Cache-Control", "no-cache"))
                self.end_headers()
                return
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.content_type)
            self.send_header("Content-Length", str(size))
            self.send_header("ETag", etag)
            self._common_headers()
            for key, value in resp.headers.items():
                self.send_header(key, value)
            self.end_headers()
            if method == "HEAD":
                return
            while True:
                chunk = fh.read(256 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def _send_stream(self, resp: Response) -> None:
        assert resp.stream is not None
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._common_headers()
        self.end_headers()
        self.close_connection = True

        def write(chunk: bytes) -> None:
            self.wfile.write(chunk)
            self.wfile.flush()

        try:
            resp.stream(write)
        except _CLIENT_GONE:
            pass
        except OSError:
            pass


class AtelierServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # never share the port with another process (Windows semantics)
    request_queue_size = 64

    def __init__(self, host: str, port: int, router: Router, static: StaticFiles, security: SecurityPolicy) -> None:
        self.router = router
        self.static = static
        self.security = security
        super().__init__((host, port), _Handler)

    def handle_error(self, request: Any, client_address: Any) -> None:  # pragma: no cover - defensive
        log.debug("Connection error from %s", client_address, exc_info=True)
