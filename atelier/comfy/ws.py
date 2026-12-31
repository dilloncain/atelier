"""A minimal RFC 6455 WebSocket client (stdlib only).

Only what ComfyUI needs: a client handshake, text/binary messages with
fragmentation, ping/pong and close. Client frames are masked as required.
"""

from __future__ import annotations

import base64
import hashlib
import os
import socket
import struct
from typing import Optional

_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

OP_CONT, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
MAX_MESSAGE = 64 * 1024 * 1024


class WebSocketClosed(ConnectionError):
    """The peer closed the connection (or it dropped)."""


class WebSocketError(ConnectionError):
    """Protocol violation or failed handshake."""


def accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + _GUID).encode("ascii")).digest()).decode("ascii")


class WebSocketClient:
    def __init__(self, host: str, port: int, path: str = "/", *, timeout: float = 10.0) -> None:
        self.host = host
        self.port = port
        self.path = path
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None
        self._buf = bytearray()
        self._mid_message = False

    # -- connection -----------------------------------------------------------
    def connect(self) -> None:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        try:
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            host_header = f"{self.host}:{self.port}" if ":" not in self.host else f"[{self.host}]:{self.port}"
            request = (
                f"GET {self.path} HTTP/1.1\r\n"
                f"Host: {host_header}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                "User-Agent: Atelier\r\n\r\n"
            )
            sock.sendall(request.encode("ascii"))
            head = self._read_http_head(sock)
            status_line, _, rest = head.partition("\r\n")
            if " 101 " not in status_line + " ":
                raise WebSocketError(f"Handshake failed: {status_line.strip()}")
            headers = {}
            for line in rest.split("\r\n"):
                k, sep, v = line.partition(":")
                if sep:
                    headers[k.strip().lower()] = v.strip()
            if headers.get("sec-websocket-accept") != accept_key(key):
                raise WebSocketError("Handshake failed: bad Sec-WebSocket-Accept")
        except BaseException:
            sock.close()
            raise
        self.sock = sock

    def _read_http_head(self, sock: socket.socket) -> str:
        data = bytearray()
        while b"\r\n\r\n" not in data:
            chunk = sock.recv(4096)
            if not chunk:
                raise WebSocketError("Connection closed during handshake")
            data += chunk
            if len(data) > 65536:
                raise WebSocketError("Handshake response too large")
        head, _, extra = bytes(data).partition(b"\r\n\r\n")
        self._buf = bytearray(extra)  # frames may arrive in the same packet
        return head.decode("latin-1")

    def settimeout(self, timeout: Optional[float]) -> None:
        if self.sock:
            self.sock.settimeout(timeout)

    def close(self) -> None:
        sock, self.sock = self.sock, None
        if sock is None:
            return
        try:
            sock.sendall(self._frame(OP_CLOSE, struct.pack("!H", 1000)))
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    # -- sending --------------------------------------------------------------
    @staticmethod
    def _frame(opcode: int, payload: bytes) -> bytes:
        header = bytearray([0x80 | opcode])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack("!H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack("!Q", n)
        mask = os.urandom(4)
        header += mask
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        return bytes(header) + masked

    def send_text(self, text: str) -> None:
        self._send(OP_TEXT, text.encode("utf-8"))

    def ping(self, payload: bytes = b"") -> None:
        self._send(OP_PING, payload)

    def _send(self, opcode: int, payload: bytes) -> None:
        if not self.sock:
            raise WebSocketClosed("not connected")
        try:
            self.sock.sendall(self._frame(opcode, payload))
        except OSError as exc:
            raise WebSocketClosed(str(exc)) from exc

    # -- receiving ------------------------------------------------------------
    def _recv_exact(self, n: int) -> bytes:
        stalls = 0
        while len(self._buf) < n:
            if not self.sock:
                raise WebSocketClosed("not connected")
            try:
                chunk = self.sock.recv(max(65536, n - len(self._buf)))
            except socket.timeout:
                if self._mid_message or self._buf:   # giving up here would lose our place in the stream
                    stalls += 1
                    if stalls < 4:
                        continue
                    raise WebSocketError("ComfyUI stopped in the middle of a message") from None
                raise
            except OSError as exc:
                raise WebSocketClosed(str(exc)) from exc
            if not chunk:
                raise WebSocketClosed("connection closed by peer")
            self._buf += chunk
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _read_frame(self) -> tuple[bool, int, bytes]:
        b0, b1 = self._recv_exact(2)
        self._mid_message = True
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F
        if length == 126:
            (length,) = struct.unpack("!H", self._recv_exact(2))
        elif length == 127:
            (length,) = struct.unpack("!Q", self._recv_exact(8))
        if length > MAX_MESSAGE:
            raise WebSocketError(f"Frame too large ({length} bytes)")
        mask = self._recv_exact(4) if masked else b""
        payload = self._recv_exact(length) if length else b""
        if masked:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self._mid_message = False
        return fin, opcode, payload

    def recv(self) -> tuple[int, bytes]:
        """Return the next complete data message as ``(opcode, payload)``.

        Control frames are handled transparently. Raises ``socket.timeout`` if
        nothing arrives within the socket timeout (the caller can ping and retry).
        """
        message = bytearray()
        message_op: Optional[int] = None
        while True:
            fin, opcode, payload = self._read_frame()
            if opcode == OP_PING:
                self._send(OP_PONG, payload)
                continue
            if opcode == OP_PONG:
                continue
            if opcode == OP_CLOSE:
                try:
                    self._send(OP_CLOSE, payload[:2])
                except WebSocketClosed:
                    pass
                raise WebSocketClosed("closed by peer")
            if opcode in (OP_TEXT, OP_BINARY):
                if message_op is not None:
                    raise WebSocketError("New message started before the previous one finished")
                message_op = opcode
            elif opcode == OP_CONT:
                if message_op is None:
                    raise WebSocketError("Continuation frame without a message")
            else:
                raise WebSocketError(f"Unknown opcode {opcode}")
            message += payload
            if len(message) > MAX_MESSAGE:
                raise WebSocketError("Message too large")
            if fin:
                return message_op, bytes(message)
