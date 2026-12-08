"""API-token storage.

On Windows tokens are encrypted with DPAPI (``CryptProtectData``), which ties
them to the current Windows user account — copying ``secrets.json`` to another
machine or account yields nothing usable. Elsewhere (tests, other platforms)
they are stored base64-encoded, which only prevents casual shoulder-surfing.
"""

from __future__ import annotations

import base64
import logging
import sys
import threading
from pathlib import Path

from .util import read_json, write_json_atomic

log = logging.getLogger(__name__)

_ENTROPY = b"Atelier/secrets/v1"


def _dpapi(data: bytes, protect: bool) -> bytes:
    import ctypes
    from ctypes import wintypes

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    def blob(raw: bytes) -> tuple[DATA_BLOB, ctypes.Array]:
        buf = ctypes.create_string_buffer(raw, len(raw))
        return DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    func = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    func.argtypes = [ctypes.POINTER(DATA_BLOB), ctypes.c_void_p, ctypes.POINTER(DATA_BLOB),
                     ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DATA_BLOB)]
    func.restype = wintypes.BOOL

    data_in, _keep1 = blob(data)
    entropy, _keep2 = blob(_ENTROPY)
    data_out = DATA_BLOB()
    CRYPTPROTECT_UI_FORBIDDEN = 0x01
    ok = func(ctypes.byref(data_in), None, ctypes.byref(entropy), None, None,
              CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(data_out))
    if not ok:
        raise OSError(ctypes.get_last_error(), "DPAPI call failed")
    try:
        return ctypes.string_at(data_out.pbData, data_out.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(data_out.pbData, ctypes.c_void_p))


class SecretStore:
    def __init__(self, path: Path, *, use_dpapi: bool | None = None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._dpapi = sys.platform == "win32" if use_dpapi is None else use_dpapi

    def _load(self) -> dict:
        data = read_json(self.path, {}) or {}
        return data if isinstance(data, dict) else {}

    def get(self, name: str) -> str | None:
        with self._lock:
            entry = self._load().get(name)
        if not isinstance(entry, dict):
            return None
        try:
            if "dpapi" in entry:
                return _dpapi(base64.b64decode(entry["dpapi"]), protect=False).decode("utf-8") or None
            if "b64" in entry:
                return base64.b64decode(entry["b64"]).decode("utf-8") or None
        except Exception as exc:  # e.g. profile changed, file copied from elsewhere
            log.warning("Stored secret %r could not be decrypted (%s); please re-enter it", name, exc)
        return None

    def set(self, name: str, value: str | None) -> None:
        value = (value or "").strip()
        with self._lock:
            data = self._load()
            if not value:
                data.pop(name, None)
            else:
                raw = value.encode("utf-8")
                entry: dict[str, str]
                if self._dpapi:
                    try:
                        entry = {"dpapi": base64.b64encode(_dpapi(raw, protect=True)).decode("ascii")}
                    except Exception as exc:
                        log.warning("DPAPI unavailable (%s); storing %r obfuscated only", exc, name)
                        entry = {"b64": base64.b64encode(raw).decode("ascii")}
                else:
                    entry = {"b64": base64.b64encode(raw).decode("ascii")}
                data[name] = entry
            write_json_atomic(self.path, data)

    def has(self, name: str) -> bool:
        return bool(self.get(name))

    def masked(self, name: str) -> str:
        value = self.get(name)
        if not value:
            return ""
        if len(value) <= 10:
            return "•" * len(value)
        return f"{value[:4]}…{value[-4:]}"
