"""Windows helpers (all degrade gracefully on other platforms)."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"
CREATE_NEW_PROCESS_GROUP = 0x00000200
DETACHED_PROCESS = 0x00000008
CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_CONSOLE = 0x00000010


def creationflags(*, hidden: bool = True, new_group: bool = False, detached: bool = False,
                  new_console: bool = False) -> int:
    if not IS_WINDOWS:
        return 0
    flags = 0
    if new_console:
        flags |= CREATE_NEW_CONSOLE
    elif detached:
        flags |= DETACHED_PROCESS
    elif hidden:
        flags |= CREATE_NO_WINDOW
    if new_group:
        flags |= CREATE_NEW_PROCESS_GROUP
    return flags


def run_quiet(args: Sequence[str], timeout: float = 15, **kw) -> subprocess.CompletedProcess:
    """Run a short helper command without flashing a console window."""
    return subprocess.run(list(args), capture_output=True, text=True, timeout=timeout,
                          creationflags=creationflags(hidden=True), errors="replace", **kw)


def clean_env(extra_remove: Iterable[str] = ()) -> dict[str, str]:
    """Environment without Python variables that would hijack another interpreter.

    Krita embeds its own Python; ComfyUI has its own venv. Inheriting
    PYTHONHOME/PYTHONPATH from whatever started Atelier makes either of them
    hang or import the wrong packages (this is what froze Krita on its splash
    screen in the previous setup).
    """
    remove = {"PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONEXECUTABLE",
              "PYTHONUSERBASE", "VIRTUAL_ENV", "PYTHONNOUSERSITE", "__PYVENV_LAUNCHER__",
              "CONDA_PREFIX", "CONDA_DEFAULT_ENV", *extra_remove}
    env = {k: v for k, v in os.environ.items() if k.upper() not in remove}
    return env


def open_path(path: Path, select: bool = False) -> None:
    """Show a folder (or select a file) in Explorer, in front of the browser."""
    path = Path(path)
    if IS_WINDOWS:
        folder = path if path.is_dir() else path.parent
        before = _explorer_windows()
        if select and path.exists():
            subprocess.Popen(["explorer.exe", "/select,", str(path)], creationflags=creationflags(hidden=False))
        else:
            os.startfile(str(folder))  # type: ignore[attr-defined]
        import threading
        threading.Thread(target=_raise_explorer, args=(before, folder.name), name="explorer-front", daemon=True).start()
        return
    opener = shutil.which("xdg-open") or shutil.which("open")
    if opener:
        subprocess.Popen([opener, str(path if path.is_dir() else path.parent)])


def _explorer_windows() -> dict[int, str]:
    """Visible Explorer folder windows (class CabinetWClass): handle -> title. Empty off Windows or on error."""
    if not IS_WINDOWS:
        return {}
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.WinDLL("user32")
        found: dict[int, str] = {}
        proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def each(hwnd, _lparam):
            cls = ctypes.create_unicode_buffer(64)
            user32.GetClassNameW(hwnd, cls, 64)
            if cls.value == "CabinetWClass" and user32.IsWindowVisible(hwnd):
                title = ctypes.create_unicode_buffer(512)
                user32.GetWindowTextW(hwnd, title, 512)
                found[int(hwnd)] = title.value
            return True
        user32.EnumWindows(proc(each), 0)
        return found
    except Exception:  # pragma: no cover - Windows only
        return {}


def _raise_explorer(before: dict[int, str], folder_name: str, timeout: float = 4.0) -> None:
    """Bring the Explorer window just opened (or the one already showing that folder) to the front.

    Windows only lets the foreground app hand over the focus, and that is the browser, not Atelier; a
    synthetic Alt key press makes Windows accept SetForegroundWindow from us, the usual workaround.
    """
    import time
    try:
        import ctypes
        user32 = ctypes.WinDLL("user32")
        end = time.time() + timeout
        hwnd = 0
        while time.time() < end and not hwnd:
            time.sleep(0.15)
            now = _explorer_windows()
            fresh = [h for h in now if h not in before]
            same = [h for h, t in now.items() if folder_name and t.lower().startswith(folder_name.lower())]
            hwnd = (fresh or same or [0])[0]
        if not hwnd:
            return
        VK_MENU, KEYUP, SW_RESTORE, SW_SHOW = 0x12, 0x0002, 9, 5
        user32.ShowWindow(hwnd, SW_RESTORE if user32.IsIconic(hwnd) else SW_SHOW)
        user32.keybd_event(VK_MENU, 0, 0, 0)
        user32.SetForegroundWindow(hwnd)
        user32.keybd_event(VK_MENU, 0, KEYUP, 0)
        user32.BringWindowToTop(hwnd)
    except Exception as exc:  # pragma: no cover - Windows only; the folder still opened
        log.debug("Couldn't bring Explorer to the front: %s", exc)


def recycle(paths: Sequence[Path], fallback_dir: Path | None = None) -> list[Path]:
    """Send files to the Recycle Bin. Returns the paths that were removed.

    Uses ``SHFileOperationW`` with ``FOF_ALLOWUNDO``; elsewhere (or if that
    fails) files are moved into ``fallback_dir`` so nothing is ever destroyed.
    """
    existing = [Path(p) for p in paths if Path(p).exists()]
    if not existing:
        return []
    if IS_WINDOWS:
        try:
            _shell_recycle(existing)
            return [p for p in existing if not p.exists()]
        except Exception as exc:
            log.warning("Recycle Bin unavailable (%s); moving to %s instead", exc, fallback_dir)
    if fallback_dir is None:
        raise OSError("No recycle bin and no fallback folder configured")
    if IS_WINDOWS:
        for p in existing:
            _check_movable(p)      # a move across drives copies first, which would leave a second copy of a locked file
    fallback_dir.mkdir(parents=True, exist_ok=True)
    moved = []
    for p in existing:
        target = fallback_dir / p.name
        n = 1
        while target.exists():
            target = fallback_dir / f"{p.stem}.{n}{p.suffix}"
            n += 1
        shutil.move(str(p), str(target))
        moved.append(p)
    return moved


def _check_movable(path: Path) -> None:
    """Raise when another program holds ``path`` open. Renaming a file to its own name changes nothing."""
    try:
        os.rename(path, path)
    except PermissionError as exc:
        raise OSError(f"{path.name} is in use by another program") from exc


def _shell_recycle(paths: Sequence[Path]) -> None:
    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT),
            ("pFrom", wintypes.LPCWSTR), ("pTo", wintypes.LPCWSTR),
            ("fFlags", ctypes.c_uint16), ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR),
        ]

    FO_DELETE = 3
    FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 0x4, 0x10, 0x40, 0x400
    from_buf = "\0".join(str(p.resolve()) for p in paths) + "\0\0"
    op = SHFILEOPSTRUCTW(None, FO_DELETE, from_buf, None,
                         FOF_SILENT | FOF_NOCONFIRMATION | FOF_ALLOWUNDO | FOF_NOERRORUI, False, None, None)
    shell32 = ctypes.WinDLL("shell32")
    shell32.SHFileOperationW.argtypes = [ctypes.POINTER(SHFILEOPSTRUCTW)]
    result = shell32.SHFileOperationW(ctypes.byref(op))
    if result != 0:
        raise OSError(f"SHFileOperationW failed with code {result:#x}")


_NETSTAT_LINE = re.compile(r"^\s*TCP\s+(\S+):(\d+)\s+\S+\s+LISTENING\s+(\d+)\s*$", re.I)


def pid_listening_on(port: int) -> int | None:
    """PID of the process listening on a local TCP ``port`` (Windows only)."""
    if not IS_WINDOWS:
        return None
    try:
        out = run_quiet(["netstat", "-ano", "-p", "TCP"], timeout=10).stdout
    except Exception:
        return None
    return parse_netstat_pid(out, port)


def parse_netstat_pid(output: str, port: int) -> int | None:
    for line in output.splitlines():
        m = _NETSTAT_LINE.match(line)
        if m and int(m.group(2)) == port:
            return int(m.group(3))
    return None


def kill_tree(pid: int) -> bool:
    if IS_WINDOWS:
        try:
            r = run_quiet(["taskkill", "/PID", str(pid), "/T", "/F"], timeout=20)
            return r.returncode == 0
        except Exception:
            return False
    try:
        os.kill(pid, 15)
        return True
    except OSError:
        return False


def process_running(image_name: str) -> bool:
    """True if a process with this executable name is running (e.g. krita.exe)."""
    if not IS_WINDOWS:
        return False
    try:
        out = run_quiet(["tasklist", "/FI", f"IMAGENAME eq {image_name}", "/FO", "CSV", "/NH"]).stdout
    except Exception:
        return False
    return image_name.lower() in out.lower()


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if IS_WINDOWS:
        try:
            out = run_quiet(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"]).stdout
        except Exception:
            return False
        return f'"{pid}"' in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def find_browser() -> tuple[str, Path] | None:
    """A Chromium browser for app-mode windows: Chrome first, then Edge."""
    if not IS_WINDOWS:
        for name in ("google-chrome", "chromium", "chromium-browser"):
            exe = shutil.which(name)
            if exe:
                return ("chrome", Path(exe))
        return None
    roots = [os.environ.get("PROGRAMFILES", r"C:\Program Files"),
             os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
             os.environ.get("LOCALAPPDATA", "")]
    for kind, rel in (("chrome", r"Google\Chrome\Application\chrome.exe"),
                      ("edge", r"Microsoft\Edge\Application\msedge.exe")):
        for root in roots:
            if root:
                p = Path(root) / rel
                if p.is_file():
                    return kind, p
    return None


def open_app_window(url: str, mode: str = "app") -> str:
    """Open the UI. ``mode`` is ``app`` (chromeless window), ``tab`` or ``none``."""
    if mode == "none":
        return "none"
    if mode == "app":
        found = find_browser()
        if found:
            kind, exe = found
            try:
                subprocess.Popen([str(exe), f"--app={url}", "--new-window"],
                                 creationflags=creationflags(detached=True), close_fds=True,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return f"app:{kind}"
            except OSError as exc:
                log.warning("Could not open %s app window: %s", kind, exc)
    import webbrowser
    webbrowser.open(url)
    return "tab"


def create_shortcut(target: Path, arguments: str, workdir: Path, icon: Path, name: str = "Atelier",
                    description: str = "Atelier — ComfyUI studio") -> Path:
    """Create ``Desktop\\<name>.lnk`` via PowerShell's WScript.Shell COM object."""
    if not IS_WINDOWS:
        raise OSError("Desktop shortcuts are only supported on Windows")

    def ps_quote(s: str) -> str:
        return "'" + str(s).replace("'", "''") + "'"

    script = (
        "$d=[Environment]::GetFolderPath('Desktop');"
        f"$p=Join-Path $d {ps_quote(name + '.lnk')};"
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($p);"
        f"$s.TargetPath={ps_quote(target)};$s.Arguments={ps_quote(arguments)};"
        f"$s.WorkingDirectory={ps_quote(workdir)};$s.IconLocation={ps_quote(icon)};"
        f"$s.Description={ps_quote(description)};$s.WindowStyle=7;$s.Save();Write-Output $p"
    )
    r = run_quiet(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                   "-Command", script], timeout=30)
    if r.returncode != 0:
        raise OSError(r.stderr.strip() or "PowerShell failed to create the shortcut")
    return Path(r.stdout.strip().splitlines()[-1])


def pythonw_for(python_exe: Path) -> Path:
    """``pythonw.exe`` next to ``python.exe`` (no console window), if present."""
    candidate = python_exe.with_name("pythonw.exe")
    return candidate if candidate.exists() else python_exe


def disk_free(path: Path) -> int | None:
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return None
