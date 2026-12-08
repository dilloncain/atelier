"""Command line entry point.

    python -m atelier            start Atelier in the background (if needed) and open it
    python -m atelier serve      run the server in this window (logs to the console)
    python -m atelier stop       ask a running Atelier to quit
"""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from . import __version__, winutil
from .util import LOCAL_OPENER

ROOT = Path(__file__).resolve().parent.parent


def setup_logging(console: bool, debug: bool = False) -> None:
    logs = ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    fh = logging.handlers.RotatingFileHandler(logs / "atelier.log", maxBytes=2_000_000, backupCount=3,
                                              encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    if console and sys.stderr is not None:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)


def _configured_port() -> int:
    try:
        data = json.loads((ROOT / "data" / "settings.json").read_text("utf-8"))
        return int(data.get("port") or 8190)
    except (OSError, ValueError):
        return 8190


def _health(port: int, timeout: float = 1.5) -> dict | None:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/health", headers={"Host": f"127.0.0.1:{port}"})
    try:
        with LOCAL_OPENER.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data if data.get("app") == "atelier" else None
    except Exception:
        return None


def _open_mode() -> str:
    try:
        data = json.loads((ROOT / "data" / "settings.json").read_text("utf-8"))
        return str(data.get("open_on_launch") or "app")
    except (OSError, ValueError):
        return "app"


def cmd_launch(args: argparse.Namespace) -> int:
    port = args.port or _configured_port()
    if _health(port):
        if not args.no_open:
            winutil.open_app_window(f"http://127.0.0.1:{port}/", _open_mode())
        return 0
    exe = winutil.pythonw_for(Path(sys.executable)) if winutil.IS_WINDOWS else Path(sys.executable)
    cmd = [str(exe), str(ROOT / "run_atelier.py"), "serve", "--quiet", "--port", str(port)]
    log_file = ROOT / "logs" / "launch.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "ab") as out:
        subprocess.Popen(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                         creationflags=winutil.creationflags(detached=True, new_group=True), close_fds=True,
                         env=winutil.clean_env())
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if _health(port):
            if not args.no_open:
                winutil.open_app_window(f"http://127.0.0.1:{port}/", _open_mode())
            return 0
        time.sleep(0.4)
    print("Atelier did not start. Details are in logs\\atelier.log and logs\\launch.log:")
    try:
        print("\n".join((ROOT / "logs" / "atelier.log").read_text("utf-8", errors="replace").splitlines()[-25:]))
    except OSError:
        pass
    return 1


def cmd_serve(args: argparse.Namespace) -> int:
    setup_logging(console=not args.quiet, debug=args.debug)
    log = logging.getLogger("atelier")
    from .app import App

    port = args.port or _configured_port()
    if args.wait_for_port:
        deadline = time.monotonic() + 20
        while _health(port) and time.monotonic() < deadline:
            time.sleep(0.5)
    if _health(port):
        log.error("Atelier is already running on port %s", port)
        return 1
    app = App(ROOT, port=port)
    try:
        app.start()
    except OSError as exc:
        log.error("Could not listen on port %s: %s", port, exc)
        return 1
    if args.open:
        app.open_ui()
    try:
        app.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    port = args.port or _configured_port()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/system/quit", data=b"{}", method="POST",
                                 headers={"X-Atelier": "1", "Content-Type": "application/json"})
    try:
        LOCAL_OPENER.open(req, timeout=5).read()
        print("Atelier is closing.")
        return 0
    except Exception as exc:
        print(f"Atelier doesn't seem to be running ({exc}).")
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="atelier", description=f"Atelier {__version__}")
    parser.add_argument("--port", type=int, default=None)
    sub = parser.add_subparsers(dest="command")
    p_launch = sub.add_parser("launch", help="start in the background and open the UI (default)")
    p_launch.add_argument("--no-open", action="store_true")
    p_serve = sub.add_parser("serve", help="run the server in the foreground")
    p_serve.add_argument("--open", action="store_true", help="open the UI once the server is up")
    p_serve.add_argument("--quiet", action="store_true")
    p_serve.add_argument("--debug", action="store_true")
    p_serve.add_argument("--wait-for-port", action="store_true")
    for p in (p_launch, p_serve):
        p.add_argument("--port", type=int, default=None, dest="port")
    sub.add_parser("stop", help="ask a running Atelier to quit")
    args = parser.parse_args(argv)
    if args.command == "serve":
        return cmd_serve(args)
    if args.command == "stop":
        return cmd_stop(args)
    if not hasattr(args, "no_open"):
        args.no_open = False
    return cmd_launch(args)


if __name__ == "__main__":
    sys.exit(main())
