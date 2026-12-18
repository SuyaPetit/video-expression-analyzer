"""Desktop launcher for Video Expression Analyzer (FastAPI + pywebview)."""

from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from typing import Sequence

import uvicorn

from vea.api.app import app


def _ensure_stdio() -> None:
    """Ensure standard streams exist when launched from a windowed PyInstaller EXE."""
    if sys.stdin is None:
        sys.stdin = open(os.devnull, "r", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _pick_available_port(preferred_port: int = 8000, host: str = "127.0.0.1") -> int:
    """Return preferred_port if free on host, otherwise bind port 0 to get an open port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, preferred_port))
            return preferred_port
        except OSError:
            pass

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _wait_for_health(url: str, timeout_sec: float = 15.0) -> bool:
    """Poll the FastAPI health endpoint until it responds 200 or timeout expires."""
    deadline = time.monotonic() + timeout_sec
    health_url = f"{url}/api/v1/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.15)
    return False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="VideoExpressionAnalyzer",
        description="Launch Video Expression Analyzer desktop studio.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Preferred local HTTP port (default: 8000; auto-selects free port if busy).",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run the local backend/frontend server without opening a GUI window.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    _ensure_stdio()
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    host = "127.0.0.1"
    port = _pick_available_port(args.port, host=host)
    url = f"http://{host}:{port}"

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    server_thread = threading.Thread(
        target=server.run,
        daemon=True,
        name="vea-desktop-uvicorn",
    )
    server_thread.start()

    stop_event = threading.Event()

    def _request_stop(*_args: object) -> None:
        stop_event.set()

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _request_stop)
            except (OSError, ValueError):
                pass

    try:
        ready = _wait_for_health(url, timeout_sec=15.0)
        if not ready:
            raise RuntimeError(f"Backend server failed to become ready at {url}/api/v1/health")

        if args.no_gui:
            print(f"Video Expression Analyzer running at {url}", flush=True)
            while not stop_event.is_set() and server_thread.is_alive():
                stop_event.wait(timeout=0.5)
            return

        try:
            import webview

            webview.create_window(
                "Video Expression Analyzer - 视频表情分析工作台",
                url,
                width=1440,
                height=920,
                min_size=(1024, 680),
                background_color="#0F1115",
            )
            webview.start()
        except Exception as exc:
            print(f"pywebview failed ({exc}); opening default browser at {url}", file=sys.stderr)
            webbrowser.open(url)
            while not stop_event.is_set() and server_thread.is_alive():
                stop_event.wait(timeout=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
        server_thread.join(timeout=5.0)


if __name__ == "__main__":
    main()
