"""PyWebView + FastAPI desktop launcher for DocShadow Cleaner (Pocket Edition)."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import urllib.request

import uvicorn

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_server(port: int, timeout: float = 15.0) -> None:
    url = f"http://127.0.0.1:{port}/api/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError("Local FastAPI server did not become ready in time.")


def main() -> None:
    parser = argparse.ArgumentParser(description="DocShadow Cleaner Pocket Desktop App")
    parser.add_argument("--server-only", action="store_true", help="Run FastAPI server only (no GUI window)")
    parser.add_argument("--port", type=int, default=0, help="Port to bind (0 = auto free port)")
    args = parser.parse_args()

    port = args.port or _find_free_port()

    if args.server_only:
        uvicorn.run("server:app", host="127.0.0.1", port=port, log_level="warning")
        return

    import webview

    config = uvicorn.Config("server:app", host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    _wait_for_server(port)

    webview.create_window(
        "DocShadow Cleaner",
        f"http://127.0.0.1:{port}",
        width=520,
        height=740,
        min_size=(440, 620),
        resizable=True,
    )
    try:
        webview.start()
    finally:
        server.should_exit = True


if __name__ == "__main__":
    main()
