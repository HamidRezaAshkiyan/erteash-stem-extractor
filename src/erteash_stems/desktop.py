"""Native desktop window wrapper (pywebview) with graceful browser fallback."""

from __future__ import annotations

import socket
import threading
import time
import urllib.request
import webbrowser
from typing import Optional


def is_pywebview_available() -> bool:
    """Return True if pywebview can be imported in this environment."""
    try:
        import webview  # noqa: F401

        return True
    except Exception:
        return False


def find_available_port(host: str = "127.0.0.1", preferred: int = 8765) -> int:
    """Return `preferred` if bindable, otherwise pick an ephemeral free port."""
    for candidate in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, candidate))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    return preferred


def _wait_for_server(url: str, timeout_sec: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/info", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def launch_desktop_app(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    title: str = "Erteash Stem Extractor — Studio V2",
    width: int = 1180,
    height: int = 820,
    native: bool = True,
    open_browser_fallback: bool = True,
) -> Optional[str]:
    """
    Start the local FastAPI Studio UI server and display it in a native OS window
    (via `pywebview`) when `native=True` and `pywebview` is installed.
    Closing the native window cleanly shuts down the local Uvicorn server.
    Falls back gracefully to the system browser if `pywebview` is unavailable.
    """
    import uvicorn

    chosen_port = find_available_port(host, port)
    url = f"http://{host}:{chosen_port}"

    config = uvicorn.Config(
        "erteash_stems.web.server:app",
        host=host,
        port=chosen_port,
        reload=False,
        log_level="warning",
    )
    uv_server = uvicorn.Server(config)

    if native and is_pywebview_available():
        import webview

        server_thread = threading.Thread(target=uv_server.run, daemon=True)
        server_thread.start()
        _wait_for_server(url, timeout_sec=15.0)

        try:
            webview.create_window(
                title=title,
                url=url,
                width=width,
                height=height,
                min_size=(860, 620),
            )
            webview.start()
        finally:
            uv_server.should_exit = True
            server_thread.join(timeout=3.0)
        return "native"

    # Graceful browser fallback
    if open_browser_fallback:
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()
    uv_server.run()
    return "browser"
