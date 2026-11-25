"""Tests for native desktop window helper and offline/port utilities."""

from __future__ import annotations

import socket

from erteash_stems.desktop import find_available_port, is_pywebview_available


def test_find_available_port_returns_valid_port() -> None:
    port = find_available_port("127.0.0.1", preferred=0)
    assert 1024 <= port <= 65535


def test_find_available_port_falls_back_when_busy() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = blocker.getsockname()[1]
        chosen = find_available_port("127.0.0.1", preferred=busy_port)
        assert chosen != busy_port
        assert 1024 <= chosen <= 65535


def test_is_pywebview_available_returns_bool() -> None:
    assert isinstance(is_pywebview_available(), bool)
