import socket
import sys
from types import ModuleType

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "reference: compares with the published rsijev package"
    )


@pytest.fixture
def eval_offline(monkeypatch):
    """Deny DNS, connections and Hub access except an explicitly bound test server."""
    allowed = set()
    connect = socket.socket.connect
    getaddrinfo = socket.getaddrinfo

    def checked_connect(sock, address):
        if address not in allowed:
            pytest.fail(f"unexpected network connection to {address!r}")
        return connect(sock, address)

    def checked_lookup(host, port, *args, **kwargs):
        if (host, port) not in allowed:
            pytest.fail(f"unexpected DNS lookup for {host!r}")
        return getaddrinfo(host, port, *args, **kwargs)

    def blocked(*args, **kwargs):
        pytest.fail("unexpected network or Hugging Face Hub access")

    monkeypatch.setattr(socket.socket, "connect", checked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", checked_lookup)
    monkeypatch.setattr(socket, "gethostbyname", blocked)
    monkeypatch.setattr(socket, "gethostbyname_ex", blocked)
    monkeypatch.setattr(socket, "gethostbyaddr", blocked)
    monkeypatch.setattr(socket.socket, "sendto", blocked)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    hub = ModuleType("huggingface_hub")
    hub.HfApi = hub.hf_hub_download = hub.snapshot_download = blocked
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return allowed


@pytest.fixture
def legacy_windows_dependencies(monkeypatch):
    """Supply pinned metadata only for mocked CLI-dispatch tests.

    These tests replace model preparation and serving. Real dependency mismatch
    rejection remains covered independently in test_windows_dependencies.py.
    """
    from vllm_jev import windows_dependencies

    original = windows_dependencies.require_windows_dependencies
    versions = dict(windows_dependencies.PROFILES["legacy"].requirements)

    def checked(model_id):
        return original(model_id, platform="win32", installed_versions=versions)

    monkeypatch.setattr(windows_dependencies, "require_windows_dependencies", checked)
