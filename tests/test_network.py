import socket

from backend.utils.network import is_local_host


def test_is_local_host_accepts_loopback():
    assert is_local_host("http://127.0.0.1:11434") is True


def test_is_local_host_accepts_localhost_name(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("127.0.0.1", 0))])
    assert is_local_host("http://localhost:11434") is True


def test_is_local_host_accepts_rfc1918_private(monkeypatch):
    for addr in ("10.0.0.5", "172.16.0.5", "192.168.1.5"):
        monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, (addr, 0))])
        assert is_local_host("http://ollama:11434") is True, addr


def test_is_local_host_rejects_public_ip(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("8.8.8.8", 0))])
    assert is_local_host("http://example.com:11434") is False


def test_is_local_host_rejects_on_dns_failure(monkeypatch):
    def raise_gaierror(*a, **k):
        raise socket.gaierror("name resolution failed")

    monkeypatch.setattr(socket, "getaddrinfo", raise_gaierror)
    assert is_local_host("http://does-not-resolve.invalid:11434") is False


def test_is_local_host_rejects_if_any_resolved_address_is_public(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **k: [
            (None, None, None, None, ("10.0.0.5", 0)),
            (None, None, None, None, ("8.8.8.8", 0)),
        ],
    )
    assert is_local_host("http://mixed:11434") is False


def test_is_local_host_docker_internal_dns_name(monkeypatch):
    # Simulates docker-compose's internal DNS resolving the "ollama" service name to a
    # private bridge-network address.
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("172.20.0.3", 0))])
    assert is_local_host("http://ollama:11434") is True


def test_is_local_host_rejects_url_with_no_hostname():
    assert is_local_host("not-a-url") is False
