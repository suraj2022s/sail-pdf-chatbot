"""Network locality checks.

Kept separate from backend/config.py so config stays free of socket/DNS imports and
this logic is trivially unit-testable in isolation.
"""
import ipaddress
import socket
from urllib.parse import urlparse


def is_local_host(url: str) -> bool:
    """Return True only if every address `url`'s host resolves to is loopback or
    RFC1918/RFC4193 private.

    Fails closed in every ambiguous case: no hostname, DNS resolution failure, or
    any resolved address that isn't confirmed loopback/private all return False.
    A hostname can resolve to multiple addresses (e.g. round-robin DNS); requiring
    ALL of them to be local avoids a partially-public configuration slipping through.
    """
    hostname = urlparse(url).hostname
    if not hostname:
        return False
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return False
    if not infos:
        return False
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            return False
        if not (ip.is_loopback or ip.is_private):
            return False
    return True
