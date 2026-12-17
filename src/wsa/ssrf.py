"""SSRF guard for outbound fetches of the public service (docs/app/design.md section 5).

Rules
    Only ``http`` and ``https`` URLs on port 80 or 443. The host name of every hop (first URL,
    each redirect, each robots.txt fetch) is resolved, and the fetch is refused when any
    resolved address is not a public unicast address: loopback, private (RFC 1918, fc00::/7),
    link-local (169.254/16, fe80::/10), CGNAT (100.64/10), multicast, reserved, unspecified,
    documentation and benchmark ranges; IPv4 addresses embedded in IPv6 (IPv4-mapped, 6to4,
    Teredo, NAT64 64:ff9b::/96) are checked as IPv4.

DNS rebinding
    ``PoliteFetcher`` checks each hop before the robots.txt lookup and the rate-limit slot
    (``check_url``) and again inside the socket connect (``connect_addresses``): the connect
    uses exactly the addresses that passed the check, so a second DNS answer cannot redirect
    the connection to an internal address.

The resolver is injectable: ``resolver(host, port) -> list of IP strings``.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Callable, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

ALLOWED_SCHEMES = ("http", "https")
ALLOWED_PORTS = (80, 443)

Resolver = Callable[[str, int], Sequence[str]]

_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")


class BlockedAddress(ValueError):
    """The URL or one of its resolved addresses is not allowed for an outbound fetch."""


def system_resolver(host: str, port: int) -> List[str]:
    """All addresses of ``host`` from the system resolver (``getaddrinfo``)."""
    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


def _embedded_ipv4(ip: ipaddress.IPv6Address) -> Optional[ipaddress.IPv4Address]:
    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if ip.sixtofour is not None:
        return ip.sixtofour
    if ip.teredo is not None:
        return ip.teredo[1]
    if ip in _NAT64:
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    # IPv4-compatible ::a.b.c.d (deprecated) also lands in ::/96
    if int(ip) >> 32 == 0 and int(ip) > 1:
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return None


def is_public_address(address: str) -> bool:
    """True only for a global unicast address that a public service may connect to."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip in _NAT64_LOCAL:
            return False
        inner = _embedded_ipv4(ip)
        if inner is not None:
            return is_public_address(str(inner))
    if (ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast
            or ip.is_reserved or ip.is_unspecified):
        return False
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT:
        return False
    return ip.is_global


def split_url(url: str) -> Tuple[str, str, int]:
    """``(scheme, host, port)`` of an allowed URL; raise ``BlockedAddress`` otherwise."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise BlockedAddress(f"invalid URL ({exc})") from None
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise BlockedAddress(f"scheme {scheme or '(none)'!r} is not allowed")
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise BlockedAddress("URL has no host")
    if parts.username is not None or parts.password is not None:
        raise BlockedAddress("URL with user info is not allowed")
    port = port if port is not None else (80 if scheme == "http" else 443)
    if port not in ALLOWED_PORTS:
        raise BlockedAddress(f"port {port} is not allowed (only 80 and 443)")
    return scheme, host, port


class SsrfGuard:
    """Resolve a host and allow it only if every address is public."""

    def __init__(self, resolver: Optional[Resolver] = None):
        self.resolver: Resolver = resolver or system_resolver

    def resolve(self, host: str, port: int) -> List[str]:
        """The checked addresses of ``host``; raise ``BlockedAddress`` if any is not public."""
        host = host.strip("[]")
        try:
            ipaddress.ip_address(host.split("%", 1)[0])
            addresses = [host]  # an IP literal needs no lookup
        except ValueError:
            try:
                addresses = list(dict.fromkeys(self.resolver(host, port)))
            except OSError as exc:
                raise BlockedAddress(f"DNS lookup failed for {host} ({type(exc).__name__})") from None
        if not addresses:
            raise BlockedAddress(f"{host} has no address")
        bad = [a for a in addresses if not is_public_address(a)]
        if bad:
            raise BlockedAddress(f"{host} resolves to a non-public address")
        return addresses

    def check_url(self, url: str) -> List[str]:
        """Check scheme, port and every resolved address of the URL's host."""
        _, host, port = split_url(url)
        return self.resolve(host, port)

    def connect_addresses(self, host: str, port: int) -> List[tuple]:
        """``getaddrinfo``-shaped entries for the checked addresses (used by the socket connect)."""
        if port not in ALLOWED_PORTS:
            raise BlockedAddress(f"port {port} is not allowed (only 80 and 443)")
        out = []
        for address in self.resolve(host, port):
            if ":" in address:
                out.append((socket.AF_INET6, socket.SOCK_STREAM, 0, "", (address, port, 0, 0)))
            else:
                out.append((socket.AF_INET, socket.SOCK_STREAM, 0, "", (address, port)))
        return out
