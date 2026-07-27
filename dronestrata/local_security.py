# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import hmac
import ipaddress
import os
import secrets
import uuid
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Mapping
from urllib.parse import parse_qs, urlparse

from .paths import OP_LOG_DIR


class ServerSecurity:
    """Pairing-token boundary for the local HTTP control plane."""

    def __init__(self, token_path: str | Path = OP_LOG_DIR / "server_token") -> None:
        self.token_path = Path(token_path)
        self.token = self._load_or_create_token()
        self.host = "127.0.0.1"
        self.port = 8877
        self.configured = False

    def _load_or_create_token(self) -> str:
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            token = self.token_path.read_text(encoding="ascii").strip()
            if len(token) >= 32:
                self.token_path.chmod(0o600)
                return token
        except OSError:
            pass
        token = secrets.token_urlsafe(32)
        staging = self.token_path.with_name(f".{self.token_path.name}.tmp-{uuid.uuid4().hex[:8]}")
        try:
            staging.write_text(token + "\n", encoding="ascii")
            staging.chmod(0o600)
            os.replace(staging, self.token_path)
        finally:
            staging.unlink(missing_ok=True)
        return token

    def configure(self, host: str, port: int) -> None:
        self.host = host
        self.port = int(port)
        self.configured = True

    @staticmethod
    def is_loopback(value: str) -> bool:
        try:
            return ipaddress.ip_address(value.split("%", 1)[0]).is_loopback
        except ValueError:
            return value in {"localhost", "ip6-localhost"}

    @property
    def loopback_bind(self) -> bool:
        return self.is_loopback(self.host)

    def _presented_token(self, headers: Mapping[str, str], path: str) -> str:
        header = headers.get("X-DroneStrata-Token", "")
        if header:
            return header
        query = parse_qs(urlparse(path).query)
        if query.get("token"):
            return query["token"][0]
        cookie = SimpleCookie()
        try:
            cookie.load(headers.get("Cookie", ""))
        except Exception:
            return ""
        morsel = cookie.get("dronestrata_session")
        return morsel.value if morsel else ""

    def token_matches(self, value: str) -> bool:
        return bool(value) and hmac.compare_digest(value, self.token)

    def host_allowed(self, host_header: str) -> bool:
        if not self.configured:
            return True
        host = (host_header or "").strip()
        if not host:
            return False
        if host.startswith("["):
            name = host[1:].split("]", 1)[0]
        else:
            name = host.rsplit(":", 1)[0] if host.count(":") <= 1 else host
        if self.loopback_bind:
            return self.is_loopback(name)
        if name == self.host or self.is_loopback(name):
            return True
        # A wildcard listener is normally reached through one of the machine's
        # concrete LAN addresses. Permit IP literals, while the pairing token and
        # same-origin check remain the actual authorization boundary. Arbitrary
        # DNS names stay blocked to reduce DNS-rebinding exposure.
        if self.host in {"0.0.0.0", "::"}:
            try:
                ipaddress.ip_address(name.split("%", 1)[0])
                return True
            except ValueError:
                return False
        return False

    def origin_allowed(self, headers: Mapping[str, str]) -> bool:
        origin = (headers.get("Origin") or "").strip()
        if not origin:
            return True
        try:
            parsed = urlparse(origin)
            origin_host = parsed.hostname or ""
            request = urlparse("//" + (headers.get("Host") or ""))
            request_host = request.hostname or ""
            origin_port = parsed.port or (443 if parsed.scheme == "https" else 80)
            request_port = request.port or 80
            return (
                parsed.scheme == "http"
                and origin_host == request_host
                and origin_port == request_port
            )
        except ValueError:
            return False

    @staticmethod
    def _fetch_site(headers: Mapping[str, str]) -> str:
        return str(headers.get("Sec-Fetch-Site") or "").strip().lower()

    def can_issue_session(self, client_ip: str, headers: Mapping[str, str], path: str) -> bool:
        if not self.configured:
            return True
        if not self.host_allowed(headers.get("Host", "")) or not self.origin_allowed(headers):
            return False
        presented = self._presented_token(headers, path)
        if self._fetch_site(headers) in {"same-site", "cross-site"} and not self.token_matches(presented):
            return False
        return self.is_loopback(client_ip) or self.token_matches(presented)

    def authorize(self, client_ip: str, headers: Mapping[str, str], path: str) -> bool:
        if not self.configured:
            return True
        if not self.host_allowed(headers.get("Host", "")) or not self.origin_allowed(headers):
            return False
        if self._fetch_site(headers) in {"same-site", "cross-site"}:
            return False
        return self.token_matches(self._presented_token(headers, path))

    def cookie_header(self) -> str:
        return f"dronestrata_session={self.token}; Path=/; HttpOnly; SameSite=Strict"

    def paired_url(self, display_host: str | None = None) -> str:
        host = display_host or self.host
        if host == "0.0.0.0":
            host = "127.0.0.1"
        return f"http://{host}:{self.port}/?token={self.token}"
