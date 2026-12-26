#!/usr/bin/env python3
"""Small localhost fetch sidecar for ztMCP.

Fetches web pages with curl_cffi browser impersonation and keeps cookies in
RAM only, isolated per target domain. ztMCP still validates the target URL
before calling POST /fetch; this service only performs the HTTP fetch.
"""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from curl_cffi import requests as cffi_requests

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8890"))
# Sliding per-domain cookie/session TTL in RAM (default 60 minutes).
COOKIE_TTL_SECONDS = int(os.environ.get("ZTMCP_FETCH_PROXY_COOKIE_TTL", "3600"))
MAX_HTML_BYTES = int(
    os.environ.get("ZTMCP_FETCH_PROXY_MAX_BYTES", str(12 * 1024 * 1024))
)
MAX_DOMAINS = int(os.environ.get("ZTMCP_FETCH_PROXY_MAX_DOMAINS", "64"))
REQUEST_TIMEOUT = float(os.environ.get("ZTMCP_FETCH_PROXY_TIMEOUT", "25"))
IMPERSONATE = os.environ.get("ZTMCP_FETCH_PROXY_IMPERSONATE", "chrome")

_sessions = {}
_sessions_lock = threading.Lock()


def _purge_expired_locked(now):
    expired = [
        domain
        for domain, (_session, last_used) in _sessions.items()
        if now - last_used > COOKIE_TTL_SECONDS
    ]
    for domain in expired:
        _sessions.pop(domain, None)


def _session_for_domain(url):
    parsed = urlparse(url)
    domain = (parsed.hostname or "").lower()
    if not domain:
        raise ValueError("target URL has no hostname")
    now = time.monotonic()
    with _sessions_lock:
        _purge_expired_locked(now)
        entry = _sessions.get(domain)
        if entry is not None:
            session, _last_used = entry
            _sessions[domain] = (session, now)
            return session
        if len(_sessions) >= MAX_DOMAINS:
            oldest = min(_sessions.items(), key=lambda item: item[1][1])[0]
            _sessions.pop(oldest, None)
        session = cffi_requests.Session(impersonate=IMPERSONATE)
        _sessions[domain] = (session, now)
        return session


def _validate_url(url):
    if not isinstance(url, str) or not url.strip():
        raise ValueError("url must be a non-empty string")
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("url must be an absolute http/https URL")
    return url.strip()


class FetchProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ztmcp-fetch-proxy/0.3.7"

    def log_message(self, fmt, *args):
        sys.stderr.write("[fetch-proxy] " + (fmt % args) + "\n")

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("/health", "/healthz"):
            now = time.monotonic()
            with _sessions_lock:
                _purge_expired_locked(now)
                domains = len(_sessions)
            self._send_json(200, {"ok": True, "domains": domains})
            return
        self._send_json(404, {"error": "use POST /fetch"})

    def do_POST(self):
        if self.path.rstrip("/") != "/fetch":
            self._send_json(404, {"error": "use POST /fetch"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 64 * 1024:
            self._send_json(400, {"error": "invalid request body length"})
            return
        try:
            request = json.loads(self.rfile.read(length).decode("utf-8"))
            url = _validate_url(request.get("url"))
            session = _session_for_domain(url)
            response = session.get(
                url,
                timeout=REQUEST_TIMEOUT,
                allow_redirects=True,
            )
            raw = response.content or b""
            truncated = len(raw) > MAX_HTML_BYTES
            if truncated:
                raw = raw[:MAX_HTML_BYTES]
            encoding = getattr(response, "encoding", None) or "utf-8"
            try:
                html = raw.decode(encoding, errors="replace")
            except LookupError:
                html = raw.decode("utf-8", errors="replace")
            self._send_json(
                200,
                {
                    "status": int(response.status_code),
                    "html": html,
                    "url": str(response.url),
                    "truncated": truncated,
                },
            )
        except Exception as exc:  # noqa: BLE001 - report upstream errors as JSON
            self._send_json(502, {"error": f"{type(exc).__name__}: {exc}"})


class FetchProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    server = FetchProxyServer((HOST, PORT), FetchProxyHandler)
    sys.stderr.write(
        f"[fetch-proxy] listening on http://{HOST}:{PORT} "
        f"(impersonate={IMPERSONATE}, cookie_ttl={COOKIE_TTL_SECONDS}s)\n"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
