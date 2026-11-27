#!/usr/bin/env python3
"""Priority lane HTTP/1.1 keep-alive relay for vLLM PM_EXCLUSIVE mode.

Rewrites POST JSON bodies to inject `"priority": PM_PRIORITY` (default -10) and
forwards requests to the upstream vLLM server while reusing per-thread TCP connections.
"""
import http.client
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LISTEN = (
    os.environ.get("PM_PROXY_HOST", "127.0.0.1"),
    int(os.environ.get("PM_PROXY_PORT", "8001")),
)
UPSTREAM = (
    os.environ.get("PM_UPSTREAM_HOST", "127.0.0.1"),
    int(os.environ.get("PM_UPSTREAM_PORT", "8000")),
)
PRIORITY = int(os.environ.get("PM_PRIORITY", "-10"))
HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
}
_LOCAL = threading.local()


def _get_conn() -> http.client.HTTPConnection:
    conn = getattr(_LOCAL, "conn", None)
    if conn is None or conn.sock is None:
        conn = http.client.HTTPConnection(*UPSTREAM, timeout=900)
        _LOCAL.conn = conn
    return conn


def _drop_conn() -> None:
    conn = getattr(_LOCAL, "conn", None)
    _LOCAL.conn = None
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.command, self.path))

    def _forward(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if self.command == "POST" and body:
            try:
                obj = json.loads(body)
                if isinstance(obj, dict):
                    obj["priority"] = PRIORITY
                    body = json.dumps(obj, ensure_ascii=False).encode()
            except ValueError:
                pass
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        headers["Content-Length"] = str(len(body))
        headers["Connection"] = "keep-alive"

        resp = None
        for attempt in range(2):
            conn = _get_conn()
            try:
                conn.request(
                    self.command, self.path, body=body if body else None, headers=headers
                )
                resp = conn.getresponse()
                break
            except (OSError, http.client.HTTPException):
                _drop_conn()
                if attempt == 1:
                    self.send_error(502, "upstream unavailable")
                    return

        self.send_response(resp.status, resp.reason)
        for k, v in resp.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            if resp.will_close:
                _drop_conn()
        except (BrokenPipeError, ConnectionResetError, OSError):
            _drop_conn()
        finally:
            self.close_connection = True

    do_GET = do_POST = _forward


if __name__ == "__main__":
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer(LISTEN, Handler).serve_forever()
