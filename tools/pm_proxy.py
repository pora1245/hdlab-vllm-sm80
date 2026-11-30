#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Priority lane HTTP/1.1 relay for vLLM PM_EXCLUSIVE mode.

Supports two routing modes via PM_PROXY_MODE:

- "model" (default): Single OpenAI/Anthropic-compatible endpoint exposing two
  model names per upstream model: `<model>` (normal batch lane, forwarded
  untouched) and `<model><PM_PRIORITY_MODEL_SUFFIX>` (default `-priority`,
  rewritten to `<model>` with priority PM_PRIORITY).
- "port": Dedicated-port mode (legacy). Every JSON POST body gets
  `"priority": PM_PRIORITY` (and the priority suffix is stripped if present).

A routed request carries the priority twice: as the JSON body field `priority`
and as vLLM's `X-Vllm-Priority` header, which vLLM's OpenAI and Anthropic
entrypoints read before the body field.

Relay rules:

- Upstream connections are pooled (HTTP/1.1 keep-alive). A pooled connection
  that sat idle for PM_PROXY_POOL_IDLE_S, or that the server already closed,
  is dropped before use.
- A request is retried once, on a new connection, only when a reused pooled
  connection failed before any response byte and within STALE_RETRY_WINDOW_S
  of sending: the keep-alive close race. Fresh connections, timeouts and
  anything after the status line are never retried, so one client request
  never starts two generations.
- Responses are streamed as they arrive (SSE included). A body that the
  upstream cuts short is relayed without its terminator, so the client sees
  the truncation instead of a short "complete" response.
- If the client disconnects before the upstream answers, the upstream
  connection is closed so vLLM aborts the request (and a priority request
  stops pausing the batch lane).
"""

import http.client
import json
import os
import queue
import re
import select
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "proxy-connection", "te", "trailer", "trailers", "transfer-encoding", "upgrade",
    "host", "content-length", "expect",
}
PRIORITY_HEADER = "X-Vllm-Priority"
# A stale keep-alive connection fails right after the request is written.
STALE_RETRY_WINDOW_S = 1.0
# http.client.RemoteDisconnected is a ConnectionResetError.
STALE_ERRORS = (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)
_DIGITS = re.compile(r"[0-9]+")
_HEX = re.compile(rb"[0-9A-Fa-f]+")


def _split_path(raw_path: str) -> tuple[str, str]:
    if "?" in raw_path:
        path, query = raw_path.split("?", 1)
        return path, "?" + query
    return raw_path, ""


def _dump_json(obj: object) -> bytes:
    try:
        return json.dumps(obj, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:  # lone surrogates from "\udXXX" escapes
        return json.dumps(obj).encode("ascii")


def _add_priority_models(payload: object, suffix: str) -> object:
    if not suffix or not isinstance(payload, dict):
        return payload
    data = payload.get("data")
    if not isinstance(data, list):
        return payload
    existing = {
        item.get("id") for item in data
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    out = []
    for item in data:
        out.append(item)
        if isinstance(item, dict):
            mid = item.get("id")
            if isinstance(mid, str) and not mid.endswith(suffix):
                alias_id = mid + suffix
                if alias_id not in existing:
                    alias = dict(item)
                    alias["id"] = alias_id
                    out.append(alias)
                    existing.add(alias_id)
    updated = dict(payload)
    updated["data"] = out
    return updated


def _route_post_body(body: bytes, mode: str, suffix: str, priority: int) -> tuple[bytes, bool]:
    """Return (body to forward, whether the request goes to the priority lane)."""
    try:
        obj = json.loads(body)
    except ValueError:
        return body, mode == "port"
    if not isinstance(obj, dict):
        return body, mode == "port"

    model = obj.get("model")
    has_suffix = bool(suffix and isinstance(model, str) and model.endswith(suffix))
    if mode == "model" and not has_suffix:
        return body, False
    if has_suffix:
        obj["model"] = model[: -len(suffix)]
    obj["priority"] = priority
    return _dump_json(obj), True


def _sock_ready(sock: socket.socket) -> bool:
    """True if `sock` has unread input or EOF; an idle pooled socket has neither."""
    try:
        readable, _, _ = select.select([sock], [], [], 0)
    except (OSError, ValueError):
        return True
    return bool(readable)


class PriorityProxyServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        listen: tuple[str, int],
        upstream: tuple[str, int],
        *,
        mode: str = "model",
        suffix: str = "-priority",
        priority: int = -10,
        timeout: float = 900,
        pool_idle_s: float = 3.0,
        client_timeout: float = 300,
        max_body_bytes: int = 512 << 20,
    ) -> None:
        if mode not in ("model", "port"):
            raise ValueError(f"PM_PROXY_MODE must be 'model' or 'port', got {mode!r}")
        self.upstream = upstream
        self.mode = mode
        self.suffix = suffix
        self.priority = priority
        self.timeout = timeout
        # Keep below the upstream keep-alive timeout (vLLM/uvicorn default 5 s).
        self.pool_idle_s = pool_idle_s
        self.client_timeout = client_timeout
        self.max_body_bytes = max_body_bytes
        self._pool: queue.LifoQueue[tuple[http.client.HTTPConnection, float]] = (
            queue.LifoQueue(maxsize=64)
        )
        super().__init__(listen, Handler)

    def new_conn(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(*self.upstream, timeout=self.timeout)

    def acquire_conn(self) -> tuple[http.client.HTTPConnection, bool]:
        """Return (connection, reused from the pool)."""
        while True:
            try:
                conn, idle_since = self._pool.get_nowait()
            except queue.Empty:
                return self.new_conn(), False
            if (
                conn.sock is not None
                and time.monotonic() - idle_since < self.pool_idle_s
                and not _sock_ready(conn.sock)
            ):
                return conn, True
            self.close_conn(conn)

    def release_conn(self, conn: http.client.HTTPConnection | None, *, reusable: bool) -> None:
        if conn is None:
            return
        if reusable and conn.sock is not None:
            try:
                self._pool.put_nowait((conn, time.monotonic()))
                return
            except queue.Full:
                pass
        self.close_conn(conn)

    @staticmethod
    def close_conn(conn: http.client.HTTPConnection | None) -> None:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def server_close(self) -> None:
        super().server_close()
        while True:
            try:
                conn, _ = self._pool.get_nowait()
            except queue.Empty:
                break
            self.close_conn(conn)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # Token streams are many small writes; do not let Nagle hold them back.
    disable_nagle_algorithm = True
    server: PriorityProxyServer

    def setup(self) -> None:
        self.timeout = self.server.client_timeout
        super().setup()

    def log_message(self, fmt, *args):
        sys.stderr.write("pm_proxy: %s\n" % (fmt % args))

    # -- client side -----------------------------------------------------

    def _send_error_json(self, status: int, message: str, err_type: str) -> None:
        if _split_path(self.path)[0].startswith("/v1/messages"):
            payload = {"type": "error", "error": {"type": err_type, "message": message}}
        else:
            payload = {"error": {"message": message, "type": err_type, "param": None, "code": status}}
        raw = json.dumps(payload).encode("utf-8")
        self.close_connection = True
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(raw)
            self.wfile.flush()
        except OSError:
            pass

    def _read_request_body(self) -> bytes | None:
        """Return the request body, or None if the request must not be forwarded."""
        codings = [
            c.strip().lower()
            for value in self.headers.get_all("Transfer-Encoding") or ()
            for c in value.split(",")
            if c.strip()
        ]
        if codings:
            if codings != ["chunked"]:
                self._send_error_json(501, "unsupported Transfer-Encoding", "not_implemented")
                return None
            return self._read_chunked_body()
        lengths = {v.strip() for v in self.headers.get_all("Content-Length") or ()}
        if not lengths:
            return b""
        value = lengths.pop()
        if lengths or not _DIGITS.fullmatch(value):
            self._send_error_json(400, "invalid Content-Length", "invalid_request_error")
            return None
        length = int(value)
        if length > self.server.max_body_bytes:
            self._send_error_json(413, "request body too large", "invalid_request_error")
            return None
        body = self.rfile.read(length)
        return body if len(body) == length else None  # short body: client left

    def _read_chunked_body(self) -> bytes | None:
        body = bytearray()
        while True:
            line = self.rfile.readline(65537)
            if not line:
                return None
            size = line.split(b";", 1)[0].strip()
            if not _HEX.fullmatch(size):
                self._send_error_json(400, "invalid chunked request body", "invalid_request_error")
                return None
            n = int(size, 16)
            if n == 0:
                break
            if len(body) + n > self.server.max_body_bytes:
                self._send_error_json(413, "request body too large", "invalid_request_error")
                return None
            chunk = self.rfile.read(n)
            if len(chunk) != n:
                return None
            body += chunk
            if self.rfile.read(2) != b"\r\n":
                self._send_error_json(400, "invalid chunked request body", "invalid_request_error")
                return None
        while True:  # trailer section
            line = self.rfile.readline(65537)
            if line in (b"", b"\r\n", b"\n"):
                return bytes(body)

    # -- upstream side ---------------------------------------------------

    @staticmethod
    def _send_upstream(conn, method, path, headers, body) -> None:
        names = {k.lower() for k, _ in headers}
        conn.putrequest(method, path, skip_accept_encoding="accept-encoding" in names)
        for key, value in headers:
            conn.putheader(key, value)
        conn.endheaders(message_body=body or None)

    def _wait_for_upstream(self, conn: http.client.HTTPConnection) -> bool:
        """Wait until the upstream answers; False if the client left first."""
        deadline = time.monotonic() + self.server.timeout
        client, upstream = self.connection, conn.sock
        if upstream is None:
            return True  # nothing to watch; getresponse() reports the error
        watch_client = True
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("upstream did not answer in time")
            socks = [upstream, client] if watch_client else [upstream]
            try:
                readable, _, _ = select.select(socks, [], [], min(remaining, 1.0))
            except (OSError, ValueError):
                return True  # let getresponse() report the socket error
            if upstream in readable:
                return True
            if client in readable:
                try:
                    peek = client.recv(1, socket.MSG_PEEK)
                except (BlockingIOError, InterruptedError):
                    continue
                except OSError:
                    return False
                if not peek:
                    return False
                watch_client = False  # pipelined bytes: stop watching the client

    def _send_buffered(self, resp: http.client.HTTPResponse, raw: bytes, drop_encoding: bool = False) -> None:
        self.send_response(resp.status, resp.reason)
        skip = HOP | ({"content-encoding"} if drop_encoding else set())
        for k, v in resp.getheaders():
            if k.lower() not in skip:
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        if raw and self.command != "HEAD":
            self.wfile.write(raw)
        self.wfile.flush()

    def _relay(self, resp: http.client.HTTPResponse) -> bool:
        """Stream the response to the client; False if the upstream cut it short."""
        self.send_response(resp.status, resp.reason)
        for k, v in resp.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        if self.command == "HEAD" or resp.status in (204, 304) or 100 <= resp.status < 200:
            resp.read()
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.flush()
            return True
        if resp.length is not None:
            framing = "length"
            self.send_header("Content-Length", str(resp.length))
        elif self.request_version != "HTTP/1.0":
            framing = "chunked"
            self.send_header("Transfer-Encoding", "chunked")
        else:
            framing = "close"
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.flush()
        while True:
            try:
                chunk = resp.read1(65536)
            except (http.client.HTTPException, OSError):
                chunk = None
            if not chunk:
                break
            if framing == "chunked":
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            else:
                self.wfile.write(chunk)
            self.wfile.flush()
        if chunk is None or resp.length:
            self.log_message("upstream response for %s %s was cut short", self.command, self.path)
            return False
        if framing == "chunked":
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        return True

    # -- request handling --------------------------------------------------

    def _forward(self):
        srv = self.server
        self.close_connection = True
        try:
            body = self._read_request_body()
        except TimeoutError:
            self._send_error_json(408, "timed out reading the request body", "timeout")
            return
        except OSError:
            return  # client went away
        if body is None:
            return

        routed = False
        if self.command == "POST" and (body or srv.mode == "port"):
            body, routed = _route_post_body(body, srv.mode, srv.suffix, srv.priority)

        path_only, query = _split_path(self.path)
        norm_path = path_only.rstrip("/")
        is_models_list = (
            srv.mode == "model"
            and self.command == "GET"
            and bool(srv.suffix)
            and norm_path == "/v1/models"
        )
        is_single_priority_model = (
            srv.mode == "model"
            and self.command == "GET"
            and bool(srv.suffix)
            and path_only.startswith("/v1/models/")
            and path_only.endswith(srv.suffix)
        )

        upstream_path = self.path
        if is_single_priority_model:
            upstream_path = path_only[: -len(srv.suffix)] + query

        drop = set(HOP)
        if is_models_list or is_single_priority_model:
            drop.add("accept-encoding")
        if routed:
            drop.add(PRIORITY_HEADER.lower())
        headers = [(k, v) for k, v in self.headers.items() if k.lower() not in drop]
        if routed:
            headers.append((PRIORITY_HEADER, str(srv.priority)))
        if body or self.command in ("POST", "PUT", "PATCH"):
            headers.append(("Content-Length", str(len(body))))
        headers.append(("Connection", "keep-alive"))

        conn, reused = srv.acquire_conn()
        resp = None
        for attempt in range(2):
            sent_at = time.monotonic()
            try:
                self._send_upstream(conn, self.command, upstream_path, headers, body)
                if not self._wait_for_upstream(conn):
                    srv.close_conn(conn)  # vLLM aborts the request on disconnect
                    self.log_message("client left before %s %s was answered", self.command, self.path)
                    return
                resp = conn.getresponse()
                break
            except TimeoutError:
                srv.close_conn(conn)
                self._send_error_json(504, "upstream timed out", "timeout")
                return
            except STALE_ERRORS:
                srv.close_conn(conn)
                if attempt == 0 and reused and time.monotonic() - sent_at < STALE_RETRY_WINDOW_S:
                    conn, reused = srv.new_conn(), False
                    continue
                self._send_error_json(502, "upstream connection failed", "upstream_unavailable")
                return
            except (OSError, http.client.HTTPException):
                srv.close_conn(conn)
                self._send_error_json(502, "upstream unavailable", "upstream_unavailable")
                return

        assert resp is not None
        reusable = False
        try:
            if is_models_list or is_single_priority_model:
                try:
                    raw = resp.read()
                except http.client.HTTPException:
                    self._send_error_json(502, "upstream response was cut short", "upstream_unavailable")
                    return
                rewritten = False
                if resp.status == 200 and raw:
                    try:
                        payload = json.loads(raw)
                        if is_models_list:
                            payload = _add_priority_models(payload, srv.suffix)
                            rewritten = True
                        elif isinstance(payload, dict) and isinstance(payload.get("id"), str):
                            if not payload["id"].endswith(srv.suffix):
                                payload = dict(payload)
                                payload["id"] = payload["id"] + srv.suffix
                            rewritten = True
                        if rewritten:
                            raw = _dump_json(payload)
                    except ValueError:
                        pass
                self._send_buffered(resp, raw, drop_encoding=rewritten)
                reusable = not resp.will_close
                return
            reusable = self._relay(resp) and not resp.will_close
        except (OSError, http.client.HTTPException):
            reusable = False  # client went away mid-response
        finally:
            srv.release_conn(conn, reusable=reusable)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_HEAD = _forward


def main() -> None:
    listen = (
        os.environ.get("PM_PROXY_HOST", "127.0.0.1"),
        int(os.environ.get("PM_PROXY_PORT", "8001")),
    )
    upstream = (
        os.environ.get("PM_UPSTREAM_HOST", "127.0.0.1"),
        int(os.environ.get("PM_UPSTREAM_PORT", "8000")),
    )
    mode = os.environ.get("PM_PROXY_MODE", "model").strip().lower()
    suffix = os.environ.get("PM_PRIORITY_MODEL_SUFFIX", "-priority")
    priority = int(os.environ.get("PM_PRIORITY", "-10"))

    server = PriorityProxyServer(
        listen,
        upstream,
        mode=mode,
        suffix=suffix,
        priority=priority,
        timeout=float(os.environ.get("PM_PROXY_TIMEOUT", "900")),
        pool_idle_s=float(os.environ.get("PM_PROXY_POOL_IDLE_S", "3")),
        client_timeout=float(os.environ.get("PM_PROXY_CLIENT_TIMEOUT", "300")),
    )
    sys.stderr.write(
        f"pm_proxy listening on http://{listen[0]}:{listen[1]} -> "
        f"http://{upstream[0]}:{upstream[1]} "
        f"(mode={mode}, suffix={suffix!r}, priority={priority})\n"
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
