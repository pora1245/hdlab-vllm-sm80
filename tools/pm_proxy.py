#!/usr/bin/env python3
"""Priority lane HTTP/1.1 keep-alive relay for vLLM PM_EXCLUSIVE mode.

Supports two routing modes via PM_PROXY_MODE:

- "model" (default): Single OpenAI-compatible endpoint exposing two model names
  per upstream model: `<model>` (normal batch lane, forwarded untouched) and
  `<model><PM_PRIORITY_MODEL_SUFFIX>` (default `-priority`, rewritten to
  `<model>` with `"priority": PM_PRIORITY` injected).
- "port": Dedicated-port mode (legacy). Injects `"priority": PM_PRIORITY` into
  every JSON POST body (and strips the priority suffix if present).
"""
import http.client
import json
import os
import queue
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
}


def _split_path(raw_path: str) -> tuple[str, str]:
    if "?" in raw_path:
        path, query = raw_path.split("?", 1)
        return path, "?" + query
    return raw_path, ""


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


def _rewrite_post_body(body: bytes, mode: str, suffix: str, priority: int) -> bytes:
    try:
        obj = json.loads(body)
    except ValueError:
        return body
    if not isinstance(obj, dict):
        return body

    model = obj.get("model")
    has_suffix = bool(suffix and isinstance(model, str) and model.endswith(suffix))
    if mode == "model":
        if not has_suffix:
            return body
        obj["model"] = model[: -len(suffix)]
        obj["priority"] = priority
        return json.dumps(obj, ensure_ascii=False).encode("utf-8")

    # mode == "port"
    if has_suffix:
        obj["model"] = model[: -len(suffix)]
    obj["priority"] = priority
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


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
        timeout: int = 900,
    ) -> None:
        if mode not in ("model", "port"):
            raise ValueError(f"PM_PROXY_MODE must be 'model' or 'port', got {mode!r}")
        self.upstream = upstream
        self.mode = mode
        self.suffix = suffix
        self.priority = priority
        self.timeout = timeout
        self._pool: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue(maxsize=64)
        super().__init__(listen, Handler)

    def acquire_conn(self) -> http.client.HTTPConnection:
        while True:
            try:
                conn = self._pool.get_nowait()
            except queue.Empty:
                return http.client.HTTPConnection(*self.upstream, timeout=self.timeout)
            if conn.sock is not None:
                return conn
            self.close_conn(conn)

    def release_conn(self, conn: http.client.HTTPConnection | None, *, reusable: bool) -> None:
        if conn is None:
            return
        if reusable and conn.sock is not None:
            try:
                self._pool.put_nowait(conn)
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
                conn = self._pool.get_nowait()
            except queue.Empty:
                break
            self.close_conn(conn)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.command, self.path))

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

    def _forward(self):
        srv: PriorityProxyServer = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""

        if self.command == "POST" and body:
            body = _rewrite_post_body(body, srv.mode, srv.suffix, srv.priority)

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

        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        if is_models_list or is_single_priority_model:
            headers = {k: v for k, v in headers.items() if k.lower() != "accept-encoding"}
        if body or self.command in ("POST", "PUT", "PATCH"):
            headers["Content-Length"] = str(len(body))
        headers["Connection"] = "keep-alive"

        conn = None
        resp = None
        for attempt in range(2):
            # A pooled keep-alive connection can have been closed by the upstream while
            # idle (uvicorn keep-alive timeout). Retrying on a second pooled connection
            # can hit another stale one and surface as a spurious 502, so the retry
            # always uses a brand-new connection.
            conn = (
                srv.acquire_conn()
                if attempt == 0
                else http.client.HTTPConnection(*srv.upstream, timeout=srv.timeout)
            )
            try:
                conn.request(
                    self.command,
                    upstream_path,
                    body=body if body else None,
                    headers=headers,
                )
                resp = conn.getresponse()
                break
            except (OSError, http.client.HTTPException):
                srv.close_conn(conn)
                conn = None
                if attempt == 1:
                    self.send_error(502, "upstream unavailable")
                    return

        assert resp is not None
        reusable = False
        try:
            if is_models_list or is_single_priority_model:
                raw = resp.read()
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
                            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    except ValueError:
                        pass
                self._send_buffered(resp, raw, drop_encoding=rewritten)
                reusable = not resp.will_close
                return

            if self.command == "HEAD" or resp.status in (204, 304) or (100 <= resp.status < 200):
                resp.read()
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()
                reusable = not resp.will_close
                return

            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            reusable = not resp.will_close
        except (BrokenPipeError, ConnectionResetError, OSError):
            reusable = False
        finally:
            srv.release_conn(conn, reusable=reusable)
            self.close_connection = True

    do_GET = do_POST = do_OPTIONS = do_HEAD = do_DELETE = _forward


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
    )
    sys.stderr.write(
        f"pm_proxy listening on http://{listen[0]}:{listen[1]} -> "
        f"http://{upstream[0]}:{upstream[1]} "
        f"(mode={mode}, suffix={suffix!r}, priority={priority})\n"
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
