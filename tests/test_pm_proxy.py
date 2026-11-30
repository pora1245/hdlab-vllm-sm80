#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/pm_proxy.py (model-suffix and dedicated-port modes).

CPU-only and self-contained: a mock upstream stands in for vLLM.
    python3 tests/test_pm_proxy.py -v
"""
import http.client
import json
import pathlib
import select
import socket
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import pm_proxy  # noqa: E402

MODEL = "deepseek-v4.1-flash"
ANTHROPIC_FRAMES = (
    b'event: message_start\ndata: {"type":"message_start"}\n\n',
    b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"text":"hi"}}\n\n',
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
)


def _chunk(data: bytes) -> bytes:
    return b"%x\r\n%s\r\n" % (len(data), data)


class MockUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        self.send_header("Connection", "X-Local")
        self.send_header("X-Local", "outbound")
        super().end_headers()

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _peer_closed(self) -> bool:
        readable, _, _ = select.select([self.connection], [], [], 0.05)
        if not readable:
            return False
        try:
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        self.server.record(self, None)
        if path == "/health":
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path == "/v1/models":
            self._json({"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "vllm"}]})
        elif path == f"/v1/models/{MODEL}":
            self._json({"id": MODEL, "object": "model", "owned_by": "vllm"})
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def do_HEAD(self):
        self.server.record(self, None)
        self.send_response(200)
        self.send_header("Content-Length", "42")
        self.end_headers()

    def do_OPTIONS(self):
        self.server.record(self, None)
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        payload = json.loads(raw) if raw else {}
        path = self.path.split("?", 1)[0]
        self.server.record(self, payload)
        try:
            getattr(self, "_post_" + path.strip("/").replace("/", "_").replace("-", "_"), self._post_default)(payload)
        except OSError:
            self.close_connection = True

    def _post_default(self, payload):
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for tok in ("hel", "lo"):
                event = {"delta": tok, "model": payload.get("model"), "priority": payload.get("priority")}
                self.wfile.write(_chunk(b"data: " + json.dumps(event, separators=(",", ":")).encode() + b"\n\n"))
                self.wfile.flush()
            self.wfile.write(_chunk(b"data: [DONE]\n\n") + b"0\r\n\r\n")
            return
        self._json({"echo": payload})

    def _post_v1_messages(self, payload):
        if not payload.get("stream"):
            self._json({"type": "message", "echo": payload})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for frame in ANTHROPIC_FRAMES:
            self.wfile.write(_chunk(frame))
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")

    def _post_gated_stream(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.wfile.write(_chunk(b"data: first\n\n"))
        self.wfile.flush()
        self.server.gate.wait(10)
        self.wfile.write(_chunk(b"data: second\n\n") + b"0\r\n\r\n")

    def _post_slow(self, payload):
        time.sleep(2.5)
        self._json({"late": True})

    def _post_drop(self, payload):
        self.close_connection = True  # read the request, never answer

    def _post_drop_late(self, payload):
        time.sleep(0.5)
        self.close_connection = True

    def _post_close_after(self, payload):
        self._json({"ok": True})
        self.close_connection = True  # keep-alive response, then close (idle timeout)

    def _post_truncate_length(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "100")
        self.end_headers()
        self.wfile.write(b'{"partial":')
        self.close_connection = True

    def _post_truncate_chunked(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.wfile.write(_chunk(b"data: one\n\n"))
        self.close_connection = True

    def _post_hold(self, payload):
        self.server.hold_started.set()
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if self._peer_closed():
                self.server.peer_closed.set()
                self.close_connection = True
                return
        self._json({"held": True})

    def _post_silent_stream(self, payload):
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.wfile.write(_chunk(b"data: first\n\n"))
        self.wfile.flush()
        self._post_hold(payload)

    def _post_stream_forever(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for i in range(200):
                self.wfile.write(_chunk(b"data: %d\n\n" % i))
                self.wfile.flush()
                time.sleep(0.05)
        except OSError:
            self.server.write_failed.set()
            raise


class MockUpstreamServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self):
        self.received = []
        self.connections = 0
        self.lock = threading.Lock()
        self.gate = threading.Event()
        self.hold_started = threading.Event()
        self.peer_closed = threading.Event()
        self.write_failed = threading.Event()
        super().__init__(("127.0.0.1", 0), MockUpstreamHandler)

    def get_request(self):
        conn = super().get_request()
        with self.lock:
            self.connections += 1
        return conn

    def record(self, handler, payload):
        with self.lock:
            self.received.append((handler.command, handler.path, payload, dict(handler.headers.items())))

    def count(self, path):
        with self.lock:
            return sum(1 for _, p, _, _ in self.received if p == path)


class ProxyTestBase(unittest.TestCase):
    def setUp(self):
        self.upstream = MockUpstreamServer()
        threading.Thread(target=self.upstream.serve_forever, daemon=True).start()
        self.upstream_addr = ("127.0.0.1", self.upstream.server_address[1])
        self.proxies = []

    def tearDown(self):
        self.upstream.gate.set()
        for srv in self.proxies:
            srv.shutdown()
            srv.server_close()
        self.upstream.shutdown()
        self.upstream.server_close()

    def _start_proxy(self, upstream=None, **kwargs):
        srv = pm_proxy.PriorityProxyServer(("127.0.0.1", 0), upstream or self.upstream_addr, **kwargs)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.proxies.append(srv)
        return srv.server_address[1]

    def _request(self, port, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            req_headers = dict(headers or {})
            if body is not None:
                req_headers.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=body, headers=req_headers)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, dict(resp.getheaders()), data
        finally:
            conn.close()

    def _raw(self, port, payload: bytes, *, timeout=10) -> bytes:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
            sock.sendall(payload)
            out = b""
            while True:
                data = sock.recv(65536)
                if not data:
                    return out
                out += data

    @staticmethod
    def _chat(model, **extra):
        return json.dumps({"model": model, "messages": [], **extra}).encode()

    def _last(self, path):
        with self.upstream.lock:
            return [r for r in self.upstream.received if r[1] == path][-1]


class TestPriorityProxy(ProxyTestBase):
    def test_model_mode_lists_both_models_and_routes_by_suffix(self):
        port = self._start_proxy(mode="model", suffix="-priority", priority=-10)

        status, _, data = self._request(port, "GET", "/v1/models")
        self.assertEqual(status, 200)
        models = [m["id"] for m in json.loads(data)["data"]]
        self.assertEqual(models, [MODEL, MODEL + "-priority"])

        status, _, data = self._request(port, "GET", f"/v1/models/{MODEL}-priority")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["id"], MODEL + "-priority")

        # The base model passes through untouched, client priority header included.
        status, _, data = self._request(
            port, "POST", "/v1/chat/completions", self._chat(MODEL),
            headers={"X-Vllm-Priority": "5"},
        )
        self.assertEqual(status, 200)
        echo = json.loads(data)["echo"]
        self.assertEqual(echo["model"], MODEL)
        self.assertNotIn("priority", echo)
        self.assertEqual(self._last("/v1/chat/completions")[3].get("X-Vllm-Priority"), "5")

        # The -priority alias strips the suffix and sets body + header priority.
        status, _, data = self._request(
            port, "POST", "/v1/chat/completions", self._chat(MODEL + "-priority"),
            headers={"X-Vllm-Priority": "5"},
        )
        self.assertEqual(status, 200)
        echo = json.loads(data)["echo"]
        self.assertEqual(echo["model"], MODEL)
        self.assertEqual(echo["priority"], -10)
        headers = self._last("/v1/chat/completions")[3]
        self.assertEqual(
            [v for k, v in headers.items() if k.lower() == "x-vllm-priority"], ["-10"]
        )

    def test_model_mode_streaming_and_options_and_health(self):
        port = self._start_proxy(mode="model", suffix="-priority", priority=-10)

        status, _, _ = self._request(port, "GET", "/health")
        self.assertEqual(status, 200)

        status, headers, data = self._request(port, "HEAD", "/health")
        self.assertEqual((status, data), (200, b""))

        status, _, data = self._request(port, "OPTIONS", "/v1/chat/completions")
        self.assertEqual(status, 204)
        self.assertEqual(data, b"")

        status, headers, data = self._request(
            port, "POST", "/v1/chat/completions", self._chat(MODEL + "-priority", stream=True),
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Transfer-Encoding"), "chunked")
        text = data.decode()
        self.assertIn(f'"model":"{MODEL}"', text)
        self.assertIn('"priority":-10', text)
        self.assertTrue(text.endswith("data: [DONE]\n\n"))

    def test_port_mode_injects_priority_on_all_posts(self):
        port = self._start_proxy(mode="port", suffix="-priority", priority=-15)

        status, _, data = self._request(port, "GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual([m["id"] for m in json.loads(data)["data"]], [MODEL])

        for model in (MODEL, MODEL + "-priority"):
            status, _, data = self._request(port, "POST", "/v1/chat/completions", self._chat(model))
            self.assertEqual(status, 200)
            echo = json.loads(data)["echo"]
            self.assertEqual((echo["model"], echo["priority"]), (MODEL, -15))
            self.assertEqual(self._last("/v1/chat/completions")[3].get("X-Vllm-Priority"), "-15")

    def test_anthropic_messages_headers_body_and_sse_frames(self):
        port = self._start_proxy()
        auth = {"x-api-key": "sk-test", "anthropic-version": "2023-06-01"}
        body = json.dumps({
            "model": MODEL + "-priority", "max_tokens": 16, "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }).encode()
        status, headers, data = self._request(port, "POST", "/v1/messages", body, headers=auth)
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"), "text/event-stream")
        self.assertEqual(data, b"".join(ANTHROPIC_FRAMES))
        _, _, payload, upstream_headers = self._last("/v1/messages")
        self.assertEqual((payload["model"], payload["priority"]), (MODEL, -10))
        self.assertEqual(upstream_headers.get("x-api-key"), "sk-test")
        self.assertEqual(upstream_headers.get("anthropic-version"), "2023-06-01")
        self.assertEqual(upstream_headers.get("X-Vllm-Priority"), "-10")

        status, _, data = self._request(port, "POST", "/v1/messages", body.replace(b'"stream": true', b'"stream": false'), headers=auth)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["echo"]["priority"], -10)

    def test_sse_is_relayed_incrementally(self):
        port = self._start_proxy()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("POST", "/gated-stream", body=self._chat(MODEL, stream=True),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            first = b""
            while b"first" not in first:
                part = resp.read1(65536)  # times out if the proxy buffers the stream
                self.assertTrue(part)
                first += part
            self.upstream.gate.set()
            rest = resp.read()
        finally:
            conn.close()
        self.assertEqual(first + rest, b"data: first\n\ndata: second\n\n")

    def test_upstream_connection_is_pooled(self):
        port = self._start_proxy()
        for _ in range(3):
            status, _, _ = self._request(port, "POST", "/v1/chat/completions", self._chat(MODEL))
            self.assertEqual(status, 200)
        self.assertEqual(self.upstream.connections, 1)

    def test_closed_pooled_connection_is_dropped_before_use(self):
        port = self._start_proxy()
        self.assertEqual(self._request(port, "POST", "/close-after", self._chat(MODEL))[0], 200)
        time.sleep(0.2)  # let the upstream FIN arrive
        self.assertEqual(self._request(port, "POST", "/v1/chat/completions", self._chat(MODEL))[0], 200)
        self.assertEqual(self.upstream.count("/v1/chat/completions"), 1)
        self.assertEqual(self.upstream.connections, 2)

    def test_stale_pooled_connection_is_retried_once(self):
        port = self._start_proxy()
        self.assertEqual(self._request(port, "POST", "/close-after", self._chat(MODEL))[0], 200)
        time.sleep(0.2)
        # Lose the race: the closed connection looks idle when it is picked.
        with mock.patch.object(pm_proxy, "_sock_ready", return_value=False):
            status, _, data = self._request(port, "GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["data"][0]["id"], MODEL)
        self.assertEqual(self.upstream.count("/v1/models"), 1)

    def test_accepted_post_on_pooled_socket_is_never_replayed(self):
        port = self._start_proxy()
        self._request(port, "GET", "/health")
        self.assertEqual(self._request(port, "POST", "/drop", self._chat(MODEL))[0], 502)
        self.assertEqual(self.upstream.count("/drop"), 1)

    def test_connection_nominated_headers_are_local(self):
        port = self._start_proxy()
        for path in ("/health", "/v1/models"):
            status, headers, _ = self._request(port, "GET", path, headers={
                "Connection": "keep-alive, X-Local", "X-Local": "inbound",
            })
            self.assertEqual(status, 200)
            self.assertNotIn("X-Local", self._last(path)[3])
            self.assertNotIn("X-Local", headers)

    def test_fresh_connection_failure_is_not_retried(self):
        port = self._start_proxy()
        status, _, data = self._request(port, "POST", "/drop", self._chat(MODEL + "-priority"))
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(data)["error"]["type"], "upstream_unavailable")
        time.sleep(0.3)
        self.assertEqual(self.upstream.count("/drop"), 1)

    def test_late_failure_on_reused_connection_is_not_retried(self):
        port = self._start_proxy()
        self.assertEqual(self._request(port, "POST", "/v1/chat/completions", self._chat(MODEL))[0], 200)
        with mock.patch.object(pm_proxy, "STALE_RETRY_WINDOW_S", 0.2):
            status, _, _ = self._request(port, "POST", "/drop-late", self._chat(MODEL))
        self.assertEqual(status, 502)
        time.sleep(0.8)
        self.assertEqual(self.upstream.count("/drop-late"), 1)

    def test_upstream_timeout_returns_504_without_retry(self):
        port = self._start_proxy(timeout=1)
        started = time.monotonic()
        status, _, data = self._request(port, "POST", "/slow", self._chat(MODEL + "-priority"))
        self.assertEqual(status, 504)
        self.assertLess(time.monotonic() - started, 2.4)
        self.assertEqual(json.loads(data)["error"]["type"], "timeout")
        time.sleep(2.0)
        self.assertEqual(self.upstream.count("/slow"), 1)

    def test_upstream_down_returns_json_errors(self):
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        dead = probe.getsockname()
        probe.close()
        port = self._start_proxy(upstream=dead)
        status, _, data = self._request(port, "GET", "/health")
        self.assertEqual(status, 502)
        self.assertEqual(json.loads(data)["error"]["code"], 502)
        status, _, data = self._request(port, "POST", "/v1/messages", self._chat(MODEL))
        self.assertEqual(status, 502)
        error = json.loads(data)
        self.assertEqual((error["type"], error["error"]["type"]), ("error", "upstream_unavailable"))

    def test_truncated_upstream_bodies_are_not_terminated(self):
        port = self._start_proxy()
        for path in ("/truncate-length", "/truncate-chunked"):
            with self.subTest(path=path):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    conn.request("POST", path, body=self._chat(MODEL), headers={"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    with self.assertRaises(http.client.IncompleteRead):
                        resp.read()
                finally:
                    conn.close()

    def test_chunked_request_body_is_decoded_and_rewritten(self):
        port = self._start_proxy()
        body = self._chat(MODEL + "-priority", note="chunked")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("POST", "/v1/chat/completions", body=iter([body[:7], body[7:]]),
                         headers={"Content-Type": "application/json", "Transfer-Encoding": "chunked"},
                         encode_chunked=True)
            resp = conn.getresponse()
            echo = json.loads(resp.read())["echo"]
        finally:
            conn.close()
        self.assertEqual(resp.status, 200)
        self.assertEqual((echo["model"], echo["priority"], echo["note"]), (MODEL, -10, "chunked"))

    def test_malformed_request_framing_is_rejected(self):
        port = self._start_proxy()
        bad = (
            b"Transfer-Encoding: chunked\r\nContent-Length: 0\r\n",
            b"Content-Length: " + b"9" * 5000 + b"\r\n",
            b"Content-Length: abc\r\n",
            b"Content-Length: -1\r\n",
            b"Content-Length: 5\r\nContent-Length: 6\r\n",
            b"Transfer-Encoding: gzip, chunked\r\n",
        )
        for header in bad:
            with self.subTest(header=header):
                out = self._raw(port, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n" + header + b"\r\n")
                status = int(out.split(b" ", 2)[1])
                self.assertIn(status, (400, 413, 501))
                self.assertIn(b'"error"', out)
        self.assertEqual(self.upstream.count("/v1/chat/completions"), 0)

    def test_expect_100_continue_is_not_forwarded(self):
        port = self._start_proxy()
        body = self._chat(MODEL + "-priority")
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\n"
                         b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body))
            self.assertTrue(sock.recv(4096).startswith(b"HTTP/1.1 100"))
            sock.sendall(body)
            out = b""
            while chunk := sock.recv(65536):
                out += chunk
        self.assertIn(b"HTTP/1.1 200", out)
        self.assertNotIn("Expect", self._last("/v1/chat/completions")[3])

    def test_http10_client_gets_unchunked_stream(self):
        port = self._start_proxy()
        body = self._chat(MODEL, stream=True)
        out = self._raw(port, b"POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\n"
                              b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
        head, _, payload = out.partition(b"\r\n\r\n")
        self.assertNotIn(b"Transfer-Encoding", head)
        self.assertTrue(payload.startswith(b"data: "))
        self.assertTrue(payload.endswith(b"data: [DONE]\n\n"))

    def test_unicode_and_lone_surrogate_bodies(self):
        port = self._start_proxy()
        body = ('{"model": "%s-priority", "messages": [{"role": "user", '
                '"content": "\\ud800 한글"}]}' % MODEL).encode()
        status, _, data = self._request(port, "POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200)
        echo = json.loads(data)["echo"]
        self.assertEqual(echo["priority"], -10)
        self.assertEqual(echo["messages"][0]["content"], "\ud800 한글")

    def test_client_disconnect_before_answer_aborts_upstream(self):
        port = self._start_proxy()
        body = self._chat(MODEL + "-priority")
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        sock.sendall(b"POST /hold HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
        self.assertTrue(self.upstream.hold_started.wait(5))
        sock.close()
        self.assertTrue(self.upstream.peer_closed.wait(5), "upstream request was not aborted")

    def test_client_disconnect_mid_stream_aborts_upstream(self):
        port = self._start_proxy()
        body = self._chat(MODEL + "-priority", stream=True)
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        sock.sendall(b"POST /stream-forever HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
        seen = b""
        while b"data: 1" not in seen:
            seen += sock.recv(4096)
        sock.close()
        self.assertTrue(self.upstream.write_failed.wait(5), "upstream stream was not aborted")

    def test_disconnect_during_silent_stream_aborts_upstream(self):
        port = self._start_proxy()
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(b"POST /silent-stream HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}")
            with sock.makefile("rb") as response:
                while True:
                    line = response.readline()
                    self.assertTrue(line)
                    if line == b"data: first\n":
                        break
        self.assertTrue(self.upstream.peer_closed.wait(3))
        self.assertEqual(self.upstream.count("/silent-stream"), 1)

    def test_concurrent_streams(self):
        port = self._start_proxy()
        results = []

        def run(i):
            model = MODEL + ("-priority" if i % 2 else "")
            results.append(self._request(port, "POST", "/v1/chat/completions", self._chat(model, stream=True)))

        threads = [threading.Thread(target=run, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        self.assertEqual(len(results), 16)
        for status, _, data in results:
            self.assertEqual(status, 200)
            self.assertTrue(data.endswith(b"data: [DONE]\n\n"))
        self.assertLessEqual(self.upstream.connections, 16)


if __name__ == "__main__":
    unittest.main()
