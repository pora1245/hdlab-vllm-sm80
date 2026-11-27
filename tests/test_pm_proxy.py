#!/usr/bin/env python3
"""Unit tests for tools/pm_proxy.py (model-suffix and dedicated-port modes)."""
import http.client
import json
import pathlib
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import pm_proxy  # noqa: E402


class MockUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path == "/v1/models":
            body = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {"id": "deepseek-v4.1-flash", "object": "model", "owned_by": "vllm"},
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/v1/models/deepseek-v4.1-flash":
            body = json.dumps(
                {"id": "deepseek-v4.1-flash", "object": "model", "owned_by": "vllm"}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        payload = json.loads(raw) if raw else {}
        self.server.received.append((self.path, payload))

        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for tok in ("hel", "lo"):
                chunk = f'data: {{"delta":"{tok}","model":"{payload.get("model")}","priority":{json.dumps(payload.get("priority"))}}}\n\n'.encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            done = b"data: [DONE]\n\n"
            self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(done), done))
            self.wfile.flush()
            return

        body = json.dumps({"echo": payload}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class MockUpstreamServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self):
        self.received = []
        super().__init__(("127.0.0.1", 0), MockUpstreamHandler)


class TestPriorityProxy(unittest.TestCase):
    def setUp(self):
        self.upstream = MockUpstreamServer()
        self.upstream_thread = threading.Thread(target=self.upstream.serve_forever, daemon=True)
        self.upstream_thread.start()
        self.upstream_addr = ("127.0.0.1", self.upstream.server_address[1])
        self.proxies = []

    def tearDown(self):
        for srv, _ in self.proxies:
            srv.shutdown()
            srv.server_close()
        self.upstream.shutdown()
        self.upstream.server_close()

    def _start_proxy(self, **kwargs):
        srv = pm_proxy.PriorityProxyServer(("127.0.0.1", 0), self.upstream_addr, **kwargs)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.proxies.append((srv, t))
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

    def test_model_mode_lists_both_models_and_routes_by_suffix(self):
        port = self._start_proxy(mode="model", suffix="-priority", priority=-10)

        # GET /v1/models returns both base model and -priority alias
        status, _, data = self._request(port, "GET", "/v1/models")
        self.assertEqual(status, 200)
        models = [m["id"] for m in json.loads(data)["data"]]
        self.assertEqual(models, ["deepseek-v4.1-flash", "deepseek-v4.1-flash-priority"])

        # GET /v1/models/<id>-priority resolves cleanly
        status, _, data = self._request(port, "GET", "/v1/models/deepseek-v4.1-flash-priority")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["id"], "deepseek-v4.1-flash-priority")

        # Normal model passes through without injected priority
        status, _, data = self._request(
            port,
            "POST",
            "/v1/chat/completions",
            json.dumps({"model": "deepseek-v4.1-flash", "messages": []}).encode(),
        )
        self.assertEqual(status, 200)
        echo = json.loads(data)["echo"]
        self.assertEqual(echo["model"], "deepseek-v4.1-flash")
        self.assertNotIn("priority", echo)

        # -priority model strips suffix and injects priority=-10
        status, _, data = self._request(
            port,
            "POST",
            "/v1/chat/completions",
            json.dumps({"model": "deepseek-v4.1-flash-priority", "messages": []}).encode(),
        )
        self.assertEqual(status, 200)
        echo = json.loads(data)["echo"]
        self.assertEqual(echo["model"], "deepseek-v4.1-flash")
        self.assertEqual(echo["priority"], -10)

    def test_model_mode_streaming_and_options_and_health(self):
        port = self._start_proxy(mode="model", suffix="-priority", priority=-10)

        status, _, _ = self._request(port, "GET", "/health")
        self.assertEqual(status, 200)

        status, _, data = self._request(port, "OPTIONS", "/v1/chat/completions")
        self.assertEqual(status, 204)
        self.assertEqual(data, b"")

        status, _, data = self._request(
            port,
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {"model": "deepseek-v4.1-flash-priority", "messages": [], "stream": True}
            ).encode(),
        )
        self.assertEqual(status, 200)
        text = data.decode()
        self.assertIn('"model":"deepseek-v4.1-flash"', text)
        self.assertIn('"priority":-10', text)
        self.assertIn("data: [DONE]", text)

    def test_port_mode_injects_priority_on_all_posts(self):
        port = self._start_proxy(mode="port", suffix="-priority", priority=-15)

        # /v1/models is passed through unchanged in port mode
        status, _, data = self._request(port, "GET", "/v1/models")
        self.assertEqual(status, 200)
        models = [m["id"] for m in json.loads(data)["data"]]
        self.assertEqual(models, ["deepseek-v4.1-flash"])

        # Base model still receives injected priority
        status, _, data = self._request(
            port,
            "POST",
            "/v1/chat/completions",
            json.dumps({"model": "deepseek-v4.1-flash", "messages": []}).encode(),
        )
        self.assertEqual(status, 200)
        echo = json.loads(data)["echo"]
        self.assertEqual(echo["model"], "deepseek-v4.1-flash")
        self.assertEqual(echo["priority"], -15)

        # Suffixed model is also stripped cleanly in port mode
        status, _, data = self._request(
            port,
            "POST",
            "/v1/chat/completions",
            json.dumps({"model": "deepseek-v4.1-flash-priority", "messages": []}).encode(),
        )
        self.assertEqual(status, 200)
        echo = json.loads(data)["echo"]
        self.assertEqual(echo["model"], "deepseek-v4.1-flash")
        self.assertEqual(echo["priority"], -15)


if __name__ == "__main__":
    unittest.main()
