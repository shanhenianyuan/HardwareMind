import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from threading import Lock


class Dashboard(BaseHTTPRequestHandler):
    lock = Lock()

    def do_POST(self):
        if self.path not in ("/api/benchmark", "/api/benchmark/gpu"):
            return self.send_error(404)
        if self.headers.get("X-HardwareMind") != "benchmark" or self.headers.get(
            "Host"
        ) not in {
            f"{host}:{self.server.server_port}" for host in ("localhost", "127.0.0.1")
        }:
            return self.send_error(403)
        self.snapshot("gpu" if self.path.endswith("/gpu") else "full")

    def snapshot(self, mode="scan"):
        if not self.lock.acquire(False):
            return self.send_error(429)
        try:
            report = self.server.target.profile(mode)
            self.respond(json.dumps(report).encode(), "application/json")
        finally:
            self.lock.release()

    def do_GET(self):
        if self.path == "/":
            body = Path(__file__).with_name("index.html").read_bytes()
            mime = "text/html"
        elif self.path == "/api/scan":
            return self.snapshot()
        else:
            return self.send_error(404)
        self.respond(body, mime)

    def respond(self, body, mime):
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
