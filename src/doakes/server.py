"""Private, single-worker Unix-socket inference. Nothing is executed or logged."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import socketserver
import stat

from .engine import Engine
from .errors import DoakesError
from .protocol import MAX_BODY, decode_request

READ_TIMEOUT = 5
MAX_REPLY = 1 << 20


class LocalServer(socketserver.UnixStreamServer):
    request_queue_size = 4

    def __init__(self, path: Path, engine: Engine):
        self.engine = engine
        self.path = Path(path)
        self.address_family_check()
        super().__init__(str(path), Handler)
        # File inode avoids deleting a replacement created by another process.
        info = self.path.stat(follow_symlinks=False)
        self.identity = (info.st_dev, info.st_ino)
        try:
            self.path.chmod(0o600)
        except BaseException:
            self.server_close()
            raise

    def address_family_check(self):
        parent = self.path.parent
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = parent.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise DoakesError("Socket must be inside an owner-only directory (mode 0700).")
        if os.path.lexists(self.path):
            raise DoakesError("Socket path already exists; Doakes will not overwrite it.")

    def get_request(self):
        sock, address = super().get_request()
        sock.settimeout(READ_TIMEOUT)
        return sock, address

    def handle_error(self, request, client_address):
        # No client contents, filenames, traceback, or tasks in server logs.
        return

    def server_close(self):
        super().server_close()
        try:
            info = self.path.stat(follow_symlinks=False)
            if getattr(self, "identity", None) == (info.st_dev, info.st_ino):
                self.path.unlink()
        except FileNotFoundError:
            pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format, *args):
        pass

    def reply(self, code, value, *, raw_body: bytes | None = None):
        body = raw_body if raw_body is not None else json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(body) > MAX_REPLY:
            code, body = 500, b'{"error":"Proposal exceeded reply size."}'
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/healthz":
            self.reply(404, {"error": "Not found."})
            return
        self.reply(200, {"model": "Doakes", "state": "ready", "execution": False})

    def do_POST(self):
        if self.path != "/v1/predict":
            self.reply(404, {"error": "Not found."})
            return
        if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Encoding"):
            self.reply(415, {"error": "Send plain JSON with Content-Length."})
            return
        if self.headers.get_content_type() != "application/json":
            self.reply(415, {"error": "Expected application/json."})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or len(lengths[0]) > 8 or not lengths[0].isascii() or not lengths[0].isdigit():
            self.reply(411, {"error": "A single Content-Length is required."})
            return
        size = int(lengths[0])
        if size < 1 or size > MAX_BODY:
            self.reply(413, {"error": "Request is too large or empty."})
            return
        try:
            body = self.rfile.read(size)
        except OSError:
            self.reply(408, {"error": "Request read timed out."})
            return
        if len(body) != size:
            self.reply(400, {"error": "Request ended early."})
            return
        try:
            args = decode_request(body)
            result = self.server.engine.predict(*args)
            payload = json.dumps(
                {"model": "Doakes", "proposal": result}, allow_nan=False, separators=(",", ":")
            ).encode("utf-8")
        except DoakesError as exc:
            self.reply(400, {"error": str(exc)})
            return
        except Exception:
            self.reply(500, {"error": "Local prediction failed."})
            return
        self.reply(200, None, raw_body=payload)
