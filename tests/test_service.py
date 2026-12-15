import base64
from contextlib import redirect_stderr, redirect_stdout
import http.client
import io
import json
from pathlib import Path
import socket
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

from doakes import cli
from doakes.errors import DoakesError
from doakes.protocol import MAX_BODY, decode_request
from doakes.server import Handler, LocalServer

IMAGE = b"\x89PNG\r\n\x1a\nsynthetic"
PNG_PATH = Path(cli.__file__).with_name("example.png")


def request_body(**extra):
    return json.dumps({
        "image_base64": base64.b64encode(IMAGE).decode(),
        "task": "Choose Preview", "cursor": [0.25, 0.6], **extra,
    }).encode()


class MockEngine:
    def __init__(self):
        self.calls = []

    def predict(self, image, task, cursor):
        self.calls.append((image, task, cursor))
        return {"gesture": "click", "position": [0.6, 0.2]}


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, address):
        super().__init__("localhost", timeout=2)
        self.address = address

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(2)
        self.sock.connect(str(self.address))


class MemoryConnection:
    def __init__(self, request):
        self.request = request
        self.response = io.BytesIO()

    def makefile(self, mode, buffering=-1):
        if mode == "rb":
            return io.BytesIO(self.request)
        raise AssertionError("unexpected stream")

    def sendall(self, data):
        self.response.write(data)


class ServiceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "runtime" / "svc.sock"
        self.engine = MockEngine()
        self.server = object.__new__(LocalServer)
        self.server.path = self.path
        self.server.engine = self.engine
        self.server.address_family_check()

    def api(self, method, path, body=None, headers=None):
        hdr = dict(headers or {})
        body = body or b""
        if method == "POST" and "Content-Length" not in hdr:
            hdr["Content-Length"] = str(len(body))
        raw = f"{method} {path} HTTP/1.0\r\n"
        raw += "".join(f"{k}: {v}\r\n" for k, v in hdr.items()) + "\r\n"
        con = MemoryConnection(raw.encode("ascii") + body)
        Handler(con, "local-test", self.server)
        status, content = con.response.getvalue().split(b"\r\n\r\n", 1)
        return int(status.split(None, 2)[1]), json.loads(content)

    def test_real_unix_socket_if_available(self):
        try:
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        except PermissionError:
            self.skipTest("Executor sandbox forbids AF_UNIX; production transport covered in CI")
        probe.close()
        with LocalServer(self.path, self.engine) as srv:
            self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
            worker = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01})
            worker.start()
            try:
                client = UnixConnection(self.path)
                self.addCleanup(client.close)
                client.request("GET", "/healthz")
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.load(response)["model"], "Doakes")
            finally:
                srv.shutdown()
                worker.join(2)
        self.assertFalse(self.path.exists())

    def test_serves_proposals_without_execution_and_reuses_engine(self):
        self.assertEqual(self.api("GET", "/healthz"),
                         (200, {"model": "Doakes", "state": "ready", "execution": False}))
        for _ in range(2):
            status, data = self.api("POST", "/v1/predict", request_body(),
                                    {"Content-Type": "application/json"})
            self.assertEqual(status, 200)
            self.assertEqual(data["proposal"], {"gesture": "click", "position": [0.6, 0.2]})
        self.assertEqual(self.engine.calls, [(IMAGE, "Choose Preview", (0.25, 0.6))] * 2)

    def test_rejects_client_paths_extra_keys_and_unbounded_requests(self):
        headers = {"Content-Type": "application/json"}
        self.assertEqual(self.api("POST", "/v1/predict", request_body(path="/etc/passwd"), headers)[0], 400)
        self.assertEqual(self.api("POST", "/v1/predict", request_body(), {})[0], 415)
        self.assertEqual(self.api("POST", "/v1/predict", b"", {
            **headers, "Content-Length": str(MAX_BODY + 1)})[0], 413)
        self.assertEqual(self.api("POST", "/v1/execute", request_body(), headers)[0], 404)
        self.assertEqual(self.engine.calls, [])

    def test_rejects_invalid_request_values(self):
        for extra in ({"cursor": [float("nan"), 0]}, {"task": ""},
                      {"task": "x" * 2000}, {"image_base64": "!!!"},
                      {"cursor": [True, 0]}, {"cursor": [1.5, 0]},
                      {"image_base64": base64.b64encode(b"not-an-image").decode()}):
            with self.subTest(extra=extra):
                with self.assertRaises(DoakesError):
                    decode_request(request_body(**extra))

    def test_no_second_server_or_world_readable_socket(self):
        self.path.touch()
        with self.assertRaisesRegex(DoakesError, "already exists"):
            LocalServer(self.path, self.engine)
        public = self.root / "public"
        public.mkdir(mode=0o755)
        public.chmod(0o755)
        with self.assertRaisesRegex(DoakesError, "owner-only"):
            LocalServer(public / "svc.sock", self.engine)

    def test_cli_uses_included_fixture(self):
        out = io.StringIO()
        with patch("doakes.cli.load_engine", return_value=self.engine), \
                patch("doakes.cli.runtime_bytes", return_value=PNG_PATH.read_bytes()), redirect_stdout(out):
            self.assertEqual(cli.main(["predict", "--fixture"]), 0)
        self.assertEqual(json.loads(out.getvalue())["gesture"], "click")
        self.assertEqual(self.engine.calls[0][0], PNG_PATH.read_bytes())

    def test_cli_invalid_workers_and_conflicting_inputs(self):
        with self.assertRaises(SystemExit):
            with redirect_stderr(io.StringIO()):
                cli.main(["predict", "--fixture", "--threads", "0"])
        with redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["predict", "any.png", "Click", "--fixture"]), 2)
        self.assertEqual(self.engine.calls, [])
