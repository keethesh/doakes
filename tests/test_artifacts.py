import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from doakes import artifacts, cli
from doakes.errors import DoakesError

FILES = {
    "assets/MANIFEST.json": b'{}',
    "assets/layout.json": b'{"test":true}',
    "assets/tokenizer.json": b'{}',
    "assets/weights.dq": b'synthetic-test-only',
}
LOCK = {
    "repository": artifacts.LOCK["repository"],
    "revision": artifacts.LOCK["revision"],
    "total_bytes": sum(map(len, FILES.values())),
    "files": {
        key: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for key, data in FILES.items()
    },
}


def fixture(root):
    for name, data in FILES.items():
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)


class ArtifactsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dest = self.root / "installed"

    def test_production_pin_and_total(self):
        self.assertEqual(artifacts.LOCK["repository"], "keethesh/Doakes-0.8B")
        with patch.dict("os.environ", {"XDG_DATA_HOME": str(self.root)}):
            self.assertEqual(artifacts.default_root(), self.root / "doakes" / artifacts.LOCK["revision"])
        self.assertEqual(artifacts.LOCK["revision"], "449098bfd32f1f0a0ecd465dd0d343f031946e82")
        self.assertEqual(artifacts.LOCK["total_bytes"], 698674412)
        self.assertEqual(sum(f["bytes"] for f in artifacts.LOCK["files"].values()), 698674412)
        self.assertEqual(artifacts.LOCK["files"]["assets/weights.dq"]["sha256"],
                         "c7ac934a21c2afa09338a3485aea8cac4ca3ec410321cc914370bf136cfdf45e")

    def test_install_local_and_idempotent(self):
        source = self.root / "download"
        fixture(source)
        actual = artifacts.install(self.dest, source, lock=LOCK)
        self.assertEqual(actual["bytes"], LOCK["total_bytes"])
        self.assertEqual(artifacts.verify(self.dest, lock=LOCK), actual)
        self.assertEqual(artifacts.install(self.dest, self.root / "absent", lock=LOCK), actual)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["download", "installed"])

    def test_mismatch_never_replaces_destination(self):
        fixture(self.dest)
        member = self.dest / "assets/weights.dq"
        bad = b"x" * len(FILES["assets/weights.dq"])
        member.write_bytes(bad)
        with self.assertRaisesRegex(DoakesError, "SHA-256"):
            artifacts.verify(self.dest, lock=LOCK)
        with self.assertRaisesRegex(DoakesError, "will not overwrite"):
            artifacts.install(self.dest, lock=LOCK)
        self.assertEqual(member.read_bytes(), bad)

    def test_corrupt_download_never_becomes_installed(self):
        def interrupted(path, lock):
            self.assertEqual(lock["revision"], artifacts.LOCK["revision"])
            fixture(path)
            (path / "assets/weights.dq").write_bytes(b"torn")
        with self.assertRaisesRegex(DoakesError, "Wrong size"):
            artifacts.install(self.dest, lock=LOCK, download=interrupted)
        self.assertFalse(self.dest.exists())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_reject_model_symlink(self):
        source = self.root / "download"
        fixture(source)
        self.dest.mkdir()
        (self.dest / "assets").symlink_to(source / "assets", target_is_directory=True)
        with self.assertRaisesRegex(DoakesError, "[Ss]ymbolic links"):
            artifacts.verify(self.dest, lock=LOCK)

    def test_hf_only_allowlisted_pinned_paths_and_no_code_execution(self):
        seen = {}
        def snapshot_download(**kwargs):
            seen.update(kwargs)
            fixture(kwargs["local_dir"])
            (kwargs["local_dir"] / ".cache").mkdir()
        patch_mod = types.SimpleNamespace(snapshot_download=snapshot_download)
        with patch.dict(sys.modules, {"huggingface_hub": patch_mod}):
            artifacts.install(self.dest, lock=LOCK)
        self.assertEqual(seen["repo_id"], LOCK["repository"])
        self.assertEqual(seen["revision"], LOCK["revision"])
        self.assertEqual(seen["allow_patterns"], list(LOCK["files"]))
        self.assertEqual(seen["endpoint"], "https://huggingface.co")
        self.assertIs(seen["token"], True)
        self.assertFalse((self.dest / ".cache").exists())

    def test_runtime_integrity_is_required_for_full_snapshot(self):
        fixture(self.dest)
        body = b"# test only"
        pin = {"sha256": hashlib.sha256(body).hexdigest()}
        full = {**LOCK, "runtime": {"dq_format.py": pin}}
        before = artifacts.verify(self.dest, lock=full, data_only=True)
        self.assertFalse(before["contains_runtime"])
        with self.assertRaisesRegex(DoakesError, "dq_format"):
            artifacts.verify(self.dest, lock=full)
        (self.dest / "dq_format.py").write_bytes(body)
        self.assertEqual(artifacts.runtime_bytes(self.dest, "dq_format.py", lock=full), body)
        self.assertTrue(artifacts.verify(self.dest, lock=full)["contains_runtime"])
        (self.dest / "dq_format.py").write_bytes(b"not the release")
        with self.assertRaisesRegex(DoakesError, "SHA-256"):
            artifacts.runtime_bytes(self.dest, "dq_format.py", lock=full)

    def test_cli_prints_verification_as_json(self):
        out = io.StringIO()
        with patch("doakes.cli.verify", return_value={"model":"Doakes"}) as v, redirect_stdout(out):
            self.assertEqual(cli.main(["verify", "--model-dir", str(self.dest)]), 0)
        v.assert_called_once_with(self.dest, data_only=False)
        self.assertEqual(json.loads(out.getvalue()), {"model": "Doakes"})
