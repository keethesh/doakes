import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from doakes import engine
from doakes.errors import DoakesError


class PayloadArray:
    def __init__(self):
        self.entries = []

    def __setitem__(self, key, value):
        self.entries.append((key, value))


class Times:
    def __truediv__(self, div):
        return [n / div for n in range(60)]


class NativeTest(unittest.TestCase):
    def test_matches_released_action_input_and_annotations(self):
        state = PayloadArray()
        calls = {}
        def zeros(shape, dtype):
            calls["state"] = shape, dtype
            return state
        def arange(n, dtype):
            calls["times"] = n, dtype
            return Times()
        def fire(input_):
            calls["fire"] = input_
            return {"status": 0}
        np = types.SimpleNamespace(zeros=zeros, arange=arange, float32="float32", float64="float64")
        model = types.SimpleNamespace(fire=fire)
        meta = {"mode": "balanced", "model_data_bytes": 698674412, "manifest_sha256": "fixture"}
        actual = engine.NativeEngine(model, meta, None, np)
        with patch.object(actual, "_jpeg", side_effect=[(b"current", (480, 300)), (b"prior", (480, 300))]):
            proposal = actual.predict(b"png", "Click Preview.", (.4, .6), previous=b"old", left_held=True)
        self.assertEqual(calls["state"], ((60, 5), "float32"))
        self.assertEqual(calls["times"], (60, "float64"))
        self.assertEqual(calls["fire"]["jpeg"], (b"prior", b"current"))
        self.assertEqual(calls["fire"]["prompt"], "Device: pc. Screen: 480x300. Task: Click Preview.")
        self.assertEqual(calls["fire"]["times"][-1], 59/30)
        self.assertEqual(state.entries, [((slice(None), slice(None, 2)), (.4, .6)), ((slice(None), 2), True)])
        self.assertEqual(proposal, {
            "status": 0, "profile": "balanced", "model_data_bytes": 698674412,
            "manifest_sha256": "fixture",
            "gesture_names": ["move / release","hold","click","double click","right click","scroll up","scroll down"],
            "columns": ["normalized x","normalized y","left button","right button","scroll"],
            "status_labels": ["in progress","complete","impossible"],
        })

    def test_caller_png_bytes_adapter_is_read_only_path_like_stream(self):
        frame = engine._Frame(b"inspect")
        self.assertIsInstance(frame, io.BytesIO)
        self.assertEqual(frame.stat().st_size, 7)
        self.assertEqual(frame.read(3), b"ins")
        self.assertEqual(frame.read_bytes(), b"inspect")

    def test_no_execution_if_any_source_checksum_is_wrong(self):
        # First source would raise if executed; second verification must stop it first.
        clean = {n: sys.modules[n] for n in engine.MODULES if n in sys.modules}
        with patch("doakes.engine.runtime_bytes", side_effect=[
            b"raise AssertionError('must not execute')", DoakesError("SHA-256 mismatch"),
        ]):
            with self.assertRaisesRegex(DoakesError, "SHA-256 mismatch"):
                engine._released_modules(Path("unused"))
        self.assertEqual({n: sys.modules[n] for n in engine.MODULES if n in sys.modules}, clean)

    def test_pinned_modules_allow_native_imports_but_never_use_sys_path(self):
        original = {n: sys.modules.pop(n, None) for n in engine.MODULES}
        self.addCleanup(self._restore, original)
        scripts = [b"value = 17", b"from dq_format import value",
                   b"def image_bytes(frame): return frame.read_bytes()"]
        old_path = list(sys.path)
        with patch("doakes.engine.runtime_bytes", side_effect=scripts):
            mods = engine._released_modules(Path("snapshot"))
        self.assertEqual(mods["dq_model"].value, 17)
        self.assertEqual(mods["_doakes_release_predict"].image_bytes(engine._Frame(b"x")), b"x")
        self.assertEqual(sys.path, old_path)
        with patch("doakes.engine.runtime_bytes", side_effect=[b"value = 18", *scripts[1:]]):
            with self.assertRaisesRegex(DoakesError, "conflicting"):
                engine._released_modules(Path("snapshot"))

    def _restore(self, original):
        for name, saved in original.items():
            sys.modules.pop(name, None)
            if saved is not None:
                sys.modules[name] = saved
