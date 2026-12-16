"""Offline adapter for Doakes: native MLX, cross-platform FastTorch (CPU/CUDA/MPS), and legacy runtime."""
from __future__ import annotations

import hashlib
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace
from typing import Any, Protocol

from .artifacts import LOCK, runtime_bytes, verify
from .errors import DoakesError
from .protocol import MAX_PIXELS

MODULES = {"dq_format": "dq_format.py", "dq_model": "dq_model.py",
           "_doakes_release_predict": "predict.py"}
_LOAD_LOCK = threading.Lock()
_THREADS: int | None = None
_GESTURES = ["move / release", "hold", "click", "double click",
             "right click", "scroll up", "scroll down"]
_COLUMNS = ["normalized x", "normalized y", "left button", "right button", "scroll"]
_STATUSES = ["in progress", "complete", "impossible"]


class Engine(Protocol):
    def predict(
        self, image: bytes, task: str, cursor: tuple[float, float], *,
        previous: bytes | None = None, left_held: bool = False,
    ) -> Any: ...


class _Frame(BytesIO):
    """Minimal read-only in-memory path interface for the unchanged image adapter."""
    def __init__(self, raw: bytes):
        super().__init__(raw)
        self.raw = raw

    def stat(self):
        return SimpleNamespace(st_size=len(self.raw))

    def read_bytes(self):
        return self.raw


def _released_modules(root: Path) -> dict[str, ModuleType]:
    # Verify everything to be executed from source first. No pyc, sys.path change,
    # arbitrary checkout import, or inference-time network fallback.
    sources = {name: runtime_bytes(root, filename) for name, filename in MODULES.items()}
    with _LOAD_LOCK:
        workspace_modules = {}
        try:
            before = {name: sys.modules[name] for name in MODULES if name in sys.modules}
            if before:
                if len(before) != len(MODULES) or any(
                    getattr(mod, "_doakes_source", None) != sources[name]
                    for name, mod in before.items()
                ):
                    raise DoakesError("A conflicting compact runtime is already imported. Start a new process.")
                return before
            for name, body in sources.items():
                filename = str(root / MODULES[name])
                mod = ModuleType(name)
                mod.__file__ = filename
                mod._doakes_source = body
                workspace_modules[name] = mod
                sys.modules[name] = mod
                exec(compile(body, filename, "exec", dont_inherit=True), mod.__dict__)
            return workspace_modules
        except BaseException:
            for name, mod in workspace_modules.items():
                if sys.modules.get(name) is mod:
                    sys.modules.pop(name)
            raise


class NativeEngine:
    def __init__(self, model, meta, release, np):
        self.model = model
        self.meta = meta
        self.release = release
        self.np = np
        self._times = self.np.arange(60, dtype=self.np.float64) / 30
        self._pil = None

    def _jpeg(self, raw: bytes):
        if self._pil is None:
            from PIL import Image, UnidentifiedImageError
            self._pil = (Image, UnidentifiedImageError)
        Image, UnidentifiedImageError = self._pil
        try:
            with Image.open(BytesIO(raw), formats=("PNG", "JPEG")) as im:
                if (not 224 <= min(im.size) <= max(im.size) <= 4096
                        or im.width * im.height > MAX_PIXELS):
                    raise DoakesError("Screenshot dimensions must be 224–4096 px and at most 4,194,304 pixels.")
                if getattr(im, "n_frames", 1) != 1:
                    raise DoakesError("Animated PNG is not supported.")
            return self.release.image_bytes(_Frame(raw))
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError):
            raise DoakesError("Screenshot could not be decoded as a single PNG or JPEG.") from None

    def predict(self, image, task, cursor, *, previous=None, left_held=False):
        now, wh = self._jpeg(image)
        if previous is None:
            old = now
        else:
            old, previous_wh = self._jpeg(previous)
            if previous_wh != wh:
                raise DoakesError("Previous frame must have the same dimensions.")
        w, h = wh
        state = self.np.zeros((60, 5), dtype=self.np.float32)
        state[:, :2] = cursor
        state[:, 2] = left_held
        result = self.model.fire(dict(
            jpeg=(old, now), prompt=f"Device: pc. Screen: {w}x{h}. Task: {task}",
            states=state, times=self._times,
        ))
        result.update(
            profile=self.meta["mode"], model_data_bytes=self.meta["model_data_bytes"],
            manifest_sha256=self.meta["manifest_sha256"], gesture_names=list(_GESTURES),
            columns=list(_COLUMNS), status_labels=list(_STATUSES),
        )
        return result


def _mlx_available() -> bool:
    try:
        import_module("mlx.core")
        return True
    except ImportError:
        return False


def _read_manifest(root: Path, *, verify_integrity: bool) -> tuple[dict[str, Any], bool]:
    assets = root / "assets"
    manifest_path = assets / "MANIFEST.json"
    if not manifest_path.is_file():
        raise DoakesError("Missing MANIFEST.json in model assets directory.")
    raw_manifest = manifest_path.read_bytes()
    meta = json.loads(raw_manifest.decode("utf-8"))
    is_compact = bool(meta.get("compact")) or (assets / "weights.mlx.safetensors").is_file()
    if not is_compact and verify_integrity:
        verify(root, data_only=True)
    meta.setdefault("model_data_bytes", LOCK["total_bytes"])
    meta["manifest_sha256"] = hashlib.sha256(raw_manifest).hexdigest()
    return meta, is_compact


def _configure_torch_threads(torch, threads: int) -> None:
    global _THREADS
    with _LOAD_LOCK:
        if _THREADS is None:
            torch.set_num_threads(threads)
            torch.set_num_interop_threads(1)
            _THREADS = threads
        elif _THREADS != threads:
            raise DoakesError("Torch threads are already configured; use a new process to change them.")


def load_engine(
    root: Path,
    threads: int,
    *,
    backend: str = "auto",
    device: str = "auto",
    low_mem: bool = False,
    verify_integrity: bool = True,
) -> Engine:
    if backend not in ("auto", "mlx", "torch", "legacy"):
        raise DoakesError("backend must be 'auto', 'mlx', 'torch', or 'legacy'.")

    assets = root / "assets"

    # 1. Apple Silicon MLX backend (fastest + lowest RAM, zero PyTorch required)
    if backend == "mlx" or (backend == "auto" and device in ("auto", "mps") and _mlx_available()):
        try:
            meta, _ = _read_manifest(root, verify_integrity=verify_integrity)
            from .mlx_engine import MLXEngine
            return MLXEngine(assets, meta)
        except ImportError:
            if backend == "mlx":
                raise DoakesError('Install the MLX extra: python -m pip install ".[mlx]"') from None

    # 2. Universal FastTorch backend (Linux/Windows/macOS CPU FP32, CUDA, MPS)
    if backend in ("auto", "torch"):
        try:
            meta, _ = _read_manifest(root, verify_integrity=verify_integrity)
            torch = import_module("torch")
            _configure_torch_threads(torch, threads)
            from .torch_engine import FastTorchEngine
            return FastTorchEngine(assets, meta, device=device, low_mem=low_mem)
        except ImportError:
            if backend == "torch":
                raise DoakesError("A native dependency is missing. Install requirements-runtime.txt.") from None

    # 3. Legacy upstream dq_model.py runner (exact untouched reference path)
    if verify_integrity:
        verify(root)
    try:
        torch = import_module("torch")
        np = import_module("numpy")
        modules = _released_modules(root)
    except ImportError:
        raise DoakesError("A native dependency is missing. Install requirements-runtime.txt.") from None
    fmt, mod, cli = [modules[name] for name in MODULES]
    try:
        meta = fmt.validate_pack(assets)
        _configure_torch_threads(torch, threads)
        return NativeEngine(mod.QDexter(assets, meta), meta, cli, np)
    except DoakesError:
        raise
    except (OSError, ValueError, RuntimeError, KeyError):
        raise DoakesError("The native compact runtime could not load its verified data.") from None
