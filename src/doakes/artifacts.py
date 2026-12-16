"""Install only the separately distributed, pinned model data."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Callable

from .errors import DoakesError

LOCK = json.loads(Path(__file__).with_name("model-lock.json").read_text(encoding="utf-8"))


def default_root() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "doakes" / LOCK["revision"]


def _pinned_file(root: Path, name: str) -> Path:
    rel = Path(name)
    p = root
    if p.is_symlink():
        raise DoakesError("The snapshot must not be a symlink.")
    for component in rel.parts:
        p = p / component
        if p.is_symlink():
            raise DoakesError(f"Symbolic links are not supported: {name}")
    if not p.is_file():
        raise DoakesError(f"Missing or non-regular snapshot file: {name}")
    return p


def _paths(lock: dict, data_only: bool) -> dict:
    return lock["files"] | ({} if data_only else lock.get("runtime", {}))


def _check_size(p: Path, name: str, spec: dict) -> None:
    if "bytes" in spec and p.stat().st_size != spec["bytes"]:
        raise DoakesError(f"Wrong size for {name}; expected {spec['bytes']} bytes.")


def runtime_bytes(root: Path, name: str, *, lock: dict = LOCK) -> bytes:
    """Load exact small runtime bytes, not cached bytecode or unverified imports."""
    spec = lock.get("runtime", {})[name]
    p = _pinned_file(root, name)
    _check_size(p, name, spec)
    with p.open("rb") as src:
        blob = src.read(1_048_577)
    if len(blob) > 1_048_576 or hashlib.sha256(blob).hexdigest() != spec["sha256"]:
        raise DoakesError(f"SHA-256 mismatch for {name}.")
    return blob


def verify(root: Path, *, lock: dict = LOCK, data_only: bool = False) -> dict:
    for name, spec in _paths(lock, data_only).items():
        p = _pinned_file(root, name)
        _check_size(p, name, spec)
        if name in lock.get("runtime", {}) and p.stat().st_size > 1_048_576:
            raise DoakesError(f"Runtime sidecar is too large: {name}")
        with p.open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        if digest != spec["sha256"]:
            raise DoakesError(f"SHA-256 mismatch for {name}.")
    return {"model": "Doakes", "revision": lock["revision"], "bytes": lock["total_bytes"],
            "contains_runtime": bool(lock.get("runtime")) and not data_only}


def _snapshot(root: Path, lock: dict) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise DoakesError('Install the download extra: python -m pip install ".[download]"') from None
    try:
        snapshot_download(
            repo_id=lock["repository"], repo_type="model", revision=lock["revision"],
            allow_patterns=list(_paths(lock, False)), local_dir=root, token=True, max_workers=2,
            endpoint="https://huggingface.co",
        )
    except Exception:
        raise DoakesError(
            "The pinned private Hugging Face download failed. Check your local sign-in and "
            "repository access, or run install --from-dir with a verified local snapshot."
        ) from None
    # Do not keep download-tool bookkeeping in the installed runtime directory.
    cache = root / ".cache"
    if cache.is_dir() and not cache.is_symlink():
        shutil.rmtree(cache)


def install(
    dest: Path, source: Path | None = None, *,
    lock: dict = LOCK, download: Callable[[Path, dict], None] = _snapshot,
) -> dict:
    if dest.exists() or dest.is_symlink():
        try:
            return verify(dest, lock=lock)
        except DoakesError:
            raise DoakesError(
                "The destination already exists but does not verify. "
                "Use a new directory; Doakes will not overwrite it."
            ) from None
    if source is not None:
        # Verify before reserving a destination or duplicating hundreds of MB.
        verified_source = verify(source, lock=lock)
    else:
        verified_source = None
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".doakes-install-") as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir(mode=0o700)
        hardlinked_all = False
        if source is None:
            download(stage, lock)
        else:
            hardlinked_all = True
            for name in _paths(lock, False):
                src_file = _pinned_file(source, name)
                p = stage / name
                p.parent.mkdir(mode=0o700, exist_ok=True)
                try:
                    os.link(src_file, p)
                except OSError:
                    hardlinked_all = False
                    shutil.copyfile(src_file, p)
        result = verified_source if (verified_source is not None and hardlinked_all) else verify(stage, lock=lock)
        # A concurrent completed install wins; never replace an existing cache.
        if dest.exists() or dest.is_symlink():
            return verify(dest, lock=lock)
        stage.rename(dest)
    return result
