"""Shared, bounded input validation for the local single-request API."""
from __future__ import annotations

import base64
import binascii
import json
import math
from pathlib import Path

from .errors import DoakesError

MAX_IMAGE = 4 * 1024 * 1024
MAX_BODY = ((MAX_IMAGE + 2) // 3) * 4 + 16384
MAX_PIXELS = 4_194_304
MAX_TASK = 1536


def task_value(task: object) -> str:
    if not isinstance(task, str) or not task.strip() or len(task) > MAX_TASK:
        raise DoakesError(f"task must be non-empty text ({MAX_TASK} characters maximum).")
    if any(ord(c) < 32 and c not in "\n\t" for c in task):
        raise DoakesError("task contains a control character.")
    return task


def cursor_value(value: object) -> tuple[float, float]:
    if (
        not isinstance(value, (tuple, list)) or len(value) != 2
        or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in value)
        or not all(math.isfinite(float(x)) for x in value)
    ):
        raise DoakesError("cursor must be [x,y] as normalised coordinates in [0,1].")
    return float(value[0]), float(value[1])


def image_bytes(value: bytes) -> bytes:
    if not 1 <= len(value) <= MAX_IMAGE:
        raise DoakesError("Screenshot must be at most 4 MiB and not empty.")
    if not value.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
        raise DoakesError("Screenshot must be a PNG or JPEG.")
    return value


def read_image(path: Path) -> bytes:
    if not path.is_file():
        raise DoakesError("Screenshot is not a regular file.")
    with path.open("rb") as src:
        return image_bytes(src.read(MAX_IMAGE + 1))


def decode_request(body: bytes) -> tuple[bytes, str, tuple[float, float]]:
    try:
        data = json.loads(body)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise DoakesError("Expected a JSON object.") from None
    if not isinstance(data, dict) or set(data) != {"image_base64", "task", "cursor"}:
        raise DoakesError("Required keys: image_base64, task, cursor.")
    if not isinstance(data["image_base64"], str):
        raise DoakesError("image_base64 must be base64 text.")
    try:
        content = base64.b64decode(data["image_base64"], validate=True)
    except (binascii.Error, ValueError):
        raise DoakesError("Invalid base64 image.") from None
    return image_bytes(content), task_value(data["task"]), cursor_value(data["cursor"])
