"""Print an HTTP-sized JSON request for a benign local screenshot and task."""
import argparse
import base64
import json
from pathlib import Path

from doakes.protocol import cursor_value, read_image, task_value

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("image", type=Path)
p.add_argument("task")
p.add_argument("--cursor", nargs=2, type=float, default=(0.5, 0.5))
a = p.parse_args()
print(json.dumps({
    "image_base64": base64.b64encode(read_image(a.image)).decode("ascii"),
    "task": task_value(a.task), "cursor": cursor_value(a.cursor),
}))
