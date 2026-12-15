"""The Doakes command line, including local-only resident inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .artifacts import default_root, install, runtime_bytes, verify
from .engine import load_engine
from .errors import DoakesError
from .protocol import cursor_value, read_image, task_value
from .server import LocalServer


def thread_value(value: str) -> int:
    try:
        threads = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("threads must be 1, 2, or 4.") from None
    if threads not in (1, 2, 4):
        raise argparse.ArgumentTypeError("threads must be 1, 2, or 4.")
    return threads


def parser() -> argparse.ArgumentParser:
    cmd = argparse.ArgumentParser(
        prog="doakes", description="Local AI action proposals, never automatic clicks or screen capture."
    )
    cmd.add_argument("--version", action="version", version=f"Doakes {__version__}")
    sub = cmd.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("install", help="Install the pinned compact runtime and model.")
    setup.add_argument("--from-dir", type=Path, metavar="SNAPSHOT")
    verify_cmd = sub.add_parser("verify", help="Check model and runtime files against the shipped lock.")
    predict = sub.add_parser("predict", help="Return a one-step proposal for an offline still image.")
    predict.add_argument("image", type=Path, nargs="?")
    predict.add_argument("task", nargs="?")
    predict.add_argument("--fixture", action="store_true", help="Use the exact release\'s synthetic palette.")
    predict.add_argument("--previous-frame", type=Path)
    predict.add_argument("--left-held", action="store_true")
    predict.add_argument("--cursor", type=float, nargs=2, default=(0.5, 0.5), metavar=("X", "Y"))
    serve = sub.add_parser("serve", help="Keep one exact model resident behind a private Unix socket.")
    serve.add_argument("--socket", type=Path, required=True, metavar="PATH")
    verify_cmd.add_argument("--data-only", action="store_true", help="Check only the four model data files.")
    for part in (setup, verify_cmd, predict, serve):
        part.add_argument("--model-dir", type=Path, default=default_root(), metavar="SNAPSHOT")
    for part in (predict, serve):
        part.add_argument("--threads", type=thread_value, default=1)
    return cmd


def emit(result):
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "install":
            emit(install(args.model_dir, args.from_dir))
        elif args.command == "verify":
            emit(verify(args.model_dir, data_only=args.data_only))
        elif args.command == "predict":
            if args.fixture:
                if args.image is not None or args.task is not None or args.previous_frame or args.left_held:
                    raise DoakesError("--fixture cannot be combined with a custom action or image.")
                image = runtime_bytes(args.model_dir, "examples/palette.png")
                goal, cursor = 'Click the "Preview" button.', (0.495, 0.635)
            elif args.image is not None and args.task is not None:
                image, goal = read_image(args.image), task_value(args.task)
                cursor = cursor_value(args.cursor)
            else:
                raise DoakesError("Provide a screenshot plus task, or use --fixture.")
            engine = load_engine(args.model_dir, args.threads)
            if args.previous_frame or args.left_held:
                previous = read_image(args.previous_frame) if args.previous_frame else None
                emit(engine.predict(image, goal, cursor, previous=previous, left_held=args.left_held))
            else:
                emit(engine.predict(image, goal, cursor))
        elif args.command == "serve":
            model = load_engine(args.model_dir, args.threads)
            with LocalServer(args.socket, model) as server:
                print("Doakes is ready on its private Unix socket.", file=sys.stderr, flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
    except DoakesError as exc:
        print(f"doakes: {exc}", file=sys.stderr)
        return 2
    except OSError:
        print("doakes: a required local file or socket could not be accessed.", file=sys.stderr)
        return 2
    return 0
