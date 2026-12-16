"""The Doakes command line, including local-only resident inference."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from . import __version__
from .artifacts import default_root, install, runtime_bytes, verify
from .engine import load_engine
from .errors import DoakesError
from .protocol import cursor_value, read_image, task_value
from .server import LocalServer


def thread_value(value: str) -> int:
    max_threads = max(4, os.cpu_count() or 4)
    try:
        threads = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"threads must be an integer between 1 and {max_threads}.") from None
    if not 1 <= threads <= max_threads:
        raise argparse.ArgumentTypeError(f"threads must be an integer between 1 and {max_threads}.")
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
    compact_cmd = sub.add_parser("compact", help="Re-pack a verified snapshot into a smaller, universal .dq pack.")
    compact_cmd.add_argument("--dest", type=Path, required=True, metavar="DIR")
    compact_cmd.add_argument("--profile", choices=("balanced", "accurate", "small"), default="balanced")
    compact_cmd.add_argument("--embed-bits", type=int, choices=(3, 4), default=4)
    compact_cmd.add_argument(
        "--prune-vocab", action="store_true",
        help="Prune non-Latin BPE merges (keeps byte fallback for all Unicode; saves ~76 MB).",
    )
    compact_cmd.add_argument("--fast", action="store_true", help="Skip re-hashing an already-verified source snapshot.")
    predict = sub.add_parser("predict", help="Return a one-step proposal for an offline still image.")
    predict.add_argument("image", type=Path, nargs="?")
    predict.add_argument("task", nargs="?")
    predict.add_argument("--fixture", action="store_true", help="Use the exact release's synthetic palette.")
    predict.add_argument("--previous-frame", type=Path)
    predict.add_argument("--left-held", action="store_true")
    predict.add_argument("--cursor", type=float, nargs=2, default=(0.5, 0.5), metavar=("X", "Y"))
    serve = sub.add_parser("serve", help="Keep one exact model resident behind a private Unix socket.")
    serve.add_argument("--socket", type=Path, required=True, metavar="PATH")
    verify_cmd.add_argument("--data-only", action="store_true", help="Check only the four model data files.")
    for part in (setup, verify_cmd, compact_cmd, predict, serve):
        part.add_argument("--model-dir", type=Path, default=default_root(), metavar="SNAPSHOT")
    for part in (predict, serve):
        part.add_argument("--threads", type=thread_value, default=min(4, os.cpu_count() or 1))
        part.add_argument("--backend", choices=("auto", "mlx", "torch", "legacy"), default="auto")
        part.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
        part.add_argument("--low-mem", action="store_true", help="Stream quantized weights on CPU for lower RAM.")
        part.add_argument("--fast", action="store_true", help="Skip SHA-256 re-verification on startup.")
    return cmd


def emit(result):
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


def _load_for_cli(args):
    if args.backend == "auto" and args.device == "auto" and not args.low_mem and not args.fast:
        return load_engine(args.model_dir, args.threads)
    return load_engine(
        args.model_dir, args.threads,
        backend=args.backend, device=args.device, low_mem=args.low_mem, verify_integrity=not args.fast,
    )


def _is_compact_dir(model_dir: Path) -> bool:
    mp = model_dir / "assets" / "MANIFEST.json"
    if not mp.is_file():
        return False
    try:
        return bool(json.loads(mp.read_text(encoding="utf-8")).get("compact"))
    except (OSError, ValueError):
        return False


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "install":
            emit(install(args.model_dir, args.from_dir))
        elif args.command == "verify":
            emit(verify(args.model_dir, data_only=args.data_only))
        elif args.command == "compact":
            from .compact import compact_snapshot
            emit(compact_snapshot(
                args.model_dir, args.dest,
                profile=args.profile, embed_bits=args.embed_bits,
                prune_vocab=args.prune_vocab, skip_verify=args.fast,
            ))
        elif args.command == "predict":
            if args.fixture:
                if args.image is not None or args.task is not None or args.previous_frame or args.left_held:
                    raise DoakesError("--fixture cannot be combined with a custom action or image.")
                if _is_compact_dir(args.model_dir):
                    image = read_image(args.model_dir / "examples" / "palette.png")
                else:
                    image = runtime_bytes(args.model_dir, "examples/palette.png")
                goal, cursor = 'Click the "Preview" button.', (0.495, 0.635)
            elif args.image is not None and args.task is not None:
                image, goal = read_image(args.image), task_value(args.task)
                cursor = cursor_value(args.cursor)
            else:
                raise DoakesError("Provide a screenshot plus task, or use --fixture.")
            engine = _load_for_cli(args)
            if args.previous_frame or args.left_held:
                previous = read_image(args.previous_frame) if args.previous_frame else None
                emit(engine.predict(image, goal, cursor, previous=previous, left_held=args.left_held))
            else:
                emit(engine.predict(image, goal, cursor))
        elif args.command == "serve":
            model = _load_for_cli(args)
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
