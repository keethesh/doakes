# Doakes

**Local action proposals, without handing over your mouse.** Give Doakes a still screenshot, an instruction and the cursor location. It returns one proposed action chunk. It never takes screenshots, clicks, types, opens applications, or sends screenshots to a service.

Doakes is an independently packaged, compact derivative of Steelman Labs’ Dexter, not an official release.

| Category                | Details                                                                                                                                                                                                                                                                      |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Model data**          | **698,674,412 bytes** (666.31 MiB) pinned; **\~507 MB** with `doakes compact --profile balanced --prune-vocab`                                                                                                                                                               |
| **Storage**             | Mixed groupwise 4/6/8-bit quantization, with selected native-precision tensors.                                                                                                                                                                                              |
| **Architecture**        | All 24 decoder and 12 vision blocks, original tokenizer, and protected output heads.                                                                                                                                                                                         |
| **Backends**            | `auto` selects native **MLX** (Apple Silicon, Torch-free) or **FastTorch** (Linux/Windows/macOS CPU, CUDA, MPS). `--backend legacy` preserves the untouched pinned `dq_model.py` runner.                                                                                     |
| **Prior qualification** | **72/72** first-chunk decision matches to the intact model on new synthetic offline cases. Both were independently correct on 37/72 and made the same 2 wrong proposals. P95 cursor drift was **0.876 px** on active cases. Another **28/28** regression comparisons agreed. |
| **Out of scope**        | Live app success and compatibility with stock Dexter, GGUF, or Transformers.                                                                                                                                                                                                 |

## Set up

Use Python 3.12. The original qualified runtime was tested on Linux CPU. This package’s installer and API tests do not establish separate Mac, GPU, or live-app results.

~~~sh
git clone https://github.com/keethesh/doakes.git
cd doakes
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install ".[download]"
# Linux CPU: opt into the smaller official CPU Torch wheel before installing the runtime set.
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0'
python -m pip install -r requirements-runtime.txt
hf auth login
doakes install
doakes verify
doakes predict --fixture
~~~

On macOS Apple Silicon, you can skip PyTorch completely and install the smaller native MLX extra instead:

~~~sh
python -m pip install ".[download,mlx]"
~~~

On other platforms where CPU wheel selection is not needed, skip the line using a custom PyTorch index. Authenticate locally with a Hugging Face account if accessing a private release. Do not put a token in a command, issue or commit.

The [lock file](src/doakes/model-lock.json) pins one private Hugging Face revision and SHA-256 for every allowed file: four model data files and eight small runtime, demo and notice files. Install verifies bytes before making the cache available; it does not execute downloaded code. Doakes uses those specific checked Python files when you explicitly run a prediction. It re-verifies them before import and has no unverified runtime or larger-model fallback. Allow about 1 GB free for a direct install, or more if retaining a separate snapshot.

Already have the full pinned Hub snapshot locally? Install `.` without the download extra, install the native requirements from an available package cache, then use `doakes install --from-dir /path/to/snapshot` or point commands directly at it with `--model-dir`. Doakes defaults to `$XDG_DATA_HOME/doakes/<revision>` or `~/.local/share/doakes/<revision>`; it does not overwrite existing snapshots.

## Offline inference

~~~sh
doakes predict screenshot.png 'Click the Preview button.' --cursor 0.45 0.5
~~~

Optional `--previous-frame` supplies a same-size prior frame; `--left-held` marks the initial left button state. Additional runtime flags for `predict` and `serve`:

- `--backend auto|mlx|torch|legacy` — `auto` picks `mlx` on Apple Silicon (when installed) and `torch` (`FastTorchEngine`) everywhere else; `legacy` runs the untouched hash-pinned `dq_model.py`.
- `--device auto|cpu|cuda|mps` — device selection for the `torch` backend (`auto` picks CUDA -> MPS -> CPU FP32).
- `--low-mem` — stream quantized linear weights from `mmap` on CPU (~34% less RAM and ~10× faster load than the legacy runtime).
- `--threads N` — CPU thread count (up to `os.cpu_count()`).
- `--fast` — skip SHA-256 re-hashing on startup for an already-verified local snapshot.

Output preserves the exact compact runtime’s 60-step action chunk and status vocabulary. Treat it as a proposal, never an execution receipt. The shipped `--fixture` uses the release’s previously tested fake Preview panel and same inputs. This repository also ships its own benign fake panel in `src/doakes/example.png` for integration tests.

## Compact model pack (smaller & faster on every platform)

`doakes compact` uses pure NumPy (no MLX or PyTorch required) to re-pack a verified snapshot into a smaller universal `.dq` pack readable by both `FastTorchEngine` and `MLXEngine`:

~~~sh
doakes compact --dest ~/.local/share/doakes/compact --profile balanced --prune-vocab
doakes predict --fixture --model-dir ~/.local/share/doakes/compact
~~~

- `--profile balanced` (default): Language MLPs at Q4 (`g=64`), vision + attention + `visual.merger.linear_fc1` at Q6 (`g=64`), with `column_scale` baked in.
- `--profile accurate`: All quantized linear layers + `visual.merger.linear_fc1` at Q6 (`g=64`).
- `--profile small`: All quantized linear layers at Q4 (`g=32`).
- `--prune-vocab`: Prunes non-Latin BPE merges while keeping all 256 byte-fallback tokens, ASCII/UI/code tokens, and special tokens (shrinks `tokenizer.json` from 12.8 MB to 3.5 MB and `embed_tokens` from 143 MB to 73.7 MB, with full UTF-8 byte fallback).

Measured on the shipped `--fixture` (Apple M5, 10-core, 16 GB RAM; all variants matched gesture `2`):

| Backend / Mode | Disk | Load | Warm Inference | Peak RSS | Drift vs Legacy |
|---|---:|---:|---:|---:|---:|
| Legacy `dq_model.py` (CPU BF16) | 698.7 MB | 6,254 ms | 25,633 ms | 1,614 MB | 0.000 px |
| `torch` CPU (`--device cpu --threads 8`) | 507.0 MB | 1,890 ms | 2,060 ms | 3,071 MB | 0.054 px |
| `torch` CPU low-mem (`--low-mem --threads 8`) | 507.0 MB | 597 ms | 2,661–3,330 ms | 1,059 MB | 0.054 px |
| `torch` GPU (`--device mps`) | 507.0 MB | 2,473 ms | 871–988 ms | 410 MB | 0.269 px |
| `mlx` (Apple Silicon auto) | 507.0 MB | 419 ms | 329 ms | 610 MB | 0.061 px |

Head-to-head against upstream [`SteelmanLabs/Dexter-1-0.8B`](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) (`MlxRunner`, BF16) on the same `480×300` `src/doakes/example.png` fixture (Apple M5, 10-core, 16 GB RAM):

| Model / Runtime | Disk | Dependencies | Load | Warm Inference | Peak RSS | Drift vs Upstream |
|---|---:|---|---:|---:|---:|---:|
| Upstream `Dexter-1-0.8B` (`MlxRunner` BF16) | 4,456.4 MB | 113 pkgs (`torch`, `transformers`, `lerobot`, etc.) | 3,577–3,591 ms | 441–482 ms (med. 472 ms) | 982–1,011 MB | 0.00 px |
| Doakes MLX (pinned pack) | 698.7 MB | Torch-free (`mlx`, `numpy`, `pillow`, `tokenizers`) | 1,615 ms | 359–386 ms (med. 360 ms) | 773 MB | 1.81 px |
| Doakes MLX (`--profile balanced --prune-vocab`) | 507.0 MB | Torch-free (`mlx`, `numpy`, `pillow`, `tokenizers`) | 419 ms | 329–338 ms | 610 MB | ~1.8–1.9 px |

## Keep Doakes resident

~~~sh
mkdir -m 700 "$HOME/.doakes-run"
doakes serve --socket "$HOME/.doakes-run/model.sock"
# In another shell with the virtual environment active:
curl --unix-socket "$HOME/.doakes-run/model.sock" http://localhost/healthz
python examples/request.py src/doakes/example.png 'Click the Preview button.' |
  curl --unix-socket "$HOME/.doakes-run/model.sock" \
    -H 'Content-Type: application/json' --data-binary @- \
    http://localhost/v1/predict
~~~

One worker loads the model once and serialises requests. The service never opens a TCP listener and only the owner can read/write the private socket. `POST /v1/predict` takes `image_base64`, `task` and `cursor`; a PNG or JPEG must be ≤4 MiB, 224–4096 px on each side and ≤4,194,304 total pixels; cursor coordinates are normalised to `[0,1]`. No file paths, URLs, arbitrary launch commands, or automatic execution. Requests and screenshots are not logged or saved. This is local IPC for benign inference, not multi-user deployment; leave a human in control for sensitive or ambiguous actions.

## Verify changes

~~~sh
PYTHONPATH=src python -m unittest discover -s tests -v
~~~

Offline tests exercise per-file integrity, checksum and torn-copy failure, authenticated-install request shaping without using credentials, exact-code loading boundaries, native input shaping with a stub, the CLI, and HTTP handling. An AF_UNIX smoke runs where allowed. The wrapper does not claim a new full-checkpoint test: earlier accuracy and offline model measurements are for the exact underlying pack, not this installer or server.

## Provenance

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for upstream pins, modifications, and model lineage. The exact runtime files, associated notices, and weight files are pinned to the [private Hugging Face release](https://huggingface.co/keethesh/Doakes-0.8B/tree/449098bfd32f1f0a0ecd465dd0d343f031946e82). No weights, captured screenshots, private evaluation cases, or credentials are in Git.
