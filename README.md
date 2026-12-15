# Doakes

**Local action proposals, without handing over your mouse.** Give Doakes a still screenshot, an instruction and the cursor location. It returns one proposed action chunk. It never takes screenshots, clicks, types, opens applications, or sends screenshots to a service.

Doakes is an independently packaged, compact derivative of Steelman Labs’ Dexter, not an official release.

| | |
|---|---|
| Model data | **698,674,412 bytes** (666.31 MiB), separate from this repo |
| Storage | Mixed groupwise 4/6/8-bit plus selected native-precision tensors |
| Architecture | All 24 decoder and 12 vision blocks, original tokenizer, protected output heads |
| Prior qualification | 72/72 first-chunk decision matches to the intact model on new synthetic offline cases. Both were independently correct on 37/72 and made the same 2 wrong proposals; p95 cursor drift was 0.876 px on active cases. Another 28/28 regression comparisons agreed. |
| Out of scope | Live app success, lower latency, hardware acceleration, and stock Dexter / GGUF / MLX / Transformers compatibility. |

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

On macOS or where CPU wheel selection is not needed, skip the line using a custom PyTorch index. Authenticate locally with a Hugging Face account that already has read access to the private release. Do not put a token in a command, issue or commit.

The [lock file](src/doakes/model-lock.json) pins one private Hugging Face revision and SHA-256 for every allowed file: four model data files and eight small runtime, demo and notice files. Install verifies bytes before making the cache available; it does not execute downloaded code. Doakes uses those specific checked Python files when you explicitly run a prediction. It re-verifies them before import and has no unverified runtime or larger-model fallback. Allow about 1 GB free for a direct install, or more if retaining a separate snapshot.

Already have the full pinned Hub snapshot locally? Install `.` without the download extra, install the native requirements from an available package cache, then use `doakes install --from-dir /path/to/snapshot` or point commands directly at it with `--model-dir`. Doakes defaults to `$XDG_DATA_HOME/doakes/<revision>` or `~/.local/share/doakes/<revision>`; it does not overwrite existing snapshots.

## Offline inference

~~~sh
doakes predict screenshot.png 'Click the Preview button.' --cursor 0.45 0.5
~~~

Optional `--previous-frame` supplies a same-size prior frame; `--left-held` marks the initial left button state. Output preserves the exact compact runtime’s 60-step action chunk and status vocabulary. Treat it as a proposal, never an execution receipt. The shipped `--fixture` uses the private release’s previously tested fake Preview panel and same inputs. This repository also ships its own benign fake panel in `src/doakes/example.png` for integration tests.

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

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for upstream pins, modifications, and model lineage. The exact runtime files, associated notices, and weight files are pinned to the [private Hugging Face release](https://huggingface.co/keethesh/Dexter-1-Compact-698MB/tree/449098bfd32f1f0a0ecd465dd0d343f031946e82). No weights, captured screenshots, private evaluation cases, or credentials are in Git.
