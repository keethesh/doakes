"""Cross-platform pure-NumPy model compactor for Doakes-0.8B (.dq v2 format).

Works on Linux, Windows, and macOS without requiring MLX or PyTorch.
Produces a smaller, faster standard `.dq` pack readable by both FastTorchEngine and MLXEngine.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from .artifacts import verify
from .errors import DoakesError

_NS = "model.vlm_with_expert.vlm.model."
_FLOAT_SUFFIX = (
    "A_log", "dt_bias", "layernorm.weight", "q_norm.weight",
    "k_norm.weight", "language_model.norm.weight", "linear_attn.norm.weight",
)
_HEAD_PREFIX = ("model.pointer_head.", "model.step_expert.", "model.task_status_head.")
_PROTECTED_DENSE = (
    "visual.patch_embed.proj.weight",
    "visual.pos_embed.weight",
    "head_tokens.weight",
    "state_proj.weight",
)
_ASCII_BPE_CHARS = set(chr(c) for c in range(33, 127)) | {"Ġ", "Ċ", "ĉ"}


def _norm_key(k: str) -> str:
    return k.removeprefix(_NS) if k.startswith(_NS) else k.removeprefix("model.")


def _is_fp32(k: str) -> bool:
    return k.startswith(_HEAD_PREFIX) or k.endswith(_FLOAT_SUFFIX)


def _bits_unpack(v: np.ndarray, bits: int) -> np.ndarray:
    v = np.ascontiguousarray(v, dtype=np.uint8)
    if bits == 8:
        return v
    if bits == 4:
        return np.stack((v & 15, v >> 4), axis=-1).reshape(v.shape[0], -1)
    if bits == 6:
        x = v.reshape(v.shape[0], -1, 3)
        y = np.empty((*x.shape[:2], 4), dtype=np.uint8)
        y[:, :, 0] = x[:, :, 0] & 63
        y[:, :, 1] = (x[:, :, 0] >> 6) | ((x[:, :, 1] & 15) << 2)
        y[:, :, 2] = (x[:, :, 1] >> 4) | ((x[:, :, 2] & 3) << 4)
        y[:, :, 3] = x[:, :, 2] >> 2
        return y.reshape(v.shape[0], -1)
    raise DoakesError(f"Unsupported source bit-width: {bits}")


def _bits_pack(q: np.ndarray, bits: int) -> np.ndarray:
    """Little-endian bitstream packing matching both dq_format.py and MLX uint32 layout."""
    q = np.ascontiguousarray(q, dtype=np.uint8)
    r = q.shape[0]
    if bits == 8:
        return q
    if bits == 4:
        x = q.reshape(r, -1, 2)
        return (x[:, :, 0] | (x[:, :, 1] << 4)).astype(np.uint8)
    if bits == 6:
        x = q.reshape(r, -1, 4)
        out = np.empty((*x.shape[:2], 3), dtype=np.uint8)
        out[:, :, 0] = (x[:, :, 0] & 63) | ((x[:, :, 1] & 3) << 6)
        out[:, :, 1] = (x[:, :, 1] >> 2) | ((x[:, :, 2] & 15) << 4)
        out[:, :, 2] = (x[:, :, 2] >> 4) | (x[:, :, 3] << 2)
        return out.reshape(r, -1)
    if bits == 3:
        x = q.reshape(r, -1, 8)
        out = np.empty((*x.shape[:2], 3), dtype=np.uint8)
        out[:, :, 0] = (x[:, :, 0] & 7) | ((x[:, :, 1] & 7) << 3) | ((x[:, :, 2] & 3) << 6)
        out[:, :, 1] = (x[:, :, 2] >> 2) | ((x[:, :, 3] & 7) << 1) | ((x[:, :, 4] & 7) << 4) | ((x[:, :, 5] & 1) << 7)
        out[:, :, 2] = (x[:, :, 5] >> 1) | ((x[:, :, 6] & 7) << 2) | ((x[:, :, 7] & 7) << 5)
        return out.reshape(r, -1)
    raise DoakesError(f"Unsupported target bit-width: {bits}")


def _dequant_chunk(raw: np.ndarray, inv_cols: np.ndarray | None, bits: int, nc: int, g: int) -> np.ndarray:
    r = raw.shape[0]
    groups = nc // g
    hdr = np.ascontiguousarray(raw[:, : groups * 4]).view("<f2").reshape(r, groups, 2).astype(np.float32)
    q = _bits_unpack(raw[:, groups * 4 :], bits).reshape(r, groups, g)
    out = (q * hdr[:, :, 0:1] + hdr[:, :, 1:2]).reshape(r, nc)
    if inv_cols is not None:
        out *= inv_cols[None, :]
    return out


def _quantize_affine(w: np.ndarray, bits: int, g: int) -> bytes:
    """Groupwise affine quantization: q = round((w - mn) / scale), stored as [fp16 scale, fp16 bias] + packed bits."""
    nr, nc = w.shape
    groups = nc // g
    wg = w.reshape(nr, groups, g)
    mn = wg.min(axis=-1, keepdims=True)
    mx_v = wg.max(axis=-1, keepdims=True)
    qmax = float((1 << bits) - 1)
    scale = (mx_v - mn) / qmax
    safe_scale = np.where(scale == 0.0, 1.0, scale)
    q = np.clip(np.rint((wg - mn) / safe_scale), 0, qmax).astype(np.uint8).reshape(nr, nc)
    hdr = np.concatenate((scale.astype("<f2"), mn.astype("<f2")), axis=-1).reshape(nr, groups * 2).view(np.uint8)
    packed = _bits_pack(q, bits)
    return np.concatenate((hdr, packed), axis=1).tobytes()


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _prune_tokenizer(src_tok_path: Path, dst_tok_path: Path) -> np.ndarray:
    """Prune rare non-Latin BPE merges while keeping all 256 byte tokens, pure ASCII/UI tokens,
    and all special/added tokens so English/UI prompts are lossless and any Unicode still works via byte fallback."""
    data = json.loads(src_tok_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = data["model"]["vocab"]
    merges: list[Any] = data["model"]["merges"]
    added: list[dict[str, Any]] = data.get("added_tokens", [])

    keep_tokens: set[str] = set()
    # Keep all 256 single-char byte-level BPE base tokens + pure ASCII/UI tokens
    for tok, tid in vocab.items():
        if len(tok) == 1 or tid < 256 or all(ch in _ASCII_BPE_CHARS for ch in tok):
            keep_tokens.add(tok)

    # Filter merges to only those whose inputs and output are in keep_tokens
    new_merges = []
    for m in merges:
        a, b = m if isinstance(m, list) else m.split(" ")
        if a in keep_tokens and b in keep_tokens and (a + b) in keep_tokens:
            new_merges.append(m)

    # Build contiguous new vocab preserving relative order
    kept_vocab_items = sorted(
        ((tid, tok) for tok, tid in vocab.items() if tok in keep_tokens),
        key=lambda x: x[0],
    )
    old_ids: list[int] = []
    new_vocab: dict[str, int] = {}
    for new_id, (old_id, tok) in enumerate(kept_vocab_items):
        new_vocab[tok] = new_id
        old_ids.append(old_id)

    # Remap added/special tokens immediately after base vocab
    new_added = []
    for item in sorted(added, key=lambda x: x["id"]):
        new_id = len(old_ids)
        old_ids.append(item["id"])
        updated = dict(item, id=new_id)
        new_added.append(updated)

    data["model"]["vocab"] = new_vocab
    data["model"]["merges"] = new_merges
    data["added_tokens"] = new_added
    dst_tok_path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return np.array(old_ids, dtype=np.int64)


def _quant_spec_for(profile: str, nk: str, mode: str, shape: tuple[int, ...], orig_k: str) -> tuple[int, int] | None:
    is_large_bf16 = (
        mode == "BF16"
        and len(shape) == 2
        and shape[0] * shape[1] >= 1_000_000
        and shape[1] % 64 == 0
        and not _is_fp32(orig_k)
        and nk not in _PROTECTED_DENSE
    )
    if not mode.startswith("Q") and not is_large_bf16:
        return None
    if profile == "accurate":
        return (6, 64)
    if profile == "balanced":
        if ".mlp." in nk and not nk.startswith("visual."):
            return (4, 64)
        return (6, 64)
    if profile == "small":
        return (4, 32)
    raise DoakesError("profile must be 'balanced', 'accurate', or 'small'.")


def compact_snapshot(
    source: Path,
    dest: Path,
    *,
    profile: str = "balanced",
    embed_bits: int = 4,
    prune_vocab: bool = False,
    skip_verify: bool = False,
) -> dict[str, Any]:
    """Re-pack a Doakes-0.8B snapshot into a smaller, faster universal `.dq` pack.

    Works on all platforms (Linux, Windows, macOS) using pure NumPy.
    """
    if profile not in ("balanced", "accurate", "small"):
        raise DoakesError("profile must be 'balanced', 'accurate', or 'small'.")
    if embed_bits not in (3, 4):
        raise DoakesError("embed_bits must be 3 or 4.")

    source = Path(source)
    dest = Path(dest)
    if not skip_verify:
        verify(source, data_only=True)

    src_assets = source / "assets"
    dst_assets = dest / "assets"
    dst_assets.mkdir(parents=True, exist_ok=True)

    layout = json.loads((src_assets / "layout.json").read_text(encoding="utf-8"))
    manifest = json.loads((src_assets / "MANIFEST.json").read_text(encoding="utf-8"))
    wpath = src_assets / "weights.dq"

    # Tokenizer (optionally pruned with byte-level fallback)
    dst_tok = dst_assets / "tokenizer.json"
    if prune_vocab:
        kept_embed_ids = _prune_tokenizer(src_assets / "tokenizer.json", dst_tok)
    else:
        shutil.copyfile(src_assets / "tokenizer.json", dst_tok)
        kept_embed_ids = None

    new_layout: dict[str, dict[str, Any]] = {}
    weights_out = dst_assets / "weights.dq"
    offset_out = 0

    with weights_out.open("wb") as out_f:
        for k, s in layout.items():
            nk = _norm_key(k)
            mode = s["kind"]
            shape = tuple(s["shape"])
            offset = s["offset"]

            # 1. embed_tokens (optionally pruned and/or re-quantized to Q3)
            if nk == "language_model.embed_tokens.weight":
                nr, nc = shape
                src_g = s["group"]
                src_bits = int(mode[1:])
                src_stride = nc * src_bits // 8 + 4 * (nc // src_g)
                raw_src = np.memmap(wpath, mode="r", dtype=np.uint8, shape=(nr, src_stride), offset=offset)
                out_nr = len(kept_embed_ids) if kept_embed_ids is not None else nr
                if embed_bits == src_bits and src_g == 64 and not s["column_scale"]:
                    if kept_embed_ids is None:
                        data_bytes = raw_src.tobytes()
                        out_f.write(data_bytes)
                        nbytes = len(data_bytes)
                    else:
                        nbytes = 0
                        for i in range(0, out_nr, 8192):
                            chunk_bytes = np.ascontiguousarray(raw_src[kept_embed_ids[i : i + 8192]]).tobytes()
                            out_f.write(chunk_bytes)
                            nbytes += len(chunk_bytes)
                    new_layout[k] = {
                        "kind": f"Q{embed_bits}", "shape": [out_nr, nc], "group": 64,
                        "column_scale": False, "offset": offset_out, "bytes": nbytes,
                    }
                    offset_out += nbytes
                else:
                    nbytes = 0
                    for i in range(0, out_nr, 4096):
                        if kept_embed_ids is None:
                            sub = raw_src[i : i + 4096]
                        else:
                            sub = raw_src[kept_embed_ids[i : i + 4096]]
                        wf = _dequant_chunk(sub, None, src_bits, nc, src_g)
                        qbytes = _quantize_affine(wf, embed_bits, 64)
                        out_f.write(qbytes)
                        nbytes += len(qbytes)
                    new_layout[k] = {
                        "kind": f"Q{embed_bits}", "shape": [out_nr, nc], "group": 64,
                        "column_scale": False, "offset": offset_out, "bytes": nbytes,
                    }
                    offset_out += nbytes
                continue

            # 2. Quantizable linear layers (bake column_scale in -> column_scale=False!)
            spec = _quant_spec_for(profile, nk, mode, shape, k)
            if spec is not None:
                bits, gs = spec
                nr, nc = shape
                if mode.startswith("Q"):
                    src_g = s["group"]
                    src_bits = int(mode[1:])
                    if s["column_scale"]:
                        hs = 2 * nc
                        cols = np.memmap(wpath, mode="r", dtype="<f2", shape=(nc,), offset=offset).astype(np.float32)
                        inv_cols = (1.0 / cols).astype(np.float32)
                    else:
                        hs = 0
                        inv_cols = None
                    raw = np.memmap(
                        wpath, mode="r", dtype=np.uint8,
                        shape=(nr, nc * src_bits // 8 + 4 * (nc // src_g)), offset=offset + hs,
                    )
                    wf = _dequant_chunk(raw, inv_cols, src_bits, nc, src_g)
                else:
                    buf = np.memmap(wpath, mode="r", dtype="<u2", shape=shape, offset=offset)
                    wf = _bf16_to_f32(np.array(buf, copy=False))
                qbytes = _quantize_affine(wf, bits, gs)
                out_f.write(qbytes)
                nbytes = len(qbytes)
                new_layout[k] = {
                    "kind": f"Q{bits}", "shape": list(shape), "group": gs,
                    "column_scale": False, "offset": offset_out, "bytes": nbytes,
                }
                offset_out += nbytes
            else:
                # 3. Copy native BF16/F32 tensor bytes verbatim
                raw_bytes = np.memmap(wpath, mode="r", dtype=np.uint8, shape=(s["bytes"],), offset=offset).tobytes()
                out_f.write(raw_bytes)
                new_layout[k] = {
                    "kind": mode, "shape": list(shape), "group": 0,
                    "column_scale": False, "offset": offset_out, "bytes": len(raw_bytes),
                }
                offset_out += len(raw_bytes)

    layout_bytes = json.dumps(new_layout, separators=(",", ":")).encode("utf-8")
    (dst_assets / "layout.json").write_bytes(layout_bytes)

    src_fixture = source / "examples" / "palette.png"
    if src_fixture.is_file():
        (dest / "examples").mkdir(exist_ok=True)
        shutil.copyfile(src_fixture, dest / "examples" / "palette.png")

    w_bytes = weights_out.stat().st_size
    t_bytes = dst_tok.stat().st_size
    l_bytes = len(layout_bytes)
    mode_name = f"compact-{profile}-e{embed_bits}" + ("-pruned" if prune_vocab else "")
    manifest_out = dict(
        manifest,
        mode=mode_name,
        compact=True,
        vocab_pruned=prune_vocab,
        model_data_bytes=w_bytes + t_bytes + l_bytes,
    )
    manifest_bytes = json.dumps(manifest_out, separators=(",", ":")).encode("utf-8")
    (dst_assets / "MANIFEST.json").write_bytes(manifest_bytes)

    return {
        "model": "Doakes",
        "mode": mode_name,
        "dest": str(dest),
        "total_bytes": w_bytes + t_bytes + l_bytes + len(manifest_bytes),
        "weights_bytes": w_bytes,
        "tokenizer_bytes": t_bytes,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
