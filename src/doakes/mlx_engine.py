"""Native Apple Silicon MLX quantized engine for Doakes-0.8B."""
from __future__ import annotations

from io import BytesIO
import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image, UnidentifiedImageError

from .errors import DoakesError
from .protocol import MAX_PIXELS

_NS = "model.vlm_with_expert.vlm.model."
_FLOAT_SUFFIX = (
    "A_log", "dt_bias", "layernorm.weight", "q_norm.weight",
    "k_norm.weight", "language_model.norm.weight", "linear_attn.norm.weight",
)
_HEAD_PREFIX = ("model.pointer_head.", "model.step_expert.", "model.task_status_head.")
_GESTURES = (
    "move / release", "hold", "click", "double click",
    "right click", "scroll up", "scroll down",
)
_COLUMNS = ("normalized x", "normalized y", "left button", "right button", "scroll")
_STATUSES = ("in progress", "complete", "impossible")
_STATE_MEANS = np.array([650.0169387569567, 382.25309131441554], dtype=np.float32)
_STATE_STD = np.float32(296.3851072094528)
_TIME_MARKERS = tuple(
    (i, f"<{(i / 30.0):.2f} seconds>")
    for i in range(60)
    if 59 - i and (59 - i - 2) % 4 == 0
)


def _norm_key(k: str) -> str:
    return k.removeprefix(_NS) if k.startswith(_NS) else k.removeprefix("model.")


def _is_fp32(k: str) -> bool:
    return k.startswith(_HEAD_PREFIX) or k.endswith(_FLOAT_SUFFIX)


@mx.compile
def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


@mx.compile
def _swiglu(gate_up: mx.array) -> mx.array:
    half = gate_up.shape[-1] // 2
    g = gate_up[..., :half]
    u = gate_up[..., half:]
    return g * mx.sigmoid(g) * u


@mx.compile
def _gelu_tanh(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


@mx.compile
def _gelu_exact(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.erf(x * 0.7071067811865475))


@mx.compile
def _softplus(x: mx.array) -> mx.array:
    return mx.where(x > 20.0, x, mx.log1p(mx.exp(mx.minimum(x, 20.0))))


@mx.compile
def _rotate(x: mx.array, c: mx.array, s: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    first = x[..., :half]
    second = x[..., half:]
    return x * c + mx.concatenate((-second, first), axis=-1) * s


def _merge_order(t: np.ndarray, h: int, w: int) -> np.ndarray:
    return t.reshape(*t.shape[:-1], h // 2, 2, w // 2, 2).swapaxes(-3, -2).reshape(*t.shape[:-1], -1)


def _vision_tables(h: int, w: int):
    yy, xx = np.meshgrid(
        np.linspace(0.0, 47.0, h, dtype=np.float32),
        np.linspace(0.0, 47.0, w, dtype=np.float32),
        indexing="ij",
    )
    x, y = xx.ravel(), yy.ravel()
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, 47), np.minimum(y0 + 1, 47)
    dx, dy = x - x0, y - y0
    ids = _merge_order(np.stack((48 * y0 + x0, 48 * y0 + x1, 48 * y1 + x0, 48 * y1 + x1)), h, w)
    coeffs = _merge_order(
        np.stack(((1.0 - dy) * (1.0 - dx), (1.0 - dy) * dx, dy * (1.0 - dx), dy * dx)), h, w
    )
    coords = _merge_order(
        np.stack((np.repeat(np.arange(h), w), np.tile(np.arange(w), h))), h, w
    ).T
    inv = 1.0 / (10000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32.0))
    tbl = np.outer(np.arange(max(h, w), dtype=np.float32), inv)
    rot = tbl[coords].reshape(h * w, -1)
    emb = np.concatenate((rot, rot), axis=-1).astype(np.float32)
    return (
        mx.array(ids),
        mx.array(coeffs[..., None]),
        mx.array(np.cos(emb))[:, None],
        mx.array(np.sin(emb))[:, None],
    )


_TEXT_INV = 1.0 / (np.float32(1e7) ** (np.arange(0, 64, 2, dtype=np.float32) / 64.0))


def _text_tables(pos: np.ndarray, dtype: mx.Dtype):
    freq = pos.astype(np.float32)[..., None] * _TEXT_INV
    inter = freq[0].copy()
    inter[:, 1:33:3] = freq[1, :, 1:33:3]
    inter[:, 2:30:3] = freq[2, :, 2:30:3]
    f = np.concatenate((inter, inter), axis=-1)
    return mx.array(np.cos(f)).astype(dtype)[:, None], mx.array(np.sin(f)).astype(dtype)[:, None]


def _smart_shape(h: int, w: int) -> tuple[int, int]:
    hh, ww = round(h / 32) * 32, round(w / 32) * 32
    if hh * ww > 518400:
        beta = math.sqrt(h * w / 518400.0)
        hh, ww = math.floor(h / beta / 32) * 32, math.floor(w / beta / 32) * 32
    elif hh * ww < 65536:
        beta = math.sqrt(65536.0 / (h * w))
        hh, ww = math.ceil(h / beta / 32) * 32, math.ceil(w / beta / 32) * 32
    return hh, ww


def _under(xy: np.ndarray, grid: tuple[int, int], span: int) -> np.ndarray:
    h, w = grid
    dims = np.array([w, h], dtype=np.int64)
    ij = np.minimum(np.floor(np.clip(xy, 0.0, 1.0) * dims).astype(np.int64), dims - 1)
    return np.stack((np.zeros(len(xy), dtype=np.int64), ij[:, 1], ij[:, 0])) + span


def _decode_pil(raw: bytes) -> Image.Image:
    try:
        im = Image.open(BytesIO(raw), formats=("PNG", "JPEG"))
        if (
            not 224 <= min(im.size) <= max(im.size) <= 4096
            or im.width * im.height > MAX_PIXELS
        ):
            im.close()
            raise DoakesError("Screenshot dimensions must be 224–4096 px and at most 4,194,304 pixels.")
        if getattr(im, "n_frames", 1) != 1:
            im.close()
            raise DoakesError("Animated PNG is not supported.")
        rgb = im.convert("RGB")
        im.close()
        return rgb
    except DoakesError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError):
        raise DoakesError("Screenshot could not be decoded as a single PNG or JPEG.") from None


class _LazyEmbed:
    """Zero-RAM mmap lookup for quantized embed_tokens (decodes only requested rows)."""

    def __init__(self, path: Path, offset: int, nr: int, nc: int, g: int, bits: int = 4):
        self.nc = nc
        self.g = g
        self.bits = bits
        self.groups = nc // g
        stride = nc * bits // 8 + 4 * self.groups
        self.raw = np.memmap(path, mode="r", dtype=np.uint8, shape=(nr, stride), offset=offset)

    def lookup(self, ids: list[int] | np.ndarray, dtype: mx.Dtype) -> mx.array:
        rows = np.ascontiguousarray(self.raw[ids])
        hdr = np.ascontiguousarray(rows[:, : self.groups * 4]).view("<f2").reshape(len(ids), self.groups, 2)
        scales = mx.array(hdr[:, :, 0]).astype(mx.float32)
        biases = mx.array(hdr[:, :, 1]).astype(mx.float32)
        q_u32 = mx.array(np.ascontiguousarray(rows[:, self.groups * 4 :]).view("<u4"))
        return mx.dequantize(q_u32, scales, biases, group_size=self.g, bits=self.bits, dtype=mx.float32).astype(dtype)


class MLXEngine:
    """Apple Silicon Metal GPU engine executing Doakes-0.8B weights directly without dequantizing."""

    def __init__(self, assets: Path, meta: dict[str, Any], *, dtype: mx.Dtype = mx.bfloat16):
        from tokenizers import Tokenizer

        self.assets = Path(assets)
        self.meta = meta
        self.dtype = dtype
        self.grid: dict[tuple[int, int], tuple[mx.array, mx.array, mx.array, mx.array]] = {}

        self.tokenizer = Tokenizer.from_file(str(self.assets / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

        self.w: dict[str, mx.array] = {}
        self.qw: dict[str, tuple[mx.array, mx.array, mx.array, mx.array | None, int, int]] = {}
        self.embed: _LazyEmbed | None = None
        self._compact_embed_q = None

        compact_weights = self.assets / "weights.mlx.safetensors"
        compact_layout = self.assets / "layout.mlx.json"
        if compact_weights.is_file() and compact_layout.is_file():
            self._load_compact(compact_weights, compact_layout)
        else:
            self._load_dq()

        self._precompute_fast_weights()

    def _load_dq(self) -> None:
        layout = json.loads((self.assets / "layout.json").read_text(encoding="utf-8"))
        wpath = self.assets / "weights.dq"
        for k, s in layout.items():
            nk = _norm_key(k)
            mode = s["kind"]
            shape = tuple(s["shape"])
            offset = s["offset"]
            if mode.startswith("Q"):
                nr, nc = shape
                g = s["group"]
                bits = int(mode[1:])
                if nk == "language_model.embed_tokens.weight":
                    self.embed = _LazyEmbed(wpath, offset, nr, nc, g, bits)
                    continue
                if s["column_scale"]:
                    hs = 2 * nc
                    cols = np.memmap(wpath, mode="r", dtype="<f2", shape=(nc,), offset=offset).astype(np.float32)
                    inv_cols = mx.array(1.0 / cols).astype(self.dtype)
                else:
                    hs = 0
                    inv_cols = None
                groups = nc // g
                raw = np.memmap(
                    wpath, mode="r", dtype=np.uint8,
                    shape=(nr, nc * bits // 8 + 4 * groups), offset=offset + hs,
                )
                hdr = np.ascontiguousarray(raw[:, : groups * 4]).view("<f2").reshape(nr, groups, 2)
                scales = mx.array(hdr[:, :, 0]).astype(self.dtype)
                biases = mx.array(hdr[:, :, 1]).astype(self.dtype)
                q_u32 = mx.array(np.ascontiguousarray(raw[:, groups * 4 :]).view("<u4"))
                self.qw[nk] = (q_u32, scales, biases, inv_cols, g, bits)
            else:
                if mode == "BF16":
                    buf = np.memmap(wpath, mode="r", dtype="<u2", shape=shape, offset=offset)
                    v = mx.array(np.array(buf, copy=True)).view(mx.bfloat16)
                else:
                    buf = np.memmap(wpath, mode="r", dtype="<f4", shape=shape, offset=offset)
                    v = mx.array(np.array(buf, copy=True))
                target_dtype = mx.float32 if _is_fp32(k) else self.dtype
                if v.dtype != target_dtype:
                    v = v.astype(target_dtype)
                if k.endswith("visual.patch_embed.proj.weight"):
                    v = v.reshape(v.shape[0], -1)
                self.w[nk] = v

    def _load_compact(self, weights_path: Path, layout_path: Path) -> None:
        meta_q = json.loads(layout_path.read_text(encoding="utf-8"))
        tensors = mx.load(str(weights_path))
        for nk, spec in meta_q["quantized"].items():
            q = tensors[nk + ".q"]
            sc = tensors[nk + ".s"].astype(self.dtype)
            bi = tensors[nk + ".b"].astype(self.dtype)
            inv_c = tensors.get(nk + ".ic")
            if inv_c is not None:
                inv_c = inv_c.astype(self.dtype)
            self.qw[nk] = (q, sc, bi, inv_c, spec["group"], spec["bits"])
        for nk in meta_q["dense"]:
            v = tensors[nk]
            if nk.endswith("visual.patch_embed.proj.weight") and v.ndim > 2:
                v = v.reshape(v.shape[0], -1)
            self.w[nk] = v
        em = meta_q.get("embed")
        if em:
            nr, nc = em["shape"]
            self.embed = _LazyEmbed(self.assets / "embed.q", 0, nr, nc, em["group"], em["bits"])

    def _precompute_fast_weights(self) -> None:
        self.rms_w: dict[str, mx.array] = {}
        self.neg_exp_a: dict[str, mx.array] = {}
        self.conv_w: dict[str, mx.array] = {}
        for k, v in self.w.items():
            if k.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight", "language_model.norm.weight")):
                self.rms_w[k] = (1.0 + v.astype(mx.float32)).astype(self.dtype)
            elif k.endswith("A_log"):
                self.neg_exp_a[k] = -mx.exp(v.astype(mx.float32))
            elif k.endswith("conv1d.weight"):
                self.conv_w[k] = v[:, 0, :].astype(self.dtype)

        # Fuse MLP gate_proj + up_proj when they share identical quant spec & no column_scale difference
        self._fused_mlp: set[int] = set()
        for idx in range(24):
            gk = f"language_model.layers.{idx}.mlp.gate_proj.weight"
            uk = f"language_model.layers.{idx}.mlp.up_proj.weight"
            if gk in self.qw and uk in self.qw:
                gq, gs, gb, gic, gg, gbits = self.qw[gk]
                uq, us, ub, uic, ug, ubits = self.qw[uk]
                if gg == ug and gbits == ubits and gic is None and uic is None:
                    self.qw[f"language_model.layers.{idx}.mlp.gate_up_proj.weight"] = (
                        mx.concatenate((gq, uq), axis=0),
                        mx.concatenate((gs, us), axis=0),
                        mx.concatenate((gb, ub), axis=0),
                        None,
                        gg,
                        gbits,
                    )
                    del self.qw[gk]
                    del self.qw[uk]
                    self._fused_mlp.add(idx)

        # Pre-cache special vision boundary tokens and all 14 time-marker token embeddings
        vstart_id = self.tokenizer.token_to_id("<|vision_start|>")
        vend_id = self.tokenizer.token_to_id("<|vision_end|>")
        self._tok_vstart = self._embed_lookup([248053 if vstart_id is None else vstart_id])
        self._tok_vend = self._embed_lookup([248054 if vend_id is None else vend_id])
        self._time_embs: dict[int, mx.array] = {
            i: self._embed_lookup(self.tokenizer.encode(label, add_special_tokens=False).ids)
            for i, label in _TIME_MARKERS
        }

        eval_list: list[mx.array] = (
            list(self.w.values())
            + list(self.rms_w.values())
            + list(self.neg_exp_a.values())
            + list(self.conv_w.values())
            + [self._tok_vstart, self._tok_vend]
            + list(self._time_embs.values())
        )
        for q, sc, bi, inv_c, _, _ in self.qw.values():
            eval_list.extend((q, sc, bi))
            if inv_c is not None:
                eval_list.append(inv_c)
        mx.eval(*eval_list)

    def _embed_lookup(self, ids: list[int]) -> mx.array:
        return self.embed.lookup(ids, self.dtype)

    def _lin(self, x: mx.array, key: str) -> mx.array:
        wk = key + ".weight"
        qentry = self.qw.get(wk)
        if qentry is not None:
            q_u32, scales, biases, inv_cols, g, bits = qentry
            inp = x * inv_cols if inv_cols is not None else x
            y = mx.quantized_matmul(inp, q_u32, scales, biases, transpose=True, group_size=g, bits=bits)
        else:
            y = x @ self.w[wk].T
        bias = self.w.get(key + ".bias")
        return y + bias if bias is not None else y

    def _norm(self, x: mx.array, key: str) -> mx.array:
        return mx.fast.layer_norm(x, self.w[key + ".weight"], self.w.get(key + ".bias"), 1e-6)

    def _rms(self, x: mx.array, key: str) -> mx.array:
        return mx.fast.rms_norm(x, self.rms_w[key], 1e-6)

    def _prep_vision_patches(self, frames_np: np.ndarray) -> tuple[mx.array, mx.array, mx.array, int]:
        h, w = frames_np.shape[1] // 16, frames_np.shape[2] // 16
        grid = self.grid.get((h, w))
        if grid is None:
            grid = _vision_tables(h, w)
            self.grid[(h, w)] = grid
        ids, coeff, cos, sin = grid
        t = mx.array(frames_np, dtype=mx.float32) * (2.0 / 255.0) - 1.0
        t = t.transpose(0, 3, 1, 2).reshape(2, 3, h // 2, 2, 16, w // 2, 2, 16)
        flat = t.transpose(2, 5, 3, 6, 1, 0, 4, 7).reshape(h * w, -1).astype(self.dtype)
        x = self._lin(flat, "visual.patch_embed.proj")
        table = self.w["visual.pos_embed.weight"]
        x = x + mx.sum(table[ids] * coeff.astype(table.dtype), axis=0)
        return x, cos, sin, h * w

    def _vision_pair(self, main_frames: np.ndarray, crop_frames: np.ndarray) -> tuple[mx.array, mx.array]:
        """Run both main and crop images through all 12 ViT blocks + merger in a single batched pass,
        reading vision weights once while keeping SDPA independent per image."""
        x0, cos0, sin0, n0 = self._prep_vision_patches(main_frames)
        x1, cos1, sin1, n1 = self._prep_vision_patches(crop_frames)
        x = mx.concatenate((x0, x1), axis=0)
        cos = mx.concatenate((cos0, cos1), axis=0)
        sin = mx.concatenate((sin0, sin1), axis=0)

        scale = 64.0 ** -0.5
        for layer in range(12):
            p = f"visual.blocks.{layer}."
            z = self._norm(x, p + "norm1")
            qkv = self._lin(z, p + "attn.qkv").reshape(-1, 3, 12, 64)
            q = _rotate(qkv[:, 0].astype(mx.float32), cos, sin).astype(self.dtype)
            k = _rotate(qkv[:, 1].astype(mx.float32), cos, sin).astype(self.dtype)
            v = qkv[:, 2]
            # Separate SDPA per image to keep O(n0^2 + n1^2) without cross-image attention
            y0 = mx.fast.scaled_dot_product_attention(
                q[:n0].transpose(1, 0, 2)[None],
                k[:n0].transpose(1, 0, 2)[None],
                v[:n0].transpose(1, 0, 2)[None],
                scale=scale,
            )[0].transpose(1, 0, 2)
            y1 = mx.fast.scaled_dot_product_attention(
                q[n0:].transpose(1, 0, 2)[None],
                k[n0:].transpose(1, 0, 2)[None],
                v[n0:].transpose(1, 0, 2)[None],
                scale=scale,
            )[0].transpose(1, 0, 2)
            y = mx.concatenate((y0, y1), axis=0).reshape(-1, 768)
            x = x + self._lin(y, p + "attn.proj")
            z = self._lin(self._norm(x, p + "norm2"), p + "mlp.linear_fc1")
            x = x + self._lin(_gelu_tanh(z), p + "mlp.linear_fc2")

        merged = self._norm(x, "visual.merger.norm").reshape(-1, 3072)
        out = self._lin(_gelu_exact(self._lin(merged, "visual.merger.linear_fc1")), "visual.merger.linear_fc2")
        m0 = n0 // 4
        return out[:m0], out[m0:]

    def _linear_attention(self, x: mx.array, p: str) -> mx.array:
        L = x.shape[0]
        raw = self._lin(x, p + "in_proj_qkv")
        cw = self.conv_w[p + "conv1d.weight"]
        padded = mx.concatenate((mx.zeros((3, raw.shape[1]), dtype=raw.dtype), raw), axis=0)
        mixed = (
            padded[0:L] * cw[:, 0]
            + padded[1 : L + 1] * cw[:, 1]
            + padded[2 : L + 2] * cw[:, 2]
            + padded[3 : L + 3] * cw[:, 3]
        )
        qkv = _silu(mixed).reshape(L, 3, 16, 128)
        q = qkv[:, 0].astype(mx.float32)
        k = qkv[:, 1].astype(mx.float32)
        v = qkv[:, 2].astype(mx.float32)
        q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (128.0 ** -0.5)
        k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)

        beta = mx.sigmoid(self._lin(x, p + "in_proj_b").astype(mx.float32))
        dt = _softplus(self._lin(x, p + "in_proj_a").astype(mx.float32) + self.w[p + "dt_bias"])
        gamma = mx.exp(self.neg_exp_a[p + "A_log"] * dt)

        out, _ = mx.fast.gated_delta_update(q[None], k[None], v[None], gamma[None], beta[None])
        out = out[0].astype(self.dtype)
        normed = mx.fast.rms_norm(out, self.w[p + "norm.weight"].astype(self.dtype), 1e-6).astype(mx.float32)
        gate = self._lin(x, p + "in_proj_z").reshape(L, 16, 128).astype(mx.float32)
        y = (normed * _silu(gate)).astype(self.dtype)
        return self._lin(y.reshape(L, -1), p + "out_proj")

    def _attention(self, x: mx.array, p: str, c: mx.array, s: mx.array) -> mx.array:
        L = x.shape[0]
        qg = self._lin(x, p + "q_proj").reshape(L, 8, 512)
        q, gate = qg[..., :256], qg[..., 256:]
        k = self._lin(x, p + "k_proj").reshape(L, 2, 256)
        v = self._lin(x, p + "v_proj").reshape(L, 2, 256)

        qn = self._rms(q, p + "q_norm.weight")
        kn = self._rms(k, p + "k_norm.weight")
        q = mx.concatenate((_rotate(qn[..., :64], c, s), qn[..., 64:]), axis=-1)
        k = mx.concatenate((_rotate(kn[..., :64], c, s), kn[..., 64:]), axis=-1)

        y = mx.fast.scaled_dot_product_attention(
            q.transpose(1, 0, 2)[None],
            k.transpose(1, 0, 2)[None],
            v.transpose(1, 0, 2)[None],
            scale=256.0 ** -0.5,
            mask="causal",
        )
        return self._lin((y[0].transpose(1, 0, 2) * mx.sigmoid(gate)).reshape(L, -1), p + "o_proj")

    def _language(self, x: mx.array, pos: np.ndarray) -> mx.array:
        c, s = _text_tables(pos, self.dtype)
        for idx in range(24):
            p = f"language_model.layers.{idx}."
            z = self._rms(x, p + "input_layernorm.weight")
            if idx % 4 == 3:
                y = self._attention(z, p + "self_attn.", c, s)
            else:
                y = self._linear_attention(z, p + "linear_attn.")
            x = x + y
            z = self._rms(x, p + "post_attention_layernorm.weight")
            if idx in self._fused_mlp:
                m = _swiglu(self._lin(z, p + "mlp.gate_up_proj"))
            else:
                m = _silu(self._lin(z, p + "mlp.gate_proj")) * self._lin(z, p + "mlp.up_proj")
            x = x + self._lin(m, p + "mlp.down_proj")
        return self._rms(x, "language_model.norm.weight").astype(mx.float32)

    def _heads(self, x: mx.array, images: list[tuple[slice, np.ndarray, np.ndarray]], prompt_len: int, held: bool, wh: np.ndarray) -> dict[str, Any]:
        status = mx.softmax(self._lin(x[-4:-2].reshape(-1), "task_status_head.projection"), axis=-1)
        vector = x[-2:].reshape(-1)
        logits = self._lin(vector, "step_expert.projection")
        query = self._lin(mx.fast.layer_norm(vector, None, None, 1e-5), "pointer_head.query")
        prompt = self._lin(mx.fast.layer_norm(x[:prompt_len], None, None, 1e-5), "pointer_head.prompt_query")
        img = mx.concatenate([x[sl] for sl, _, _ in images], axis=0)
        xy_np = np.concatenate([coords for _, coords, _ in images], axis=0).astype(np.float32)
        size_np = np.concatenate([sizes for _, _, sizes in images], axis=0).astype(np.float32)
        xy = mx.array(xy_np)
        key = self._lin(mx.concatenate((mx.fast.layer_norm(img, None, None, 1e-5), xy), axis=-1), "pointer_head.key")
        q_all = mx.concatenate((query[None], prompt), axis=0)
        scores_mx = mx.logsumexp((q_all @ key.T) / 16.0, axis=0)
        mx.eval(status, logits, scores_mx)

        scores = np.array(scores_mx, dtype=np.float32)
        logits_np = np.array(logits, dtype=np.float32)
        status_np = np.array(status, dtype=np.float32)

        nf = len(images[0][1])
        fullbest = int(np.argmax(scores[:nf]))
        centre = xy_np[fullbest]
        lo = (xy_np[nf:] - size_np[nf:] * 0.5).min(axis=0)
        hi = (xy_np[nf:] + size_np[nf:] * 0.5).max(axis=0)
        near = (np.abs(xy_np - centre) <= 1.5 * size_np[fullbest]).all(axis=-1)
        cropped = np.arange(len(xy_np)) >= nf
        mask = (near & cropped) if ((centre >= lo) & (centre < hi)).all() and (cropped & near).any() else ~cropped
        best = int(np.argmax(np.where(mask, scores, -np.inf)))
        local = (np.abs(xy_np - xy_np[best]) <= 1.5 * size_np[best]).all(axis=-1) & (size_np == size_np[best]).all(axis=-1)
        m_scores = np.where(mask & local, scores, -np.inf)
        m_scores -= np.max(m_scores)
        prob = np.exp(m_scores)
        prob /= np.sum(prob)
        point = np.clip((prob[:, None] * xy_np).sum(axis=0), 0.0, 1.0)

        raw_gesture = int(np.argmax(logits_np))
        if held:
            logits_np = logits_np.copy()
            logits_np[4:] = -np.inf
        gesture = int(np.argmax(logits_np))

        controls = np.zeros((4, 5), dtype=np.float32)
        controls[:, :2] = point
        if gesture == 1:
            controls[:, 2] = 1.0
        elif gesture == 3:
            controls[[0, 2], 2] = 1.0
        elif gesture == 2 or (gesture == 0 and held):
            controls[0, 2] = 1.0
        elif gesture == 4:
            controls[0, 3] = 1.0
        elif gesture >= 5:
            controls[0, 4] = 1.0 if gesture == 5 else -1.0

        return {
            "pointer_xy": point.tolist(),
            "task_status": status_np.tolist(),
            "gesture": gesture,
            "raw_gesture": raw_gesture,
            "actions": controls.tolist(),
            "size": wh.tolist(),
            "profile": self.meta["mode"],
            "model_data_bytes": self.meta["model_data_bytes"],
            "manifest_sha256": self.meta["manifest_sha256"],
            "gesture_names": list(_GESTURES),
            "columns": list(_COLUMNS),
            "status_labels": list(_STATUSES),
        }

    def predict(
        self,
        image: bytes,
        task: str,
        cursor: tuple[float, float],
        *,
        previous: bytes | None = None,
        left_held: bool = False,
    ) -> dict[str, Any]:
        now_im = _decode_pil(image)
        W, H = now_im.size
        if previous is None:
            old_im = now_im
        else:
            old_im = _decode_pil(previous)
            if old_im.size != (W, H):
                raise DoakesError("Previous frame must have the same dimensions.")

        wh = np.array([W, H], dtype=np.float32)
        cx, cy = float(cursor[0]), float(cursor[1])
        x0 = max(0, min(int(round(cx * W)) - 112, W - 224))
        y0 = max(0, min(int(round(cy * H)) - 112, H - 224))

        crop_im = now_im.crop((x0, y0, x0 + 224, y0 + 224)).resize((672, 672), Image.Resampling.BILINEAR)
        crop_arr = np.asarray(crop_im, dtype=np.uint8)
        crop_frames = np.stack((crop_arr, crop_arr), axis=0)

        fh, fw = _smart_shape(H, W)
        if (fw, fh) != (W, H):
            now_rs = np.asarray(now_im.resize((fw, fh), Image.Resampling.BILINEAR), dtype=np.uint8)
            old_rs = now_rs if previous is None else np.asarray(old_im.resize((fw, fh), Image.Resampling.BILINEAR), dtype=np.uint8)
        else:
            now_rs = np.asarray(now_im, dtype=np.uint8)
            old_rs = now_rs if previous is None else np.asarray(old_im, dtype=np.uint8)
        main_frames = np.stack((old_rs, now_rs), axis=0)
        main_grid = (fh // 32, fw // 32)

        # Single batched vision pass for both main & crop frames
        main_enc, crop_enc = self._vision_pair(main_frames, crop_frames)

        proj_row = np.zeros((1, 5), dtype=np.float32)
        proj_row[0, :2] = (np.array([cx, cy], dtype=np.float32) * wh - _STATE_MEANS) / _STATE_STD
        proj_row[0, 2] = 1.0 if left_held else -1.0
        proj_row[0, 3:] = -1.0
        projected_1 = self._lin(mx.array(proj_row, dtype=self.dtype), "state_proj")
        cursor_xy = np.array([[cx, cy]], dtype=np.float32)

        prompt_str = f"Device: pc. Screen: {W}x{H}. Task: {task}\n"
        prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False).ids

        values: list[mx.array] = []
        positions: list[np.ndarray] = []
        images: list[tuple[slice, np.ndarray, np.ndarray]] = []
        pos = 0
        length = 0

        def sequential(t: mx.array):
            nonlocal pos, length
            n = t.shape[0]
            values.append(t)
            positions.append(np.broadcast_to(np.arange(pos, pos + n, dtype=np.int64), (3, n)).copy())
            pos += n
            length += n

        def add_visual(enc: mx.array, grid: tuple[int, int], box: np.ndarray, main: int | None = None) -> int:
            nonlocal pos, length
            sequential(self._tok_vstart)
            start = pos
            gh, gw = grid
            yy, xx = np.meshgrid(np.arange(gh, dtype=np.int64), np.arange(gw, dtype=np.int64), indexing="ij")
            size = box[2:] / np.array([gw, gh], dtype=np.float32)
            coords = np.stack((xx.ravel(), yy.ravel()), axis=-1).astype(np.float32)
            xy = box[:2] + (coords + 0.5) * size
            images.append((slice(length, length + gh * gw), xy, np.broadcast_to(size, (gh * gw, 2)).copy()))
            if main is None:
                positions.append(
                    np.stack((np.zeros(gh * gw, dtype=np.int64), yy.ravel(), xx.ravel())) + start
                )
                values.append(enc)
                length += enc.shape[0]
            else:
                values.append(enc)
                positions.append(_under(xy, main_grid, main))
                length += enc.shape[0]
            pos += max(gh, gw)
            sequential(self._tok_vend)
            return start

        sequential(self._embed_lookup(prompt_ids))
        span = add_visual(main_enc, main_grid, np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32))
        add_visual(
            crop_enc,
            (21, 21),
            np.array([x0 / W, y0 / H, 224.0 / W, 224.0 / H], dtype=np.float32),
            span,
        )

        cursor_pos = _under(cursor_xy, main_grid, span)
        for i in range(60):
            tm = self._time_embs.get(i)
            if tm is not None:
                sequential(tm)
            values.append(projected_1)
            positions.append(cursor_pos)
            length += 1

        sequential(self.w["head_tokens.weight"])

        x = mx.concatenate(values, axis=0)
        pos_arr = np.concatenate(positions, axis=1)
        hidden = self._language(x, pos_arr)
        return self._heads(hidden, images, len(prompt_ids), left_held, wh)
