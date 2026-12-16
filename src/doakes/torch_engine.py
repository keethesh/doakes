"""Cross-platform fast PyTorch engine for Doakes-0.8B (Linux/Windows/macOS CPU, CUDA, MPS)."""
from __future__ import annotations

from io import BytesIO
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torch.nn import functional as F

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
_TEXT_INV = 1.0 / (np.float32(1e7) ** (np.arange(0, 64, 2, dtype=np.float32) / 64.0))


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
    if bits == 3:
        x = v.reshape(v.shape[0], -1, 3)
        y = np.empty((*x.shape[:2], 8), dtype=np.uint8)
        b0, b1, b2 = x[:, :, 0], x[:, :, 1], x[:, :, 2]
        y[:, :, 0] = b0 & 7
        y[:, :, 1] = (b0 >> 3) & 7
        y[:, :, 2] = (b0 >> 6) | ((b1 & 1) << 2)
        y[:, :, 3] = (b1 >> 1) & 7
        y[:, :, 4] = (b1 >> 4) & 7
        y[:, :, 5] = (b1 >> 7) | ((b2 & 3) << 1)
        y[:, :, 6] = (b2 >> 2) & 7
        y[:, :, 7] = b2 >> 5
        return y.reshape(v.shape[0], -1)
    if bits == 2:
        return np.stack((v & 3, (v >> 2) & 3, (v >> 4) & 3, v >> 6), axis=-1).reshape(v.shape[0], -1)
    raise DoakesError(f"Unsupported bit-width: {bits}")


def _dequant_rows(raw: np.ndarray, inv_cols: np.ndarray | None, bits: int, nc: int, g: int) -> np.ndarray:
    r = raw.shape[0]
    groups = nc // g
    hdr = np.ascontiguousarray(raw[:, : groups * 4]).view("<f2").reshape(r, groups, 2).astype(np.float32)
    q = _bits_unpack(raw[:, groups * 4 :], bits).reshape(r, groups, g)
    out = (q * hdr[:, :, 0:1] + hdr[:, :, 1:2]).reshape(r, nc)
    if inv_cols is not None:
        out *= inv_cols[None, :]
    return out


def _rotate(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return x * c + torch.cat((-second, first), dim=-1) * s


def _rms(x: torch.Tensor, w_plus_1: torch.Tensor) -> torch.Tensor:
    t = x.float()
    return (t * torch.rsqrt((t * t).mean(-1, keepdim=True) + 1e-6) * w_plus_1).to(x.dtype)


def _delta(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_decay: torch.Tensor, beta: torch.Tensor, block: int = 64) -> torch.Tensor:
    n, h, d = q.shape
    pad = (-n) % block

    def unit(x: torch.Tensor) -> torch.Tensor:
        a = x.float()
        return a * torch.rsqrt((a * a).sum(-1, keepdim=True) + 1e-6)

    def layout(x: torch.Tensor) -> torch.Tensor:
        return F.pad(x.transpose(0, 1), (0, 0, 0, pad)).reshape(h, -1, block, x.shape[-1])

    Q, K, V = layout(unit(q) * (d ** -0.5)), layout(unit(k)), layout(v.float())
    B = layout(beta[..., None])
    G = layout(log_decay[..., None]).cumsum(-2)
    decay = (G - G.transpose(-2, -1)).tril().exp().tril()
    A = G.exp()
    T = K.transpose(-2, -1)
    lower = ((K @ T) * decay * B).tril(-1)
    local = (Q @ T) * decay
    kfinal = T * decay[..., -1:, :]
    state = q.new_zeros((h, d, d), dtype=torch.float32)
    out = []
    if q.device.type == "mps":
        # PyTorch MPS solve_triangular can produce NaN; run the tiny (16, 64, 64) triangular solve on CPU.
        lower_cpu = lower.cpu()
        for i in range(Q.shape[1]):
            Ai = A[:, i]
            base = (V[:, i] - Ai * (K[:, i] @ state)) * B[:, i]
            residual = torch.linalg.solve_triangular(lower_cpu[:, i], base.cpu(), upper=False, unitriangular=True).to(q.device)
            y = Ai * (Q[:, i] @ state) + local[:, i] @ residual
            state = Ai[:, -1:] * state + kfinal[:, i] @ residual
            out.append(y)
    else:
        for i in range(Q.shape[1]):
            Ai = A[:, i]
            base = (V[:, i] - Ai * (K[:, i] @ state)) * B[:, i]
            residual = torch.linalg.solve_triangular(lower[:, i], base, upper=False, unitriangular=True)
            y = Ai * (Q[:, i] @ state) + local[:, i] @ residual
            state = Ai[:, -1:] * state + kfinal[:, i] @ residual
            out.append(y)
    return torch.cat(out, dim=1).transpose(0, 1)[:n]


def _merge_order(t: np.ndarray, h: int, w: int) -> np.ndarray:
    return t.reshape(*t.shape[:-1], h // 2, 2, w // 2, 2).swapaxes(-3, -2).reshape(*t.shape[:-1], -1)


def _vision_tables(h: int, w: int, device: torch.device):
    yy, xx = np.meshgrid(
        np.linspace(0.0, 47.0, h, dtype=np.float32),
        np.linspace(0.0, 47.0, w, dtype=np.float32),
        indexing="ij",
    )
    x, y = xx.ravel(), yy.ravel()
    x0, y0 = x.astype(np.int64), y.astype(np.int64)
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
        torch.from_numpy(np.ascontiguousarray(ids)).to(device),
        torch.from_numpy(np.ascontiguousarray(coeffs[..., None].astype(np.float32))).to(device),
        torch.from_numpy(np.cos(emb))[:, None].to(device),
        torch.from_numpy(np.sin(emb))[:, None].to(device),
    )


def _text_tables(pos: np.ndarray, dtype: torch.dtype, device: torch.device):
    freq = pos.astype(np.float32)[..., None] * _TEXT_INV
    inter = freq[0].copy()
    inter[:, 1:33:3] = freq[1, :, 1:33:3]
    inter[:, 2:30:3] = freq[2, :, 2:30:3]
    f = np.concatenate((inter, inter), axis=-1)
    return (
        torch.from_numpy(np.cos(f)).to(device=device, dtype=dtype)[:, None],
        torch.from_numpy(np.sin(f)).to(device=device, dtype=dtype)[:, None],
    )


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


class _LazyEmbedTorch:
    """Zero-RAM mmap lookup for quantized embed_tokens (decodes only requested rows)."""

    def __init__(self, path: Path, offset: int, nr: int, nc: int, g: int, bits: int = 4):
        self.nc = nc
        self.g = g
        self.bits = bits
        stride = nc * bits // 8 + 4 * (nc // g)
        self.raw = np.memmap(path, mode="r", dtype=np.uint8, shape=(nr, stride), offset=offset)

    def lookup(self, ids: list[int], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        arr = _dequant_rows(self.raw[ids], None, self.bits, self.nc, self.g)
        return torch.from_numpy(arr).to(device=device, dtype=dtype)


class _StreamingWeight:
    """Keeps quantized linear weights in mmap (~430 MB total) and dequantizes on-the-fly per call."""

    def __init__(self, raw: np.ndarray, inv_cols: np.ndarray | None, bits: int, nc: int, g: int):
        self.raw = raw
        self.inv_cols = inv_cols
        self.bits = bits
        self.nc = nc
        self.g = g

    def materialize(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        arr = _dequant_rows(self.raw, self.inv_cols, self.bits, self.nc, self.g)
        return torch.from_numpy(arr).to(device=device, dtype=dtype)


def _auto_device_and_dtype(device_arg: str = "auto") -> tuple[torch.device, torch.dtype]:
    if device_arg == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return dev, dt
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps"), torch.bfloat16
        return torch.device("cpu"), torch.float32
    dev = torch.device(device_arg)
    if dev.type == "cuda":
        return dev, (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    if dev.type == "mps":
        return dev, torch.bfloat16
    return dev, torch.float32


class FastTorchEngine:
    """Universal PyTorch engine with lazy mmap embeddings, fast depthwise conv, batched vision,
    optimal CPU FP32 / GPU BF16 execution, and optional low-RAM streaming weight mode."""

    def __init__(
        self,
        assets: Path,
        meta: dict[str, Any],
        *,
        device: str = "auto",
        low_mem: bool = False,
    ):
        from tokenizers import Tokenizer

        self.assets = Path(assets)
        self.meta = meta
        self.device, self.dtype = _auto_device_and_dtype(device)
        self.low_mem = low_mem
        self.grid: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        self.tokenizer = Tokenizer.from_file(str(self.assets / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

        self.w: dict[str, torch.Tensor] = {}
        self.sw: dict[str, _StreamingWeight] = {}
        self.embed: _LazyEmbedTorch | None = None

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
                    self.embed = _LazyEmbedTorch(wpath, offset, nr, nc, g, bits)
                    continue
                if s["column_scale"]:
                    hs = 2 * nc
                    cols = np.memmap(wpath, mode="r", dtype="<f2", shape=(nc,), offset=offset).astype(np.float32)
                    inv_cols = (1.0 / cols).astype(np.float32)
                else:
                    hs = 0
                    inv_cols = None
                raw = np.memmap(
                    wpath, mode="r", dtype=np.uint8,
                    shape=(nr, nc * bits // 8 + 4 * (nc // g)), offset=offset + hs,
                )
                if self.low_mem:
                    self.sw[nk] = _StreamingWeight(raw, inv_cols, bits, nc, g)
                else:
                    target_dt = torch.float32 if _is_fp32(k) else self.dtype
                    val = torch.empty(shape, dtype=target_dt)
                    for i in range(0, nr, 640):
                        f = _dequant_rows(raw[i : i + 640], inv_cols, bits, nc, g)
                        val[i : i + len(f)] = torch.from_numpy(f)
                    self.w[nk] = val.to(self.device)
            else:
                if mode == "BF16":
                    buf = np.memmap(wpath, mode="r", dtype="<u2", shape=shape, offset=offset)
                    v = torch.from_numpy(np.array(buf, copy=True)).view(torch.bfloat16)
                else:
                    buf = np.memmap(wpath, mode="r", dtype="<f4", shape=shape, offset=offset)
                    v = torch.from_numpy(np.array(buf, copy=True))
                target_dt = torch.float32 if _is_fp32(k) else self.dtype
                v = v.to(device=self.device, dtype=target_dt)
                if nk == "visual.patch_embed.proj.weight" and v.ndim > 2:
                    v = v.flatten(1)
                self.w[nk] = v

    def _precompute_fast_weights(self) -> None:
        self.rms_w: dict[str, torch.Tensor] = {}
        self.neg_exp_a: dict[str, torch.Tensor] = {}
        self.conv_w: dict[str, torch.Tensor] = {}
        for k, v in self.w.items():
            if k.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight", "language_model.norm.weight")):
                self.rms_w[k] = (1.0 + v.float()).to(self.device)
            elif k.endswith("A_log"):
                self.neg_exp_a[k] = (-v.float().exp()).to(self.device)
            elif k.endswith("conv1d.weight"):
                # Shape (6144, 1, 4) -> (4, 6144) contiguous for fast shifted slice-mul!
                self.conv_w[k] = v[:, 0, :].T.contiguous().to(device=self.device, dtype=self.dtype)

        # Fuse gate_proj + up_proj when both are materialized in memory
        self._fused_mlp: set[int] = set()
        for idx in range(24):
            gk = f"language_model.layers.{idx}.mlp.gate_proj.weight"
            uk = f"language_model.layers.{idx}.mlp.up_proj.weight"
            if gk in self.w and uk in self.w:
                self.w[f"language_model.layers.{idx}.mlp.gate_up_proj.weight"] = torch.cat(
                    (self.w.pop(gk), self.w.pop(uk)), dim=0
                )
                self._fused_mlp.add(idx)

        vstart_id = self.tokenizer.token_to_id("<|vision_start|>")
        vend_id = self.tokenizer.token_to_id("<|vision_end|>")
        self._tok_vstart = self.embed.lookup([248053 if vstart_id is None else vstart_id], self.dtype, self.device)
        self._tok_vend = self.embed.lookup([248054 if vend_id is None else vend_id], self.dtype, self.device)
        self._time_embs: dict[int, torch.Tensor] = {
            i: self.embed.lookup(self.tokenizer.encode(label, add_special_tokens=False).ids, self.dtype, self.device)
            for i, label in _TIME_MARKERS
        }

    def _lin(self, x: torch.Tensor, key: str) -> torch.Tensor:
        wk = key + ".weight"
        w = self.w.get(wk)
        if w is None:
            w = self.sw[wk].materialize(x.dtype, self.device)
        return F.linear(x, w, self.w.get(key + ".bias"))

    def _norm(self, x: torch.Tensor, key: str) -> torch.Tensor:
        return F.layer_norm(x, (x.shape[-1],), self.w[key + ".weight"], self.w.get(key + ".bias"), 1e-6)

    def _prep_vision_patches(self, frames_np: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        h, w = frames_np.shape[1] // 16, frames_np.shape[2] // 16
        grid = self.grid.get((h, w))
        if grid is None:
            grid = _vision_tables(h, w, self.device)
            self.grid[(h, w)] = grid
        ids, coeff, cos, sin = grid
        t = torch.from_numpy(frames_np).to(device=self.device, dtype=torch.float32) * (2.0 / 255.0) - 1.0
        t = t.permute(0, 3, 1, 2).reshape(2, 3, h // 2, 2, 16, w // 2, 2, 16)
        flat = t.permute(2, 5, 3, 6, 1, 0, 4, 7).reshape(h * w, -1).to(self.dtype)
        x = self._lin(flat, "visual.patch_embed.proj")
        table = self.w["visual.pos_embed.weight"]
        x = x + (table[ids] * coeff.to(table.dtype)).sum(0)
        return x, cos, sin, h * w

    def _vision_pair(self, main_frames: np.ndarray, crop_frames: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x0, cos0, sin0, n0 = self._prep_vision_patches(main_frames)
        x1, cos1, sin1, n1 = self._prep_vision_patches(crop_frames)
        x = torch.cat((x0, x1), dim=0)
        cos = torch.cat((cos0, cos1), dim=0)
        sin = torch.cat((sin0, sin1), dim=0)

        for layer in range(12):
            p = f"visual.blocks.{layer}."
            z = self._norm(x, p + "norm1")
            q, k, v = self._lin(z, p + "attn.qkv").reshape(-1, 3, 12, 64).unbind(1)
            q = _rotate(q.float(), cos, sin).to(self.dtype)
            k = _rotate(k.float(), cos, sin).to(self.dtype)
            y0 = F.scaled_dot_product_attention(
                q[:n0].transpose(0, 1)[None], k[:n0].transpose(0, 1)[None], v[:n0].transpose(0, 1)[None]
            )[0].transpose(0, 1)
            y1 = F.scaled_dot_product_attention(
                q[n0:].transpose(0, 1)[None], k[n0:].transpose(0, 1)[None], v[n0:].transpose(0, 1)[None]
            )[0].transpose(0, 1)
            y = torch.cat((y0, y1), dim=0).reshape(-1, 768)
            x = x + self._lin(y, p + "attn.proj")
            z = self._lin(self._norm(x, p + "norm2"), p + "mlp.linear_fc1")
            x = x + self._lin(F.gelu(z, approximate="tanh"), p + "mlp.linear_fc2")

        merged = self._norm(x, "visual.merger.norm").reshape(-1, 3072)
        out = self._lin(F.gelu(self._lin(merged, "visual.merger.linear_fc1")), "visual.merger.linear_fc2")
        m0 = n0 // 4
        return out[:m0], out[m0:]

    def _linear_attention(self, x: torch.Tensor, p: str) -> torch.Tensor:
        L = len(x)
        raw = self._lin(x, p + "in_proj_qkv")
        cw = self.conv_w[p + "conv1d.weight"]  # (4, 6144)
        padded = F.pad(raw, (0, 0, 3, 0))
        mixed = padded[0:L] * cw[0] + padded[1 : L + 1] * cw[1] + padded[2 : L + 2] * cw[2] + padded[3 : L + 3] * cw[3]
        q, k, v = F.silu(mixed).reshape(-1, 3, 16, 128).unbind(1)
        beta = self._lin(x, p + "in_proj_b").float().sigmoid()
        dt = F.softplus(self._lin(x, p + "in_proj_a").float() + self.w[p + "dt_bias"])
        decay = self.neg_exp_a[p + "A_log"] * dt
        out = _delta(q, k, v, decay, beta).to(self.dtype).float()
        normed = (out * torch.rsqrt(out.square().mean(-1, keepdim=True) + 1e-6)).to(self.dtype).float()
        gate = self._lin(x, p + "in_proj_z").reshape(-1, 16, 128)
        y = (self.w[p + "norm.weight"] * normed * F.silu(gate.float())).to(self.dtype)
        return self._lin(y.reshape(L, -1), p + "out_proj")

    def _attention(self, x: torch.Tensor, p: str, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        L = len(x)
        q, gate = self._lin(x, p + "q_proj").reshape(L, 8, 512).chunk(2, -1)
        k = self._lin(x, p + "k_proj").reshape(L, 2, 256)
        v = self._lin(x, p + "v_proj").reshape(L, 2, 256)
        qn = _rms(q, self.rms_w[p + "q_norm.weight"])
        kn = _rms(k, self.rms_w[p + "k_norm.weight"])
        q = torch.cat((_rotate(qn[..., :64], c, s), qn[..., 64:]), -1)
        k = torch.cat((_rotate(kn[..., :64], c, s), kn[..., 64:]), -1)
        y = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
            is_causal=True, enable_gqa=True,
        )
        return self._lin((y[0].transpose(0, 1) * gate.sigmoid()).reshape(L, -1), p + "o_proj")

    def _language(self, x: torch.Tensor, pos: np.ndarray) -> torch.Tensor:
        c, s = _text_tables(pos, self.dtype, self.device)
        for idx in range(24):
            p = f"language_model.layers.{idx}."
            z = _rms(x, self.rms_w[p + "input_layernorm.weight"])
            if idx % 4 == 3:
                y = self._attention(z, p + "self_attn.", c, s)
            else:
                y = self._linear_attention(z, p + "linear_attn.")
            x = x + y
            z = _rms(x, self.rms_w[p + "post_attention_layernorm.weight"])
            if idx in self._fused_mlp:
                g, u = self._lin(z, p + "mlp.gate_up_proj").chunk(2, dim=-1)
                m = F.silu(g) * u
            else:
                m = F.silu(self._lin(z, p + "mlp.gate_proj")) * self._lin(z, p + "mlp.up_proj")
            x = x + self._lin(m, p + "mlp.down_proj")
        return _rms(x, self.rms_w["language_model.norm.weight"]).float()

    def _heads(self, x: torch.Tensor, images: list[tuple[slice, np.ndarray, np.ndarray]], prompt_len: int, held: bool, wh: np.ndarray) -> dict[str, Any]:
        status = self._lin(x[-4:-2].flatten(), "task_status_head.projection").softmax(-1)
        vector = x[-2:].flatten()
        logits = self._lin(vector, "step_expert.projection")
        query = self._lin(F.layer_norm(vector, (2048,)), "pointer_head.query")
        prompt = self._lin(F.layer_norm(x[:prompt_len], (1024,)), "pointer_head.prompt_query")
        img = torch.cat([x[sl] for sl, _, _ in images])
        xy_np = np.concatenate([coords for _, coords, _ in images], axis=0).astype(np.float32)
        size_np = np.concatenate([sizes for _, _, sizes in images], axis=0).astype(np.float32)
        xy = torch.from_numpy(xy_np).to(self.device)
        key = self._lin(torch.cat((F.layer_norm(img, (1024,)), xy), -1), "pointer_head.key")
        scores = ((torch.cat((query[None], prompt)) @ key.T) / 16.0).logsumexp(0).cpu().numpy()
        logits_np = logits.cpu().numpy()
        status_np = status.cpu().numpy()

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

    @torch.inference_mode()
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

        main_enc, crop_enc = self._vision_pair(main_frames, crop_frames)

        proj_row = np.zeros((1, 5), dtype=np.float32)
        proj_row[0, :2] = (np.array([cx, cy], dtype=np.float32) * wh - _STATE_MEANS) / _STATE_STD
        proj_row[0, 2] = 1.0 if left_held else -1.0
        proj_row[0, 3:] = -1.0
        projected_1 = self._lin(torch.from_numpy(proj_row).to(device=self.device, dtype=self.dtype), "state_proj")
        cursor_xy = np.array([[cx, cy]], dtype=np.float32)

        prompt_str = f"Device: pc. Screen: {W}x{H}. Task: {task}\n"
        prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False).ids

        values: list[torch.Tensor] = []
        positions: list[np.ndarray] = []
        images: list[tuple[slice, np.ndarray, np.ndarray]] = []
        pos = 0
        length = 0

        def sequential(t: torch.Tensor):
            nonlocal pos, length
            n = t.shape[0]
            values.append(t)
            positions.append(np.broadcast_to(np.arange(pos, pos + n, dtype=np.int64), (3, n)).copy())
            pos += n
            length += n

        def add_visual(enc: torch.Tensor, grid: tuple[int, int], box: np.ndarray, main: int | None = None) -> int:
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
                positions.append(np.stack((np.zeros(gh * gw, dtype=np.int64), yy.ravel(), xx.ravel())) + start)
                values.append(enc)
                length += enc.shape[0]
            else:
                values.append(enc)
                positions.append(_under(xy, main_grid, main))
                length += enc.shape[0]
            pos += max(gh, gw)
            sequential(self._tok_vend)
            return start

        sequential(self.embed.lookup(prompt_ids, self.dtype, self.device))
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

        x = torch.cat(values, dim=0)
        pos_arr = np.concatenate(positions, axis=1)
        hidden = self._language(x, pos_arr)
        return self._heads(hidden, images, len(prompt_ids), left_held, wh)
