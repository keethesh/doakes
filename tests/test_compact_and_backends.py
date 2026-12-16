import unittest
import numpy as np

from doakes import cli, compact, engine
from doakes.errors import DoakesError


class CompactAndBackendsTest(unittest.TestCase):
    def test_bit_pack_unpack_roundtrip(self):
        rng = np.random.default_rng(42)
        for bits in (3, 4, 6, 8):
            q = rng.integers(0, 1 << bits, size=(4, 64), dtype=np.uint8)
            packed = compact._bits_pack(q, bits)
            unpacked = compact._bits_unpack(packed, bits) if bits != 3 else None
            if unpacked is not None:
                np.testing.assert_array_equal(unpacked, q)
            else:
                from doakes.torch_engine import _bits_unpack as torch_unpack
                np.testing.assert_array_equal(torch_unpack(packed, 3), q)

    def test_affine_quantize_roundtrip_accuracy(self):
        rng = np.random.default_rng(7)
        w = rng.standard_normal((8, 128)).astype(np.float32) * 0.1
        for bits, tol in ((4, 0.05), (6, 0.015), (8, 0.005)):
            raw_bytes = compact._quantize_affine(w, bits, 64)
            stride = 128 * bits // 8 + 4 * (128 // 64)
            raw = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(8, stride)
            rec = compact._dequant_chunk(raw, None, bits, 128, 64)
            self.assertLess(float(np.max(np.abs(w - rec))), tol)

    def test_cli_parses_new_universal_flags(self):
        p = cli.parser()
        args = p.parse_args(["predict", "--fixture", "--backend", "torch", "--device", "cpu", "--low-mem", "--fast", "--threads", "4"])
        self.assertEqual(args.backend, "torch")
        self.assertEqual(args.device, "cpu")
        self.assertTrue(args.low_mem)
        self.assertTrue(args.fast)
        cargs = p.parse_args(["compact", "--dest", "/tmp/out", "--profile", "balanced", "--prune-vocab", "--embed-bits", "3"])
        self.assertEqual(cargs.profile, "balanced")
        self.assertTrue(cargs.prune_vocab)
        self.assertEqual(cargs.embed_bits, 3)

    def test_invalid_backend_rejected(self):
        with self.assertRaisesRegex(DoakesError, "backend"):
            engine.load_engine(cli.default_root(), 1, backend="invalid")
