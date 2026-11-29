#!/usr/bin/env python3

# Hermetic contract checks for the ROCmFPX/ROCmI4 GGUF quant types. These do
# not need libggml: block layouts, UE4M3 scales and code signs are checked
# against hand-computed blocks.

import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent))

import gguf
from gguf.constants import GGMLQuantizationType as GQT
from gguf import quants as q


ROCMFPX_TYPES = {
    GQT.Q4_0_ROCMFP4:      (32, 2 + 16),
    GQT.Q4_0_ROCMFP4_FAST: (32, 1 + 16),
    GQT.Q6_0_ROCMFPX:      (32, 24 + 2),
    GQT.Q8_0_ROCMFPX:      (32, 32 + 1),
    GQT.Q3_0_ROCMFPX:      (32, 12 + 2),
    GQT.Q2_0_ROCMFPX:      (32, 8 + 2),
    GQT.Q4_0_ROCMI4:       (32, 1 + 16),
}


class TestRocmFpxQuants(unittest.TestCase):

    def test_block_sizes_match_reference_layouts(self):
        for qtype, expected in ROCMFPX_TYPES.items():
            with self.subTest(qtype=qtype.name):
                self.assertEqual(gguf.GGML_QUANT_SIZES[qtype], expected)

    def test_ue4m3_scale_decode(self):
        for byte in range(256):
            exp = byte >> 3
            mant = byte & 7
            if byte > 0x7e:
                expected = 0.0
            elif exp == 0:
                expected = mant * 2.0**-10
            else:
                expected = math.ldexp(8 + mant, exp - 11)

            with self.subTest(byte=byte):
                got = q._rocmfpx_ue4m3_to_fp32(np.array([byte], dtype=np.uint8))[0]
                self.assertEqual(float(got), np.float32(expected).item())

    def test_q8_0_rocmfpx_scale_and_signed_codes(self):
        # e=0x0a -> (8 + 2) * 2^-10; codes are signed bytes.
        scale = 10 / 1024
        block = np.zeros((1, 33), dtype=np.uint8)
        block[0, 0] = 0x01
        block[0, 1] = 0x80  # -128
        block[0, 2] = 0xff  # -1
        block[0, 32] = 0x0a

        out = gguf.dequantize(block.ravel(), GQT.Q8_0_ROCMFPX)
        self.assertEqual(out.shape, (32,))
        self.assertEqual(out[0], np.float32(scale))
        self.assertEqual(out[1], np.float32(-128 * scale))
        self.assertEqual(out[2], np.float32(-scale))
        self.assertTrue(np.all(out[3:] == 0))

    def test_invalid_scale_decodes_to_zero(self):
        for byte in (0x7f, 0x80, 0xff):
            with self.subTest(byte=byte):
                block = np.full((1, 33), 0x7f, dtype=np.uint8)  # qs = -1
                block[0, 32] = byte
                out = gguf.dequantize(block.ravel(), GQT.Q8_0_ROCMFPX)
                self.assertTrue(np.all(out == 0))

    def test_q6_0_rocmfpx_two_halves_and_sign(self):
        # 6-bit codes: element 0 = +1, element 1 = -1 (0x21), rest zero.
        scale0 = 10 * 2.0**-10  # e=0x0a
        scale1 = 10 * 2.0**-9   # e=0x12
        block = np.zeros((1, 26), dtype=np.uint8)
        block[0, 0] = 0x41
        block[0, 1] = 0x08
        block[0, 24] = 0x0a
        block[0, 25] = 0x12

        out = gguf.dequantize(block.ravel(), GQT.Q6_0_ROCMFPX)
        self.assertEqual(out.shape, (32,))
        self.assertEqual(out[0], np.float32(scale0))
        self.assertEqual(out[1], np.float32(-scale0))
        self.assertTrue(np.all(out[2:16] == 0))
        self.assertTrue(np.all(out[16:] == 0))

    def test_q3_0_rocmfpx_magnitudes_and_sign(self):
        # 3-bit codes: element 0 = +1, element 1 = -1 (code 5), rest zero.
        scale0 = 10 * 2.0**-10  # e=0x0a
        scale1 = 10 * 2.0**-9   # e=0x12
        block = np.zeros((1, 14), dtype=np.uint8)
        block[0, 0] = 0x29
        block[0, 12] = 0x0a
        block[0, 13] = 0x12

        out = gguf.dequantize(block.ravel(), GQT.Q3_0_ROCMFPX)
        self.assertEqual(out.shape, (32,))
        self.assertEqual(out[0], np.float32(scale0))
        self.assertEqual(out[1], np.float32(-scale0))
        self.assertTrue(np.all(out[2:16] == 0))
        self.assertTrue(np.all(out[16:] == 0))

    def test_q4_0_rocmi4_signed_nibbles(self):
        scale = 10 / 1024
        block = np.zeros((1, 17), dtype=np.uint8)
        block[0, 0] = 0x8f  # low nibble -1, high nibble -8
        block[0, 16] = 0x0a

        out = gguf.dequantize(block.ravel(), GQT.Q4_0_ROCMI4)
        self.assertEqual(out.shape, (32,))
        self.assertEqual(out[0], np.float32(-scale))
        self.assertEqual(out[16], np.float32(-8 * scale))
        self.assertTrue(np.all(np.delete(out, (0, 16)) == 0))

    def test_shape_helpers_round_trip_and_reject_partial_blocks(self):
        for qtype, (block_size, type_size) in ROCMFPX_TYPES.items():
            with self.subTest(qtype=qtype.name):
                self.assertEqual(
                    gguf.quants.quant_shape_to_byte_shape((2, 2 * block_size), qtype),
                    (2, 2 * type_size),
                )
                self.assertEqual(
                    gguf.quants.quant_shape_from_byte_shape((2, 2 * type_size), qtype),
                    (2, 2 * block_size),
                )
                with self.assertRaises(ValueError):
                    gguf.quants.quant_shape_to_byte_shape((2, block_size + 1), qtype)
                with self.assertRaises(ValueError):
                    gguf.quants.quant_shape_from_byte_shape((2, type_size + 1), qtype)


if __name__ == '__main__':
    unittest.main()
