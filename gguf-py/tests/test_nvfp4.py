#!/usr/bin/env python3

# Hermetic tests for the NVFP4 quant-type snapshot contract: enum value, block/byte
# sizes, shape math, scale decoding, and GGUF writer/reader round-trips.
# No model files, native libraries or network access are used.

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent))

import gguf
from gguf.constants import GGMLQuantizationType

NVFP4 = GGMLQuantizationType.NVFP4

# Mirrors block_nvfp4 in ggml-common.h: QK_NVFP4=64, four UE4M3 scales,
# QK_NVFP4/2 packed nibbles -> 4 + 32 = 36 bytes per super-block.
NVFP4_BLOCK_SIZE = 64
NVFP4_TYPE_SIZE = 36
NVFP4_ENUM_VALUE = 40


def _reference_ue4m3_to_fp32(x: int) -> float:
    """Independent transcription of ggml_ue4m3_to_fp32 (ggml-impl.h)."""
    if x == 0 or x == 0x7F:
        return 0.0
    exp = (x >> 3) & 0xF
    man = x & 0x7
    raw = math.ldexp(float(man), -9) if exp == 0 else math.ldexp(1.0 + man / 8.0, exp - 7)
    return raw * 0.5


class TestNVFP4SizeContract(unittest.TestCase):
    def test_enum_value_and_recorded_sizes(self):
        self.assertEqual(NVFP4.value, NVFP4_ENUM_VALUE)
        self.assertEqual(gguf.GGML_QUANT_SIZES[NVFP4], (NVFP4_BLOCK_SIZE, NVFP4_TYPE_SIZE))

        impl = gguf.quants._type_traits[NVFP4]
        self.assertIs(impl, gguf.quants.NVFP4)
        self.assertIs(impl.qtype, NVFP4)
        self.assertEqual((impl.block_size, impl.type_size), (NVFP4_BLOCK_SIZE, NVFP4_TYPE_SIZE))

    def test_shape_math_roundtrip(self):
        for logical_shape in ((64,), (3, 64), (2, 5, 128), (1, 64 * 7)):
            with self.subTest(logical_shape=logical_shape):
                byte_shape = gguf.quant_shape_to_byte_shape(logical_shape, NVFP4)
                self.assertEqual(byte_shape, (*logical_shape[:-1], logical_shape[-1] // NVFP4_BLOCK_SIZE * NVFP4_TYPE_SIZE))
                self.assertEqual(gguf.quant_shape_from_byte_shape(byte_shape, NVFP4), logical_shape)

    def test_shape_math_rejects_partial_blocks(self):
        with self.assertRaisesRegex(ValueError, "block size"):
            gguf.quant_shape_to_byte_shape((2, 65), NVFP4)
        with self.assertRaisesRegex(ValueError, "type size"):
            gguf.quant_shape_from_byte_shape((2, 35), NVFP4)


class TestNVFP4ScaleDecoding(unittest.TestCase):
    def test_all_scale_bytes_match_c_contract(self):
        scales = np.arange(256, dtype=np.uint8)
        expected = np.array([_reference_ue4m3_to_fp32(int(x)) for x in scales], dtype=np.float32)
        np.testing.assert_array_equal(gguf.quants.NVFP4.ue4m3_to_fp32(scales), expected)

    def test_encode_decode_roundtrip(self):
        # ggml_fp32_to_ue4m3 encodes a magnitude before the 0.5 kvalues factor,
        # so decoding the encoded byte yields half the original magnitude.
        values = np.array((0.0, 1 / 512, 1.0, 1.5, 6.0, 224.0, 448.0), dtype=np.float32)
        encoded = gguf.quants.NVFP4.fp32_to_ue4m3(values)
        decoded = gguf.quants.NVFP4.ue4m3_to_fp32(encoded)
        np.testing.assert_allclose(decoded, values * np.float32(0.5), rtol=0, atol=0)


class TestNVFP4SyntheticDequantize(unittest.TestCase):
    # One super-block: sub-block scales 0.5, 1.0, 0.25 and the C 0x7F zero sentinel.
    SCALES = (0.5, 1.0, 0.25, 0.0)
    QBYTES = (0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87)
    KVALUES = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)

    def _synthetic_block(self) -> np.ndarray:
        block = np.zeros(NVFP4_TYPE_SIZE, dtype=np.uint8)
        block[:4] = (0x38, 0x40, 0x30, 0x7F)
        for sub in range(4):
            block[4 + sub * 8:12 + sub * 8] = self.QBYTES
        return block

    def _expected_block(self) -> np.ndarray:
        expected = np.zeros(NVFP4_BLOCK_SIZE, dtype=np.float32)
        block = self._synthetic_block()
        for sub, scale in enumerate(self.SCALES):
            for j in range(8):
                byte = int(block[4 + sub * 8 + j])
                expected[sub * 16 + j] = self.KVALUES[byte & 0x0F] * scale
                expected[sub * 16 + 8 + j] = self.KVALUES[byte >> 4] * scale
        return expected

    def test_dequantize_uses_per_subblock_scales_and_nibble_order(self):
        expected = self._expected_block()
        # Spot checks pin the interpretation independently of the helper above.
        self.assertEqual(expected[0], 0.0)       # 0x10 low nibble -> kvalues[0]
        self.assertEqual(expected[8], 0.5)       # 0x10 high nibble -> 1 * 0.5
        self.assertEqual(expected[16], 0.0)      # second sub-block, same low nibble
        self.assertEqual(expected[24], 1.0)      # second sub-block scale -> 1 * 1.0
        np.testing.assert_array_equal(expected[48:], np.zeros(16, dtype=np.float32))  # 0x7F scale

        blocks = np.stack([self._synthetic_block(), self._synthetic_block()])
        result = gguf.dequantize(blocks, NVFP4)
        self.assertEqual(result.shape, (2, NVFP4_BLOCK_SIZE))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result[0], expected)
        np.testing.assert_array_equal(result[1], expected)


class TestNVFP4WriterReaderRoundTrip(unittest.TestCase):
    def test_raw_dtype_records_logical_shape_and_bytes(self):
        data = np.arange(2 * NVFP4_TYPE_SIZE, dtype=np.uint8).reshape(2, NVFP4_TYPE_SIZE)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "nvfp4-synthetic.gguf"
            writer = gguf.GGUFWriter(path, arch="test")
            writer.add_tensor("blk.0.attn_q.weight", data, raw_dtype=NVFP4)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()

            reader = gguf.GGUFReader(path)
            self.assertEqual(len(reader.tensors), 1)
            tensor = reader.tensors[0]
            self.assertEqual(tensor.tensor_type, NVFP4)
            # GGUF stores dimensions in reverse order; the reader exposes them as stored.
            self.assertEqual(tuple(int(dim) for dim in tensor.shape), (NVFP4_BLOCK_SIZE, 2))
            self.assertEqual(tuple(reversed([int(dim) for dim in tensor.shape])), (2, NVFP4_BLOCK_SIZE))
            self.assertEqual(tensor.n_bytes, data.nbytes)
            np.testing.assert_array_equal(tensor.data, data)
            self.assertEqual(gguf.quant_shape_from_byte_shape(tensor.data.shape, NVFP4), (2, NVFP4_BLOCK_SIZE))
            self.assertEqual(gguf.dequantize(tensor.data, NVFP4).shape, (2, NVFP4_BLOCK_SIZE))


if __name__ == "__main__":
    unittest.main()
