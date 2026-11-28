#!/usr/bin/env python3
"""Hermetic GGUFReader tests built from synthetic in-memory bytes.

No model files, inference, or native code are involved: every buffer is
generated in this module and fed to the reader through a patched memmap.
"""

import os
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent))

import gguf

GGUFValueType = gguf.GGUFValueType
GGMLQuantizationType = gguf.GGMLQuantizationType

_SCALAR_CODE = {
    GGUFValueType.UINT8: 'B', GGUFValueType.INT8: 'b',
    GGUFValueType.UINT16: 'H', GGUFValueType.INT16: 'h',
    GGUFValueType.UINT32: 'I', GGUFValueType.INT32: 'i',
    GGUFValueType.FLOAT32: 'f',
    GGUFValueType.UINT64: 'Q', GGUFValueType.INT64: 'q',
    GGUFValueType.FLOAT64: 'd', GGUFValueType.BOOL: '?',
}


def _string(text, order):
    encoded = text.encode('utf-8')
    return struct.pack(order + 'Q', len(encoded)) + encoded


def _value(vtype, value, order):
    if vtype == GGUFValueType.STRING:
        return _string(value, order)
    if vtype == GGUFValueType.ARRAY:
        elem_type, items = value
        out = struct.pack(order + 'I', int(elem_type)) + struct.pack(order + 'Q', len(items))
        return out + b''.join(_value(elem_type, item, order) for item in items)
    return struct.pack(order + _SCALAR_CODE[vtype], value)


def _synthetic_gguf(*, version=gguf.GGUF_VERSION, metadata=(), raw_metadata=(),
                    tensors=(), order='<', magic=b'GGUF', alignment=None,
                    tensor_count=None, kv_count=None):
    """Return (bytes, data_offset) for a tiny, fully synthetic GGUF file."""
    buf = bytearray(magic)
    buf += struct.pack(order + 'I', version)
    buf += struct.pack(order + 'Q', len(tensors) if tensor_count is None else tensor_count)
    buf += struct.pack(order + 'Q', len(metadata) + len(raw_metadata) if kv_count is None else kv_count)
    for key, vtype, value in metadata:
        buf += _string(key, order)
        buf += struct.pack(order + 'I', int(vtype))
        buf += _value(vtype, value, order)
    for raw_field in raw_metadata:
        buf += raw_field
    for name, dims, dtype, offset, data in tensors:
        buf += _string(name, order)
        buf += struct.pack(order + 'I', len(dims))
        for dim in dims:
            buf += struct.pack(order + 'Q', dim)
        buf += struct.pack(order + 'I', int(dtype))
        buf += struct.pack(order + 'Q', offset)
    align = gguf.GGUF_DEFAULT_ALIGNMENT if alignment is None else alignment
    buf += b'\x00' * (-len(buf) % align)
    data_offset = len(buf)
    for _name, _dims, _dtype, _offset, data in tensors:
        buf += data
    return bytes(buf), data_offset


def _read(data):
    """Construct a real GGUFReader without touching the filesystem."""
    with patch('gguf.gguf_reader.np.memmap',
               new=lambda path, mode='r': np.frombuffer(data, dtype=np.uint8)):
        return gguf.GGUFReader('<synthetic>')


class TestGGUFHeaderValidation(unittest.TestCase):

    def test_rejects_bad_magic(self):
        data, _ = _synthetic_gguf(magic=b'NOPE')
        with self.assertRaisesRegex(ValueError, 'GGUF magic invalid'):
            _read(data)

    def test_supported_versions(self):
        for version in gguf.gguf_reader.READER_SUPPORTED_VERSIONS:
            with self.subTest(version=version):
                data, _ = _synthetic_gguf(version=version)
                reader = _read(data)
                self.assertEqual(reader.fields['GGUF.version'].contents(), version)
                self.assertEqual(reader.fields['GGUF.tensor_count'].contents(), 0)
                self.assertEqual(reader.fields['GGUF.kv_count'].contents(), 0)

    def test_rejects_unsupported_version(self):
        for version in (1, 4, 99):
            with self.subTest(version=version):
                data, _ = _synthetic_gguf(version=version)
                with self.assertRaisesRegex(ValueError, f'version {version}'):
                    _read(data)

    def test_detects_opposite_byte_order(self):
        metadata = [('general.name', GGUFValueType.STRING, 'big endian model')]
        tensors = [('weights', [2], GGMLQuantizationType.F32, 0,
                    struct.pack('>2f', 1.5, -2.5))]
        data, data_offset = _synthetic_gguf(metadata=metadata, tensors=tensors, order='>')
        reader = _read(data)
        self.assertEqual(reader.byte_order, 'S')
        self.assertEqual(reader.endianess, gguf.GGUFEndian.BIG)
        self.assertEqual(reader.get_field('general.name').contents(), 'big endian model')
        tensor = reader.get_tensor(0)
        self.assertEqual(tensor.data_offset, data_offset)
        self.assertEqual(tensor.data.tolist(), [1.5, -2.5])


class TestGGUFMetadataValues(unittest.TestCase):

    def test_scalar_value_types_round_trip(self):
        cases = [
            (GGUFValueType.UINT8, 200), (GGUFValueType.INT8, -120),
            (GGUFValueType.UINT16, 60000), (GGUFValueType.INT16, -30000),
            (GGUFValueType.UINT32, 4000000000), (GGUFValueType.INT32, -2000000000),
            (GGUFValueType.FLOAT32, 1.25),
            (GGUFValueType.UINT64, 2 ** 40), (GGUFValueType.INT64, -(2 ** 40)),
            (GGUFValueType.FLOAT64, 1.0 / 3.0), (GGUFValueType.BOOL, True),
        ]
        metadata = [(f'field.{vtype.name}', vtype, value) for vtype, value in cases]
        data, _ = _synthetic_gguf(metadata=metadata)
        reader = _read(data)
        for vtype, value in cases:
            with self.subTest(vtype=vtype):
                field = reader.get_field(f'field.{vtype.name}')
                self.assertEqual(field.types, [vtype])
                self.assertEqual(field.contents(), value)

    def test_string_and_array_values(self):
        metadata = [
            ('general.name', GGUFValueType.STRING, 'synthetic'),
            ('general.tags', GGUFValueType.ARRAY,
             (GGUFValueType.STRING, ['alpha', 'beta', ''])),
            ('test.ints', GGUFValueType.ARRAY,
             (GGUFValueType.INT32, [-1, 0, 42])),
        ]
        data, _ = _synthetic_gguf(metadata=metadata)
        reader = _read(data)
        self.assertEqual(reader.get_field('general.name').contents(), 'synthetic')
        tags = reader.get_field('general.tags')
        self.assertEqual(tags.types, [GGUFValueType.ARRAY, GGUFValueType.STRING])
        self.assertEqual(tags.contents(), ['alpha', 'beta', ''])
        self.assertEqual(tags.contents(1), 'beta')
        ints = reader.get_field('test.ints')
        self.assertEqual(ints.types, [GGUFValueType.ARRAY, GGUFValueType.INT32])
        self.assertEqual(ints.contents(), [-1, 0, 42])
        self.assertEqual(ints.contents(2), 42)
        self.assertIsNone(reader.get_field('does.not.exist'))

    def test_unknown_metadata_type_is_rejected(self):
        bad_field = _string('bad.key', '<') + struct.pack('<I', 200)
        data, _ = _synthetic_gguf(raw_metadata=[bad_field])
        with self.assertRaises(ValueError):
            _read(data)

    def test_duplicate_metadata_key_is_rejected(self):
        metadata = [('general.name', GGUFValueType.STRING, 'first'),
                    ('general.name', GGUFValueType.STRING, 'second')]
        data, _ = _synthetic_gguf(metadata=metadata)
        with self.assertRaisesRegex(KeyError, 'Duplicate general.name'):
            _read(data)


class TestGGUFTensorDescriptors(unittest.TestCase):

    def test_tensor_info_and_data_layout(self):
        float_data = struct.pack('<6f', 0, 1, 2, 3, 4, 5)
        half_data = struct.pack('<4e', 1.0, 2.0, 3.0, 4.0)
        tensors = [
            ('weight', [2, 3], GGMLQuantizationType.F32, 0, float_data),
            ('bias', [4], GGMLQuantizationType.F16, 24, half_data),
        ]
        data, data_offset = _synthetic_gguf(tensors=tensors)
        reader = _read(data)

        weight = reader.get_tensor(0)
        self.assertEqual(weight.name, 'weight')
        self.assertEqual(weight.tensor_type, GGMLQuantizationType.F32)
        self.assertEqual(weight.shape.tolist(), [2, 3])
        self.assertEqual((weight.n_elements, weight.n_bytes), (6, 24))
        self.assertEqual(weight.data_offset, data_offset)
        self.assertEqual(weight.data.tolist(), [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])

        bias = reader.get_tensor(1)
        self.assertEqual(bias.name, 'bias')
        self.assertEqual(bias.shape.tolist(), [4])
        self.assertEqual((bias.n_elements, bias.n_bytes), (4, 8))
        self.assertEqual(bias.data_offset, data_offset + 24)
        self.assertEqual(bias.data.tolist(), [1.0, 2.0, 3.0, 4.0])

    def test_duplicate_tensor_name_is_rejected(self):
        tensors = [('weight', [1], GGMLQuantizationType.F32, 0, struct.pack('<f', 1.0)),
                   ('weight', [1], GGMLQuantizationType.F32, 8, struct.pack('<f', 2.0))]
        data, _ = _synthetic_gguf(tensors=tensors)
        with self.assertRaisesRegex(ValueError, 'duplicated tensor with name weight'):
            _read(data)


class TestGGUFAlignmentValidation(unittest.TestCase):

    def test_invalid_alignment_values_are_rejected(self):
        for value in (0, 3, 31):
            with self.subTest(alignment=value):
                metadata = [('general.alignment', GGUFValueType.UINT32, value)]
                data, _ = _synthetic_gguf(metadata=metadata)
                with self.assertRaisesRegex(ValueError, 'Invalid alignment'):
                    _read(data)

    def test_bad_alignment_type_is_rejected(self):
        metadata = [('general.alignment', GGUFValueType.STRING, '32')]
        data, _ = _synthetic_gguf(metadata=metadata)
        with self.assertRaisesRegex(ValueError, 'Bad type for general.alignment'):
            _read(data)

    def test_custom_alignment_is_honored(self):
        metadata = [('general.alignment', GGUFValueType.UINT32, 64)]
        tensors = [('x', [2], GGMLQuantizationType.F32, 0, struct.pack('<2f', 7.0, 8.0))]
        data, data_offset = _synthetic_gguf(metadata=metadata, tensors=tensors, alignment=64)
        reader = _read(data)
        self.assertEqual(reader.alignment, 64)
        self.assertEqual(data_offset % 64, 0)
        self.assertEqual(reader.data_offset, data_offset)
        self.assertEqual(reader.get_tensor(0).data.tolist(), [7.0, 8.0])


if __name__ == '__main__':
    unittest.main()
