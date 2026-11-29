"""Mellum conversion must fail when expert tensors are left unprocessed.

An incomplete expert merge used to be silently dropped, producing a GGUF
missing expert weights.  This mirrors the guard used by the other MoE
converters (Zaya, command_r, deepseek).
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "gguf-py"))

import torch  # noqa: E402

from conversion.base import ModelBase  # noqa: E402
from conversion.mellum import MellumModel  # noqa: E402


def _model(experts):
    m = object.__new__(MellumModel)
    m.block_count = 1
    m._experts = experts
    return m


def test_incomplete_expert_merge_raises():
    buffered = {"model.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros(1, 1)}
    m = _model([buffered])

    with patch.object(ModelBase, "prepare_tensors", return_value=None):
        with pytest.raises(ValueError, match="Unprocessed expert tensors"):
            m.prepare_tensors()


def test_empty_expert_buffers_are_accepted():
    m = _model([{}])

    with patch.object(ModelBase, "prepare_tensors", return_value=None) as base_prepare:
        m.prepare_tensors()

    base_prepare.assert_called_once_with()


def test_missing_expert_buffers_are_accepted():
    m = _model(None)

    with patch.object(ModelBase, "prepare_tensors", return_value=None) as base_prepare:
        m.prepare_tensors()

    base_prepare.assert_called_once_with()
