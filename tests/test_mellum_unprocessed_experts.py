#!/usr/bin/env python3
"""Regression check: Mellum conversion must fail on unprocessed expert tensors.

Before the fix, incomplete expert merges were silently dropped, producing a GGUF
missing expert weights.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "gguf-py"))

import torch
from conversion.mellum import MellumModel


def main() -> int:
    # Bypass ModelBase.__init__ heavy filesystem/model loading.
    m = object.__new__(MellumModel)
    m.block_count = 1
    m._experts = [{} for _ in range(m.block_count)]
    m.find_hparam = lambda keys, optional=False: 2

    # Buffer one expert tensor but never complete the merge (need 2 experts * 3 = 6).
    t = torch.zeros(1, 1)
    list(MellumModel.modify_tensors(m, t, "model.layers.0.mlp.experts.0.gate_proj.weight", 0))

    try:
        MellumModel.prepare_tensors(m)
    except ValueError as e:
        if "Unprocessed expert tensors" in str(e):
            print("ok")
            return 0
        print(f"wrong error: {e}", file=sys.stderr)
        return 1

    print("FAIL: incomplete expert merge was silently accepted", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
