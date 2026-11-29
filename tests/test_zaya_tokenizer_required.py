#!/usr/bin/env python3
"""Regression check: Zaya conversion must fail clearly on an unusable tokenizer.

ZayaModel.__init__ used to swallow every LlamaHfVocab failure and fall back to
the config vocab size. If tokenizer.json was missing or unreadable (for example
after a failed restart), conversion continued with an unverified vocab size and
could emit an embedding tensor inconsistent with the written vocabulary.
"""

import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "gguf-py"))

from conversion.zaya import ZayaModel


def expect_error(label: str, fn, needle: str) -> bool:
    try:
        fn()
    except ValueError as e:
        if needle in str(e):
            print(f"ok: {label}")
            return True
        print(f"FAIL: {label}: wrong error: {e}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"FAIL: {label}: unexpected {type(e).__name__}: {e}", file=sys.stderr)
        return False
    print(f"FAIL: {label}: no error was raised", file=sys.stderr)
    return False


def main() -> int:
    ok = True

    with tempfile.TemporaryDirectory() as tmp:
        zaya = object.__new__(ZayaModel)
        zaya.dir_model = Path(tmp)
        load_vocab_size = zaya._load_tokenizer_vocab_size

        # No tokenizer.json at all: LlamaHfVocab raises FileNotFoundError.
        ok = expect_error("missing tokenizer.json", load_vocab_size, "tokenizer.json") and ok

        # Present but unreadable as JSON.
        (zaya.dir_model / "tokenizer.json").write_text("{not json", encoding="utf-8")
        ok = expect_error("unreadable tokenizer.json", load_vocab_size, "tokenizer.json") and ok

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
