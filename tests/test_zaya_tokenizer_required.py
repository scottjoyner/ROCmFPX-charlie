#!/usr/bin/env python3
"""Regression checks for the fail-closed Zaya tokenizer load (x1-370 recovery).

ZayaModel.__init__ used to swallow every LlamaHfVocab failure and fall back to
the config vocab size. If tokenizer.json was missing or unreadable (for example
after a failed node restart), conversion continued with an unverified vocab size
and could emit an embedding tensor inconsistent with the written vocabulary.
"""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "gguf-py"))

from conversion.base import TextModel  # noqa: E402
from conversion.zaya import ZayaModel  # noqa: E402
import gguf.vocab  # noqa: E402


def make_zaya(path: Path) -> ZayaModel:
    zaya = object.__new__(ZayaModel)
    zaya.dir_model = path
    return zaya


def expect_error(label: str, fn, needle: str) -> None:
    try:
        fn()
    except ValueError as e:
        assert needle in str(e), f"{label}: wrong error: {e}"
        assert "tokenizer.json" in str(e), f"{label}: path not named: {e}"
        return
    except Exception as e:
        raise AssertionError(f"{label}: unexpected {type(e).__name__}: {e}") from e
    raise AssertionError(f"{label}: no error was raised")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        zaya = make_zaya(Path(tmp))
        load_vocab_size = zaya._load_tokenizer_vocab_size

        # No tokenizer.json at all: LlamaHfVocab raises FileNotFoundError.
        expect_error("missing tokenizer.json", load_vocab_size, "tokenizer.json")

        # Present but unreadable as JSON.
        (zaya.dir_model / "tokenizer.json").write_text("{not json", encoding="utf-8")
        expect_error("unreadable tokenizer.json", load_vocab_size, "tokenizer.json")

        # Present and valid JSON, but not a usable HF tokenizer (e.g. a partial
        # write that still parses): LlamaHfVocab raises KeyError/TypeError here.
        (zaya.dir_model / "tokenizer.json").write_text('{"vocab": []}', encoding="utf-8")
        expect_error("tokenizer.json without model", load_vocab_size, "tokenizer.json")

        # Good tokenizer: the vocab size is returned verbatim, not wrapped.
        original = gguf.vocab.LlamaHfVocab

        class FakeVocab:
            def __init__(self, base_path: Path):
                assert base_path == zaya.dir_model

            vocab_size = 1234

        gguf.vocab.LlamaHfVocab = FakeVocab
        try:
            assert load_vocab_size() == 1234, "valid tokenizer was not accepted"
        finally:
            gguf.vocab.LlamaHfVocab = original

        # And set_gguf_parameters writes that value rather than the config fallback.
        class FakeWriter:
            vocab_sizes = []

            def add_vocab_size(self, value):
                self.vocab_sizes.append(value)

            def __getattr__(self, name):
                return lambda *args, **kwargs: None

        with patch.object(TextModel, "set_gguf_parameters", lambda self: None):
            zaya._tokenizer_vocab_size = 1234
            writer = FakeWriter()
            zaya.gguf_writer = writer
            zaya.hparams = {"vocab_size": 999}
            zaya.set_gguf_parameters()

        assert writer.vocab_sizes == [1234], f"unexpected vocab sizes: {writer.vocab_sizes}"


if __name__ == "__main__":
    main()
