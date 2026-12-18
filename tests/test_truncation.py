"""Tiny CPU tokenizers check content budgets, special tokens and preview fidelity."""

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BertTokenizerFast, PreTrainedTokenizerFast

from scripts.preview_slices import _inspect
from src.data import truncation
from src.data.truncation import GROUPS, Truncator
from src.models.classical import make_baseline
from src.utils.config import RESULT_MODELS, config


@pytest.fixture
def wordpiece(tmp_path: Path) -> BertTokenizerFast:
    path = tmp_path / "vocab.txt"
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "market", "##s", "win", "goal", "."]
    path.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    return BertTokenizerFast(vocab_file=str(path), do_lower_case=True)


def _bytes() -> PreTrainedTokenizerFast:
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    engine = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    engine.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return PreTrainedTokenizerFast(tokenizer_object=engine)


def test_baseline_matches_configured_word_analyzer() -> None:
    cutter = Truncator.for_model(config(), "baseline")
    tfidf = make_baseline(42)["tfidf"]
    tokenize = tfidf.build_tokenizer()
    normalize = tfidf.build_preprocessor()
    for short in ("", "I", "Goal!", "A café & 3 teams"):
        result = cutter.truncate(short, 16)
        assert result.text == short and not result.changed
    text = "A Café in U.S. ﬁnance 24 " * 25
    words = tokenize(normalize(text))
    for k in (16, 32, 64):
        result = cutter.truncate(text, k)
        assert result.changed and tokenize(normalize(result.text)) == words[:k]
    assert cutter.truncate("I saw A goal! Again", 2).text == "I saw A goal"


@pytest.mark.parametrize("model", ["cnn", "student", "bert", "lora", "distilbert", "deberta"])
def test_exact_encoder_inputs(
    model: str, wordpiece: BertTokenizerFast, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A tiny shared tokenizer double checks model routing without any Hub access.
    factory = Mock(return_value=wordpiece)
    monkeypatch.setattr(truncation, "_require_local", lambda spec: None)
    monkeypatch.setattr(truncation.neural, "tokenizer", factory)
    cfg = config(True)
    cutter = Truncator.for_model(cfg, model)
    factory.assert_called_once_with(cfg, model)
    texts = ["", "Goal", "Markets win.", "win " + "markets " * 40]
    for k in (16, 32, 64):
        actual = cutter.batch(texts, k)
        limit = min(k, 48)
        expected = wordpiece(texts, padding="max_length", truncation=True, max_length=limit)
        for i, cut in enumerate(actual):
            assert cut == cutter.truncate(texts[i], k)
            assert list(cut.input_ids) == expected["input_ids"][i]
            assert list(cut.attention_mask) == expected["attention_mask"][i]
            assert len(cut.input_ids) == limit
            assert cut.input_ids[0] == wordpiece.cls_token_id
            assert cut.input_ids[sum(cut.attention_mask) - 1] == wordpiece.sep_token_id
            assert cut.changed == (i == 3)
            if not cut.changed:
                assert cut.text == texts[i]
    assert cutter.batch([], 16) == []
    with pytest.raises(ValueError):
        cutter.truncate("goal", 2)


def test_embed_lr_uses_own_cap(
    wordpiece: BertTokenizerFast, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config(True, ["embed_lr.max_length=12"])
    monkeypatch.setattr(truncation, "_require_local", lambda spec: None)
    resolver = Mock(return_value=Path("fixture"))
    monkeypatch.setattr(truncation, "assets", resolver)
    monkeypatch.setattr(BertTokenizerFast, "from_pretrained", Mock(return_value=wordpiece))
    cutter = Truncator.for_model(cfg, "embed_lr")
    resolver.assert_called_once_with(cfg.embed_lr, weights=False)
    assert len(cutter.truncate("markets " * 20, 32).input_ids) == 12


def test_qwen_cuts_article_only_at_complete_characters() -> None:
    tok = _bytes()
    cutter = Truncator("qwen", tok, article_chars=12)
    for short in ("", "One", "OK!"):
        assert cutter.truncate(short, 16).text == short
    assert cutter.truncate("ABC🔥def", 5).text == "ABC"
    assert cutter.truncate("ABC🔥def", 7).text == "ABC🔥"
    assert cutter.truncate("abcdefghijklmnop", 16).text == "abcdefghijkl"
    with pytest.raises(ValueError):
        cutter.truncate("hello", 0)


def test_offline_preview_is_reproducible(
    wordpiece: BertTokenizerFast, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert {name for group in GROUPS.values() for name in group} == set(RESULT_MODELS)
    cfg = config()
    tokenizer = _bytes()

    def fixture(settings: object, model: str) -> Truncator:
        if model == "baseline":
            return Truncator("baseline")
        if model.startswith("llm"):
            return Truncator("qwen", tokenizer, article_chars=512)
        return Truncator("wordpiece", wordpiece, max_length=96)

    monkeypatch.setattr(Truncator, "for_model", staticmethod(fixture))
    articles = pd.DataFrame(
        {
            "text": ["Markets win. " + "goal " * (80 + i) for i in range(4)],
            "label": list(range(4)),
        }
    )
    original = articles.copy()
    records, examples = _inspect(articles, cfg)
    assert (records, examples) == _inspect(articles, cfg)
    assert len(records) == 19 and all(len(items) == 3 for items in examples.values())
    cfg.robustness.slices.seed += 1
    changed, _ = _inspect(articles, cfg)
    for name, first in records.items():
        assert (first["sha256"] != changed[name]["sha256"]) == name.startswith("typos")
    pd.testing.assert_frame_equal(articles, original)


def test_missing_assets_cannot_trigger_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(truncation, "ROOT", tmp_path)
    monkeypatch.setattr(truncation, "assets", Mock(side_effect=AssertionError("Network access")))
    with pytest.raises(ValueError, match="local tokenizer"):
        Truncator.for_model(config(), "llm")
    with pytest.raises(ValueError, match="Unsupported"):
        Truncator.for_model(config(), "unknown")
