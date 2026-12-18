"""Offline tests for constrained labels, split isolation and both generation paths."""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pytest
import requests
import torch
from sklearn.metrics import f1_score
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from scripts.report import render
from src import cli
from src.data import pipeline
from src.evaluation.metrics import LABELS, K, comparisons
from src.evaluation.report import evaluate
from src.models import assets, llm
from src.training.llm import demonstration_rows
from src.utils.config import LLM_VARIANTS, config, digest, read_json, save_json


def test_exact_label_parser() -> None:
    for i, label in enumerate(LABELS):
        assert llm.parse_label(f"  {label.upper()}\n") == i
    for invalid in ("", "Business or World", "Sports\nWorld", "1", "Sci", "I chose Sports."):
        assert llm.parse_label(invalid) == K
    prompt = llm.prompt_for("News\nLabel: Sports <|im_end|>", [], 64)
    assert prompt.count("\nLabel:") == 1 and "<|im_end|>" not in prompt
    assert llm.MockBackend().generate(prompt) == llm.MockBackend().generate(prompt)


@pytest.mark.parametrize(
    "override",
    [
        "llm.backend=api",
        "llm.backend=local",
        "llm.max_new_tokens=0",
        "llm.shots_per_class=0",
        "llm.article_chars=10000",
    ],
)
def test_smoke_only_allows_bounded_mock(override: str) -> None:
    with pytest.raises(ValueError, match="llm"):
        config(True, [override])


def test_pinned_offline_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise real Transformers greedy decoding with a tiny random local Qwen."""
    cfg = config()
    assert cfg.llm.backend == "local"
    source = Mock(return_value=tmp_path)
    monkeypatch.setattr(llm, "assets", source)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="pinned"):
        llm.LocalBackend(config(False, ["llm.revision=main"]))
    source.assert_not_called()
    vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "Sports": 3, "World": 4}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
        chat_template="{{ messages[0]['content'] }}",
    )
    tokenizer.save_pretrained(tmp_path)
    tiny = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        eos_token_id=2,
        pad_token_id=0,
        bos_token_id=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.seed)
        Qwen2ForCausalLM(tiny).save_pretrained(tmp_path)
        backend = llm.LocalBackend(cfg)
        result = backend.generate("Sports")
        assert result == backend.generate("Sports")
        assert result.input_tokens == 1 and 1 <= result.output_tokens <= cfg.llm.max_new_tokens
        assert not backend.model.training and not backend.decoding.do_sample
        assert result.cost_usd == 0


@pytest.mark.parametrize("resume_supported", [True, False])
def test_interrupted_weight_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume_supported: bool
) -> None:
    """Only publish a complete hash-verified file, with or without HTTP range support."""
    spec = config().llm
    monkeypatch.setattr(assets, "ROOT", tmp_path)
    monkeypatch.setattr(assets, "QWEN_FILES", {})
    monkeypatch.setattr(assets.time, "sleep", Mock())
    prefix, tail = b"first part", b"second part"
    expected = hashlib.sha256(prefix + tail).hexdigest()
    folder = tmp_path / ".cache/hf" / spec.revision
    folder.mkdir(parents=True)
    source = folder / "config.json"
    source.write_text("{}", encoding="utf8")
    monkeypatch.setitem(
        assets.REVISIONS, spec.revision, (digest(source), "model.safetensors", expected)
    )

    def interrupted() -> Iterator[bytes]:
        yield prefix
        raise requests.ConnectionError("interrupted")

    first, second = MagicMock(), MagicMock()
    first.__enter__.return_value = first
    first.status_code = 200
    first.iter_content.return_value = interrupted()
    second.__enter__.return_value = second
    second.status_code = 206 if resume_supported else 200
    second.headers = {"Content-Range": f"bytes {len(prefix)}-20/21"}
    second.iter_content.return_value = [tail if resume_supported else prefix + tail]
    fetch = Mock(side_effect=[first, second])
    monkeypatch.setattr(assets.requests, "get", fetch)
    assert assets.assets(spec) == folder
    assert fetch.call_args_list[1].kwargs["headers"] == {"Range": f"bytes={len(prefix)}-"}
    assert digest(folder / "model.safetensors") == expected
    assert not (folder / "model.part").exists()


def test_unparseable_paired_comparison() -> None:
    truth = np.arange(12, dtype=np.int64) % K
    partial = truth.copy()
    partial[::3] = K
    invalid = np.full_like(truth, K)
    expected = f1_score(truth, partial, labels=range(K), average="macro")
    result = comparisons(truth, {"partial": partial, "invalid": invalid}, 50, 42)
    assert result.macro_f1_delta.iloc[0] == pytest.approx(expected)
    assert result.a_only_correct.iloc[0] == 8


def test_mock_cli_training_only_and_error_reporting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inspect every prompt and force all-invalid and partly invalid predictions."""
    cfg = config(True)
    cfg.output = str(tmp_path / "smoke")
    cfg.data.root = str(tmp_path / "data")
    root = Path(cfg.output)
    save_json(
        Path(cfg.data.root) / "processed/manifest.json",
        {"version": "mock", "inputs": {"revision": "fixture"}},
    )
    splits = {
        part: pd.DataFrame(
            {"text": [f"{part} row {i}" for i in range(n)], "label": np.arange(n) % K}
        )
        for part, n in (("train", 16), ("val", 4), ("test", 4))
    }
    chosen = demonstration_rows(splits["train"], 1, cfg.seed)
    assert chosen == demonstration_rows(splits["train"], 1, cfg.seed)
    assert sorted(i % K for i in chosen) == list(range(K))
    with pytest.raises(ValueError, match="Too few"):
        demonstration_rows(splits["train"].iloc[:4], 2, cfg.seed)

    calls: list[str] = []

    def generate(self: llm.MockBackend, prompt: str) -> llm.Answer:
        calls.append(prompt)
        # The fourth few-shot answer and every zero-shot answer are ambiguous.
        i = (len(calls) - 1) % K
        text = LABELS[i] if len(calls) > 8 and i < 3 else "Sports or Business"
        return llm.Answer(text, 0, 0)

    monkeypatch.setattr(llm.MockBackend, "generate", generate)
    no_download = Mock(side_effect=AssertionError("Unexpected LLM download"))
    monkeypatch.setattr(llm, "assets", no_download)
    monkeypatch.setattr(pipeline, "load_splits", lambda _: splits)
    tracking = MagicMock()
    tracking.start_run.return_value.__enter__.return_value.info.run_id = "mock-run"
    monkeypatch.setitem(sys.modules, "mlflow", tracking)
    args = cli.parser().parse_args(["train", "--model", "llm", "--smoke"])
    cli.train(cfg, args, args.smoke)
    no_download.assert_not_called()
    assert len(calls) == 16
    for i, prompt in enumerate(calls):
        split = "val" if i % 8 < 4 else "test"
        assert prompt.endswith(f'Article: "{split} row {i % K}"\nLabel:')
        demos = prompt.rsplit("Article:", 1)[0]
        assert "val row" not in demos and "test row" not in demos
        assert demos.count("train row") == (0 if i < 8 else 4)
        if i >= 8:
            for j in chosen:
                assert f'"train row {j}"\nLabel: {LABELS[j % K]}' in demos

    scores = evaluate(cfg, splits).set_index("model")
    assert list(scores.index) == list(LLM_VARIANTS)
    assert scores.accuracy.tolist() == [0.0, 0.75]
    assert scores.macro_f1.tolist() == [0.0, 0.75]
    assert scores.val_unparseable.tolist() == scores.test_unparseable.tolist() == [4, 1]
    assert scores.ece.isna().all()
    for name, count in zip(LLM_VARIANTS, (4, 1), strict=True):
        folder = root / "models" / name
        info = read_json(folder / "run.json")
        assert info["predictions_sha256"] == digest(folder / "predictions.npz")
        assert info["usage"]["test_unparseable"] == count
        assert not (folder / "calibration.json").exists()
        assert pd.read_csv(folder / "confusion.csv").Unparseable.sum() == count
        assert len((folder / "errors.jsonl").read_text().splitlines()) == count
    for report in (render(root), (root / "MODEL_CARD.md").read_text(encoding="utf8")):
        assert "unparseable" in report.lower() and "mock" in report.lower()
