"""Offline MiniLM tests with a tiny local encoder and real logistic regression."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone
from transformers import BertConfig, BertModel

from scripts.report import NAMES, render
from src import cli
from src.data import pipeline
from src.evaluation.report import evaluate
from src.models import embeddings
from src.models.assets import MINILM_REVISION, REVISIONS, VOCAB_SHA
from src.utils.config import config, digest, read_json, save_json


@pytest.mark.parametrize(
    "override",
    ["embed_lr.c=0", "embed_lr.c=.inf", "embed_lr.batch_size=0", "embed_lr.max_length=257"],
)
def test_embed_lr_invalid_settings(override: str) -> None:
    with pytest.raises(ValueError, match="embed_lr"):
        config(True, [override])


@pytest.mark.parametrize("override", ["embed_lr.id=other/model", "embed_lr.revision=main"])
def test_embed_lr_rejects_unpinned_assets(override: str, monkeypatch: pytest.MonkeyPatch) -> None:
    download = Mock(side_effect=AssertionError("Unexpected asset access"))
    monkeypatch.setattr(embeddings, "assets", download)
    with pytest.raises(ValueError, match="pinned"):
        embeddings.SentenceEncoder(config(True, [override]).embed_lr)
    download.assert_not_called()


def test_pool_ignores_padding_and_normalizes() -> None:
    hidden = torch.tensor([[[3.0, 0.0], [0.0, 4.0], [90.0, 99.0]]])
    actual = embeddings.pool(hidden, torch.tensor([[1, 1, 0]]))
    torch.testing.assert_close(actual, torch.tensor([[0.6, 0.8]]))


def test_embed_lr_smoke_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Train through the CLI and reproduce both held-out outputs from the saved CPU pipeline."""
    args = cli.parser().parse_args(
        [
            "train",
            "--model",
            "embed_lr",
            "--smoke",
            "--set",
            "embed_lr.c=2.5",
            "--set",
            "embed_lr.batch_size=3",
            "--set",
            "embed_lr.max_length=12",
        ]
    )
    cfg = config(args.smoke, args.overrides)
    cfg.output = str(tmp_path)
    cfg.data.root = str(tmp_path / "data")
    save_json(
        tmp_path / "data/processed/manifest.json",
        {"version": "local", "inputs": {"revision": "fixture"}},
    )
    topics = ["world", "sports", "business", "tech"]
    splits = {
        "train": pd.DataFrame(
            {"text": topics + [f"news {t}" for t in topics], "label": [0, 1, 2, 3] * 2}
        ),
        "val": pd.DataFrame({"text": [f"{t} news" for t in topics], "label": [1, 2, 3, 0]}),
        "test": pd.DataFrame({"text": [f"{t} today" for t in topics], "label": [3, 0, 1, 2]}),
    }
    monkeypatch.setattr(pipeline, "load_splits", lambda _: splits)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    tracking = MagicMock()
    tracking.start_run.return_value.__enter__.return_value.info.run_id = "local-run"
    monkeypatch.setitem(sys.modules, "mlflow", tracking)

    source = tmp_path / "tiny"
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "news", "today", *topics]
    tiny = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=16,
    )
    monkeypatch.setattr(embeddings, "assets", Mock(return_value=source))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.seed)
        BertModel(tiny, add_pooling_layer=False).save_pretrained(source)
        (source / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
        cli.train(cfg, args, args.smoke)

    folder = tmp_path / "models/embed_lr"
    path = folder / "pipeline.joblib"
    model = joblib.load(path)
    encoder, clf = model["encoder"].func, model["clf"]
    assert not encoder.model.training
    assert all(not p.requires_grad and p.device.type == "cpu" for p in encoder.model.parameters())
    assert clf.C == 2.5 and clf.random_state == cfg.seed
    train = splits["train"]
    features = encoder(train.text.tolist())
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-6)
    # The held-out labels deliberately disagree with the training labels.
    expected = clone(clf).fit(features, train.label)
    np.testing.assert_allclose(clf.coef_, expected.coef_, atol=1e-6)
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        for key in ("val", "test"):
            logits = model.decision_function(splits[key].text.tolist())
            np.testing.assert_allclose(saved[f"{key}_logits"], logits, atol=1e-6)
            np.testing.assert_array_equal(saved[f"{key}_labels"], splits[key].label)

    stats = read_json(folder / "stats.json")
    assert stats["trainable_params"] == clf.coef_.size + clf.intercept_.size
    assert stats["params"] == stats["trainable_params"] + sum(
        p.numel() for p in encoder.model.parameters()
    )
    meta = read_json(folder / "run.json")
    assert meta["mlflow_run"] == "local-run" and meta["model"] == "embed_lr"
    assert meta["seed"] == cfg.seed and meta["revision"] == MINILM_REVISION
    assert meta["backbone_sha256"] == REVISIONS[MINILM_REVISION][2]
    assert meta["vocab_sha256"] == VOCAB_SHA and meta["weights"] == digest(path)
    tracking.log_params.assert_called_once_with(
        {key: value for key, value in meta.items() if key != "mlflow_run"}
    )

    results = evaluate(cfg, splits)
    assert results.model.tolist() == ["embed_lr"]
    assert read_json(folder / "calibration.json")["fitted_on"] == "val"
    assert "**embed_lr**" in (tmp_path / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert NAMES["embed_lr"] in render(tmp_path)
