"""Offline data contracts using a tiny, local News fixture."""

from __future__ import annotations

import hashlib
import io
import json
import random
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from src.data import pipeline
from src.training.multiseed import fixed_splits
from src.utils.config import digest


@pytest.fixture
def news(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DictConfig:
    """Mirror an upstream snapshot including duplicate and conflicting records."""
    raw = tmp_path / "raw"
    raw.mkdir()
    train = [(f"Article {i} on topic {y}", y) for i in range(32) for y in range(4)]
    test = [(f"Final {i} in topic {y}", y) for i in range(8) for y in range(4)]
    train.extend(
        [
            ("Article 0 on   topic 0", 0),
            ("Ambiguous story", 1),
            ("ambiguous story", 0),
            ("FINAL 0 in topic 2", 2),
        ]
    )
    for name, rows in [("train", train), ("test", test)]:
        path = raw / f"{name}.parquet"
        pd.DataFrame(rows, columns=["text", "label"]).to_parquet(path, index=False)
        monkeypatch.setitem(pipeline.SHA256, name, hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(pipeline, "urlopen", lambda *a, **kw: pytest.fail("Unexpected network"))
    return OmegaConf.create(
        {
            "seed": 42,
            "data": {
                "root": str(tmp_path),
                "val_fraction": 0.25,
                "train_limit": 0,
                "val_limit": 0,
                "test_limit": 0,
            },
        }
    )


def test_clean_split_and_cache(news: DictConfig, tmp_path: Path) -> None:
    pipeline.prepare(news)
    frames = pipeline.load_splits(news)
    assert {name: len(df) for name, df in frames.items()} == {"train": 96, "val": 32, "test": 32}
    assert frames["test"].iloc[2].text == "Final 0 in topic 2"
    texts = pd.concat(frames.values()).text.str.casefold()
    assert texts.is_unique and "ambiguous story" not in texts.to_list()
    root = tmp_path / "processed"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["removed"] == {
        "train_test_overlap": 1,
        "duplicate_train_rows": 1,
        "conflicting_train_rows": 2,
    }
    (root / "train.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="corrupt"):
        pipeline.load_splits(news)
    pipeline.prepare(news)
    repaired = pipeline.load_splits(news)
    for split in frames:
        pd.testing.assert_frame_equal(frames[split], repaired[split])


def test_stratified_samples_and_config_changes(news: DictConfig) -> None:
    news.data.train_limit, news.data.val_limit, news.data.test_limit = 32, 16, 8
    pipeline.prepare(news)
    frames = pipeline.load_splits(news)
    for name in pipeline.SPLITS:
        assert frames[name].label.value_counts().tolist() == [news.data[f"{name}_limit"] // 4] * 4
    news.seed += 1
    with pytest.raises(ValueError, match="stale"):
        pipeline.load_splits(news)
    pipeline.prepare(news)
    assert not frames["train"].equals(pipeline.load_splits(news)["train"])


@pytest.mark.parametrize("smoke", [False, True])
def test_multiseed_preserves_rows_order_and_hashes(
    news: DictConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke: bool
) -> None:
    """Vary only training randomness and reread the same pinned files for every seed."""
    pipeline.prepare(news)
    paths = [*tmp_path.glob("*/*.parquet"), tmp_path / "processed/manifest.json"]
    before = {p: digest(p) for p in paths}
    monkeypatch.setattr(pipeline, "prepare", lambda _: pytest.fail("Unexpected resplit"))
    reference = fixed_splits(news, smoke)
    for seed in (42, 43, 44):
        news.run_seed = seed
        current = fixed_splits(news, smoke)
        assert news.seed == 42
        for split in pipeline.SPLITS:
            pd.testing.assert_frame_equal(current[split], reference[split], check_exact=True)
        assert {p: digest(p) for p in paths} == before
    (tmp_path / "processed/test.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        fixed_splits(news, smoke)


def test_integrity_before_publish(
    news: DictConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = tmp_path / "raw/test.parquet"
    original.write_bytes(b"bad cache")
    monkeypatch.setattr(pipeline, "urlopen", lambda *a, **kw: io.BytesIO(b"bad download"))
    with pytest.raises(ValueError, match="SHA-256"):
        pipeline.prepare(news)
    assert original.read_bytes() == b"bad cache"
    assert not (tmp_path / "processed/manifest.json").exists()


def test_cleaning_and_reproducible_augmentation() -> None:
    assert pipeline.clean_text("  A&amp;B\\  Ｃ\tD ") == "A&B C D"
    text = "Company will not raise the tax on a 12 percent return"
    augmented = pipeline.augment(text, random.Random(42))
    assert pipeline.augment(text, random.Random(42)) == augmented
    assert len(text.split()) == len(augmented.split()) + 1
    assert "not" in augmented and "12" in augmented
    assert pipeline.augment("Good news", random.Random(1)) == "Good news"


def test_rejects_invalid_labels_and_leakage() -> None:
    valid = pd.DataFrame({"text": ["one", "two", "three", "four"], "label": [0, 1, 2, 3]})
    with pytest.raises(ValueError, match="overlapping"):
        pipeline._check_disjoint({"train": valid, "test": valid})
    with pytest.raises(ValueError, match="integer classes"):
        pipeline._check_disjoint({"train": valid.assign(label=[0, 1, 2, 4])})
