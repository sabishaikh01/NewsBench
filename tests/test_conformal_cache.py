"""Exercise the replay safety checks with small synthetic probabilities and local files."""

from pathlib import Path

import numpy as np
import pytest
from omegaconf import DictConfig
from scipy.special import softmax

from scripts import cache_conformal as replay
from scripts.preview_slices import input_sha256
from src.data.truncation import Cut
from src.evaluation.conformal_cache import SHIFTED, SliceCache
from src.evaluation.metrics import Floats
from src.evaluation.robustness import Bundle
from src.evaluation.robustness_data import _sha256
from src.evaluation.robustness_models import Scorer
from src.evaluation.robustness_report import Results
from src.utils.config import digest


def test_slice_hash_covers_actual_inputs_and_order() -> None:
    rows = [Cut("first", False), Cut("second", True)]
    saved = {"sha256": input_sha256(rows), "rows": 2}
    assert replay.check_hash("headline", rows, saved) == saved["sha256"]
    with pytest.raises(ValueError, match="SHA-256"):
        replay.check_hash("headline", rows[::-1], saved)
    encoded = [Cut("preview", True, (1, 3, 2), (1, 1, 1))]
    assert input_sha256(encoded) == input_sha256([Cut("other", True, (1, 3, 2), (1, 1, 1))])
    assert input_sha256(encoded) != input_sha256([Cut("preview", True, (1, 3, 2), (1, 1, 0))])


@pytest.mark.parametrize("model", ["baseline", "student", "embed_lr"])
def test_strict_clean_guard_for_every_family(model: str) -> None:
    replay.check_clean(0.9123009, 0.9123, model, 42)
    for score in (0.9123011, 0.9122989, float("nan")):
        with pytest.raises(ValueError, match="clean macro-F1 mismatch"):
            replay.check_clean(score, 0.9123, model, 42)


def test_cache_round_trip_and_tampering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def logits(batch: list[str], limit: int | None) -> Floats:
        calls.append(limit)
        return np.eye(4)[[int(text[-1]) for text in batch]] * 2.0

    scorer = Scorer(logits, 2.0, 3)
    monkeypatch.setattr(replay, "_scorer", lambda *args: scorer)
    bundle = Bundle(tmp_path, DictConfig({}), dict(model="cnn", seed=42), False)
    labels = np.arange(4, dtype=np.int64)
    ids = ("0", "1", "2", "3")
    row = {"n": 4, "per_seed": [{"seed": 42, "macro_f1": 1.0}]}
    report = Results("full", {"batch_size": 3}, {"cnn": dict.fromkeys(SHIFTED, row)}, (), [], False)
    views = {
        key: replay.View(
            [f"private text {i}" for i in ids], labels, ids, 16 if key == "truncate_16" else None
        )
        for key in SHIFTED
    }
    files = replay._write_views(tmp_path, bundle, views, report)
    assert calls.count(16) == 2
    fingerprints = dict.fromkeys(SHIFTED, _sha256(list(ids)))
    cache = SliceCache(tmp_path, {"files": files, "ids_sha256": fingerprints}, report)
    for key in SHIFTED:
        p, y = cache.load("cnn", 42, key, labels)
        np.testing.assert_allclose(p, softmax(np.eye(4), axis=1))
        np.testing.assert_array_equal(y, labels)
    rel = "cnn/seed-42/headline.npz"
    path = tmp_path / rel
    with np.load(path, allow_pickle=False) as arrays:
        assert set(arrays.files) == {"probabilities", "labels", "ids"}
        assert arrays["ids"].tolist() == list(ids)
    np.savez(path, ids=ids[::-1], labels=labels, probabilities=np.eye(4))
    with pytest.raises(ValueError, match="checksum"):
        cache.load("cnn", 42, "headline", labels)
    files[rel] = digest(path)
    with pytest.raises(ValueError, match="ID order"):
        cache.load("cnn", 42, "headline", labels)
