"""Offline tests using deterministic four-topic logits and a miniature text corpus."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import f1_score

from src.evaluation.metrics import LABELS, comparisons, fit_temperature, nll, reliability
from src.evaluation.report import evaluate
from src.utils.config import digest, read_json, save_json


def test_scaling_preserves_ranking_and_does_not_hurt_validation() -> None:
    y = np.arange(20, dtype=np.int64) % 4
    logits = np.eye(4)[y] * 16.0
    logits[0] = logits[1]
    temp = fit_temperature(logits, y)
    assert temp > 1
    assert nll(logits / temp, y) < nll(logits, y)
    np.testing.assert_array_equal((logits / temp).argmax(1), logits.argmax(1))
    assert np.isfinite(nll(logits * 10_000, y))


def test_calibration_includes_unit_confidence() -> None:
    y = np.arange(4, dtype=np.int64)
    bins, ece = reliability(np.eye(4)[y], y)
    assert bins["count"].sum() == 4
    assert bins["bin"].tolist() == [9]
    assert ece == 0
    _, wrong = reliability(np.eye(4)[(y + 1) % 4], y)
    assert wrong == 1


def test_paired_resampling_and_holm() -> None:
    y = np.arange(100, dtype=np.int64) % 4
    other = y.copy()
    other[:15] = 3
    models = {"a": y, "b": y, "c": other}
    frame = comparisons(y, models, 100, 76)
    pd.testing.assert_frame_equal(frame, comparisons(y, models, 100, 76))
    assert frame.loc[0, "ci_low"] == frame.loc[0, "ci_high"] == 0
    assert frame.loc[0, "mcnemar_p"] == 1.0
    expected = 1 - f1_score(y, other, average="macro")
    assert frame.loc[1, "macro_f1_delta"] == pytest.approx(expected)
    assert frame.loc[1, "holm_p"] == pytest.approx(3 * frame.loc[1, "mcnemar_p"])
    assert comparisons(y, {"a": y}, 100, 76).empty


def _fixture(root: Path) -> tuple[DictConfig, dict[str, pd.DataFrame]]:
    cfg = OmegaConf.create(
        {"seed": 24, "output": str(root), "eval": {"target": 0.9, "folds": 2, "bootstrap": 100}}
    )
    splits = {}
    for name in ("train", "val", "test"):
        labels = np.arange(24, dtype=np.int64) % 4
        texts = [f"{LABELS[label]} article {i} {name}" for i, label in enumerate(labels)]
        splits[name] = pd.DataFrame({"text": texts, "label": labels})
    return cfg, splits


def _save_prediction(root: Path, name: str, corrupt: str = "") -> Path:
    folder = root / "models" / name
    folder.mkdir(parents=True)
    y = np.arange(24, dtype=np.int64) % 4
    val = np.eye(4)[y]
    test = val.copy()
    if name == "cnn":
        test[0] = test[1]
    if corrupt == "logits":
        test[1, 0] = np.nan
    np.savez(
        folder / "predictions.npz",
        test_logits=test,
        val_logits=val,
        test_labels=y[::-1] if corrupt == "labels" else y,
        val_labels=y,
    )
    stats = {"params": 5, "trainable_params": 5, "train_seconds": 0.1, "latency_ms": 0.5}
    (folder / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    return folder


def test_report_contains_measured_scores_and_errors(tmp_path: Path) -> None:
    cfg, splits = _fixture(tmp_path)
    baseline = _save_prediction(tmp_path, "baseline")
    cnn = _save_prediction(tmp_path, "cnn")
    cfg.data = {"root": str(tmp_path)}
    manifest = tmp_path / "processed" / "manifest.json"
    save_json(manifest, {"version": "miniature", "inputs": {"revision": "unit-test"}})
    stats = cnn / "stats.json"
    save_json(stats, {**read_json(stats), "dataset": digest(manifest)})
    table = evaluate(cfg, splits).set_index("model")
    assert table.loc["baseline", "macro_f1"] == 1
    assert table.loc["cnn", "accuracy"] == pytest.approx(23 / 24)
    assert table.loc["cnn", "temperature"] == table.loc["baseline", "temperature"]
    assert json.loads((cnn / "calibration.json").read_text())["fitted_on"] == "val"
    assert json.loads((cnn / "errors.jsonl").read_text())["row"] == 0
    assert (baseline / "diagnostics.png").stat().st_size > 1000
    assert len(pd.read_csv(tmp_path / "comparisons.csv")) == 1
    assert pd.read_csv(tmp_path / "baseline_cv.csv")["n_eval"].sum() == len(splits["train"])
    assert "miniature" in (tmp_path / "MODEL_CARD.md").read_text(encoding="utf-8")
    save_json(manifest, {"version": "updated", "inputs": {"revision": "unit-test"}})
    with pytest.raises(ValueError, match="dataset manifest"):
        evaluate(cfg, splits)


@pytest.mark.parametrize(("corrupt", "message"), [("labels", "label order"), ("logits", "logits")])
def test_invalid_predictions_fail_before_reporting(
    tmp_path: Path, corrupt: str, message: str
) -> None:
    cfg, splits = _fixture(tmp_path)
    _save_prediction(tmp_path, "cnn", corrupt)
    with pytest.raises(ValueError, match=message):
        evaluate(cfg, splits)
    assert not (tmp_path / "results.csv").exists()
