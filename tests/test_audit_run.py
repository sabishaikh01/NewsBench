"""Exercise the real fold fits and reporting with a tiny frozen vocabulary fixture."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from omegaconf import DictConfig

from src import cli
from src.data import pipeline
from src.evaluation import audit_run as runner
from src.evaluation.audit import audit_scores
from src.evaluation.report import baseline_folds
from src.utils.config import config, digest, read_json, save_json

TOPICS = (
    "diplomacy elections treaty",
    "football striker stadium",
    "finance earnings shares",
    "software hardware processors",
)


def _frame(split: str, n: int) -> pd.DataFrame:
    labels = np.arange(n) % 4
    texts = [f"{TOPICS[k]} {TOPICS[k]} PRIVATE {split}row{i}" for i, k in enumerate(labels)]
    if split == "train":
        labels[3] = 2  # A technology article recorded as Business.
    return pd.DataFrame({"text": texts, "label": labels})


def _encoder(texts: list[str], cfg: DictConfig, device: str) -> NDArray[np.float32]:
    assert device == "cpu"
    assert all("trainrow" in text for text in texts)
    return np.array(
        [[float(text.startswith(t)) for t in TOPICS] for text in texts], dtype=np.float32
    )


@pytest.fixture
def local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.chdir(tmp_path)
    tracking = MagicMock()
    tracking.start_run.return_value.__enter__.return_value.info.run_id = "local-audit"
    monkeypatch.setitem(sys.modules, "mlflow", tracking)
    monkeypatch.setattr(runner, "_encode", _encoder)
    monkeypatch.setattr(pipeline, "prepare", Mock(side_effect=AssertionError("No preparation")))
    cfg = config(True)
    root = Path(cfg.data.root) / "processed"
    root.mkdir(parents=True)
    parts = {}
    for split, n in (("train", 128), ("val", 32), ("test", 32)):
        path = root / f"{split}.parquet"
        _frame(split, n).to_parquet(path, index=False)
        parts[split] = {"sha256": digest(path)}
    save_json(root / "manifest.json", {"inputs": pipeline._inputs(cfg), "splits": parts})
    return tracking


def test_shared_folds_rebuild_tfidf_and_flag_planted_error(local: MagicMock) -> None:
    train = _frame("train", 128)
    cfg = config(True)
    a, b, assigned = runner.out_of_fold(train, cfg, "cpu")
    for fold, (fit, holdout, model) in enumerate(baseline_folds(train, 5, 42, 4.0), 1):
        assert np.all(assigned[holdout] == fold)
        assert not set(fit).intersection(holdout)
        assert all(f"trainrow{i}" not in model["tfidf"].vocabulary_ for i in holdout)
        np.testing.assert_allclose(a[holdout], model.predict_proba(train.iloc[holdout].text))
    flags, _ = audit_scores(train.label.to_numpy(), a, b)
    assert flags.train_id.tolist() == [3]
    assert flags.suggested_label.tolist() == ["Sci/Tech"]
    repeated = runner.out_of_fold(train, cfg, "cpu")
    for before, after in zip((a, b, assigned), repeated, strict=True):
        np.testing.assert_array_equal(before, after)


def test_audit_cli_only_review_has_text(local: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    source = Path("runs/smoke/data/processed")
    before = {p: digest(p) for p in source.iterdir()}
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "newsbench",
            "audit",
            "--smoke",
            "--set",
            "audit.device=cpu",
            "--set",
            "audit.seed=43",
            "--set",
            "output=runs/audit-test",
        ],
    )
    cli.main()
    target = Path("runs/audit-test")
    manifest = read_json(target / "audit_manifest.json")
    assert manifest["profile"] == "smoke" and manifest["mlflow_run"] == "local-audit"
    assert manifest["seed"] == 43 and sum(manifest["fold_sizes"]) == 128
    assert manifest["summary"]["flagged"] == 1
    assert manifest["diagnostic"]["original"]["n_train"] == 128
    assert manifest["diagnostic"]["without_flagged"]["n_train"] == 127
    assert manifest["review_rows"] == 1
    assert all(digest(target / key) == value for key, value in manifest["files"].items())
    assert {p: digest(p) for p in source.iterdir()} == before
    review = pd.read_csv(target / "audit_review.csv", keep_default_na=False)
    assert review.human_label.tolist() == [""]
    assert review.text.tolist() == [_frame("train", 128).iloc[3].text]
    assert set(p.name for p in target.iterdir()) == {
        "audit.csv",
        "audit_review.csv",
        "audit_manifest.json",
    }
    for name in ("audit.csv", "audit_manifest.json"):
        assert "PRIVATE" not in (target / name).read_text("utf8")
    assert {Path(c.args[0]).name for c in local.log_artifact.call_args_list} == {
        "audit.csv",
        "audit_manifest.json",
    }
    assert not local.log_artifacts.called
    with pytest.raises(FileExistsError):
        cli.main()


def test_review_is_capped_and_ranked(local: MagicMock) -> None:
    cfg = config(True, ["output=runs/audit-ranked"])
    train = _frame("train", 128)
    labels = train.label.to_numpy()
    probs = np.zeros((len(labels), 4))
    rows = np.arange(len(labels))
    probs[rows, labels] = np.linspace(0.15, 0.01, len(labels))
    probs[rows, (labels + 1) % 4] = 1 - probs[rows, labels]
    flags, summary = audit_scores(labels, probs, probs)
    comparison = {
        name: {"val_macro_f1": 0.0, "test_macro_f1": 0.0}
        for name in ("original", "without_flagged", "delta")
    }
    path = runner._publish(cfg, {}, flags, train, summary, comparison)
    review = pd.read_csv(path.parent / "audit_review.csv", keep_default_na=False)
    assert review.train_id.tolist() == list(range(127, 87, -1))
    assert review.text.tolist() == train.iloc[review.train_id].text.tolist()
    assert (review.human_label == "").all()


def test_refuses_paths_outside_new_runs_child(local: MagicMock) -> None:
    for target in ("public", "runs/../reports", "runs/full", "runs/smoke/data", "runs/smoke"):
        with pytest.raises(ValueError, match="output"):
            runner.run(config(True, [f"output={target}"]), smoke=True)
    with pytest.raises(ValueError, match="agreement"):
        runner.run(config(True, ["output=runs/safe", "robustness.audit.agreement=1.1"]), smoke=True)
