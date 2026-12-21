"""Offline OOD CLI, validation-only cutoffs, score archives and replay integrity."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from test_conformal_run import expanded as expanded

from scripts.expanded import choose_root
from src import cli
from src.evaluation.conformal_cache import SHIFTED, SliceCache
from src.evaluation.conformal_run import Sample
from src.evaluation.ood_cache import Replay
from src.evaluation.ood_run import View, _inputs, _measure, run
from src.utils.config import config, digest, read_json


@pytest.mark.usefixtures("expanded")
def test_offline_cli_preserves_source_and_records_single_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = choose_root(True, resume=True)
    before = {p: digest(p) for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "newsbench",
            "ood",
            "--smoke",
            "--model",
            "baseline",
            "--set",
            "ood.validation_fpr=0.1",
            "--set",
            "output=out",
        ],
    )
    cli.main()
    out = Path("out")
    manifest = read_json(out / "ood_manifest.json")
    assert manifest["profile"] == "smoke" and manifest["target_fpr"] == 0.1
    assert manifest["mlflow_run"] and "word_shuffle" in manifest["skipped"]
    assert all(digest(out / path) == sha for path, sha in manifest["files"].items())
    assert {p: digest(p) for p in root.rglob("*") if p.is_file()} == before
    with (out / "ood.csv").open(encoding="utf8", newline="") as handle:
        (row,) = csv.DictReader(handle)
    assert (row["model"], row["method"], row["evaluation"]) == ("baseline", "msp", "test")
    assert row["aggregation"] == "single" and row["threshold_std"] == ""
    assert row["auroc"] == row["fpr95"] == ""
    assert float(row["threshold"]) == pytest.approx(0.3)
    assert float(row["validation_fpr"]) == 0
    with np.load(out / "scores/baseline/seed-42.npz", allow_pickle=False) as scores:
        np.testing.assert_allclose(scores["test__msp"], 0.2)
        assert not scores["test__msp__flag"].any()
        assert "test__energy" not in scores.files
        assert scores["test__ids"].tolist() == ["0", "1", "2", "3"]
    with pytest.raises(FileExistsError):
        cli.main()


@pytest.mark.usefixtures("expanded")
def test_neural_seed_aggregation_and_saved_temperature() -> None:
    path = run(config(True, ["output=out"]), model="cnn", smoke=True)
    result = read_json(path)
    msp, energy = result["results"]
    assert energy["method"] == "energy" and abs(energy["threshold"]) < 1e-10
    assert msp["aggregation"] == "mean" and msp["n_runs"] == 3
    assert [r["seed"] for r in msp["per_seed"]] == [42, 43, 44]
    assert msp["flagged_rate"] == pytest.approx(0.25)
    assert msp["flagged_rate_std"] == pytest.approx(0.25)
    assert all(r["temperature"] == 2 for r in result["manifest"]["classifiers"])


def test_shifted_diagnostics_do_not_change_thresholds() -> None:
    def view(confidence: float) -> View:
        p = np.tile([confidence] + [(1 - confidence) / 3] * 3, (20, 1))
        return View(Sample(p, np.arange(20) % 4), np.arange(20).astype(str), np.log(p))

    views = {"val": view(0.8), "test": view(0.9), "huffpost_full": view(0.3)}
    rows, arrays = _measure(views, 1.0, 0.05)
    row = rows["msp", "huffpost_full"]
    assert row["auroc"] == 1 and row["fpr95"] == 0
    assert row["flagged_rate"] == row["error_recall"] == 1
    assert arrays["huffpost_full__msp__flag"].all()
    assert not arrays["test__msp__flag"].any()
    assert ("energy", "huffpost_full") in rows
    views.update(test=view(0.27), huffpost_full=view(0.95))
    changed, _ = _measure(views, 1.0, 0.05)
    assert changed["msp", "huffpost_full"]["auroc"] == 0
    for key in rows:
        assert rows[key]["threshold"] == changed[key]["threshold"]


def test_tampered_shuffle_archive_fails_before_scoring(tmp_path: Path) -> None:
    key = "cnn/seed-42/word_shuffle.npz"
    path = tmp_path / key
    path.parent.mkdir(parents=True)
    np.savez(path, logits=np.zeros((4, 4)))
    replay = Replay(tmp_path, {"files": {key: digest(path)}})
    assert replay.load("cnn", 42, "word_shuffle", 4).shape == (4, 4)
    np.savez(path, logits=np.ones((4, 4)))
    with pytest.raises(ValueError, match="checksum"):
        replay.load("cnn", 42, "word_shuffle", 4)


@pytest.mark.usefixtures("expanded")
def test_rechecks_shifted_probabilities_and_preserves_control_order() -> None:
    root = choose_root(True, resume=True)
    source = read_json(root / "manifest.json")
    identity = next(r for r in source["classifiers"] if r["model"] == "cnn")
    cache = MagicMock(spec=SliceCache)
    cache.folder = Path("probabilities")
    folder = cache.folder / "cnn/seed-42"
    folder.mkdir(parents=True)
    np.savez(folder / "huffpost_full.npz", ids=np.array(["a", "b", "d", "c"]))
    saved = np.tile([0.4, 0.2, 0.2, 0.2], (4, 1))
    cache.load.return_value = saved, np.arange(4)
    replay = MagicMock(spec=Replay)
    replay.index = {"max_abs_errors": {f"cnn/seed-42/{key}.npz": 0.0 for key in SHIFTED}}
    replay.load.return_value = 2 * np.log(saved)
    views, _ = _inputs(root, source, identity, {}, cache, replay)
    assert views["huffpost_full"].ids.tolist() == ["a", "b", "d", "c"]
    np.testing.assert_array_equal(views["word_shuffle"].ids, views["test"].ids)
    np.testing.assert_allclose(views["word_shuffle"].sample.probabilities, saved)
    # The stored comparison says zero, but the actual replay now disagrees.
    replay.load.return_value = np.log(saved)
    with pytest.raises(ValueError, match="probability difference"):
        _inputs(root, source, identity, {}, cache, replay)


@pytest.mark.usefixtures("expanded")
def test_protected_output_and_invalid_options() -> None:
    with pytest.raises(ValueError, match="protected"):
        run(config(True, ["output=runs/full/forbidden"]), model="baseline", smoke=True)
    with pytest.raises(ValueError, match="validation_fpr"):
        run(config(True, ["robustness.ood.validation_fpr=0"]), model="cnn", smoke=True)
    with pytest.raises(ValueError, match="fitted"):
        run(config(True), model="llm", smoke=True)
