"""Run the offline CLI on saved arrays only. No data files or model weights are needed."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src import cli
from src.evaluation.conformal_run import run
from src.utils.config import config, digest, read_json, save_json


@pytest.fixture
def expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    tracking = MagicMock()
    tracking.start_run.return_value.__enter__.return_value.info.run_id = "test-conformal"
    monkeypatch.setitem(sys.modules, "mlflow", tracking)
    root = Path("runs/expanded-smoke-20261220-010101")
    root.mkdir(parents=True)
    Path("runs/last_expanded_smoke_path.txt").write_text(root.as_posix(), encoding="utf8")
    splits = {
        "val": {"rows": 21, "view_sha256": "validation"},
        "test": {"rows": 4, "view_sha256": "test"},
    }
    classifiers = []
    for model, seed in [("baseline", 42), ("cnn", 42), ("cnn", 43), ("cnn", 44)]:
        folder = root / "neural" / f"seed-{seed}" / "models" / model
        folder.mkdir(parents=True)
        # The saved temperature of two must undo the factor of two on these logits.
        val = np.tile([0.7, 0.1, 0.1, 0.1], (21, 1))
        test = np.tile([0.8, 0.1, 0.05, 0.05], (4, 1))
        test[: seed - 42] = 0.25
        np.savez(
            folder / "predictions.npz",
            val_labels=np.zeros(21, dtype=np.int64),
            val_logits=2 * np.log(val),
            test_labels=np.arange(4),
            test_logits=2 * np.log(test),
        )
        save_json(folder / "calibration.json", {"temperature": 2, "fitted_on": "val"})
        save_json(folder / "config.json", {"run_seed": seed})
        save_json(folder / "stats.json", {"version": "version"})
        save_json(
            folder / "run.json",
            dict(
                model=model,
                seed=seed,
                split_seed=42,
                dataset="dataset",
                weights="version",
                mlflow_run="training",
                val_view_sha256="validation",
                test_view_sha256="test",
            ),
        )
        files = ("predictions.npz", "run.json", "config.json", "stats.json")
        save_json(folder / "completed.json", {key: digest(folder / key) for key in files})
        classifiers.append(
            dict(
                model=model,
                seed=seed,
                version="version",
                training_run="training",
                calibration_sha256=digest(folder / "calibration.json"),
                config_sha256=digest(folder / "config.json"),
            )
        )
    save_json(
        root / "manifest.json",
        dict(
            kind="combined-fitted-model-comparison",
            smoke=True,
            split_seed=42,
            dataset="dataset",
            classifiers=classifiers,
            splits=splits,
        ),
    )
    return root


def test_offline_cli(expanded: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = {p: digest(p) for p in expanded.rglob("*") if p.is_file()}
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "newsbench",
            "conformal",
            "--smoke",
            "--model",
            "baseline",
            "--set",
            "conformal.alpha=0.2",
            "--set",
            "conformal.max_set_size=2",
            "--set",
            "output=out",
        ],
    )
    cli.main()
    out = Path("out")
    sidecar = read_json(out / "conformal_manifest.json")
    assert sidecar["profile"] == "smoke" and sidecar["mlflow_run"] == "test-conformal"
    assert sidecar["alpha"] == 0.2 and sidecar["max_set_size"] == 2
    assert [s["seed"] for s in sidecar["stratified_splits"]] == list(range(1729, 1749))
    summary = read_json(out / "conformal.json")["split_study"]
    assert len(summary) == 2
    assert all(len(item["per_split"]) == 20 for item in summary)
    assert all(item["test_seed_std"] is None for item in summary)
    assert "conformal_splits.csv" in sidecar["files"]
    assert set(sidecar["skipped"]) == {"huffpost_full", "headline", "truncate_16", "typos_0.05"}
    assert all(digest(out / k) == h for k, h in sidecar["files"].items())
    with (out / "conformal.csv").open(encoding="utf8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert all(r["aggregation"] == "single" and r["coverage_std"] == "" for r in rows)
    for r in rows:
        expected = 0.3 if r["method"] == "lac" else 0.7
        assert float(r["threshold"]) == pytest.approx(expected)
        assert int(r["n_calibration"]) == (21 if r["calibration"] == "full" else 10)
        assert int(r["n"]) == (11 if r["evaluation"] == "val_check" else 4)
    assert before == {p: digest(p) for p in expanded.rglob("*") if p.is_file()}
    assert not Path("runs/full").exists()
    with pytest.raises(FileExistsError, match="overwrite"):
        cli.main()


def test_seed_summary_and_no_test_calibration(expanded: Path) -> None:
    cfg = config(True, ["output=null", "robustness.conformal.split_validation=false"])
    output = run(cfg, model="cnn", smoke=True)
    assert output.parent.parent == expanded.resolve()
    results = read_json(output)["results"]
    assert len(results) == 2
    lac = next(r for r in results if r["method"] == "lac")
    assert lac["threshold"] == pytest.approx(0.3)
    assert lac["threshold_std"] == 0
    assert [x["review_rate"] for x in lac["per_seed"]] == [0, 0.25, 0.5]
    assert lac["review_rate"] == lac["review_rate_std"] == 0.25
    assert lac["seeds"] == "42,43,44"


@pytest.mark.parametrize("missing", ["calibration.json", "predictions.npz"])
def test_missing_artifacts_stop_before_publication(expanded: Path, missing: str) -> None:
    (expanded / "neural/seed-42/models/baseline" / missing).unlink()
    with pytest.raises(FileNotFoundError):
        run(config(True, ["output=out"]), model="baseline", smoke=True)
    assert not Path("out").exists()


def test_reject_stale_calibration_and_protected_output(expanded: Path) -> None:
    with pytest.raises(ValueError, match="protected"):
        run(config(True, ["output=runs/full/new"]), model="baseline", smoke=True)
    assert not Path("runs/full").exists()
    path = expanded / "neural/seed-42/models/baseline/calibration.json"
    save_json(path, {"temperature": 9, "fitted_on": "val"})
    with pytest.raises(ValueError, match="checksum"):
        run(config(True, ["output=out"]), model="baseline", smoke=True)
    assert not Path("out").exists()
