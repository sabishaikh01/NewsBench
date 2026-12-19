"""Exercise the read-only command with tiny, local snapshots and no learned models."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from src import cli
from src.data import pipeline
from src.data.external import HuffPost
from src.evaluation import robustness as rb
from src.evaluation.metrics import Ints
from src.evaluation.robustness_data import build_external
from src.utils.config import RESULT_MODELS, config, digest, read_json, save_json


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DictConfig:
    monkeypatch.chdir(tmp_path)
    tracker = MagicMock()
    tracker.start_run.return_value.__enter__.return_value.info.run_id = "offline"
    monkeypatch.setitem(sys.modules, "mlflow", tracker)
    monkeypatch.setattr(rb, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "train", Mock(side_effect=AssertionError("training")))
    monkeypatch.setattr(pipeline, "prepare", Mock(side_effect=AssertionError("preparation")))
    cfg = config(True)
    cfg.output = "out"
    cfg.data.root = "tiny"
    return cfg


def _data(cfg: DictConfig) -> str:
    directory = Path(cfg.data.root) / "processed"
    directory.mkdir(parents=True)
    splits = {}
    for split in ("train", "val", "test"):
        frame = pd.DataFrame(
            dict(
                text=[f"{i} an article about {split}. More news." for i in range(4)],
                label=list(range(4)),
            )
        )
        path = directory / f"{split}.parquet"
        frame.to_parquet(path, index=False)
        splits[split] = {"sha256": digest(path)}
    save_json(
        directory / "manifest.json",
        dict(inputs=pipeline._inputs(cfg), splits=splits, version="tiny"),
    )
    return digest(directory / "manifest.json")


def _bundle(cfg: DictConfig, dataset: str, name: str = "baseline", seed: int | None = None) -> Path:
    out = Path(cfg.output)
    if seed is not None:
        out = out / f"seed-{seed}"
    folder = out / "models" / name
    folder.mkdir(parents=True)
    path = folder / ("pipeline.joblib" if name == "baseline" else "best.safetensors")
    path.write_bytes(b"fixture")
    snapshot = cfg.copy()
    snapshot.run_seed = seed
    save_json(folder / "config.json", OmegaConf.to_container(snapshot, resolve=True))
    save_json(folder / "stats.json", dict(version=digest(path), dataset=dataset))
    save_json(folder / "calibration.json", dict(temperature=2.0, fitted_on="val"))
    (out / "results.csv").write_text(
        f"model,macro_f1,temperature\n{name},1.0,2.0\n", encoding="utf8"
    )
    return folder


def _mock(monkeypatch: pytest.MonkeyPatch) -> Mock:
    def predict(texts: list[str], limit: int | None = None) -> Ints:
        if limit == 16:
            return np.zeros(len(texts), dtype=np.int64)
        return np.arange(len(texts), dtype=np.int64) % 4

    load = Mock()
    load.return_value.predict.side_effect = predict
    monkeypatch.setattr(rb, "load_scorer", load)
    return load


def test_offline_cli_loads_stored_artifacts_only(
    settings: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.evaluation import report

    for operation in ("evaluate", "cross_validate", "fit_temperature"):
        monkeypatch.setattr(report, operation, Mock(side_effect=AssertionError(operation)))
    folder = _bundle(settings, _data(settings))
    before = {p: digest(p) for p in folder.iterdir()}
    mock = _mock(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "newsbench",
            "robustness",
            "--model",
            "baseline",
            "--smoke",
            "--set",
            "data.root=tiny",
            "--set",
            "output=out",
            "--set",
            "device=cpu",
            "--set",
            "eval.bootstrap=51",
            "--set",
            "robustness.slices.seed=77",
        ],
    )
    cli.main()
    assert before == {p: digest(p) for p in folder.iterdir()}
    mock.assert_called_once()
    assert mock.call_args.args[3] == 2.0
    assert mock.call_args.kwargs["device"] == "cpu"
    # Clean, headline, three cuts, three typo levels and one shared external batch.
    assert mock.return_value.predict.call_count == 9
    root = Path(settings.output)
    manifest = read_json(root / "robustness_manifest.json")
    assert manifest["slice_seed"] == 77 and manifest["resamples"] == 51
    assert manifest["bootstrap_seed"] == 1729 and manifest["mlflow_run"] == "offline"
    assert manifest["external"]["source_kind"] == "smoke_fixture"
    assert manifest["bundles"][0]["version"] == digest(folder / "pipeline.joblib")
    assert manifest["bundles"][0]["stored_macro_f1"] == 1.0
    assert all(digest(root / p) == sha for p, sha in manifest["files"].items())
    rows = read_json(root / "robustness.json")["results"]
    by_name = {r["slice"]: r for r in rows}
    assert len(by_name) == 14
    assert by_name["clean"]["macro_f1"] == 1 and by_name["clean"]["drop"] == 0
    assert by_name["truncate_16"]["drop"] == pytest.approx(0.9)
    assert by_name["truncate_16"]["ci_method"] == "paired"
    assert by_name["huffpost_full"]["ci_method"] == "independent"
    assert by_name["huffpost_deduplicated_later"]["n"] == 8
    with (root / "robustness.csv").open(encoding="utf8") as f:
        assert [r["slice"] for r in csv.DictReader(f)] == list(by_name)
    cli.main()
    assert read_json(root / "robustness.json")["results"] == rows


def test_no_artifacts_never_loads_models_or_data(
    settings: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = _mock(monkeypatch)
    monkeypatch.setattr(rb, "load_external", Mock(side_effect=AssertionError("no evaluations")))
    rows = read_json(rb.run(settings, model="all", smoke=True))["results"]
    assert [r["model"] for r in rows] == list(RESULT_MODELS)
    assert all(r["status"] == "not run" and r["macro_f1"] is None and r["reason"] for r in rows)
    load.assert_not_called()


def test_no_smoke_fallback_for_real_external_data(
    settings: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.data import external

    monkeypatch.setattr(external, "urlopen", Mock(side_effect=AssertionError("network")))
    with pytest.raises(FileNotFoundError, match="Offline"):
        rb.load_external(settings, smoke=False, ag_manifest_sha256="fixture")
    cached = external.cache_path(settings)
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        rb.load_external(settings, smoke=True, ag_manifest_sha256="fixture")


def test_reproduction_fails_before_any_slice(
    settings: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bundle(settings, _data(settings))
    (Path(settings.output) / "results.csv").write_text(
        "model,macro_f1\nbaseline,0.95\n", encoding="utf8"
    )
    load = _mock(monkeypatch)
    with pytest.raises(ValueError, match="clean macro-F1 mismatch"):
        rb.run(settings, model="baseline", smoke=True)
    assert load.return_value.predict.call_count == 1
    assert not (Path(settings.output) / "robustness.json").exists()
    rb.check_clean("baseline", 42, 0.9220960041582095, 0.92210)
    with pytest.raises(ValueError, match="mismatch"):
        rb.check_clean("baseline", 42, 0.92209, 0.92210)


@pytest.mark.parametrize("model", ["baseline", "embed_lr"])
def test_sklearn_clean_tolerance_is_fixed(model: str) -> None:
    assert rb.check_clean(model, 42, 0.800005, 0.8) == 5e-6
    with pytest.raises(ValueError, match="clean macro-F1 mismatch"):
        rb.check_clean(model, 42, 0.8001, 0.8, neural_tolerance=0.01)


@pytest.mark.parametrize("model", rb.NEURAL_MODELS)
def test_neural_clean_tolerance_and_warning(model: str, caplog: pytest.LogCaptureFixture) -> None:
    rb.check_clean(model, 42, 0.8, 0.8)
    assert not caplog.records
    assert rb.check_clean(model, 42, 0.7999, 0.8) == 5e-4
    assert len(caplog.records) == 1 and caplog.records[0].levelname == "WARNING"
    assert f"{model} seed 42" in caplog.text and "difference -0.0001" in caplog.text
    rb.check_clean(model, 42, 0.8005, 0.8)
    with pytest.raises(ValueError, match="clean macro-F1 mismatch"):
        rb.check_clean(model, 42, 0.801, 0.8)
    with pytest.raises(ValueError, match="clean macro-F1 mismatch"):
        rb.check_clean(model, 42, 0.8005000000001, 0.8)


def test_bert_cpu_reproduction_and_override() -> None:
    scores = (0.9140427087, 0.9141787853)
    default = config().robustness.neural_clean_tolerance
    assert rb.check_clean("bert", 42, *scores, neural_tolerance=default) == 5e-4
    tighter = config(False, ["robustness.neural_clean_tolerance=0.0001"])
    with pytest.raises(ValueError, match="clean macro-F1 mismatch"):
        rb.check_clean(
            "bert", 42, *scores, neural_tolerance=tighter.robustness.neural_clean_tolerance
        )


def test_drops_use_reproduced_clean_and_record_difference(
    settings: DictConfig, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _bundle(settings, _data(settings), "bert")
    root = Path(settings.output)
    reference = root / "results.csv"
    reference.write_text("model,macro_f1,temperature\nbert,0.9999,2.0\n", encoding="utf8")
    before = digest(reference)
    mock = _mock(monkeypatch)
    settings.robustness.neural_clean_tolerance = 0.00005
    with pytest.raises(ValueError, match="clean macro-F1 mismatch"):
        rb.run(settings, model="bert", smoke=True)
    assert mock.return_value.predict.call_count == 1
    assert not (root / "robustness.json").exists()

    settings.robustness.neural_clean_tolerance = 0.0002
    result = read_json(rb.run(settings, model="bert", smoke=True))
    assert "bert seed 42" in caplog.text and "difference +0.0001" in caplog.text
    assert digest(reference) == before
    manifest = read_json(root / "robustness_manifest.json")
    assert result["manifest"]["bundles"] == manifest["bundles"]
    bundle = manifest["bundles"][0]
    assert bundle["stored_macro_f1"] == 0.9999
    assert bundle["reproduced_macro_f1"] == 1.0
    assert bundle["clean_macro_f1_diff"] == pytest.approx(0.0001)
    assert bundle["clean_tolerance"] == 0.0002
    for row in result["results"]:
        assert row["drop"] == pytest.approx(1.0 - row["macro_f1"])
        assert row["per_seed"][0]["drop"] == pytest.approx(row["drop"])
    headline = next(r for r in result["results"] if r["slice"] == "headline")
    assert headline["ci_low"] == headline["ci_high"] == headline["drop"] == 0.0
    for file in ("report.html", "MODEL_CARD.md"):
        assert "clean AG News macro-F1 reproduced in this run" in (root / file).read_text("utf8")


@pytest.mark.parametrize("bad", [-1e-4, float("nan"), float("inf"), True, 1])
def test_invalid_neural_tolerance_rejected(settings: DictConfig, bad: float) -> None:
    settings.robustness.neural_clean_tolerance = bad
    with pytest.raises(ValueError, match="neural_clean_tolerance"):
        rb.run(settings, model="bert", smoke=True)


def test_corruption_and_incomplete_calibration(
    settings: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _bundle(settings, _data(settings))
    load = _mock(monkeypatch)
    calibration = folder / "calibration.json"
    calibration.unlink()
    row = read_json(rb.run(settings, model="baseline", smoke=True))["results"][0]
    assert row["status"] == "not run" and "calibration.json" in row["reason"]
    save_json(calibration, dict(temperature=1, fitted_on="test"))
    with pytest.raises(ValueError, match="calibration"):
        rb.run(settings, model="baseline", smoke=True)
    (folder / "pipeline.joblib").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        rb.run(settings, model="baseline", smoke=True)
    load.assert_not_called()


def test_multi_seed_suite_uses_only_calibrated_seeds(
    settings: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _data(settings)
    _mock(monkeypatch)
    for seed in (42, 43, 44):
        folder = _bundle(settings, dataset, "distilbert", seed)
        if seed == 44:
            (folder / "calibration.json").unlink()
    output = rb.run(settings, model="distilbert", smoke=True)
    report = read_json(output)
    clean = report["results"][0]
    assert clean["seeds"] == [42, 43] and clean["n_runs"] == 2
    assert clean["aggregation"] == "mean ± std" and clean["macro_f1_std"] == 0
    assert "seed-44" in report["manifest"]["excluded_bundles"]["distilbert"][0]
    root = Path(settings.output)
    (root / "per_seed.csv").write_text(
        "model,seed,profile,macro_f1\ndistilbert,42,smoke,1.0\ndistilbert,43,smoke,0.9\n",
        encoding="utf8",
    )
    bundles, _ = rb._discover(settings, "distilbert", True)
    assert bundles[43].metadata["stored_macro_f1"] == 0.9
    (root / "seed-43/models/distilbert/calibration.json").unlink()
    selected, _ = rb._discover(settings, "distilbert", True)
    assert list(selected) == [42]


def test_external_subsamples_use_verified_ids_and_correct_local_indices() -> None:
    rows = [
        (f"Article {year} {topic} {number}", topic, f"{year}-01-01")
        for year in (2016, 2021)
        for topic in range(4)
        for number in range(2 + topic)
    ]
    frame = pd.DataFrame(rows, columns=["text", "label", "date"])
    data = HuffPost(frame, {}, tuple(f"id-{i}" for i in range(len(frame))))

    def views(seed: int) -> rb.ExternalViews:
        return build_external(
            data, frozenset({"id-0"}), cutoff="2018-01-01", seed=seed, smoke=False
        )

    result = views(42)
    assert result.metadata == views(42).metadata
    assert (
        result.metadata["views"]["huffpost_full"]["balanced_ids_sha256"]
        != views(43).metadata["views"]["huffpost_full"]["balanced_ids_sha256"]
    )
    assert len(result.texts) == len(rows)
    for key, (index, balanced) in result.views.items():
        if "deduplicated" in key:
            assert 0 not in index
        assert np.ptp(np.bincount(result.labels[index][balanced])) == 0
        if key.endswith("earlier"):
            assert all(result.texts[i].startswith("Article 2016") for i in index)
        if key.endswith("later"):
            assert all(result.texts[i].startswith("Article 2021") for i in index)
    assert len(result.views["huffpost_full"][1]) == 16
    assert len(result.views["huffpost_deduplicated"][1]) == 12


def test_incorrect_dataset_rejected_before_inference(
    settings: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    _data(settings)
    _bundle(settings, "wrong-manifest")
    load = _mock(monkeypatch)
    with pytest.raises(ValueError, match="different dataset"):
        rb.run(settings, model="baseline", smoke=True)
    load.assert_not_called()


def test_cuda_alias_forwarded_without_touching_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    mock = Mock()
    monkeypatch.setattr(rb, "run", mock)
    monkeypatch.setattr(
        sys, "argv", ["newsbench", "robustness", "--model", "deberta", "--set", "device=cuda"]
    )
    cli.main()
    assert mock.call_args.args[0].robustness.device == "cuda"
    assert mock.call_args.kwargs == {"model": "deberta", "smoke": False}
