"""Offline contract checks with a tiny TF-IDF graph and a validation-only archive."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from src import cli
from src.evaluation.reliability_sidecar import generate
from src.inference.api import create_app
from src.inference.linear import GRAPH, linear_graph
from src.inference.predictor import LABELS
from src.inference.reliability import CHECKSUM, SIDECAR, Thresholds
from src.utils.config import ROOT, digest, read_json, save_json


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """At temperature 2, 'sport' has probabilities (1, 9, 1, 1) / 12."""
    folder = tmp_path / "bundle"
    baseline = tmp_path / "models/baseline"
    processed = tmp_path / "data/processed"
    for path in (folder, baseline, processed):
        path.mkdir(parents=True)
    linear_graph(np.array([[0], [2 * np.log(9)], [0], [0]]), np.zeros(4), folder / GRAPH)
    save_json(folder / "tokenizer.json", {"terms": ["sport"], "idf": [1.0]})
    labels = np.arange(20) % 4
    val = processed / "val.parquet"
    pd.DataFrame({"label": labels}).to_parquet(val)
    save_json(
        processed / "manifest.json",
        {
            "inputs": {"classes": LABELS},
            "splits": {"val": {"rows": 20, "sha256": digest(val)}},
        },
    )
    # All true classes have probabilities 0.50, 0.52, ..., 0.88. No test arrays exist.
    p = 0.5 + np.arange(20) * 0.02
    probs = np.repeat(((1 - p) / 3)[:, None], 4, axis=1)
    probs[np.arange(20), labels] = p
    np.savez(baseline / "predictions.npz", val_labels=labels, val_logits=2 * np.log(probs))
    (baseline / "pipeline.joblib").write_bytes(b"hash only, never deserialize")
    version = digest(baseline / "pipeline.joblib")
    dataset = digest(processed / "manifest.json")
    save_json(baseline / "stats.json", {"version": version, "dataset": dataset})
    save_json(baseline / "calibration.json", {"temperature": 2.0, "fitted_on": "val"})
    save_json(
        folder / "manifest.json",
        {
            "version": "fixture-v1",
            "graph": GRAPH,
            "labels": LABELS,
            "temperature": 2.0,
            "max_length": 4096,
            "source_model": version,
            "data_version": dataset,
            "sha256": {f: digest(folder / f) for f in (GRAPH, "tokenizer.json")},
        },
    )
    return folder


@pytest.fixture
def thresholds(bundle: Path) -> Thresholds:
    return generate(bundle, bundle.parent / "models/baseline", bundle.parent / "data/processed")


def test_cli_deterministic_validation_only(
    bundle: Path, thresholds: Thresholds, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ceil(21 * .9) = 19, so LAC uses the second-smallest true probability.
    assert thresholds.lac_quantile == pytest.approx(1 - 0.52)
    assert thresholds.ood_threshold == pytest.approx(0.52)
    assert thresholds.validation_sha256 == digest(bundle.parent / "data/processed/val.parquet")
    assert thresholds.n_validation == 20
    assert (bundle / CHECKSUM).read_text() == digest(bundle / SIDECAR)
    before = {p.name: digest(p) for p in bundle.iterdir()}
    monkeypatch.delenv("BUNDLE_DIR", raising=False)
    monkeypatch.chdir(bundle.parent)
    monkeypatch.setattr(sys, "argv", ["newsbench", "reliability-sidecar", "--set", "output=."])
    cli.main()
    assert {p.name: digest(p) for p in bundle.iterdir()} == before


@pytest.mark.parametrize("problem", ["temperature", "labels", "validation", "source"])
def test_generation_rejects_mismatch(bundle: Path, problem: str) -> None:
    baseline = bundle.parent / "models/baseline"
    processed = bundle.parent / "data/processed"
    if problem == "temperature":
        save_json(baseline / "calibration.json", {"temperature": 1.0, "fitted_on": "val"})
    elif problem == "labels":
        np.savez(
            baseline / "predictions.npz", val_labels=np.zeros(20), val_logits=np.zeros((20, 4))
        )
    elif problem == "validation":
        (processed / "val.parquet").write_bytes(b"wrong split")
    else:
        (baseline / "pipeline.joblib").write_bytes(b"wrong pipeline")
    with pytest.raises(ValueError):
        generate(bundle, baseline, processed)
    assert not (bundle / SIDECAR).exists()


def test_old_response_schema_snapshot() -> None:
    schemas = create_app().openapi()["components"]["schemas"]
    prediction = schemas["Prediction"]
    optional = prediction["properties"].pop("reliability")
    assert {"type": "null"} in optional["anyOf"]
    assert prediction == {
        "type": "object",
        "title": "Prediction",
        "description": "One prediction with calibrated probabilities in manifest order.",
        "required": ["label", "confidence", "probabilities", "version"],
        "properties": {
            "label": {"type": "string", "title": "Label"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1, "title": "Confidence"},
            "probabilities": {
                "type": "object",
                "title": "Probabilities",
                "additionalProperties": {"type": "number"},
            },
            "version": {"type": "string", "title": "Version"},
        },
    }
    assert schemas["BatchResponse"] == {
        "type": "object",
        "title": "BatchResponse",
        "required": ["predictions"],
        "properties": {
            "predictions": {
                "type": "array",
                "items": {"$ref": "#/components/schemas/Prediction"},
                "title": "Predictions",
            }
        },
    }


def test_boundaries_and_multiple_labels(thresholds: Thresholds) -> None:
    cutoffs = thresholds.model_copy(update={"lac_quantile": 0.625, "ood_threshold": 0.5})
    # Both 1 - 0.5 and 1 - 0.375 meet the LAC cutoff. MSP equals its cutoff.
    item = cutoffs.signals(dict(zip(LABELS, [0.5, 0.375, 0.125, 0.0], strict=True)))
    assert item.prediction_set == ["World", "Sports"]
    assert item.set_size == 2 and item.needs_review and not item.ood_flag


@pytest.mark.usefixtures("thresholds")
def test_read_only_single_batch_and_limits(bundle: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = OmegaConf.load(ROOT / "docker-compose.yml").services.api
    assert service.read_only and service.volumes[0].read_only
    assert service.volumes[0].target == "/bundle"
    before = {p.name: (digest(p), p.stat().st_mtime_ns) for p in bundle.iterdir()}
    original_open = Path.open

    def read_only(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if path.is_relative_to(bundle):
            assert mode in ("r", "rb")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", read_only)
    with TestClient(create_app(bundle)) as client:
        single = client.post("/predict", json={"text": "sport"}).json()
        assert single["label"] == "Sports" and single["version"] == "fixture-v1"
        assert single["confidence"] == pytest.approx(0.75)
        assert list(single["probabilities"].values()) == pytest.approx(
            [1 / 12, 0.75, 1 / 12, 1 / 12]
        )
        assert single["reliability"] == {
            "prediction_set": ["Sports"],
            "set_size": 1,
            "needs_review": False,
            "ood_score": single["confidence"],
            "ood_flag": False,
        }
        batch = client.post("/batch", json={"texts": ["unknown", "sport"]}).json()
        low, high = batch["predictions"]
        assert high == single
        assert low["reliability"] == {
            "prediction_set": [],
            "set_size": 0,
            "needs_review": True,
            "ood_score": 0.25,
            "ood_flag": True,
        }
        for item in (low, high):
            r = item["reliability"]
            assert type(r["set_size"]) is int and type(r["ood_score"]) is float
            assert type(r["needs_review"]) is bool and type(r["ood_flag"]) is bool
        assert client.post("/batch", json={"texts": ["x" * 4096] * 32}).status_code == 200
        assert client.post("/batch", json={"texts": ["x"] * 33}).status_code == 422
        assert client.post("/predict", json={"text": "x" * 4097}).status_code == 422
        assert client.post("/predict", json={"text": "x" * (2**21)}).status_code == 413
    assert {p.name: (digest(p), p.stat().st_mtime_ns) for p in bundle.iterdir()} == before


@pytest.mark.usefixtures("thresholds")
@pytest.mark.parametrize("problem", ["absent", "no_digest", "modified", "invalid", "stale"])
def test_optional_failure(bundle: Path, problem: str, caplog: pytest.LogCaptureFixture) -> None:
    path, checksum = bundle / SIDECAR, bundle / CHECKSUM
    if problem == "absent":
        path.unlink()
    elif problem == "no_digest":
        checksum.unlink()
    elif problem == "modified":
        path.write_bytes(path.read_bytes() + b" ")
    elif problem == "invalid":
        path.write_text(json.dumps({"alpha": 0.2}))
        checksum.write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    else:
        manifest = bundle / "manifest.json"
        save_json(manifest, {**read_json(manifest), "temperature": 1.5})
    with TestClient(create_app(bundle)) as client:
        assert client.get("/health").status_code == 200
        single = client.post("/predict", json={"text": "sport"}).json()
        assert single["label"] == "Sports" and single["reliability"] is None
        batch = client.post("/batch", json={"texts": ["sport", "unknown"]}).json()
        assert [p["reliability"] for p in batch["predictions"]] == [None, None]
    assert caplog.text.count("Returning null reliability") == 1
