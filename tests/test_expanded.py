"""Offline checks of the complete expanded layout, using tiny saved logits."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from scripts import combine_expanded as combine
from scripts import expanded, report
from src.evaluation.pareto import LATENCY_METHOD, chart_data, read_rows
from src.training.multiseed import _manifest, suite_config
from src.training.records import view_sha256
from src.utils.config import (
    FITTED_MODELS,
    NEURAL_MODELS,
    digest,
    read_json,
    save_json,
)


def test_step_a_paths_survive_new_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    full = expanded.choose_root(False, False)
    smoke = expanded.choose_root(True, False)
    assert smoke != full
    pointer = tmp_path / "runs/last_expanded_path.txt"
    assert pointer.read_text("utf8").strip() == full.as_posix()
    assert expanded.choose_root(False, True) == full
    assert expanded.choose_root(True, True) == smoke
    for unsafe in (smoke.as_posix(), "runs/full", "..", "runs/expanded-20261220-120000"):
        pointer.write_text(unsafe, encoding="utf8")
        with pytest.raises(ValueError, match="resume path"):
            expanded.choose_root(False, True)


@pytest.fixture
def suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "expanded-smoke"
    source = root / "neural"
    cfg = suite_config(True, [f"output={source.as_posix()}"])
    labels = np.arange(8) % 4
    frames = {
        part: pd.DataFrame({"text": [f"{part} article {i}" for i in range(8)], "label": labels})
        for part in ("train", "val", "test")
    }
    monkeypatch.setattr(combine, "fixed_splits", lambda *_: frames)
    dataset = tmp_path / "data/processed/manifest.json"
    save_json(dataset, {"splits": {k: {"sha256": k} for k in frames}})
    save_json(source / "manifest.json", _manifest(cfg, frames, "neural", True))
    views = {f"{key}_view_sha256": view_sha256(frame) for key, frame in frames.items()}
    references = ["model,seed,profile,macro_f1"]
    for model in FITTED_MODELS:
        for seed in cfg.multiseed.seeds if model in NEURAL_MODELS else [42]:
            folder = source / f"seed-{seed}" / "models" / model
            cfg.run_seed = seed
            save_json(folder / "config.json", OmegaConf.to_container(cfg))
            weights = folder / ("best.safetensors" if model in NEURAL_MODELS else "pipeline.joblib")
            weights.write_bytes(f"{model}-{seed}".encode())
            save_json(
                folder / "stats.json",
                dict(
                    dataset=digest(dataset),
                    version=digest(weights),
                    train_seconds=1,
                    params=120,
                    trainable_params=12,
                    latency_ms=0.25,
                    latency_method=LATENCY_METHOD,
                    bench_runs=100,
                    warmup_runs=3,
                ),
            )
            save_json(
                folder / "run.json",
                dict(model=model, seed=seed, split_seed=42, dataset=digest(dataset), **views),
            )
            save_json(folder / "calibration.json", {"temperature": 1.0, "fitted_on": "val"})
            logits = np.eye(4)[labels]
            np.savez(
                folder / "predictions.npz",
                val_labels=labels,
                test_labels=labels,
                val_logits=logits,
                test_logits=logits,
            )
            if model != "embed_lr":
                references.append(f"{model},{seed},smoke,1.0")
    (source / "per_seed.csv").write_text("\n".join(references), encoding="utf8")
    (source / "seed-42/results.csv").write_text(
        "model,profile,macro_f1\nbaseline,smoke,1.0\nembed_lr,smoke,1.0\n", encoding="utf8"
    )
    return root


def test_combine_and_render_smoke(suite: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = digest(suite / "neural/per_seed.csv")
    monkeypatch.setattr(sys, "argv", ["combine_expanded", str(suite), "--smoke"])
    combine.main()
    assert digest(suite / "neural/per_seed.csv") == original
    rows = read_rows(suite / "per_seed.csv")
    assert len(rows) == 20 and {r["profile"] for r in rows} == {"smoke"}
    points = chart_data(read_rows(suite / "results.csv"), "smoke")
    assert {p.model for p in points} == set(FITTED_MODELS)
    assert all(p.runs == (3 if p.model in NEURAL_MODELS else 1) for p in points)
    assert not combine.verified_robustness(suite, True)

    manifest = read_json(suite / "manifest.json")
    saved = {
        "profile": "smoke",
        "ag_news": {"test_view_sha256": manifest["splits"]["test"]["view_sha256"]},
        "bundles": manifest["classifiers"],
        "slice_seed": 42,
        "bootstrap_seed": 1729,
        "resamples": 100,
    }
    results = [
        dict(
            profile="smoke",
            model=name,
            slice="clean",
            status="measured",
            source="ag_news",
            macro_f1=1.0,
            n=8,
        )
        for name in FITTED_MODELS
    ]
    path = suite / "robustness-20261219-150000/robustness.json"
    save_json(path, {"manifest": saved, "results": results})
    assert combine.verified_robustness(suite, True)
    monkeypatch.setattr(sys, "argv", ["report", "smoke", "--run-dir", str(suite)])
    report.main()
    for filename in ("report.html", "MODEL_CARD.md"):
        text = (suite / filename).read_text("utf8")
        assert "Smoke results only" in text and "Robustness" in text
    saved["bundles"][0]["version"] = "changed"
    save_json(path, {"manifest": saved, "results": results})
    assert not combine.verified_robustness(suite, True)


def test_combine_rejects_mismatch_before_publication(suite: Path) -> None:
    with pytest.raises(ValueError, match="profile"):
        combine.combine(suite)
    broken = suite / "neural/seed-44/models/deberta/calibration.json"
    broken.unlink()
    with pytest.raises(ValueError, match="deberta"):
        combine.combine(suite, True)
    assert not (suite / "results.csv").exists()
    assert not (suite / "manifest.json").exists()
