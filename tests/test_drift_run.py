"""Offline semantic CLI, paired sampling, privacy and Evidently decision checks."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig

from src import cli
from src.data.external import HuffPost
from src.evaluation import drift_run as dr
from src.evaluation.drift_semantic import Embeddings
from src.inference.monitor import _features, descriptor_test
from src.utils.config import config, digest, read_json


def test_draw_plan_is_paired_balanced_and_repeatable() -> None:
    labels = np.tile(np.arange(4), 25)
    opts = config(True).robustness.semantic
    plan = dr._plan(labels, 50, opts)
    repeated = dr._plan(labels, 50, opts)
    assert len(plan) == 21
    for a, b in zip(plan, repeated, strict=True):
        np.testing.assert_array_equal(a.indices, b.indices)
        assert a.seed == b.seed and len(set(a.indices)) == 20
    current = {d.scenario: d.indices for d in plan if d.number == 0}
    assert (labels[current["sports_70"]] == 1).sum() == 14
    clean = current["no_shift"]
    for factor, name in enumerate(("headline", "typos_0.05", "word_shuffle"), start=1):
        np.testing.assert_array_equal(current[name] - factor * len(labels), clean)
    assert np.all(current["huffpost"] >= 4 * len(labels))
    for pct in dr.MIXES:
        mix = current[f"huffpost_{pct}pct"]
        k = pct * 20 // 100
        np.testing.assert_array_equal(mix[:k], current["huffpost"][:k])
        np.testing.assert_array_equal(mix[k:], clean[k:])
    opts.seed += 1
    assert not np.array_equal(dr._plan(labels, 50, opts)[0].indices, clean)
    with pytest.raises(ValueError, match="Insufficient"):
        dr._plan(labels, 19, opts)


def _tiny_encoder(texts: list[str], cfg: DictConfig, device: str) -> Embeddings:
    assert device == "cpu" and cfg.embed_lr.revision == dr.MINILM_REVISION
    return (
        np.stack(
            [np.frombuffer(hashlib.sha256(t.encode()).digest(), dtype=np.uint8)[:6] for t in texts]
        )
        / 255
    ).astype(np.float32)


def _texts(tag: str, n: int) -> list[str]:
    # Give all five descriptors some variance, including within the first sentence.
    return [
        f"PRIVATE {tag} {i} in the {'news ' * (1 + i % 4)}today. More details." for i in range(n)
    ]


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    tracking = MagicMock()
    tracking.start_run.return_value.__enter__.return_value.info.run_id = "tiny"
    monkeypatch.setitem(sys.modules, "mlflow", tracking)

    def articles(tag: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "text": _texts(tag, 80),
                "label": np.arange(80) % 4,
            }
        )

    train, test = articles("train"), articles("test")
    monkeypatch.setattr(dr.pipeline, "load_splits", lambda cfg: {"train": train, "test": test})
    monkeypatch.setattr(dr.pipeline, "prepare", Mock(side_effect=AssertionError("No preparation")))

    def external(cfg: DictConfig, *, offline: bool) -> HuffPost:
        assert offline
        return HuffPost(articles("HuffPost"), {}, tuple(map(str, range(80))))

    monkeypatch.setattr(dr, "load_huffpost", external)
    monkeypatch.setattr(dr, "_encode", _tiny_encoder)
    return tmp_path


def test_offline_semantic_monitor_and_privacy(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "newsbench",
            "monitor",
            "--semantic",
            "--smoke",
            "--set",
            "semantic.n_permutations=99",
            "--set",
            "output=out",
        ],
    )
    cli.main()
    folder = workspace / "out"
    payload = read_json(folder / "drift.json")
    meta = payload["manifest"]
    assert meta["profile"] == "smoke" and meta["settings"]["n_permutations"] == 99
    assert len(meta["reference_embedding_sha256"]) == 64
    assert len(payload["summary"]) == 10 and len(payload["draws"]) == 21
    for r in payload["draws"]:
        assert len(r["current_embedding_sha256"]) == 64
        assert sum(k.startswith("ks_") for k in r) == 5
        assert r["evidently"] == (r["evidently_count"] >= 3)
        assert r["mmd"] == (r["mmd_p"] <= 0.05)
        assert r["classifier"] == (r["classifier_p"] <= 0.05)
    for name, sha in meta["files"].items():
        assert digest(folder / name) == sha
    assert {f.name for f in folder.iterdir()} == {"drift.json", "drift.html", "drift.csv"}
    assert all("PRIVATE" not in f.read_text("utf8") for f in folder.iterdir())
    with pytest.raises(FileExistsError):
        cli.main()


def test_local_current_csv_skips_huffpost_and_shares_reference(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dr, "load_huffpost", Mock(side_effect=AssertionError("No external data")))
    cfg = config(True, ["output=result", "monitor.current_csv=incoming.csv"])
    pd.DataFrame({"text": _texts("incoming", 40)}).to_csv(workspace / "incoming.csv", index=False)
    report = read_json(dr.run(cfg, smoke=True))
    assert [s["scenario"] for s in report["summary"]] == ["incoming"]
    assert len(report["draws"]) == 2
    assert (
        report["draws"][0]["current_embedding_sha256"]
        != report["draws"][1]["current_embedding_sha256"]
    )
    assert "PRIVATE" not in str(report)
    cfg.output = "other"
    assert read_json(dr.run(cfg, smoke=True))["draws"] == report["draws"]


def test_evidently_dataset_alert_and_single_feature_are_distinct() -> None:
    frame = _features(pd.DataFrame({"text": _texts("story", 40)}), 42)
    other = frame.copy()
    other["characters"] += 100
    result = descriptor_test(frame, other)
    assert result["evidently_count"] == 1 and result["ks_characters"] < 0.01
    other["words"] += 100
    other["uppercase_fraction"] += 0.5
    assert descriptor_test(frame, other)["evidently_count"] == 3


def test_validation_and_protected_output(workspace: Path) -> None:
    with pytest.raises(ValueError, match="protected"):
        dr.run(config(True, ["output=runs/full/denied"]), smoke=True)
    with pytest.raises(ValueError, match="multiples"):
        dr.run(config(True, ["robustness.semantic.sample_size=17"]), smoke=True)
    with pytest.raises(ValueError, match="n_permutations"):
        dr.run(config(True, ["robustness.semantic.n_permutations=0"]), smoke=True)
