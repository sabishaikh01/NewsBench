"""Offline checks of seed isolation, checkpoint dispatch and paired test-row resampling."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig
from sklearn.metrics import f1_score

from src.cli import parser
from src.evaluation.metrics import Ints, K, paired_bootstrap
from src.training import engine, multiseed, records
from src.utils.config import NEURAL_MODELS, ONCE_MODELS, digest, model_dir, read_json, save_json


def test_seed_plan_and_fixed_references() -> None:
    cfg = multiseed.suite_config(True, [])
    assert cfg.data.root == "data" and cfg.seed == 42 and cfg.llm.backend == "mock"
    plan = multiseed._plan(cfg, "all")
    assert list(plan) == [42, 43, 44]
    assert cfg.output == "runs/multiseed-smoke"
    for name in ONCE_MODELS:
        assert [s for s in plan if name in plan[s]] == [42]
    for names in plan.values():
        assert set(NEURAL_MODELS).issubset(names)
        assert "llm_few" in names and names.index(cfg.train.teacher) < names.index("student")
    assert multiseed._plan(cfg, "student")[43] == [cfg.train.teacher, "student"]
    assert set(multiseed._plan(cfg, "neural")[42]) == {"baseline", *NEURAL_MODELS}


@pytest.mark.parametrize(
    "setting",
    [
        "seed=43",
        "data.test_limit=8",
        "data.root=other",
        "multiseed.seeds=[42,42]",
        "multiseed.seeds=[43,44]",
        "multiseed.bootstrap_seed=-1",
        "eval.bootstrap=0",
    ],
)
def test_unsafe_or_invalid_plan_rejected(setting: str) -> None:
    with pytest.raises(ValueError):
        multiseed.suite_config(False, [setting])


def test_paired_bootstrap_reuses_indices_across_models_and_seeds() -> None:
    """Compare every draw to a direct implementation, including unparseable answers."""
    y = np.arange(16, dtype=np.int64) % K
    ref = y.copy()
    ref[::3] = 0
    runs = np.stack([ref, y, y.copy()])
    runs[2, 2::4] = K
    n, seed = 67, 1729
    actual = paired_bootstrap(y, ref, runs, n, seed)
    rng = np.random.default_rng(seed)

    def direct(index: Ints) -> list[float]:
        def score(pred: Ints) -> float:
            return float(
                f1_score(y[index], pred[index], labels=range(K), average="macro", zero_division=0)
            )

        return [score(run) - score(ref) for run in runs]

    expected = [direct(np.arange(len(y)))]
    expected.extend(direct(r) for r in rng.integers(len(y), size=(n, len(y))))
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    np.testing.assert_array_equal(actual[:, 0], np.zeros(n + 1))
    np.testing.assert_array_equal(actual, paired_bootstrap(y, ref, runs, n, seed))


def test_interrupted_suite_and_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the real storage, scoring and report paths without fetching model weights."""
    root = tmp_path / "suite"
    data = tmp_path / "data"
    frames = {
        split: pd.DataFrame(
            {
                "text": [f"{split} {i} topic {i % K}" for i in range(12)],
                "label": np.arange(12) % K,
            }
        )
        for split in ("train", "val", "test")
    }
    source = data / "processed/manifest.json"
    save_json(source, {"splits": {key: {"sha256": key} for key in frames}})
    cfg = multiseed.suite_config(True, ["eval.bootstrap=33"])
    cfg.output, cfg.data.root = str(root), str(data)
    monkeypatch.setattr(multiseed, "suite_config", lambda *_: cfg)
    monkeypatch.setattr(multiseed, "load_splits", lambda _: frames)
    monkeypatch.setattr(multiseed.torch.cuda, "device_count", lambda: 0)
    tracking = MagicMock()
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    def set_tracking_uri(uri: str) -> None:
        # The real MLflow client sets this variable for subprocesses.
        monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)

    tracking.set_tracking_uri.side_effect = set_tracking_uri
    tracking.start_run.return_value.__enter__.return_value.info.run_id = "local"
    monkeypatch.setitem(sys.modules, "mlflow", tracking)
    calls: list[tuple[int, bool]] = []

    def fit(run: DictConfig, name: str, splits: multiseed.Frames, *, resume: bool) -> None:
        assert run.seed == 42
        for key in frames:
            pd.testing.assert_frame_equal(splits[key], frames[key], check_exact=True)
        calls.append((run.run_seed, resume))
        folder = model_dir(run, name)
        if run.run_seed == 43 and not resume:
            save_json(folder / "checkpoints/last.json", {"epoch": 1})
            raise InterruptedError
        predictions = {}
        for split in ("val", "test"):
            labels = splits[split].label.to_numpy(copy=True)
            labels[: run.run_seed - 41] = 3
            predictions[split] = np.eye(K)[labels]
        stats = {"params": 4, "trainable_params": 4, "train_seconds": 1.0, "latency_ms": 0.5}
        weights = folder / "weights.json"
        save_json(weights, {"seed": run.run_seed})
        records.record(run, name, splits, predictions, stats, weights)

    monkeypatch.setattr(engine, "fit", fit)
    args = parser().parse_args(["multiseed", "--smoke", "--model", "cnn"])
    with pytest.raises(InterruptedError):
        multiseed.run_suite(args)
    assert "MLFLOW_TRACKING_URI" not in os.environ
    first = root / "seed-42/models/cnn/run.json"
    original = first.stat().st_mtime_ns, digest(first)
    with pytest.raises(FileExistsError):
        multiseed.run_suite(args)
    args.resume = True
    multiseed.run_suite(args)
    assert calls == [(42, False), (43, False), (43, True), (44, False)]
    assert (first.stat().st_mtime_ns, digest(first)) == original
    logged = [call.args[0] for call in tracking.log_params.call_args_list]
    assert [r["seed"] for r in logged] == [42, 42, 43, 44]
    for params, call in zip(logged, tracking.set_tracking_uri.call_args_list, strict=True):
        assert call.args[0].endswith(f"/seed-{params['seed']}/mlflow.db")
    assert "MLFLOW_TRACKING_URI" not in os.environ
    assert {r["split_seed"] for r in logged} == {42}
    assert len({r["test_view_sha256"] for r in logged}) == 1
    summary = pd.read_csv(root / "results.csv").set_index("model")
    per_seed = pd.read_csv(root / "per_seed.csv")
    assert pd.isna(summary.loc["baseline", "macro_f1_std"])
    values = per_seed.loc[per_seed.model == "cnn", "macro_f1"].to_numpy()
    row = summary.loc["cnn"]
    assert row.macro_f1_std == pytest.approx(values.std(ddof=1))
    assert row.macro_f1_mean == pytest.approx(values.mean())
    assert row.delta_vs_baseline == pytest.approx(
        values.mean() - summary.loc["baseline", "macro_f1_mean"]
    )

    def predictions_at(name: str, seed: int) -> Ints:
        path = root / f"seed-{seed}/models" / name / "predictions.npz"
        with np.load(path, allow_pickle=False) as archive:
            return archive["test_logits"].argmax(axis=1)

    draws = paired_bootstrap(
        frames["test"].label.to_numpy(),
        predictions_at("baseline", 42),
        np.stack([predictions_at("cnn", s) for s in (42, 43, 44)]),
        33,
        1729,
    )
    expected = np.quantile(draws[1:].mean(axis=1), [0.025, 0.975])
    np.testing.assert_allclose([row.ci_low, row.ci_high], expected)
    assert read_json(root / "manifest.json")["resamples"] == 33
    for file in ("report.html", "MODEL_CARD.md"):
        report = (root / file).read_text("utf-8")
        assert "run once" in report and "±" in report and "1729" in report
    multiseed.run_suite(args)
    assert len(calls) == 4
    cfg.train.epochs += 1
    with pytest.raises(ValueError, match="original"):
        multiseed.run_suite(args)
    cfg.train.epochs -= 1
    first.write_bytes(b"broken")
    with pytest.raises(ValueError, match="corrupt"):
        multiseed.run_suite(args)
