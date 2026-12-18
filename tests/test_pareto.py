"""Offline coverage for comparable measurement, profile separation and report generation."""

from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from scripts.pareto import section
from scripts.report import render
from src.evaluation.pareto import (
    LATENCY_METHOD,
    Row,
    card_section,
    chart_data,
    complete,
    frontier,
    read_rows,
    timing_metadata,
)
from src.evaluation.report import evaluate
from src.models.llm import Answer, LocalBackend
from src.training import llm
from src.utils.config import RESULT_MODELS, config, save_json


def measured(model: str, **changes: str) -> Row:
    return {
        "model": model,
        "profile": "full",
        "macro_f1": "0.90",
        "params": "1500",
        "latency_ms": "2.5",
        "latency_method": LATENCY_METHOD,
        "warmup_runs": "3",
        "bench_runs": "100",
        **changes,
    }


def test_three_objectives_and_long_latency() -> None:
    rows = complete(
        [
            measured("baseline"),
            measured("cnn", latency_ms="3"),
            measured("student", latency_ms="3", params="1000"),
            measured("bert"),  # Exact ties should both survive.
            measured(
                "llm_zero", latency_ms="40000", backend="local", params="490000000", macro_f1="0.91"
            ),
        ],
        "full",
    )
    points = chart_data(rows, "full")
    assert frontier(points) == {"baseline", "bert", "student", "llm_zero"}
    assert points[-1].latency == 40000
    html = section(rows, "full")
    assert 'data-model="llm_zero"' in html and "40,000.0000" in html
    assert "log scale" in html and "single-run" in html
    assert html.count('data-profile="full"') == len(points)
    assert 'data-model="deberta"' not in html
    assert "deberta" in html and "not run" in html
    assert "Interpretation" in card_section(rows)


def test_seed_spread_and_profile_guard() -> None:
    rows = complete(
        [
            measured("baseline", macro_f1_mean="0.9", macro_f1_std="", n_runs="1"),
            measured("cnn", macro_f1_mean="0.87", macro_f1_std="0.04", n_runs="3"),
        ],
        "full",
    )
    baseline, cnn = chart_data(rows, "full")
    assert baseline.std is None and cnn.std == 0.04 and cnn.f1 == 0.87
    assert section(rows, "full").count('class="error-bar"') == 1
    assert "0.87000 ± 0.04000" in card_section(rows)
    with pytest.raises(ValueError, match="profiles"):
        chart_data([measured("baseline"), measured("cnn", profile="smoke")], "full")


def test_ineligible_measurements_and_legacy_provenance(tmp_path: Path) -> None:
    rows = complete(
        [
            measured("cnn", bench_runs="8"),
            measured("bert", warmup_runs="0"),
            measured("lora", params=""),
            measured("student", latency_ms="nan"),
            measured("baseline", latency_method=""),
            measured("llm_zero", backend="mock"),
            measured("llm_few", backend="api"),
            measured("distilbert", macro_f1="inf"),
        ],
        "full",
    )
    assert not chart_data(rows, "full")
    assert "No comparable CPU measurements" in section(rows, "full")
    stats = {"dataset": "fixture", "p95_ms": 1.1}
    for name in ("baseline", "llm_zero"):
        folder = tmp_path / name
        save_json(folder / "config.json", OmegaConf.to_container(config()))
        evidence = timing_metadata(folder, stats, "full")
        assert evidence["bench_runs"] == (100 if name == "baseline" else None)
        with pytest.raises(ValueError, match="Profile mismatch"):
            timing_metadata(folder, stats, "smoke")


def test_offline_smoke_report_and_missing_rows(tmp_path: Path) -> None:
    """A custom output directory must not turn a smoke measurement into a full one."""
    cfg = config(True)
    cfg.output = str(tmp_path)
    cfg.data.root = str(tmp_path / "data")
    folder = tmp_path / "models" / "baseline"
    save_json(folder / "config.json", OmegaConf.to_container(cfg))
    save_json(
        folder / "stats.json",
        {
            "params": 40,
            "trainable_params": 40,
            "train_seconds": 0.02,
            "latency_ms": 1.0,
            "latency_method": LATENCY_METHOD,
            "warmup_runs": 3,
            "bench_runs": 100,
        },
    )
    labels = np.arange(16) % 4
    splits = {
        part: pd.DataFrame(
            {"text": [f"{part} topic{k} row{i}" for i, k in enumerate(labels)], "label": labels}
        )
        for part in ("train", "val", "test")
    }
    logits = np.eye(4)[labels]
    np.savez(
        folder / "predictions.npz",
        val_labels=labels,
        test_labels=labels,
        val_logits=logits,
        test_logits=logits,
    )
    assert evaluate(cfg, splits).model.tolist() == ["baseline"]
    rows = read_rows(tmp_path / "results.csv")
    assert {r["model"] for r in rows} == set(RESULT_MODELS)
    assert {r["profile"] for r in rows} == {"smoke"}
    assert all(
        r["status"] == "not run" and not r["macro_f1"] and not r["params"]
        for r in rows
        if r["model"] != "baseline"
    )
    html = render(tmp_path)
    assert html.count('data-profile="smoke"') == 1 and 'data-profile="full"' not in html
    assert html.index("<svg") < html.index('aria-label="Pareto comparison data"')
    assert "prefers-color-scheme:dark" in html and "Small-sample smoke" in html
    for token in ("<script src", "https://", "http://", "fetch(", "@import", "@font-face"):
        assert token not in html
    for report in (html, (tmp_path / "MODEL_CARD.md").read_text("utf-8")):
        assert "Interpretation" in report and "single historical dataset" in report
        assert "single-run" in report and "not run" in report


def test_local_llm_rebuilds_first_test_prompt_each_time() -> None:
    cfg = config()
    assert cfg.eval.bench_runs == config(True).eval.bench_runs == 100
    splits = {
        part: pd.DataFrame(
            {"text": [f"{part} row {i}" for i in range(8)], "label": np.arange(8) % 4}
        )
        for part in ("train", "val", "test")
    }
    backend = Mock(spec=LocalBackend, params=100, model=Mock(), model_id="fixture", revision="v1")
    backend.generate.return_value = Answer("World", 12, 1)
    with (
        patch.object(llm, "backend_for", return_value=backend),
        patch.object(llm, "record") as record,
        patch.object(llm, "prompt_for", wraps=llm.prompt_for) as prompt,
    ):
        llm.run_llm(cfg, splits)
    backend.model.cpu.assert_called_once()
    assert backend.generate.call_count == prompt.call_count == 2 * (16 + 3 + 100)
    for i, call in enumerate(prompt.call_args_list[32:]):
        assert call.args[0] == "test row 0"
        assert len(call.args[1]) == (0 if i < 103 else 4)
    for call in record.call_args_list:
        stats = call.args[4]
        assert stats["bench_runs"] == 100 and stats["warmup_runs"] == 3
        assert stats["input_tokens"] == 16 * 12
