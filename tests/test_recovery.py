"""Exercise a real interrupted CPU fit and the multi-process OOM supervisor."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
from transformers import BertTokenizerFast

from src.training import distributed, engine
from src.utils.config import config, read_json, save_json


def test_retry_all_ranks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = config(True)
    cfg.output = str(tmp_path)
    events: list[tuple[list[str], dict[str, str]]] = []

    def run(
        command: list[str], env: dict[str, str], check: bool
    ) -> subprocess.CompletedProcess[str]:
        events.append((command.copy(), env.copy()))
        if len(events) == 1:
            save_json(tmp_path / "models/cnn/checkpoints/last.json", {"epoch": 1})
            save_json(Path(env["NEWSBENCH_OOM"]), {"batch": 16, "accumulation": 2})
            return subprocess.CompletedProcess(command, 1)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(distributed.subprocess, "run", run)
    distributed.launch(
        cfg, "cnn", 2, True, False, ["run_seed=44", "output=run/seed-44"], multiseed=True
    )
    command, env = events[-1]
    assert len(events) == 2 and "--resume" in command and "run_seed=44" in command
    assert "multiseed" in command and "output=run/seed-44" in command
    assert env["NEWSBENCH_BATCH"] == "8" and env["NEWSBENCH_ACCUMULATION"] == "4"


def test_worker_error_does_not_trigger_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = config(True)
    cfg.output = str(tmp_path)
    run = Mock(return_value=subprocess.CompletedProcess(["torchrun"], 1))
    monkeypatch.setattr(distributed.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        distributed.launch(cfg, "bert", 2, True, False, [])
    run.assert_called_once()


def test_resumes_after_first_epoch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the complete model and optimizer schedule but interrupt the worker between epochs."""
    cfg = config(True, ["train.epochs=2", "train.batch_size=4", "train.max_length=12"])
    cfg.train.precision = "no"
    cfg.run_seed = 43
    cfg.output = str(tmp_path / "run")
    cfg.data.root = str(tmp_path / "data")
    save_json(tmp_path / "data/processed/manifest.json", {"version": "offline-fixture"})
    vocab = tmp_path / "vocab.txt"
    vocab.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nworld\nsports\nbusiness\ntechnology\n",
        encoding="utf-8",
    )
    tok = BertTokenizerFast(vocab_file=str(vocab))
    monkeypatch.setattr(engine, "tokenizer", lambda _cfg, _name: tok)
    monkeypatch.setattr(engine, "record", Mock())
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    topic = pd.DataFrame(
        {"text": ["world", "sports", "business", "technology"] * 2, "label": list(range(4)) * 2}
    )
    frames = {"train": topic, "val": topic, "test": topic}
    persist = engine.checkpoint

    def interrupted(*args: Any) -> None:
        persist(*args)
        raise InterruptedError("simulated preemption")

    monkeypatch.setattr(engine, "checkpoint", interrupted)
    with pytest.raises(InterruptedError):
        engine.fit(cfg, "cnn", frames)
    checkpoint = Path(cfg.output) / "models/cnn/checkpoints/last.json"
    first = read_json(checkpoint)
    assert first["epoch"] == 1
    cfg.run_seed = 44
    assert first["signature"] != engine.signature(cfg, "cnn", 1)
    cfg.run_seed = 43
    monkeypatch.setattr(engine, "checkpoint", persist)
    result = engine.fit(cfg, "cnn", frames, resume=True)
    last = read_json(checkpoint)
    assert 0.0 <= result <= 1.0
    assert last["epoch"] == 2 and len(last["history"]) == 2
    assert last["history"][0] == first["history"][0]
    assert last["history"][-1]["lr"] == 0.0
