"""Offline checks of model, checkpoint and retry semantics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf.errors import ConfigAttributeError, ConfigKeyError
from safetensors.torch import load_file
from torch import nn

from src.models.classical import make_baseline
from src.models.neural import Student, TextCNN
from src.training import engine
from src.training.state import EMA, best_weights
from src.utils.config import config, read_json, save_json


def test_config_override() -> None:
    cfg = config(True, ["train.lr.bert=0.0003"])
    assert cfg.train.lr.bert == 0.0003
    assert cfg.train.epochs == 1 and cfg.data.train_limit == 128
    with pytest.raises((ConfigAttributeError, ConfigKeyError)):
        config(False, ["train.botch_size=99"])
    with pytest.raises(ValueError):
        config(False, ["train.batch_size=0"])


@pytest.mark.parametrize("model", [Student(40, 0.0), TextCNN(40, 0.0)])
def test_padding_and_gradient(model: nn.Module) -> None:
    model.eval()
    ids = torch.tensor([[2, 4, 5, 3], [2, 3, 0, 0]])
    first = model(ids, ids.ne(0))
    padded = nn.functional.pad(ids, (0, 4))
    second = model(padded, padded.ne(0))
    assert first.shape == (2, 4)
    torch.testing.assert_close(first, second)
    second.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_distillation_loss() -> None:
    logits = torch.tensor([[0.3, -0.4, 0.7, 1.1], [0.5, 0.2, 0.1, 0.3]], requires_grad=True)
    labels = torch.tensor([3, 2])
    teacher = torch.zeros_like(logits)
    hard = engine.loss_fn(logits, labels, None, 2.0, 0.0)
    mixed = engine.loss_fn(logits, labels, teacher, 2.0, 0.0)
    torch.testing.assert_close(hard, mixed)
    soft = engine.loss_fn(logits, labels, teacher, 2.0, 0.8)
    soft.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_ema_restores_after_failure(tmp_path: Path) -> None:
    layer = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.zero_()
    ema = EMA(layer, 0.5)
    with torch.no_grad():
        layer.weight.fill_(2)
    ema.update(layer)
    dest = tmp_path / "model.safetensors"
    with pytest.raises(RuntimeError), ema.applied(layer):
        best_weights(layer, dest)
        raise RuntimeError("simulated validation error")
    assert torch.all(layer.weight == 2)
    assert torch.all(load_file(str(dest))["weight"] == 1)


def test_oom_halves_batch_and_preserves_effective_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config(True)
    cfg.output = str(tmp_path)
    calls: list[tuple[int, int, bool]] = []

    def retry(*args: Any) -> float:
        calls.append((args[4], args[5], args[3]))
        if len(calls) == 1:
            save_json(tmp_path / "models/bert/checkpoints/last.json", {"epoch": 1})
            raise torch.cuda.OutOfMemoryError("simulated allocation failure")
        return 0.6

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(engine, "_fit", retry)
    assert engine.fit(cfg, "bert", {}) == 0.6
    assert calls == [(16, 2, False), (8, 4, True)]


def test_checkpoint_hash_rejects_unrelated_run(tmp_path: Path) -> None:
    folder = tmp_path / "checkpoints"
    save_json(folder / "last.json", {"signature": "other", "epoch": 1})
    assert read_json(folder / "last.json")["epoch"] == 1
    from unittest.mock import Mock

    from src.training.state import restore

    manager = Mock()
    with pytest.raises(ValueError, match="Resume"):
        restore(manager, tmp_path, "this")
    manager.load_state.assert_not_called()


def test_sparse_baseline() -> None:
    model = make_baseline(42)
    model.fit(
        ["soccer game", "world talks", "profit shares", "computer chips"], np.array([1, 0, 2, 3])
    )
    assert model.decision_function(["soccer"]).shape == (1, 4)
    assert model.predict(["world talks"])[0] == 0
