"""Offline tests of inference-only restoration with tiny stand-ins and no fitting."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor, nn
from transformers import BertTokenizerFast

from src.data.truncation import Truncator
from src.evaluation import robustness_models as models
from src.evaluation.metrics import Floats
from src.utils.config import config


def test_baseline_uses_stored_temperature_and_word_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = Mock()
    pipeline.__getitem__ = Mock(return_value=SimpleNamespace(classes_=np.arange(4)))
    pipeline.decision_function.side_effect = [
        [[2, 4, 0, 0], [0, 0, 4, 0]],
        [[0, 0, 0, 4]],
    ]
    monkeypatch.setattr(models.joblib, "load", Mock(return_value=pipeline))
    scaled = Mock(wraps=models.softmax)
    monkeypatch.setattr(models, "softmax", scaled)
    scorer = models.load_scorer("baseline", Path("unused"), config(True), 2, batch_size=2)
    labels = scorer.predict(["A win for Madrid", "Hello", "Sport"], 2)
    assert labels.tolist() == [1, 2, 3]
    assert pipeline.decision_function.call_args_list[0].args == (["A win for", "Hello"],)
    np.testing.assert_array_equal(scaled.call_args_list[0].args[0], [[1, 2, 0, 0], [0, 0, 2, 0]])
    pipeline.fit.assert_not_called()


def test_embed_lr_caps_the_saved_encoder_for_each_view(monkeypatch: pytest.MonkeyPatch) -> None:
    lengths: list[int] = []

    class Encoder:
        model = nn.Identity()
        tokenizer = Mock()
        max_length = 48

        def __call__(self, texts: list[str]) -> Floats:
            assert not self.model.training and torch.is_inference_mode_enabled()
            lengths.append(self.max_length)
            return np.zeros((len(texts), 2))

    head = Mock(classes_=np.arange(4))
    head.decision_function.return_value = [[0, 1, 0, 0]]
    pipeline = {"clf": head, "encoder": SimpleNamespace(func=Encoder())}
    monkeypatch.setattr(models.joblib, "load", Mock(return_value=pipeline))
    scorer = models.load_scorer("embed_lr", Path("unused"), config(True), 1.0)
    for budget in (16, 64, 32, None):
        assert scorer.predict(["Example"], budget).tolist() == [1]
    assert lengths == [16, 48, 32, 48]
    head.fit.assert_not_called()


def test_neural_restores_saved_tensors_and_encodes_directly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lengths: list[int] = []

    class TinyClassifier(nn.Module):
        scores: Tensor

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("scores", torch.zeros(4))

        def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
            assert not self.training and torch.is_inference_mode_enabled()
            assert input_ids.shape == attention_mask.shape
            assert input_ids.device.type == "cpu"
            assert int(input_ids[0, 0]) == 2 and int(input_ids[0, -1]) == 3
            lengths.append(input_ids.shape[1])
            return self.scores.expand(input_ids.shape[0], -1)

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nnews\n", encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(vocab))
    cutter = Truncator("wordpiece", tok, max_length=48)
    monkeypatch.setattr(Truncator, "for_model", Mock(return_value=cutter))
    monkeypatch.setattr(models.neural, "build", Mock(return_value=TinyClassifier()))
    path = tmp_path / "best.safetensors"
    save_file({"scores": torch.tensor([0.0, 0.0, 1.0, 0.0])}, str(path))
    scorer = models.load_scorer("student", path, config(True), 0.5)
    for budget in (16, 64, None):
        assert scorer.predict(["news " * 60], budget).tolist() == [2]
    assert lengths == [16, 48, 48]


def test_absent_pretrained_weights_do_not_fetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(models, "ROOT", tmp_path)
    monkeypatch.setattr(models, "_require_local", Mock())
    monkeypatch.setattr(models.neural, "assets", Mock(side_effect=AssertionError("network")))
    with pytest.raises(ValueError, match="local backbone"):
        models.load_scorer("deberta", tmp_path / "best.safetensors", config(True), 1.0)


@pytest.mark.parametrize("temp", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_temperature_fails_before_loading(temp: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        models.load_scorer("baseline", Path("unused"), config(True), temp)
