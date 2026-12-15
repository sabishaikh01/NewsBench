"""Exercise the serving contract with an offline WordPiece tokenizer and real ONNX graph."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace

from src.inference.api import create_app
from src.inference.monitor import _features, monitor
from src.inference.predictor import LABELS, Predictor


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """Score each word by lookup, masking padding and summing logits over the article."""
    vocab = {"[PAD]": 0, "[UNK]": 1, "sport": 2, "tech": 3}
    tokenizer = Tokenizer(WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    weights = np.zeros((len(vocab), len(LABELS)), dtype=np.float32)
    weights[0, 0], weights[2, 1], weights[3, 3] = 100, 2, 2
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["weights", "input_ids"], ["scores"]),
            helper.make_node("Unsqueeze", ["attention_mask", "last"], ["expanded"]),
            helper.make_node("Cast", ["expanded"], ["mask"], to=TensorProto.FLOAT),
            helper.make_node("Mul", ["scores", "mask"], ["masked"]),
            helper.make_node("ReduceSum", ["masked", "middle"], ["logits"], keepdims=0),
        ],
        "word_scores",
        [
            helper.make_tensor_value_info(name, TensorProto.INT64, ["batch", 6])
            for name in ("input_ids", "attention_mask")
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 4])],
        initializer=[
            numpy_helper.from_array(weights, "weights"),
            numpy_helper.from_array(np.array([2], dtype=np.int64), "last"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "middle"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, tmp_path / "model.int8.onnx")
    manifest = {
        "version": "offline-test",
        "max_length": 6,
        "labels": LABELS,
        "temperature": 2.0,
        "sha256": {
            name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
            for name in ("tokenizer.json", "model.int8.onnx")
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def test_single_and_batch(bundle: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    with TestClient(create_app(bundle)) as client:
        assert client.get("/health").json() == {"status": "ok", "version": "offline-test"}
        single = client.post("/predict", json={"text": "&nbsp;ｓｐｏｒｔ "}).json()
        assert single["label"] == "Sports"
        assert single["confidence"] == pytest.approx(math.e / (math.e + 3))
        assert sum(single["probabilities"].values()) == pytest.approx(1)
        batch = client.post("/batch", json={"texts": ["tech private", "sport"]}).json()
        assert batch["predictions"][0]["label"] == "Sci/Tech"
        assert batch["predictions"][1] == single
    assert "private" not in caplog.text


def test_validation(bundle: Path) -> None:
    with TestClient(create_app(bundle)) as client:
        for text in ("  ", "&nbsp;", "a" * 4097, None, 99):
            assert client.post("/predict", json={"text": text}).status_code == 422
        for texts in ([], ["sport", ""], ["tech"] * 33):
            assert client.post("/batch", json={"texts": texts}).status_code == 422
        response = client.post("/predict", json={"text": "secret", "unexpected": "secret"})
        assert response.status_code == 422 and "secret" not in response.text
        too_large = client.post("/predict", json={"text": "x" * (2 * 1024 * 1024)})
        assert too_large.status_code == 413


def test_tampered_bundle_fails_before_serving(bundle: Path) -> None:
    (bundle / "model.int8.onnx").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        Predictor(bundle)


def test_invalid_drift_input() -> None:
    with pytest.raises(ValueError, match="blank"):
        _features(pd.DataFrame({"text": ["ok", "  "]}), 42)


def test_drift_csv(tmp_path: Path) -> None:
    csv = tmp_path / "incoming.csv"
    incoming = pd.DataFrame({"text": [f"PRIVATE {i} " * (8 + i % 3) + "report" for i in range(32)]})
    incoming.to_csv(csv, index=False)
    reference = pd.DataFrame(
        {"text": [f"News article {i}" + " today" * (i % 3) for i in range(128)]}
    )
    cfg = OmegaConf.create(
        {"output": str(tmp_path), "seed": 42, "monitor": {"current_csv": str(csv)}}
    )
    monitor(cfg, {"train": reference})
    result = (tmp_path / "drift.json").read_text(encoding="utf-8")
    assert json.loads(result)["metrics"]
    assert (tmp_path / "drift.html").stat().st_size > 0
    assert "PRIVATE" not in result
