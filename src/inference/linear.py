"""Export a sparse, four-class linear model without sklearn at serving time."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnx
import pandas as pd
from omegaconf import DictConfig
from onnx import TensorProto, helper, numpy_helper
from sklearn.metrics import f1_score

from src.data.pipeline import LABELS
from src.evaluation.metrics import fit_temperature
from src.inference.predictor import MAX_CHARS, Predictor
from src.training.records import latency
from src.utils.config import digest, model_dir, read_json, save_json

GRAPH = "model.linear.onnx"


def linear_graph(coefficients: np.ndarray, intercept: np.ndarray, dest: Path) -> None:
    """Gather only active term coefficients to avoid a dense batch x vocabulary matrix."""
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["W", "input_ids"], ["terms"], axis=0),
            helper.make_node("Unsqueeze", ["tfidf", "last"], ["scale"]),
            helper.make_node("Mul", ["terms", "scale"], ["votes"]),
            helper.make_node("ReduceSum", ["votes", "middle"], ["scores"], keepdims=0),
            helper.make_node("Add", ["scores", "bias"], ["logits"]),
        ],
        "sparse-logistic",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "active"]),
            helper.make_tensor_value_info("tfidf", TensorProto.DOUBLE, ["batch", "active"]),
        ],
        [helper.make_tensor_value_info("logits", TensorProto.DOUBLE, ["batch", 4])],
        initializer=[
            numpy_helper.from_array(coefficients.T.astype(np.float64), "W"),
            numpy_helper.from_array(intercept.astype(np.float64), "bias"),
            numpy_helper.from_array(np.array([2], dtype=np.int64), "last"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "middle"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, dest)


def export_linear(cfg: DictConfig, splits: dict[str, pd.DataFrame], stage: Path) -> dict[str, Any]:
    """Verify the saved baseline against every validation and test prediction before publishing."""
    folder = model_dir(cfg, "baseline")
    stats = read_json(folder / "stats.json")
    source = folder / "pipeline.joblib"
    if digest(source) != stats["version"] or stats["dataset"] != digest(
        Path(cfg.data.root) / "processed/manifest.json"
    ):
        raise ValueError("Rebuild the baseline on the selected dataset before exporting")
    # Load only local training artifacts. The deployment has no joblib dependency.
    pipeline = joblib.load(source)
    vectorizer, clf = pipeline["tfidf"], pipeline["clf"]
    stage.mkdir(parents=True, exist_ok=True)
    linear_graph(clf.coef_, clf.intercept_, stage / GRAPH)
    save_json(
        stage / "tokenizer.json",
        {"terms": vectorizer.get_feature_names_out().tolist(), "idf": vectorizer.idf_.tolist()},
    )
    with np.load(folder / "predictions.npz", allow_pickle=False) as ref:
        temperature = fit_temperature(ref["val_logits"], splits["val"].label.to_numpy())
        manifest = {
            "graph": GRAPH,
            "labels": list(LABELS),
            "max_length": MAX_CHARS,
            "source_model": stats["version"],
            "data_version": stats["dataset"],
            "sha256": {p: digest(stage / p) for p in (GRAPH, "tokenizer.json")},
            "temperature": float(temperature),
        }
        version = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:20]
        save_json(stage / "manifest.json", {"version": version, **manifest})
        for file in stage.iterdir():
            file.chmod(0o644)
        api = Predictor(stage)
        result: dict[str, Any] = {"linear_version": version}
        for split in ("val", "test"):
            texts = splits[split].text.tolist()
            logits = np.concatenate(
                [api.logits(texts[i : i + 32]) for i in range(0, len(texts), 32)]
            )
            np.testing.assert_allclose(logits, ref[split + "_logits"], rtol=1e-9, atol=1e-9)
            result[f"linear_{split}_macro_f1"] = float(
                f1_score(splits[split].label, logits.argmax(1), average="macro")
            )
        example = [splits["test"].text.iloc[0]]
        result["linear_end_to_end"] = latency(lambda: api.predict(example), cfg.eval.bench_runs)
        result["linear_bytes"] = sum(file.stat().st_size for file in stage.iterdir())
        return result
