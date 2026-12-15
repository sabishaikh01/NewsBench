"""Export a verified, versioned student and benchmark CPU INT8 inference."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from omegaconf import DictConfig
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file
from sklearn.metrics import f1_score

from src.data.pipeline import LABELS
from src.evaluation.metrics import fit_temperature
from src.inference.linear import GRAPH, export_linear
from src.inference.predictor import Predictor
from src.models.neural import Student, tokenizer
from src.training.batches import encode
from src.training.records import latency
from src.utils.config import digest, model_dir, read_json, save_json

LOG = logging.getLogger(__name__)


def _session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


@torch.inference_mode()
def export(cfg: DictConfig, splits: dict[str, pd.DataFrame]) -> Path:
    """Quantize the embedding lookup as well as projection weights, then refit temperature."""
    root = Path(cfg.output)
    src = model_dir(cfg, "student")
    weights = src / "best.safetensors"
    meta = read_json(src / "stats.json")
    if meta["version"] != digest(weights) or meta["dataset"] != digest(
        Path(cfg.data.root) / "processed/manifest.json"
    ):
        raise ValueError("Stale student weights or dataset")
    trained = read_json(src / "config.json")["train"]
    length = int(trained["max_length"])
    tok = tokenizer(cfg)
    model = Student(len(tok), trained["dropout"]).eval()
    model.load_state_dict(load_file(str(weights)))
    val_ids, val_mask = encode(tok, splits["val"].text.tolist(), length)
    ids, mask = val_ids[:4], val_mask[:4]
    sample = {"input_ids": ids.numpy(), "attention_mask": mask.numpy()}
    float_path = src / "model.onnx"
    torch.onnx.export(
        model,
        (ids, mask),
        str(float_path),
        input_names=list(sample),
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={
            "input_ids": {0: "batch", 1: "tokens"},
            "attention_mask": {0: "batch", 1: "tokens"},
            "logits": {0: "batch"},
        },
    )
    onnx.checker.check_model(str(float_path))
    fp = _session(float_path)
    np.testing.assert_allclose(
        fp.run(None, sample)[0], model(ids, mask).numpy(), atol=1e-5, rtol=1e-4
    )
    test_inputs = encode(tok, splits["test"].text.tolist(), length)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        path = stage / "model.int8.onnx"
        quantize_dynamic(
            str(float_path),
            str(path),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm", "Gather"],
        )
        onnx.checker.check_model(str(path))
        if path.stat().st_size >= float_path.stat().st_size:
            raise RuntimeError("INT8 model did not compress")
        quant = _session(path)
        single = {k: v[:1] for k, v in sample.items()}
        bench: dict[str, Any] = {}
        predicted: dict[str, np.ndarray] = {}
        example = [splits["test"].text.iloc[0]]
        for kind, session, graph, target in (
            ("fp32", fp, float_path, "bundle-fp32"),
            ("int8", quant, path, "bundle-int8"),
        ):
            calibrated = fit_temperature(
                infer(session, val_ids, val_mask).astype(np.float64), splits["val"].label.to_numpy()
            )
            scores = infer(session, *test_inputs)
            if not np.isfinite(scores).all():
                raise RuntimeError(f"Non-finite {kind} predictions")
            predicted[kind] = scores.argmax(1)
            out = stage / kind
            out.mkdir()
            filename = f"model.{kind}.onnx"
            shutil.copyfile(graph, out / filename)
            tok.backend_tokenizer.save(str(out / "tokenizer.json"))
            manifest = {
                "sha256": {f: digest(out / f) for f in (filename, "tokenizer.json")},
                "graph": filename,
                "labels": list(LABELS),
                "max_length": length,
                "temperature": float(calibrated),
                "source_model": meta["version"],
                "data_version": meta["dataset"],
            }
            version = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:20]
            save_json(out / "manifest.json", {"version": version, **manifest})
            for file in out.iterdir():
                file.chmod(0o644)
            api = Predictor(out)
            bench[f"{kind}_version"] = version
            bench[f"{kind}_bytes"] = graph.stat().st_size
            bench[f"{kind}_end_to_end"] = latency(
                partial(api.predict, example), cfg.eval.bench_runs
            )
            bench[f"{kind}_model_only"] = latency(
                partial(session.run, None, single), cfg.eval.bench_runs
            )
            bench[f"{kind}_macro_f1"] = float(
                f1_score(splits["test"].label, predicted[kind], average="macro")
            )
            publish(root, out, version, target, filename)
        chosen = "fp32"
        if (model_dir(cfg, "baseline") / "stats.json").exists():
            linear = stage / "linear"
            bench.update(export_linear(cfg, splits, linear))
            publish(root, linear, bench["linear_version"], "bundle-linear", GRAPH)
            if bench["linear_val_macro_f1"] >= meta["val_macro_f1"]:
                chosen = "linear"
        bench["default"] = chosen
        bench["version"] = bench[f"{chosen}_version"]
        primary = stage / "selected"
        shutil.copytree(root / "versions" / bench["version"], primary)
        publish(
            root, primary, bench["version"], "bundle", read_json(primary / "manifest.json")["graph"]
        )
        bench["label_agreement"] = float((predicted["fp32"] == predicted["int8"]).mean())
        save_json(root / "benchmark.json", bench)
    LOG.info("Verified ONNX exports %s", bench)
    return root / "bundle"


def infer(session: ort.InferenceSession, ids: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """Score identical, ordered batches for the FP32 and INT8 comparisons."""
    return np.concatenate(
        [
            session.run(None, {"input_ids": i.numpy(), "attention_mask": m.numpy()})[0]
            for i, m in zip(ids.split(32), mask.split(32), strict=True)
        ]
    )


def publish(root: Path, stage: Path, version: str, target: str, filename: str) -> None:
    """Retain immutable versions for rollback and publish the current manifest last."""
    dest = root / "versions" / version
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        snapshot = stage.parent / version
        shutil.copytree(stage, snapshot)
        snapshot.chmod(0o755)
        os.replace(snapshot, dest)
    Predictor(dest)
    bundle = root / target
    bundle.mkdir(exist_ok=True)
    bundle.chmod(0o755)
    for file in (filename, "tokenizer.json", "manifest.json"):
        os.replace(stage / file, bundle / file)
