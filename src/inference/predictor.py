"""Load an immutable, checksum-verified NewsBench bundle and classify text on CPU."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer

from src.data.text import clean_text
from src.inference.reliability import Reliability, load_sidecar
from src.inference.sparse import SparseEncoder

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
MAX_BATCH = 32
MAX_CHARS = 4096


class InvalidArticle(ValueError):
    """The article cannot be classified after text normalization."""


class Manifest(BaseModel):
    """Serving contract shared by the exporter and the inference process."""

    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    version: str = Field(min_length=1, max_length=128)
    labels: list[str]
    temperature: float = Field(gt=0)
    max_length: int = Field(ge=3, le=4096)
    sha256: dict[str, str]
    graph: Literal["model.int8.onnx", "model.fp32.onnx", "model.linear.onnx"] = "model.int8.onnx"

    def verify_files(self, bundle: Path) -> None:
        """Check the required files before serving or generating optional metadata."""
        if self.labels != LABELS:
            raise ValueError("Unexpected class order in bundle")
        for name in (self.graph, "tokenizer.json"):
            with (bundle / name).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if self.sha256.get(name) != digest:
                raise ValueError(f"Bundle checksum mismatch for {name}")


class Prediction(BaseModel):
    """One prediction with calibrated probabilities in manifest order."""

    label: str
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[str, float]
    version: str
    reliability: Reliability | None = None


class Predictor:
    """Create once per worker. Encoding and ORT execution are read-only after startup."""

    def __init__(self, bundle: Path) -> None:
        raw = (bundle / "manifest.json").read_bytes()
        self.manifest = Manifest.model_validate_json(raw)
        self.manifest.verify_files(bundle)
        self.thresholds = (
            load_sidecar(bundle, raw) if self.manifest.graph == "model.linear.onnx" else None
        )

        self.sparse: SparseEncoder | None = None
        expected = {"input_ids": "tensor(int64)", "attention_mask": "tensor(int64)"}
        if self.manifest.graph == "model.linear.onnx":
            self.sparse = SparseEncoder(bundle / "tokenizer.json")
            expected = {"input_ids": "tensor(int64)", "tfidf": "tensor(double)"}
        else:
            self.tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
            pad_id = self.tokenizer.token_to_id("[PAD]")
            if pad_id is None:
                raise ValueError("Tokenizer must define [PAD]")
            self.tokenizer.enable_truncation(max_length=self.manifest.max_length)
            self.tokenizer.enable_padding(length=self.manifest.max_length, pad_id=pad_id)
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.session = ort.InferenceSession(
            str(bundle / self.manifest.graph),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs = {item.name: item.type for item in self.session.get_inputs()}
        if inputs != expected:
            raise ValueError(f"Unexpected ONNX inputs: {inputs}")

    def logits(self, normalized: Sequence[str]) -> np.ndarray:
        """Accept preprocessed, ordered articles for export parity checks and prediction."""
        if self.sparse is not None:
            inputs = self.sparse.encode(normalized)
        else:
            encoded = self.tokenizer.encode_batch(normalized)
            inputs = {
                "input_ids": np.asarray([row.ids for row in encoded], dtype=np.int64),
                "attention_mask": np.asarray(
                    [row.attention_mask for row in encoded], dtype=np.int64
                ),
            }
        return np.asarray(self.session.run(None, inputs)[0], dtype=np.float64)

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        """Run a bounded batch, preserving order and applying validation-set temperature."""
        if isinstance(texts, str) or not 1 <= len(texts) <= MAX_BATCH:
            raise ValueError(f"Expected 1 to {MAX_BATCH} articles")
        if any(len(text) > MAX_CHARS for text in texts):
            raise InvalidArticle(f"Expected articles of at most {MAX_CHARS} characters")
        normalized = [clean_text(text) for text in texts]
        if any(not text or len(text) > MAX_CHARS for text in normalized):
            raise InvalidArticle(f"Expected 1 to {MAX_CHARS} characters after normalization")
        logits = self.logits(normalized)
        if logits.shape != (len(texts), len(LABELS)) or not np.isfinite(logits).all():
            raise RuntimeError("Invalid model output")
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits / self.manifest.temperature)
        probabilities = weights / weights.sum(axis=1, keepdims=True)
        predictions = []
        for row in probabilities:
            calibrated = dict(zip(LABELS, row.tolist(), strict=True))
            predictions.append(
                Prediction(
                    label=LABELS[int(row.argmax())],
                    confidence=float(row.max()),
                    probabilities=calibrated,
                    version=self.manifest.version,
                    reliability=self.thresholds.signals(calibrated) if self.thresholds else None,
                )
            )
        return predictions
