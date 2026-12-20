"""Restore a verified training artifact for offline, inference-only slice scoring."""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from omegaconf import DictConfig
from safetensors.torch import load_file
from scipy.special import softmax

from src.data.truncation import Truncator, _require_local
from src.evaluation.metrics import Floats, Ints, K
from src.models import neural
from src.models.assets import REVISIONS
from src.models.embeddings import SentenceEncoder
from src.training.batches import encode
from src.utils.config import NEURAL_MODELS, ROOT, digest, read_json

Logits = Callable[[list[str], int | None], Floats]


@dataclass(frozen=True)
class Scorer:
    """Apply the stored validation temperature to batched, source-ordered logits."""

    logits: Logits
    temperature: float
    batch_size: int

    @torch.inference_mode()
    def probabilities(self, texts: list[str], limit: int | None = None) -> Floats:
        """Keep the calibrated distribution in the original article order."""
        result = np.empty((len(texts), K), dtype=np.float64)
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            scaled = self.logits(batch, limit) / self.temperature
            if scaled.shape != (len(batch), K) or not np.isfinite(scaled).all():
                raise ValueError("Invalid calibrated logits in robustness evaluation")
            result[start : start + len(batch)] = softmax(scaled, axis=1)
        return result

    def predict(self, texts: list[str], limit: int | None = None) -> Ints:
        return self.probabilities(texts, limit).argmax(axis=1).astype(np.int64)


def _linear(name: str, weights: Path, cfg: DictConfig, device: str, batch_size: int) -> Logits:
    # Only load trusted local training artifacts after the caller verifies their SHA-256.
    pipeline = joblib.load(weights)
    head = pipeline["clf"]
    if not np.array_equal(head.classes_, np.arange(K)):
        raise ValueError("Unexpected class order in the trained linear head")
    if name == "baseline":
        cutter = Truncator.for_model(cfg, name)

        def sparse(texts: list[str], limit: int | None) -> Floats:
            if limit is not None:
                texts = [cut.text for cut in cutter.batch(texts, limit)]
            return np.asarray(pipeline.decision_function(texts), dtype=np.float64)

        return sparse

    # The fitted pipeline already contains the frozen encoder and its tokenizer.
    encoder: SentenceEncoder = pipeline["encoder"].func
    if encoder.max_length != cfg.embed_lr.max_length:
        raise ValueError("MiniLM length differs from the saved training configuration")
    encoder.model.to(device).eval()
    budget = Truncator("embed_lr", encoder.tokenizer, encoder.max_length)

    def dense(texts: list[str], limit: int | None) -> Floats:
        # Shallow copy keeps the large model shared and scopes the cap to one batch.
        view = copy(encoder)
        view.batch_size = batch_size
        if limit is not None:
            view.max_length = budget.effective_limit(limit)
        return np.asarray(head.decision_function(view(texts)), dtype=np.float64)

    return dense


def _check_backbone(spec: DictConfig) -> None:
    """Fail before the training builder could attempt to retrieve missing assets."""
    _require_local(spec)
    _, filename, sha = REVISIONS[spec.revision]
    path = ROOT / ".cache/hf" / spec.revision / filename
    if not path.is_file() or digest(path) != sha:
        raise ValueError(f"Missing or unverified local backbone {path}")


def _neural(name: str, weights: Path, cfg: DictConfig, device: str) -> Logits:
    if name not in ("cnn", "student"):
        _check_backbone(cfg[name])
    cutter = Truncator.for_model(cfg, name)
    tokenizer = cutter.tokenizer
    if tokenizer is None:
        raise ValueError(f"Missing tokenizer for {name}")
    with torch.random.fork_rng(devices=[]):
        model = neural.build(name, cfg, len(tokenizer))
    model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
    model.to(device).eval()
    # Match the saved Accelerate prediction precision when running on the original GPU.
    dtype = None
    if device == "cuda":
        precision = read_json(weights.with_name("stats.json")).get("precision", "no")
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)

    def logits(texts: list[str], limit: int | None) -> Floats:
        length = cfg.train.max_length if limit is None else cutter.effective_limit(limit)
        # Use the exact padded IDs and masks used by Step 3, without decoding previews.
        ids, mask = encode(tokenizer, texts, length)
        with torch.autocast(device, dtype=dtype, enabled=dtype is not None):
            raw = neural.forward(model, ids.to(device), mask.to(device))
        return np.asarray(raw.float().cpu().numpy(), dtype=np.float64)

    return logits


def load_scorer(
    name: str,
    weights: Path,
    cfg: DictConfig,
    temperature: float,
    *,
    device: str = "cpu",
    batch_size: int = 16,
) -> Scorer:
    """Restore a previously trained classifier using its own configuration snapshot."""
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected a positive, finite validation temperature")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected a positive integer batch size")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unsupported or unavailable inference device {device}")
    if name in ("baseline", "embed_lr"):
        logits = _linear(name, weights, cfg, device, batch_size)
    elif name in NEURAL_MODELS:
        logits = _neural(name, weights, cfg, device)
    else:
        raise ValueError(f"No trained classifier loader for {name}")
    return Scorer(logits, temperature, batch_size)
