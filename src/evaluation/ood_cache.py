"""Identity and numerical checks shared by OOD replay and offline scoring."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import softmax

from src.evaluation.conformal_cache import SliceCache
from src.evaluation.metrics import Floats, K
from src.utils.config import digest, read_json

TOLERANCE = 1e-5
CONTROL = "word_shuffle"
Record = dict[str, Any]


def shuffle_words(texts: list[str], seed: int) -> list[str]:
    """Permute whitespace-separated words in test order, independently of model training."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("shuffle_seed must be an unsigned 32-bit integer")
    rng = random.Random(seed)
    result = []
    for text in texts:
        words = text.split()
        rng.shuffle(words)
        result.append(" ".join(words))
    return result


def check_inputs(hashes: dict[str, str], ids: dict[str, str], index: Record) -> None:
    if hashes != index["input_sha256"] or ids != index["ids_sha256"]:
        raise ValueError("Perturbation hashes or ordered article IDs differ from conformal cache")


def check_probabilities(logits: Floats, temperature: float, probabilities: Floats) -> float:
    """Compare every class on every article, without relative tolerance."""
    if (
        logits.ndim != 2
        or logits.shape[1] != K
        or not len(logits)
        or logits.shape != probabilities.shape
        or not math.isfinite(temperature)
        or temperature <= 0
        or not np.isfinite(logits).all()
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError("Invalid logits, probabilities or validation temperature")
    error = float(np.max(np.abs(softmax(logits / temperature, axis=1) - probabilities)))
    if not math.isfinite(error) or error > TOLERANCE:
        raise ValueError(f"Maximum probability difference {error:.12g} exceeds {TOLERANCE}")
    return error


@dataclass(frozen=True)
class Replay:
    folder: Path
    index: Record

    def load(self, name: str, seed: int, key: str, n: int) -> Floats:
        """Rows follow the previously verified ID order. No text is stored."""
        relative = f"{name}/seed-{seed}/{key}.npz"
        path = self.folder / relative
        if digest(path) != self.index["files"].get(relative):
            raise ValueError(f"OOD logit checksum mismatch: {relative}")
        with np.load(path, allow_pickle=False) as arrays:
            logits = arrays["logits"]
            if (
                arrays.files != ["logits"]
                or logits.shape != (n, K)
                or logits.dtype != np.float64
                or not np.isfinite(logits).all()
            ):
                raise ValueError(f"Invalid OOD logits: {relative}")
        return np.asarray(logits, dtype=np.float64)


def find_replay(root: Path, cache: SliceCache, shuffle_seed: int) -> Replay | None:
    """Only a complete replay bound to this exact probability cache can supply logits."""
    path = max(root.glob("ood-cache-*/cache_manifest.json"), default=None)
    if path is None:
        return None
    index = read_json(path)
    check_inputs(index["input_sha256"], index["ids_sha256"], cache.index)
    if (
        index["profile"] != "full"
        or index["conformal_manifest_sha256"] != digest(cache.folder / "cache_manifest.json")
        or index["source_manifest_sha256"] != digest(root / "manifest.json")
        or index["shuffle_seed"] != shuffle_seed
        or index["shuffle_ids_sha256"] != cache.index["ids_sha256"]["headline"]
        or index["tolerance"] != TOLERANCE
    ):
        raise ValueError("Stale OOD cache or mismatched shuffle seed")
    return Replay(path.parent, index)
