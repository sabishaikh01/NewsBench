"""Evaluate one frozen generator with zero and training-only few-shot prompts."""

from __future__ import annotations

import hashlib
import logging
import math
import random
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from src.evaluation.metrics import Ints, K
from src.models.assets import QWEN_FILES, QWEN_REVISION, REVISIONS
from src.models.llm import Backend, Example, LocalBackend, backend_for, parse_label, prompt_for
from src.training.records import latency, record
from src.utils.config import LLM_VARIANTS, training_seed

LOG = logging.getLogger(__name__)


def demonstration_rows(train: pd.DataFrame, per_class: int, seed: int) -> list[int]:
    """Return balanced, seeded positional indices into the training frame only."""
    rng = random.Random(seed)
    labels = train["label"].to_numpy()
    rows: list[int] = []
    for label in range(K):
        candidates = np.flatnonzero(labels == label).tolist()
        if len(candidates) < per_class:
            raise ValueError(f"Too few training examples for class {label}")
        rows.extend(rng.sample(candidates, per_class))
    rng.shuffle(rows)
    return rows


def _infer(
    cfg: DictConfig,
    backend: Backend,
    splits: dict[str, pd.DataFrame],
    rows: list[int],
) -> tuple[dict[str, Ints], dict[str, Any], dict[str, str | int | float], Callable[[], int]]:
    train = splits["train"]
    examples: list[Example] = [(str(train.iloc[i].text), int(train.iloc[i].label)) for i in rows]
    limit = int(cfg.llm.article_chars)
    prompts_hash = hashlib.sha256()
    stats: dict[str, Any] = {
        "backend": cfg.llm.backend,
        "model_id": backend.model_id,
        "revision": backend.revision,
        "shots": len(rows),
        "params": backend.params,
        "trainable_params": 0,
        "train_seconds": 0.0,
        "batch_size": 1,
        "latency_ms": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_hits": 0,
    }
    costs: list[float] = []
    predictions: dict[str, Ints] = {}
    started = time.perf_counter()
    for split in ("val", "test"):
        # Queries deliberately see only text. Held-out labels enter at scoring time.
        texts = splits[split]["text"]
        answers = np.empty(len(texts), dtype=np.int64)
        for i, article in enumerate(texts):
            prompt = prompt_for(article, examples, limit)
            prompts_hash.update(hashlib.sha256(prompt.encode()).digest())
            answer = backend.generate(prompt)
            answers[i] = parse_label(answer.text)
            stats["input_tokens"] += answer.input_tokens
            stats["output_tokens"] += answer.output_tokens
            stats["cache_hits"] += int(answer.cached)
            costs.append(answer.cost_usd)
        predictions[split] = answers
        stats[f"{split}_unparseable"] = int(np.count_nonzero(answers == K))
        LOG.info(
            "LLM %s, %d shots, %s: %d/%d unparseable",
            cfg.llm.backend,
            len(rows),
            split,
            stats[f"{split}_unparseable"],
            len(texts),
        )
    stats["generation_seconds"] = time.perf_counter() - started
    stats["cost_usd"] = math.fsum(costs)
    metadata: dict[str, str | int | float] = {
        "backend": cfg.llm.backend,
        "backbone": backend.model_id,
        "revision": backend.revision,
        "shots": len(rows),
        "train_rows": ",".join(map(str, rows)),
        "article_chars": limit,
        "max_new_tokens": cfg.llm.max_new_tokens,
        "prompts_sha256": prompts_hash.hexdigest(),
    }
    if cfg.llm.backend == "local":
        config_sha, _, weights_sha = REVISIONS[QWEN_REVISION]
        metadata.update(backbone_sha256=weights_sha, config_sha256=config_sha)
        for file, checksum in QWEN_FILES.items():
            metadata[file.removesuffix(".json") + "_sha256"] = checksum
    elif cfg.llm.backend == "api":
        metadata.update(
            input_usd_per_million=cfg.llm.api.input_usd_per_million,
            output_usd_per_million=cfg.llm.api.output_usd_per_million,
        )

    def single() -> int:
        prompt = prompt_for(splits["test"].text.iloc[0], examples, limit)
        return parse_label(backend.generate(prompt).text)

    return predictions, stats, metadata, single


def run_llm(
    cfg: DictConfig, splits: dict[str, pd.DataFrame], variants: tuple[str, ...] = LLM_VARIANTS
) -> None:
    """Change only training demonstration selection. Greedy decoding stays fixed."""
    if not variants or not set(variants).issubset(LLM_VARIANTS):
        raise ValueError("Unknown LLM variant")
    few = (
        demonstration_rows(splits["train"], cfg.llm.shots_per_class, training_seed(cfg))
        if "llm_few" in variants
        else []
    )
    backend = backend_for(cfg)
    runs = [_infer(cfg, backend, splits, few if name == "llm_few" else []) for name in variants]
    # Do not benchmark a remote service, cache or mock as if it were a CPU model.
    if isinstance(backend, LocalBackend):
        backend.model.cpu().float()
    for name, (pred, stats, metadata, single) in zip(variants, runs, strict=True):
        if isinstance(backend, LocalBackend):
            stats.update(latency(single, cfg.eval.bench_runs))
        record(cfg, name, splits, pred, stats, None, generation=metadata)
        LOG.info(
            "%s tokens in/out %d/%d, cache hits %d, estimated cost $%.8f",
            name,
            stats["input_tokens"],
            stats["output_tokens"],
            stats["cache_hits"],
            stats["cost_usd"],
        )
