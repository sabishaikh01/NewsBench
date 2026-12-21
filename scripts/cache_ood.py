"""Explicitly replay missing neural logits and one shuffled control using local weights."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.cache_conformal import View, _scorer, _views
from scripts.combine_expanded import _saved
from scripts.expanded import choose_root
from src.evaluation.conformal_cache import SHIFTED, SliceCache, find_cache
from src.evaluation.metrics import Floats, K
from src.evaluation.ood_cache import (
    CONTROL,
    TOLERANCE,
    check_inputs,
    check_probabilities,
    shuffle_words,
)
from src.evaluation.robustness import Bundle, _articles, _bundle
from src.evaluation.robustness_data import _sha256
from src.evaluation.robustness_models import Scorer
from src.utils.config import FITTED_MODELS, NEURAL_MODELS, config, digest, read_json, save_json

LOG = logging.getLogger(__name__)


@torch.inference_mode()
def _predict(scorer: Scorer, view: View) -> Floats:
    logits = np.empty((len(view.texts), K), dtype=np.float64)
    for i in range(0, len(view.texts), scorer.batch_size):
        batch = view.texts[i : i + scorer.batch_size]
        raw = scorer.logits(batch, view.limit)
        if raw.shape != (len(batch), K) or not np.isfinite(raw).all():
            raise ValueError("Invalid replay logits")
        logits[i : i + len(batch)] = raw
    return logits


def _bundles(root: Path, cache: SliceCache, views: dict[str, View]) -> list[Bundle]:
    """Verify all weight identities, stored temperatures and reference rows before inference."""
    bundles = []
    expected = {
        (m, s) for m in FITTED_MODELS for s in ((42, 43, 44) if m in NEURAL_MODELS else (42,))
    }
    for prior in cache.report.manifest["bundles"]:
        name, seed = prior["model"], prior["seed"]
        expected.remove((name, seed))
        folder = root / "neural" / f"seed-{seed}" / "models" / name
        bundle = _bundle(folder, seed if name in NEURAL_MODELS else None, False)
        for key in (
            "model",
            "seed",
            "dataset",
            "version",
            "config_sha256",
            "test_view_sha256",
            "temperature",
            "calibration_sha256",
            "training_run",
            "stored_macro_f1",
        ):
            if bundle.metadata[key] != prior[key]:
                raise ValueError(f"{name} seed {seed}: {key} changed since robustness")
        for key in SHIFTED:
            _, labels = cache.load(name, seed, key, views["headline"].labels)
            if not np.array_equal(labels, views[key].labels):
                raise ValueError(f"Reference labels changed for {key}")
        bundles.append(bundle)
    if expected:
        raise ValueError(f"Missing fitted models: {expected}")
    return bundles


def _replay(
    bundle: Bundle, cache: SliceCache, views: dict[str, View], errors: dict[str, float]
) -> dict[str, Floats]:
    name, seed = bundle.metadata["model"], bundle.metadata["seed"]
    scorer = _scorer(bundle, cache.index["batch_size"])
    arrays = {}
    keys = (*SHIFTED, CONTROL) if name in NEURAL_MODELS else (CONTROL,)
    for key in keys:
        item = f"{name}/seed-{seed}/{key}.npz"
        LOG.info("Scoring %s", item)
        logits = _predict(scorer, views[key])
        if key != CONTROL:
            reference, _ = cache.load(name, seed, key, views[CONTROL].labels)
            try:
                errors[item] = check_probabilities(logits, scorer.temperature, reference)
            except ValueError as exc:
                raise ValueError(f"{item}: {exc}") from exc
            LOG.info("Verified %s max absolute probability error %.12g", item, errors[item])
        arrays[item] = logits
    return arrays


def run() -> Path:
    """Publish only after every reference comparison passes. No article text leaves memory."""
    root = choose_root(False, resume=True)
    source = read_json(root / "manifest.json")
    report = _saved(root, False, source)
    if report is None or source["smoke"] or not torch.cuda.is_available():
        raise ValueError("Expected full expanded results with robustness and a CUDA device")
    saved = report.manifest
    cache = find_cache(root, report)
    if (
        cache is None
        or saved["device"] != "cuda"
        or saved["batch_size"] != cache.index["batch_size"]
    ):
        raise ValueError("Missing matching CUDA conformal cache")
    cfg = config()
    articles = _articles(cfg, False, False)
    preview = Path("runs/phase2-step3/slices_manifest.json")
    views, hashes = _views(cfg, saved, read_json(preview), articles)
    ids = {name: _sha256(list(view.ids)) for name, view in views.items()}
    check_inputs(hashes, ids, cache.index)
    bundles = _bundles(root, cache, views)
    seed = cfg.robustness.ood.shuffle_seed
    shuffled = shuffle_words(articles.texts, seed)
    views[CONTROL] = View(shuffled, articles.truth, views["headline"].ids)
    index: dict[str, Any] = {
        "profile": "full",
        "source_manifest_sha256": digest(root / "manifest.json"),
        "conformal_manifest_sha256": digest(cache.folder / "cache_manifest.json"),
        "slices_manifest_sha256": digest(preview),
        "robustness_run": saved["mlflow_run"],
        "slice_seed": saved["slice_seed"],
        "batch_size": saved["batch_size"],
        "input_sha256": hashes,
        "ids_sha256": ids,
        "shuffle_ids_sha256": ids["headline"],
        "shuffle_seed": seed,
        "shuffle_sha256": _sha256(shuffled),
        "shuffle_rows": len(shuffled),
        "shuffle_changed": sum(a != b for a, b in zip(shuffled, articles.texts, strict=True)),
        "shuffle_algorithm": "random.Random(seed).shuffle on whitespace tokens in test order",
        "shuffle_hash_format": "SHA-256 of ordered compact JSON string array, ensure_ascii=True",
        "tolerance": TOLERANCE,
        "device": {
            b.metadata["model"]: ("cpu" if b.metadata["model"] == "baseline" else "cuda")
            for b in bundles
        },
    }
    LOG.info(
        "Verified reference inputs. Shuffle seed %d, SHA-256 %s", seed, index["shuffle_sha256"]
    )
    errors: dict[str, float] = {}
    arrays: dict[str, Floats] = {}
    for bundle in bundles:
        arrays.update(_replay(bundle, cache, views, errors))
    output = root / f"ood-cache-{datetime.now():%Y%m%d-%H%M%S-%f}"
    output.mkdir()
    files = {}
    for key, logits in arrays.items():
        path = output / key
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            np.savez_compressed(handle, logits=logits)
        files[key] = digest(path)
    save_json(output / "cache_manifest.json", {**index, "max_abs_errors": errors, "files": files})
    LOG.info(
        "Verified %d comparisons, maximum error %.12g. Saved %d logit arrays under %s",
        len(errors),
        max(errors.values()),
        len(files),
        output,
    )
    return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
