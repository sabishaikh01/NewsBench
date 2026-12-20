"""Explicit CUDA replay of the four missing conformal views from a verified full run."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from threadpoolctl import threadpool_limits

from scripts.combine_expanded import _saved
from scripts.expanded import choose_root
from scripts.preview_slices import input_sha256
from src.data.external import load_huffpost
from src.data.robustness import headline_only, typo_noise
from src.data.truncation import GROUPS, Cut, Truncator
from src.evaluation.metrics import LABELS, Ints
from src.evaluation.robustness import Articles, Bundle, _articles, _bundle
from src.evaluation.robustness_data import _sha256
from src.evaluation.robustness_metrics import macro_f1
from src.evaluation.robustness_models import Scorer, load_scorer
from src.evaluation.robustness_report import Results
from src.utils.config import NEURAL_MODELS, config, digest, read_json, save_json

LOG = logging.getLogger(__name__)
Record = dict[str, Any]
TOLERANCE = 1e-6


@dataclass(frozen=True)
class View:
    texts: list[str]
    labels: Ints
    ids: tuple[str, ...]
    limit: int | None = None


def check_hash(name: str, cuts: list[Cut], saved: Record) -> str:
    """Reject any change of content or order before loading a classifier."""
    actual = input_sha256(cuts)
    if actual != saved["sha256"] or len(cuts) != saved["rows"]:
        raise ValueError(f"{name} input SHA-256 mismatch: {actual} vs {saved['sha256']}")
    LOG.info("Verified %s (%d) %s", name, len(cuts), actual)
    return actual


def _views(
    cfg: DictConfig, saved: Record, preview: Record, articles: Articles
) -> tuple[dict[str, View], dict[str, str]]:
    ext = saved["external"]
    seed = saved["slice_seed"]
    expected = {
        "seed": seed,
        "dataset": articles.metadata["dataset"],
        "test_sha256": articles.metadata["test_sha256"],
        "huffpost_sha256": ext["raw_sha256"],
        "mapping_sha256": ext["mapping_sha256"],
        "leakage_sha256": ext["leakage_sha256"],
        "cutoff": saved["cutoff"],
        "primary": ext["primary"],
        "token_limits": saved["token_limits"],
        "typo_rates": saved["typo_rates"],
        "rows": len(articles.texts),
    }
    if any(preview.get(key) != value for key, value in expected.items()):
        raise ValueError("Robustness and preview slice provenance differ")
    if articles.metadata != saved["ag_news"] or list(LABELS) != saved["labels"]:
        raise ValueError("Wrong AG News snapshot, test order or class order")
    if seed != ext["seed"] or 16 not in saved["token_limits"] or 0.05 not in saved["typo_rates"]:
        raise ValueError("Expected the original slice seed, 16-token and 5% views")

    texts = articles.texts
    ids = tuple(str(i) for i in range(len(texts)))
    views = {
        "headline": View([headline_only(t) for t in texts], articles.truth, ids),
        "typos_0.05": View([typo_noise(t, 0.05, seed) for t in texts], articles.truth, ids),
    }
    hashes = {}
    for name, view in views.items():
        cuts = [Cut(t, t != original) for t, original in zip(view.texts, texts, strict=True)]
        hashes[name] = check_hash(name, cuts, preview["slices"][name])

    for group, models in GROUPS.items():
        if group == "qwen":
            continue
        name = f"truncate_{group}_16"
        prior = preview["slices"][name]
        cutter = Truncator.for_model(cfg, models[0])
        if list(models) != prior["models"] or cutter.revision != prior["revision"]:
            raise ValueError(f"Tokenizer identity mismatch for {group}")
        hashes[name] = check_hash(name, cutter.batch(texts, 16), prior)
    views["truncate_16"] = View(texts, articles.truth, ids, 16)

    data = load_huffpost(cfg, offline=True)
    full = ext["views"]["huffpost_full"]
    for key in ("raw_sha256", "mapping_sha256", "normalization_sha256", "view_sha256"):
        if data.manifest[key] != ext[key]:
            raise ValueError(f"HuffPost {key} mismatch")
    hashes["huffpost_ids"] = _sha256(list(data.ids))
    hashes["huffpost_full"] = data.manifest["view_sha256"]
    if hashes["huffpost_ids"] != full["ids_sha256"] or len(data.ids) != full["n"]:
        raise ValueError("HuffPost mapped IDs or order differ from robustness")
    LOG.info(
        "Verified %d mapped HuffPost articles and IDs %s", len(data.ids), hashes["huffpost_ids"]
    )
    views["huffpost_full"] = View(
        data.frame.text.tolist(), data.frame.label.to_numpy(dtype=np.int64), data.ids
    )
    return views, hashes


def _scorer(bundle: Bundle, batch_size: int) -> Scorer:
    info = bundle.metadata
    return load_scorer(
        info["model"],
        bundle.weights,
        bundle.settings,
        info["temperature"],
        device="cpu" if info["model"] == "baseline" else "cuda",
        batch_size=batch_size,
    )


def check_clean(actual: float, stored: float, name: str, seed: int) -> None:
    if not math.isclose(actual, stored, rel_tol=0.0, abs_tol=TOLERANCE):
        raise ValueError(
            f"{name} seed {seed} clean macro-F1 mismatch: {actual:.12f} vs {stored:.12f}, "
            f"tolerance {TOLERANCE}"
        )


def _preflight(root: Path, saved: Record, articles: Articles) -> tuple[list[Bundle], list[Record]]:
    """Finish every clean check before requesting any shifted probabilities."""
    bundles, checks = [], []
    for prior in saved["bundles"]:
        name, seed = prior["model"], prior["seed"]
        folder = root / "neural" / f"seed-{seed}" / "models" / name
        bundle = _bundle(folder, seed if name in NEURAL_MODELS else None, False)
        info = bundle.metadata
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
            if info[key] != prior[key]:
                raise ValueError(f"{name} seed {seed}: {key} changed since robustness")
        with np.load(folder / "predictions.npz", allow_pickle=False) as arrays:
            if not np.array_equal(articles.truth, arrays["test_labels"]):
                raise ValueError(f"Test labels changed for {name} seed {seed}")
        clean = _scorer(bundle, saved["batch_size"]).probabilities(articles.texts)
        actual = macro_f1(articles.truth, clean.argmax(axis=1))
        stored = info["stored_macro_f1"]
        check_clean(actual, stored, name, seed)
        LOG.info("Clean passed %s seed %d, difference %+.10g", name, seed, actual - stored)
        checks.append(
            dict(
                model=name,
                seed=seed,
                stored=stored,
                reproduced=actual,
                difference=actual - stored,
                temperature=info["temperature"],
                device=prior["device"],
            )
        )
        bundles.append(bundle)
    return bundles, checks


def _write_views(
    output: Path, bundle: Bundle, views: dict[str, View], report: Results
) -> dict[str, str]:
    name, seed = bundle.metadata["model"], bundle.metadata["seed"]
    scorer = _scorer(bundle, report.manifest["batch_size"])
    hashes = {}
    for key, view in views.items():
        probabilities = scorer.probabilities(view.texts, view.limit)
        measured = macro_f1(view.labels, probabilities.argmax(axis=1))
        previous = next(x for x in report.models[name][key]["per_seed"] if x["seed"] == seed)
        if not math.isclose(measured, previous["macro_f1"], rel_tol=0.0, abs_tol=TOLERANCE):
            raise ValueError(f"Slice reproduction mismatch: {name} seed {seed} {key}")
        path = output / name / f"seed-{seed}" / f"{key}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            np.savez_compressed(
                f, probabilities=probabilities, labels=view.labels, ids=np.asarray(view.ids)
            )
        hashes[path.relative_to(output).as_posix()] = digest(path)
    LOG.info("Saved and checked four slices for %s seed %d", name, seed)
    return hashes


def run() -> Path:
    root = choose_root(False, resume=True)
    source = read_json(root / "manifest.json")
    report = _saved(root, False, source)
    if report is None or source["smoke"] or len(source["classifiers"]) != 20:
        raise ValueError("Expected a matching completed full expanded benchmark and robustness run")
    saved = report.manifest
    if saved["device"] != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Expected the original CUDA profile and an available CUDA device")
    path = Path("runs/phase2-step3/slices_manifest.json")
    cfg = config()
    articles = _articles(cfg, False, False)
    views, hashes = _views(cfg, saved, read_json(path), articles)
    bundles, checks = _preflight(root, saved, articles)
    output = root / f"conformal-cache-{datetime.now():%Y%m%d-%H%M%S-%f}"
    output.mkdir()
    files = {}
    for bundle in bundles:
        files.update(_write_views(output, bundle, views, report))
    index = {
        "profile": "full",
        "source_manifest_sha256": digest(root / "manifest.json"),
        "slices_manifest_sha256": digest(path),
        "robustness_run": saved["mlflow_run"],
        "slice_seed": saved["slice_seed"],
        "batch_size": saved["batch_size"],
        "input_sha256": hashes,
        "ids_sha256": {name: _sha256(list(view.ids)) for name, view in views.items()},
        "clean_tolerance": TOLERANCE,
        "clean_checks": checks,
        "files": files,
    }
    save_json(output / "cache_manifest.json", index)
    LOG.info("Completed %d verified arrays under %s", len(files), output)
    return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()
