"""Read-only robustness evaluation. Only previously calibrated local runs can be scored."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from threadpoolctl import threadpool_limits

from src.data import pipeline
from src.data.external import evaluation_output
from src.data.robustness import headline_only, typo_noise
from src.evaluation.metrics import LABELS, Ints
from src.evaluation.robustness_data import ExternalViews, load_external
from src.evaluation.robustness_metrics import Predictions, macro_f1, summarize
from src.evaluation.robustness_models import load_scorer
from src.training.records import view_sha256
from src.utils.config import (
    LLM_VARIANTS,
    NEURAL_MODELS,
    RESULT_MODELS,
    ROOT,
    config,
    digest,
    read_json,
    save_json,
    training_seed,
)

LOG = logging.getLogger(__name__)
Record = dict[str, Any]
ROUNDING = 0.000005  # Half a unit in the fifth decimal place of reported macro-F1.


@dataclass(frozen=True)
class Bundle:
    weights: Path
    settings: DictConfig
    metadata: Record
    fixed_view: bool


@dataclass(frozen=True)
class Articles:
    texts: list[str]
    truth: Ints
    metadata: Record


def _reference(table: Path, name: str, seed: int | None) -> dict[str, str]:
    """Use the per-seed reference when available, never the across-seed mean."""
    with table.open(newline="", encoding="utf-8-sig") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["model"] == name and (seed is None or int(r["seed"]) == seed)
        ]
    if len(rows) != 1 or not rows[0].get("macro_f1"):
        raise ValueError(f"Expected one stored clean macro-F1 for {name}, seed {seed} in {table}")
    return rows[0]


def _bundle(folder: Path, expected_seed: int | None, smoke: bool) -> Bundle:
    """Validate old and new training records before deserializing any fitted object."""
    name = folder.name
    weights = folder / (
        "pipeline.joblib" if name in ("baseline", "embed_lr") else "best.safetensors"
    )
    calibration = folder / "calibration.json"
    for path in (weights, calibration, folder / "config.json", folder / "stats.json"):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name} in {folder}")
    stats = read_json(folder / "stats.json")
    cfg = OmegaConf.create(read_json(folder / "config.json"))
    assert isinstance(cfg, DictConfig)
    seed = training_seed(cfg)
    version = digest(weights)
    if stats["version"] != version:
        raise ValueError(f"Weight SHA-256 mismatch in {folder}")
    if expected_seed is not None and seed != expected_seed:
        raise ValueError(f"Training seed mismatch in {folder}")
    run_path = folder / "run.json"
    run = read_json(run_path) if run_path.is_file() else {}
    expected = dict(
        model=name, seed=seed, weights=version, dataset=stats["dataset"], split_seed=cfg.seed
    )
    # Early runs recorded only the MLflow ID. Newer runs also bind these fields.
    if any(k in run and run[k] != v for k, v in expected.items()):
        raise ValueError(f"Inconsistent training provenance in {folder}")
    temp = read_json(calibration)
    temperature = temp.get("temperature")
    if (
        temp.get("fitted_on") != "val"
        or not isinstance(temperature, (float, int))
        or isinstance(temperature, bool)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError(f"Invalid validation calibration in {folder}")

    source = folder.parents[1]
    table = source / "results.csv"
    suite_table = source.parent / "per_seed.csv"
    is_suite = expected_seed is not None and suite_table.is_file()
    if is_suite:
        table = suite_table
    if not table.is_file():
        raise ValueError(f"No clean score reference for {folder} at {table}")
    row = _reference(table, name, seed if is_suite else None)
    profile = "smoke" if smoke else "full"
    if (
        row.get("profile", profile) != profile
        or row.get("dataset", stats["dataset"]) != stats["dataset"]
    ):
        raise ValueError(f"Reference profile or dataset mismatch for {folder}")
    if row.get("temperature") and not math.isclose(
        float(row["temperature"]), temperature, abs_tol=1e-8
    ):
        raise ValueError(f"Stored calibration differs from {table} for {name}")
    view = run.get("test_view_sha256")
    if row.get("test_view_sha256") and view != row["test_view_sha256"]:
        raise ValueError(f"Test view mismatch between {folder} and {table}")
    if row.get("mlflow_run") and row["mlflow_run"] != run.get("mlflow_run"):
        raise ValueError(f"Reference points to a different training run for {folder}")
    # An expanded suite's linear models can use seed-42/results.csv and still
    # share the neural suite's class-balanced view of the full test parquet.
    fixed_view = smoke and cfg.data.test_limit == 0
    if fixed_view and not view:
        raise ValueError(f"Missing suite smoke test view SHA-256 in {folder}")
    metadata = dict(
        seed=seed,
        version=version,
        model=name,
        folder=folder.as_posix(),
        dataset=stats["dataset"],
        test_view_sha256=view,
        training_run=run.get("mlflow_run"),
        revision=run.get("revision", OmegaConf.select(cfg, f"{name}.revision")),
        training_device=stats.get("device", "cpu"),
        training_precision=stats.get("precision", "fp32"),
        config_sha256=digest(folder / "config.json"),
        calibration_sha256=digest(calibration),
        temperature=temperature,
        fitted_on="val",
        reference=table.as_posix(),
        reference_sha256=digest(table),
        stored_macro_f1=float(row["macro_f1"]),
    )
    return Bundle(weights, cfg, metadata, fixed_view)


def _discover(cfg: DictConfig, name: str, smoke: bool) -> tuple[dict[int, Bundle], list[str]]:
    """Prefer a complete per-seed suite and use a standalone run at most once per seed."""
    if name in LLM_VARIANTS:
        return {}, ["Prompt-only predictions have no trained classifier or validation calibration"]
    source = Path(cfg.robustness.model_root or cfg.output)
    multi = cfg.robustness.multiseed_root
    if multi:
        suite = Path(multi)
    elif any(source.glob("seed-*/models")):
        suite = source
    elif source.resolve() == Path(config(smoke).output).resolve():
        suite = Path("runs/multiseed-smoke" if smoke else "runs/multiseed")
    else:
        suite = source
    candidates: list[tuple[Path, int | None]] = []
    single = source / "models" / name
    seeds = cfg.multiseed.seeds if name in NEURAL_MODELS else [cfg.seed]
    for seed in seeds:
        folder = suite / f"seed-{seed}" / "models" / name
        if folder.is_dir() and (name in NEURAL_MODELS or not single.is_dir()):
            candidates.append((folder, seed))
    if not candidates or (single.is_dir() and all(p != single for p, _ in candidates)):
        candidates.append((single, None))
    bundles: dict[int, Bundle] = {}
    skipped = []
    for folder, expected_seed in candidates:
        try:
            item = _bundle(folder, expected_seed, smoke)
        except FileNotFoundError as exc:
            skipped.append(str(exc))
            continue
        seed = int(item.metadata["seed"])
        if seed in bundles:
            skipped.append(f"{folder}: seed {seed} already represented by the suite")
        else:
            bundles[seed] = item
    return bundles, skipped


def _articles(cfg: DictConfig, smoke: bool, fixed_view: bool) -> Articles:
    """Verify the training snapshot and read only test rows. Suite smoke uses a fixed view."""
    source = config() if fixed_view else cfg
    processed = Path(source.data.root) / "processed"
    manifest = processed / "manifest.json"
    if not pipeline._valid_cache(processed, pipeline._inputs(source)):
        raise ValueError(f"Missing or mismatched processed snapshot at {processed}")
    info = read_json(manifest)
    frame = pd.read_parquet(processed / "test.parquet")
    pipeline._validate(frame, "test")
    if fixed_view:
        frame = (
            frame.groupby("label", sort=False)
            .head(config(True).data.test_limit // len(LABELS))
            .reset_index(drop=True)
        )
    if (smoke and len(frame) > config(True).data.test_limit) or (
        not smoke and any(info["inputs"]["limits"].values())
    ):
        raise ValueError("Cannot mix smoke and full AG News data")
    return Articles(
        frame.text.tolist(),
        frame.label.to_numpy(dtype=np.int64),
        dict(
            dataset=digest(manifest),
            test_sha256=info["splits"]["test"]["sha256"],
            test_view_sha256=view_sha256(frame),
            rows=len(frame),
            version=info["version"],
        ),
    )


def check_clean(
    name: str, seed: int, actual: float, stored: float, *, neural_tolerance: float = 0.0005
) -> float:
    """Check one seed before scoring shifted views and return its absolute tolerance."""
    neural = name in NEURAL_MODELS
    tolerance = neural_tolerance if neural else ROUNDING
    # Compare the recorded decimals at the inclusive boundary without an extra epsilon.
    if not (
        0 <= actual <= 1
        and 0 <= stored <= 1
        and abs(Decimal(str(actual)) - Decimal(str(stored))) <= Decimal(str(tolerance))
    ):
        raise ValueError(
            f"{name} seed {seed}: clean macro-F1 mismatch, reproduced {actual:.10f}, "
            f"stored {stored:.10f}, difference {actual - stored:+.10g} (tolerance {tolerance}). "
            "Check weights, test view, "
            "tokenization and inference device/precision."
        )
    log = LOG.warning if neural and actual != stored else LOG.info
    log(
        "%s seed %s clean macro-F1 reproduced %.10f, stored %.10f, "
        "difference %+.10g within tolerance %g",
        name,
        seed,
        actual,
        stored,
        actual - stored,
        tolerance,
    )
    return tolerance


def _score(
    cfg: DictConfig, bundle: Bundle, articles: Articles, external: ExternalViews
) -> dict[str, Predictions]:
    meta = bundle.metadata
    name, seed = meta["model"], meta["seed"]
    if meta["dataset"] != articles.metadata["dataset"] or (
        meta["test_view_sha256"]
        and meta["test_view_sha256"] != articles.metadata["test_view_sha256"]
    ):
        raise ValueError(f"{name} seed {seed} was trained on a different dataset or test view")
    opts = cfg.robustness
    scorer = load_scorer(
        name,
        bundle.weights,
        bundle.settings,
        meta["temperature"],
        device=opts.device,
        batch_size=opts.batch_size,
    )
    texts, truth = articles.texts, articles.truth
    clean = scorer.predict(texts)
    actual = macro_f1(truth, clean)
    stored = meta["stored_macro_f1"]
    tolerance = check_clean(
        name, seed, actual, stored, neural_tolerance=opts.neural_clean_tolerance
    )
    meta.update(
        reproduced_macro_f1=actual,
        clean_macro_f1_diff=actual - stored,
        clean_tolerance=tolerance,
        test_view_sha256=articles.metadata["test_view_sha256"],
        device="cpu" if name == "baseline" else opts.device,
    )
    cap = None
    if name in NEURAL_MODELS:
        cap = bundle.settings.train.max_length
    elif name == "embed_lr":
        cap = bundle.settings.embed_lr.max_length
    meta["effective_token_limits"] = [
        min(limit, cap) if cap is not None else limit for limit in opts.slices.token_limits
    ]
    predictions = {"clean": Predictions(truth, clean)}
    first = [headline_only(text) for text in texts]
    predictions["headline"] = Predictions(truth, scorer.predict(first))
    for limit in opts.slices.token_limits:
        predictions[f"truncate_{limit}"] = Predictions(truth, scorer.predict(texts, limit))
    for rate in opts.slices.typo_rates:
        noisy = [typo_noise(text, rate, opts.slices.seed) for text in texts]
        predictions[f"typos_{rate:g}"] = Predictions(truth, scorer.predict(noisy))
    answers = scorer.predict(external.texts)
    for key, (index, balanced) in external.views.items():
        predictions[key] = Predictions(external.labels[index], answers[index], balanced)
    return predictions


def _publish(cfg: DictConfig, manifest: Record, rows: list[Record]) -> Path:
    """Publish only a complete result, independently of the original training manifest."""
    import mlflow

    from scripts.report import write_robustness
    from src.evaluation.robustness_report import audit_counts

    root = evaluation_output(cfg, offline=True)
    external = manifest["external"]
    if external.get("source_kind") == "huffpost":
        # Carry the verified counts with the results so offline copies need no other data.
        audit = Path(cfg.robustness.slices.leakage_dir) / "leakage.json"
        external["leakage_counts"] = audit_counts(external, audit)
    csv_path, json_path = root / "robustness.csv", root / "robustness.json"
    manifest_path = root / "robustness_manifest.json"
    columns = [
        "model",
        "profile",
        "slice",
        "status",
        "n",
        "macro_f1",
        "macro_f1_std",
        "accuracy",
        "accuracy_std",
        "drop",
        "drop_std",
        "ci_low",
        "ci_high",
        "ci_method",
        "aggregation",
        "n_runs",
        "seeds",
        "balanced_n",
        "balanced_macro_f1",
        "balanced_macro_f1_std",
    ]
    columns += sorted({key for row in rows for key in row}.difference(columns))

    def cell(value: Any) -> Any:
        return (
            json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            if isinstance(value, (list, dict))
            else value
        )

    with mlflow.start_run(run_name="robustness") as active:
        manifest["mlflow_run"] = active.info.run_id
        params = {
            key: manifest[key]
            for key in ("profile", "device", "slice_seed", "bootstrap_seed", "resamples", "cutoff")
        }
        if manifest["ag_news"]:
            params["ag_news.test_sha256"] = manifest["ag_news"]["test_sha256"]
        if manifest["external"]:
            for key in (
                "raw_sha256",
                "view_sha256",
                "source_kind",
                "mapping_sha256",
                "leakage_sha256",
            ):
                if key in manifest["external"]:
                    params["external." + key] = manifest["external"][key]
        for item in manifest["bundles"]:
            prefix = f"{item['model']}.{item['seed']}"
            params.update(
                {
                    f"{prefix}.{k}": item[k]
                    for k in (
                        "seed",
                        "version",
                        "dataset",
                        "test_view_sha256",
                        "calibration_sha256",
                        "clean_tolerance",
                    )
                }
            )
        mlflow.log_params(params)
        metrics = {
            f"{item['model']}.{item['seed']}.{field}": float(item[field])
            for item in manifest["bundles"]
            for field in ("stored_macro_f1", "reproduced_macro_f1", "clean_macro_f1_diff")
        }
        for row in rows:
            if row["status"] == "measured":
                for key in (
                    "macro_f1",
                    "accuracy",
                    "drop",
                    "ci_low",
                    "ci_high",
                    "macro_f1_std",
                    "balanced_macro_f1",
                    "n",
                ):
                    if row.get(key) is not None:
                        metrics[f"{row['model']}.{row['slice']}.{key}"] = float(row[key])
        if metrics:
            mlflow.log_metrics(metrics)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows({k: cell(v) for k, v in row.items()} for row in rows)
        save_json(json_path, {"manifest": manifest, "results": rows})
        files = {p.name: digest(p) for p in (csv_path, json_path)}
        save_json(manifest_path, {**manifest, "files": files})
        html, card = write_robustness(root, manifest["profile"])
        files.update({p.name: digest(p) for p in (html, card)})
        save_json(manifest_path, {**manifest, "files": files})
        for path in (manifest_path, csv_path, json_path, html, card):
            mlflow.log_artifact(str(path))
    LOG.info("Saved %d robustness rows to %s", len(rows), root)
    return json_path


def _validate(cfg: DictConfig) -> None:
    opts = cfg.robustness
    limits, rates = list(opts.slices.token_limits), list(opts.slices.typo_rates)
    if opts.device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    tolerance = opts.neural_clean_tolerance
    if type(tolerance) not in (int, float) or not 0 <= tolerance < 1:
        raise ValueError("robustness.neural_clean_tolerance must be a number in [0, 1)")
    if any(type(v) is not int or v < 1 for v in (cfg.eval.bootstrap, opts.batch_size)):
        raise ValueError("eval.bootstrap and robustness.batch_size must be positive integers")
    if type(opts.slices.seed) is not int:
        raise ValueError("Invalid slice seed")
    if (
        not limits
        or any(type(v) is not int or v < 3 for v in limits)
        or len(set(limits)) != len(limits)
    ):
        raise ValueError("Use distinct token limits >= 3")
    if (
        not rates
        or any(type(r) not in (int, float) or not 0 < r <= 1 for r in rates)
        or len({f"{v:g}" for v in rates}) != len(rates)
    ):
        raise ValueError("Use distinct typo rates in (0,1]")


def run(cfg: DictConfig, *, model: str, smoke: bool) -> Path:
    """Score complete bundles only, keeping the original split, labels and calibrations."""
    import torch

    _validate(cfg)
    if model not in ("all", "neural", "llm", *RESULT_MODELS):
        raise ValueError(f"Unknown model {model}")
    names = {"all": RESULT_MODELS, "neural": NEURAL_MODELS, "llm": LLM_VARIANTS}.get(
        model, (model,)
    )
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    opts = cfg.robustness.slices
    profile = "smoke" if smoke else "full"
    draws, seed = cfg.eval.bootstrap, cfg.multiseed.bootstrap_seed
    manifest: Record = dict(
        profile=profile,
        device=cfg.robustness.device,
        batch_size=cfg.robustness.batch_size,
        slice_seed=opts.seed,
        token_limits=list(opts.token_limits),
        typo_rates=list(opts.typo_rates),
        cutoff=opts.cutoff,
        bootstrap_seed=seed,
        resamples=draws,
        confidence=0.95,
        drop_definition="clean macro-F1 reproduced in this run minus slice macro-F1",
        strict_clean_tolerance=ROUNDING,
        neural_clean_tolerance=cfg.robustness.neural_clean_tolerance,
        labels=list(LABELS),
        bundles=[],
        excluded_bundles={},
        ag_news={},
        external={},
    )
    rows: list[Record] = []
    tests: dict[bool, Articles] = {}
    external = None
    for name in names:
        bundles, skipped = _discover(cfg, name, smoke)
        if skipped:
            manifest["excluded_bundles"][name] = skipped
            LOG.info("%s: %s", name, " / ".join(skipped))
        base = dict(
            model=name, profile=profile, slice_seed=opts.seed, bootstrap_seed=seed, resamples=draws
        )
        if not bundles:
            rows.append(
                dict(
                    **base,
                    status="not run",
                    slice=None,
                    n_runs=0,
                    reason=" / ".join(skipped),
                    n=None,
                    macro_f1=None,
                    accuracy=None,
                    drop=None,
                    ci_low=None,
                    ci_high=None,
                )
            )
            continue
        runs: dict[int, dict[str, Predictions]] = {}
        for number, bundle in sorted(bundles.items()):
            if bundle.fixed_view not in tests:
                articles = _articles(cfg, smoke, bundle.fixed_view)
                if (
                    tests
                    and articles.metadata["test_view_sha256"]
                    != next(iter(tests.values())).metadata["test_view_sha256"]
                ):
                    raise ValueError(
                        "Cannot combine different AG News test views. Choose one run root."
                    )
                tests[bundle.fixed_view] = articles
                manifest["ag_news"] = articles.metadata
            articles = tests[bundle.fixed_view]
            if external is None:
                full = ROOT / "data/processed/manifest.json"
                ag_sha = articles.metadata["dataset"]
                if smoke:
                    ag_sha = digest(full) if full.is_file() else ""
                external = load_external(cfg, smoke, ag_sha)
                manifest["external"] = external.metadata
            with threadpool_limits(limits=2):
                runs[number] = _score(cfg, bundle, articles, external)
            manifest["bundles"].append(bundle.metadata)
        summaries = summarize(runs, draws=draws, seed=seed)
        for row in summaries:
            origin = (
                external.metadata["source_kind"]
                if external is not None and row["slice"].startswith("huffpost_")
                else "ag_news"
            )
            rows.append(dict(**base, status="measured", source=origin, **row))
    return _publish(cfg, manifest, rows)
