"""Evaluate split conformal prediction from a completed expanded run, without inference."""

from __future__ import annotations

import csv
import hashlib
import logging
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
from omegaconf import DictConfig
from scipy.special import softmax

from scripts.expanded import choose_root
from src.data.external import evaluation_output
from src.evaluation.conformal import METHODS, calibrate, metrics
from src.evaluation.conformal_cache import SHIFTED, find_cache
from src.evaluation.conformal_repeat import repeated_coverage, stratified_halves
from src.evaluation.metrics import LABELS, Floats, Ints, K
from src.evaluation.robustness_report import Results, latest
from src.training.multiseed import _completed
from src.utils.config import FITTED_MODELS, NEURAL_MODELS, ROOT, digest, read_json, save_json

LOG = logging.getLogger(__name__)
Record = dict[str, Any]
Measurement = dict[str, float | None]
LIMITATION = (
    "Validation already informed model selection and temperature scaling. Even the second "
    "half is held out only from quantile fitting. Coverage is empirical for these runs."
)


@dataclass(frozen=True)
class Sample:
    probabilities: Floats
    labels: Ints

    def subset(self, indices: Ints) -> Sample:
        return Sample(self.probabilities[indices], self.labels[indices])


def _models(model: str) -> tuple[str, ...]:
    if model == "all":
        return FITTED_MODELS
    if model == "neural":
        return NEURAL_MODELS
    if model not in FITTED_MODELS:
        raise ValueError("Conformal prediction requires a fitted probability model")
    return (model,)


def _load(
    root: Path, source: Record, identity: Record, reference: dict[str, Ints]
) -> tuple[Sample, Sample, Record]:
    """Verify prediction identity and reconstruct the original float64 softmax."""
    name, seed = identity["model"], identity["seed"]
    folder = root / "neural" / f"seed-{seed}" / "models" / name
    archive = folder / "predictions.npz"
    calibration = folder / "calibration.json"
    if not archive.is_file() or not _completed(folder):
        raise FileNotFoundError(f"Missing completed predictions at {archive}")
    run = read_json(folder / "run.json")
    expected = {
        "model": name,
        "seed": seed,
        "split_seed": source["split_seed"],
        "dataset": source["dataset"],
        "weights": identity["version"],
        "mlflow_run": identity["training_run"],
        **{f"{s}_view_sha256": source["splits"][s]["view_sha256"] for s in ("val", "test")},
    }
    if any(run.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Model, seed, version or ordered dataset mismatch in {folder}")
    if digest(folder / "config.json") != identity["config_sha256"]:
        raise ValueError(f"Configuration checksum mismatch in {folder}")
    if digest(calibration) != identity["calibration_sha256"]:
        raise ValueError(f"Calibration checksum mismatch in {folder}")
    saved = read_json(calibration)
    temperature = saved.get("temperature")
    if (
        saved.get("fitted_on") != "val"
        or not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError(f"Expected a saved validation temperature in {calibration}")

    samples: dict[str, Sample] = {}
    with np.load(archive, allow_pickle=False) as arrays:
        for split in ("val", "test"):
            n = source["splits"][split]["rows"]
            if not {f"{split}_labels", f"{split}_logits"}.issubset(arrays.files):
                raise ValueError(f"Missing {split} labels or logits in {archive}")
            y = arrays[f"{split}_labels"]
            raw = np.asarray(arrays[f"{split}_logits"], dtype=np.float64)
            if y.shape != (n,) or y.dtype.kind not in "iu" or raw.shape != (n, K):
                raise ValueError(f"Invalid {split} predictions in {archive}")
            if not np.isfinite(raw).all() or not np.array_equal(reference.setdefault(split, y), y):
                raise ValueError(f"Nonfinite logits or inconsistent {split} labels in {archive}")
            samples[split] = Sample(softmax(raw / temperature, axis=1), y)
    provenance = {
        **identity,
        "revision": run.get("revision"),
        "predictions_sha256": digest(archive),
        "temperature": temperature,
        "fitted_on": "val",
    }
    return samples["val"], samples["test"], provenance


def _summary(runs: dict[int, Measurement]) -> Record:
    """Give each seed equal weight. Never substitute zero for undefined accuracy or SD."""
    result: Record = {}
    for field in next(iter(runs.values())):
        values = [value for row in runs.values() if (value := row[field]) is not None]
        complete = len(values) == len(runs)
        result[field] = mean(values) if complete else None
        result[field + "_std"] = stdev(values) if complete and len(values) > 1 else None
    return result


def _evaluate(
    samples: dict[int, tuple[Sample, Sample]],
    options: DictConfig,
    halves: tuple[Ints, Ints] | None,
    shifted: dict[int, dict[str, Sample]],
) -> list[Record]:
    """Fit separate thresholds for every method and seed using validation only."""
    rows: list[Record] = []
    for method in METHODS:
        for mode in ("full", "half") if halves is not None else ("full",):
            by_view: dict[str, dict[int, Measurement]] = {"test": {}}
            sizes: dict[str, int] = {}
            for seed, (validation, test) in samples.items():
                fit = validation
                views = {"test": test, **shifted.get(seed, {})}
                if mode == "half" and halves is not None:
                    fit = validation.subset(halves[0])
                    views["val_check"] = validation.subset(halves[1])
                threshold = calibrate(fit.probabilities, fit.labels, method, options.alpha)
                for view, sample in views.items():
                    sizes[view] = len(sample.labels)
                    by_view.setdefault(view, {})[seed] = {
                        "threshold": threshold,
                        **metrics(
                            sample.probabilities,
                            sample.labels,
                            method,
                            threshold,
                            options.max_set_size,
                        ),
                    }
            for view, runs in by_view.items():
                rows.append(
                    {
                        "method": method,
                        "calibration": mode,
                        "evaluation": view,
                        "n_calibration": len(fit.labels),
                        "n": sizes[view],
                        "aggregation": "single" if len(runs) == 1 else "mean",
                        "n_runs": len(runs),
                        "seeds": ",".join(map(str, runs)),
                        **_summary(runs),
                        "per_seed": [{"seed": s, **values} for s, values in runs.items()],
                    }
                )
    return rows


def _write_table(path: Path, rows: list[Record], detail: str) -> None:
    """Preserve nested seed and split records in JSON, with flat summaries in CSV."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, [k for k in rows[0] if k != detail], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _publish(cfg: DictConfig, manifest: Record, rows: list[Record], study: list[Record]) -> Path:
    """Write sidecar checksums and metrics under a dedicated local MLflow run."""
    import mlflow

    output = evaluation_output(cfg, offline=True)
    table = output / "conformal.csv"
    split_table = output / "conformal_splits.csv"
    results = output / "conformal.json"
    sidecar = output / "conformal_manifest.json"
    with mlflow.start_run(run_name="conformal") as active:
        manifest["mlflow_run"] = active.info.run_id
        params = {
            k: manifest[k]
            for k in (
                "profile",
                "alpha",
                "max_set_size",
                "split_validation",
                "split_seed",
                "repeats",
                "dataset",
                "source_manifest_sha256",
            )
        }
        if "cache" in manifest:
            params["cache_manifest_sha256"] = manifest["cache"]["manifest_sha256"]
            params["slice_seed"] = manifest["cache"]["slice_seed"]
        for record in manifest["classifiers"]:
            prefix = f"{record['model']}.{record['seed']}"
            for key in ("seed", "version", "revision", "predictions_sha256", "calibration_sha256"):
                if record[key] is not None:
                    params[f"{prefix}.{key}"] = record[key]
        mlflow.log_params(params)
        logged: dict[str, float] = {}
        for row in rows:
            prefix = ".".join(row[k] for k in ("model", "method", "calibration", "evaluation"))
            for key in row["per_seed"][0]:
                if key == "seed":
                    continue
                for field in (key, key + "_std"):
                    if row[field] is not None:
                        logged[f"{prefix}.{field}"] = row[field]
        for item in study:
            for field, value in item.items():
                if field.startswith(("val_check_", "test_")) and value is not None:
                    logged[f"{item['model']}.{item['method']}.splits.{field}"] = value
        keys = list(logged)
        for start in range(0, len(keys), 500):
            mlflow.log_metrics({k: logged[k] for k in keys[start : start + 500]})
        _write_table(table, rows, "per_seed")
        paths = [table, results]
        if study:
            _write_table(split_table, study, "per_split")
            paths.append(split_table)
        save_json(results, {"manifest": manifest, "results": rows, "split_study": study})
        save_json(sidecar, {**manifest, "files": {p.name: digest(p) for p in paths}})
        for path in [*paths, sidecar]:
            mlflow.log_artifact(str(path))
    LOG.info("Saved %d conformal summaries to %s", len(rows), output)
    return results


def run(cfg: DictConfig, *, model: str, smoke: bool) -> Path:
    """Read only the selected expanded profile. No data preparation or model execution."""
    names = _models(model)
    options = cfg.robustness.conformal
    if type(options.split_validation) is not bool or type(options.use_cache) is not bool:
        raise ValueError("split_validation and use_cache must be true or false")
    if type(options.split_seed) is not int or not 0 <= options.split_seed < 2**32:
        raise ValueError("split_seed must be an unsigned 32-bit integer")
    root = choose_root(smoke, resume=True)
    source = read_json(root / "manifest.json")
    if source.get("smoke") is not smoke or source.get("kind") != "combined-fitted-model-comparison":
        raise ValueError(f"Expected a matching expanded run at {root}")
    profile = "smoke" if smoke else "full"
    output = (
        Path(cfg.output) if cfg.output else root / f"conformal-{datetime.now():%Y%m%d-%H%M%S-%f}"
    )
    target = output.resolve()
    protected = (Path("runs/full"), ROOT / "runs/full", ROOT / "reports", root / "neural")
    if any(target.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Choose a separate conformal output outside protected artifacts")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"Refusing to overwrite a nonempty output: {target}")

    splits = source["splits"]
    plan: list[tuple[Ints, Ints]] = []
    robustness = latest(root, profile)
    cache = None
    skipped = {}
    if options.use_cache and not smoke and isinstance(robustness, Results):
        cache = find_cache(root, robustness)
    if cache is None:
        reason = "No matching probability cache" if options.use_cache else "Cache disabled"
        skipped = dict.fromkeys(SHIFTED, reason)
        LOG.warning("Skipped %s. %s.", ", ".join(SHIFTED), reason)
    LOG.warning(LIMITATION)
    manifest: Record = {
        "profile": profile,
        "source": root.as_posix(),
        "source_manifest_sha256": digest(root / "manifest.json"),
        "dataset": source["dataset"],
        "splits": splits,
        "data_split_seed": source["split_seed"],
        "labels": LABELS,
        "alpha": options.alpha,
        "max_set_size": options.max_set_size,
        "split_validation": options.split_validation,
        "split_seed": options.split_seed,
        "repeats": options.repeats if options.split_validation else 0,
        "methods": METHODS,
        "aps": "inclusive cumulative probability, descending, ties by class index",
        "probabilities": "softmax(saved logits / saved validation temperature)",
        "limitation": LIMITATION,
        "skipped": skipped,
        "classifiers": [],
    }
    if isinstance(robustness, Results):
        manifest["robustness_run"] = robustness.manifest.get("mlflow_run")
    if cache is not None:
        manifest["cache"] = {
            **cache.index,
            "folder": cache.folder.as_posix(),
            "manifest_sha256": digest(cache.folder / "cache_manifest.json"),
        }
    reference: dict[str, Ints] = {}
    rows: list[Record] = []
    study: list[Record] = []
    for name in names:
        selected = sorted(
            (c for c in source["classifiers"] if c["model"] == name), key=lambda x: x["seed"]
        )
        expected = [42, 43, 44] if name in NEURAL_MODELS else [42]
        if [c["seed"] for c in selected] != expected:
            raise ValueError(f"Expected saved predictions for {name} seeds {expected}")
        samples = {}
        shifted: dict[int, dict[str, Sample]] = {}
        for identity in selected:
            validation, test, provenance = _load(root, source, identity, reference)
            manifest["classifiers"].append(provenance)
            seed = identity["seed"]
            samples[seed] = (validation, test)
            if cache is not None:
                shifted[seed] = {
                    key: Sample(*cache.load(name, seed, key, test.labels)) for key in SHIFTED
                }
        if options.split_validation:
            if not plan:
                plan = stratified_halves(reference["val"], options.split_seed, options.repeats)
                manifest["stratified_splits"] = [
                    {
                        "seed": options.split_seed + i,
                        "fit_n": len(fit),
                        "check_n": len(check),
                        "fit_sha256": hashlib.sha256(fit.astype("<i8").tobytes()).hexdigest(),
                        "check_sha256": hashlib.sha256(check.astype("<i8").tobytes()).hexdigest(),
                    }
                    for i, (fit, check) in enumerate(plan)
                ]
            for method in METHODS:
                study.append(
                    {
                        "model": name,
                        "method": method,
                        "profile": profile,
                        "alpha": options.alpha,
                        "n_runs": len(samples),
                        "first_split_seed": options.split_seed,
                        **repeated_coverage(samples, method, options.alpha, plan),
                    }
                )
        for row in _evaluate(samples, options, plan[0] if plan else None, shifted):
            rows.append(
                {
                    "model": name,
                    "profile": profile,
                    "alpha": options.alpha,
                    "max_set_size": options.max_set_size,
                    **row,
                }
            )
    cfg = cfg.copy()
    cfg.output = str(target)
    return _publish(cfg, manifest, rows, study)
