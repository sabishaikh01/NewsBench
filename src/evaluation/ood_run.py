"""Offline OOD evaluation of saved model outputs. Never fit or invoke a model."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from omegaconf import DictConfig
from scipy.special import softmax

from scripts.combine_expanded import KIND, _saved
from scripts.expanded import choose_root
from src.data.external import evaluation_output
from src.evaluation.conformal_cache import SHIFTED, SliceCache, find_cache
from src.evaluation.conformal_run import Measurement, Sample, _load, _models, _summary, _write_table
from src.evaluation.metrics import LABELS, Floats, Ints
from src.evaluation.ood import detection, energy, flag_metrics, msp, threshold
from src.evaluation.ood_cache import CONTROL, TOLERANCE, Replay, check_probabilities, find_replay
from src.utils.config import FITTED_MODELS, NEURAL_MODELS, ROOT, digest, read_json, save_json

LOG = logging.getLogger(__name__)
Record = dict[str, Any]
Arrays = dict[str, NDArray[Any]]


@dataclass(frozen=True)
class View:
    sample: Sample
    ids: NDArray[np.str_]
    logits: Floats | None


def _inputs(
    root: Path,
    source: Record,
    identity: Record,
    reference: dict[str, Ints],
    cache: SliceCache | None,
    replay: Replay | None,
) -> tuple[dict[str, View], Record]:
    """Use the identical input and calibration checks as conformal evaluation."""
    validation, test, provenance = _load(root, source, identity, reference)
    name, seed = identity["model"], identity["seed"]
    temperature = provenance["temperature"]
    folder = root / "neural" / f"seed-{seed}" / "models" / name
    views: dict[str, View] = {}
    with np.load(folder / "predictions.npz", allow_pickle=False) as a:
        for split, sample in (("val", validation), ("test", test)):
            ids: NDArray[np.str_] = np.arange(len(sample.labels)).astype(str)
            raw = (
                np.asarray(a[f"{split}_logits"], dtype=np.float64)
                if name in NEURAL_MODELS
                else None
            )
            views[split] = View(sample, ids, raw)
    if cache is None:
        return views, provenance

    for key in SHIFTED:
        sample = Sample(*cache.load(name, seed, key, test.labels))
        ids = views["test"].ids
        if key == "huffpost_full":
            with np.load(
                cache.folder / name / f"seed-{seed}" / f"{key}.npz", allow_pickle=False
            ) as data:
                ids = data["ids"].astype(str)
        raw = None
        if replay is not None and name in NEURAL_MODELS:
            raw = replay.load(name, seed, key, len(sample.labels))
            recorded = replay.index["max_abs_errors"][f"{name}/seed-{seed}/{key}.npz"]
            if not 0 <= recorded <= TOLERANCE:
                raise ValueError(f"Invalid replay check for {name} seed {seed} {key}")
            check_probabilities(raw, temperature, sample.probabilities)
        views[key] = View(sample, ids, raw)
    if replay is not None:
        raw = replay.load(name, seed, CONTROL, len(test.labels))
        shuffled = Sample(softmax(raw / temperature, axis=1), test.labels)
        views[CONTROL] = View(shuffled, views["test"].ids, raw if name in NEURAL_MODELS else None)
    return views, provenance


def _measure(
    views: dict[str, View], temperature: float, fpr: float
) -> tuple[dict[tuple[str, str], Measurement], Arrays]:
    """Apply each validation cutoff unchanged. ROC operating points are diagnostics only."""
    scores: dict[str, dict[str, Floats]] = {"msp": {}}
    arrays: Arrays = {}
    for key, view in views.items():
        scores["msp"][key] = msp(view.sample.probabilities)
        if view.logits is not None:
            scores.setdefault("energy", {})[key] = energy(view.logits, temperature)
        arrays[f"{key}__ids"] = view.ids
    metrics: dict[tuple[str, str], Measurement] = {}
    for method, values in scores.items():
        cutoff = threshold(values["val"], fpr)
        actual = float(np.mean(values["val"] > cutoff))
        for key, x in values.items():
            prefix = f"{key}__{method}"
            arrays[prefix] = x
            arrays[prefix + "__flag"] = x > cutoff
            if key == "val":
                continue
            sample = views[key].sample
            row: Measurement = {
                "threshold": cutoff,
                "validation_fpr": actual,
                "auroc": None,
                "fpr95": None,
            }
            if key != "test":
                row.update(detection(values["test"], x))
            row.update(flag_metrics(x, cutoff, sample.probabilities, sample.labels))
            metrics[method, key] = row
    return metrics, arrays


def _evaluate(
    root: Path,
    source: Record,
    manifest: Record,
    names: tuple[str, ...],
    cache: SliceCache | None,
    replay: Replay | None,
) -> tuple[list[Record], dict[str, Arrays]]:
    reference: dict[str, Ints] = {}
    rows: list[Record] = []
    archives = {}
    for name in names:
        selected = sorted(
            (c for c in source["classifiers"] if c["model"] == name), key=lambda x: x["seed"]
        )
        expected = [42, 43, 44] if name in NEURAL_MODELS else [42]
        if [c["seed"] for c in selected] != expected:
            raise ValueError(f"Expected saved predictions for {name} seeds {expected}")
        grouped: dict[tuple[str, str], dict[int, Measurement]] = {}
        for identity in selected:
            seed = identity["seed"]
            views, record = _inputs(root, source, identity, reference, cache, replay)
            manifest["classifiers"].append(record)
            metrics, arrays = _measure(views, record["temperature"], manifest["target_fpr"])
            archives[f"scores/{name}/seed-{seed}.npz"] = arrays
            for key, measurement in metrics.items():
                grouped.setdefault(key, {})[seed] = measurement
        for (method, view), runs in grouped.items():
            rows.append(
                {
                    "model": name,
                    "method": method,
                    "evaluation": view,
                    "profile": manifest["profile"],
                    "n": len(views[view].ids),
                    "n_validation": len(reference["val"]),
                    "target_fpr": manifest["target_fpr"],
                    "aggregation": "single" if len(runs) == 1 else "mean",
                    "n_runs": len(runs),
                    "seeds": ",".join(map(str, runs)),
                    **_summary(runs),
                    "per_seed": [{"seed": seed, **values} for seed, values in runs.items()],
                }
            )
    return rows, archives


def _publish(
    cfg: DictConfig, manifest: Record, rows: list[Record], archives: dict[str, Arrays]
) -> Path:
    import mlflow

    output = evaluation_output(cfg, offline=True)
    table, results, sidecar = (output / p for p in ("ood.csv", "ood.json", "ood_manifest.json"))
    with mlflow.start_run(run_name="ood") as active:
        manifest["mlflow_run"] = active.info.run_id
        params = {
            k: manifest[k]
            for k in (
                "profile",
                "dataset",
                "data_split_seed",
                "target_fpr",
                "source_manifest_sha256",
            )
        }
        if "cache" in manifest:
            params["cache_manifest_sha256"] = manifest["cache"]["manifest_sha256"]
            params["slice_seed"] = manifest["cache"]["slice_seed"]
        if "replay" in manifest:
            for key in ("shuffle_seed", "shuffle_sha256", "manifest_sha256"):
                params[f"replay.{key}"] = manifest["replay"][key]
        for record in manifest["classifiers"]:
            prefix = f"{record['model']}.{record['seed']}"
            for field in (
                "seed",
                "version",
                "revision",
                "predictions_sha256",
                "calibration_sha256",
                "temperature",
            ):
                if record[field] is not None:
                    params[f"{prefix}.{field}"] = record[field]
        mlflow.log_params(params)
        logged: dict[str, float] = {}
        for row in rows:
            prefix = ".".join(row[k] for k in ("model", "method", "evaluation"))
            for key in row["per_seed"][0]:
                if key == "seed":
                    continue
                for field in (key, key + "_std"):
                    if row[field] is not None:
                        logged[f"{prefix}.{field}"] = row[field]
        keys = list(logged)
        for i in range(0, len(keys), 500):
            mlflow.log_metrics({k: logged[k] for k in keys[i : i + 500]})
        hashes = {}
        for relative, arrays in archives.items():
            path = output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                np.savez_compressed(handle, allow_pickle=False, **arrays)
            hashes[relative] = digest(path)
        _write_table(table, rows, "per_seed")
        save_json(results, {"manifest": manifest, "results": rows})
        save_json(
            sidecar,
            {
                **manifest,
                "files": {**hashes, table.name: digest(table), results.name: digest(results)},
            },
        )
        for path in (table, results, sidecar):
            mlflow.log_artifact(str(path))
    LOG.info(
        "Saved %d OOD summaries and %d article score archives to %s",
        len(rows),
        len(archives),
        output,
    )
    return results


def run(cfg: DictConfig, *, model: str, smoke: bool) -> Path:
    """Score the matching expanded profile with no downloads, training or model inference."""
    if model not in (*FITTED_MODELS, "all", "neural"):
        raise ValueError("OOD scoring requires a fitted probability model")
    names = _models(model)
    opts = cfg.robustness.ood
    if type(opts.shuffle_seed) is not int or not 0 <= opts.shuffle_seed < 2**32:
        raise ValueError("shuffle_seed must be an unsigned 32-bit integer")
    if type(opts.validation_fpr) not in (int, float) or not 0 < opts.validation_fpr < 1:
        raise ValueError("validation_fpr must be strictly between 0 and 1")
    root = choose_root(smoke, resume=True)
    source = read_json(root / "manifest.json")
    if source.get("smoke") is not smoke or source.get("kind") != KIND:
        raise ValueError(f"Expected a matching expanded run at {root}")
    output = Path(cfg.output) if cfg.output else root / f"ood-{datetime.now():%Y%m%d-%H%M%S-%f}"
    target = output.resolve()
    protected = (Path("runs/full"), ROOT / "runs/full", ROOT / "reports", root / "neural")
    if any(target.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Choose a separate OOD output outside protected artifacts")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"Refusing to overwrite a nonempty output: {target}")

    manifest: Record = {
        "profile": "smoke" if smoke else "full",
        "source": root.as_posix(),
        "source_manifest_sha256": digest(root / "manifest.json"),
        "dataset": source["dataset"],
        "splits": source["splits"],
        "data_split_seed": source["split_seed"],
        "labels": LABELS,
        "target_fpr": opts.validation_fpr,
        "calibration": "AG News validation per seed and score. Flag scores strictly above the cutoff.",
        "msp": "1 - max(softmax(logits / T))",
        "energy": "-T * logsumexp(logits / T), neural classifiers only",
        "positive": "shifted view",
        "fpr95": "Minimum AG News test FPR at shifted TPR >= 0.95. Diagnostic only.",
        "error_recall": "Fraction of top-1 errors flagged. Shuffle retains original article labels.",
        "skipped": {},
        "classifiers": [],
    }
    report = None if smoke else _saved(root, False, source)
    cache = find_cache(root, report) if report is not None else None
    replay = find_replay(root, cache, opts.shuffle_seed) if cache is not None else None
    if cache is None and not smoke and any(root.glob("conformal-cache-*/cache_manifest.json")):
        raise ValueError("Cannot match the shifted probability cache to the expanded models")
    for key, item in (("cache", cache), ("replay", replay)):
        if item is not None:
            manifest[key] = {
                **item.index,
                "folder": item.folder.as_posix(),
                "manifest_sha256": digest(item.folder / "cache_manifest.json"),
            }
    if cache is None:
        manifest["skipped"].update(
            dict.fromkeys(SHIFTED, "No shifted probabilities in this profile")
        )
    if replay is None:
        manifest["skipped"][CONTROL] = "No OOD replay in this profile"
        if cache is not None and set(names).intersection(NEURAL_MODELS):
            manifest["skipped"]["shifted_energy"] = "No replayed neural logits"
    if manifest["skipped"]:
        LOG.warning("Skipped unavailable comparisons: %s", manifest["skipped"])
    rows, archives = _evaluate(root, source, manifest, names, cache, replay)
    cfg = cfg.copy()
    cfg.output = str(target)
    return _publish(cfg, manifest, rows, archives)
