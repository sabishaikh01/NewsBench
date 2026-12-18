"""Summarize training variability and paired test-row uncertainty separately."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.metrics import f1_score

from src.evaluation.metrics import Ints, K, paired_bootstrap
from src.evaluation.pareto import TIMING, profile_of
from src.evaluation.report import _load, publish_results
from src.training.records import view_sha256
from src.utils.config import digest, read_json


def summarize(
    cfg: DictConfig, splits: dict[str, pd.DataFrame], runs: dict[str, dict[int, Path]]
) -> pd.DataFrame:
    """Compare every run with one baseline, ordering models by validation F1 only."""
    if len(runs.get("baseline", {})) != 1 or not all(runs.values()):
        raise ValueError("Expected one baseline and at least one run per model")
    dataset = digest(Path(cfg.data.root) / "processed/manifest.json")
    views = {f"{name}_view_sha256": view_sha256(frame) for name, frame in splits.items()}
    draws = int(cfg.eval.bootstrap)
    bootstrap_seed = int(cfg.multiseed.bootstrap_seed)
    rows: list[dict[str, object]] = []
    tests: list[Ints] = []
    profile = profile_of(cfg)
    for name, folders in runs.items():
        for seed, folder in sorted(folders.items()):
            run = read_json(folder / "run.json")
            if (
                folder.name != name
                or run.get("model") != name
                or run.get("seed") != seed
                or run.get("split_seed") != cfg.seed
                or run.get("dataset") != dataset
                or any(run.get(key) != value for key, value in views.items())
            ):
                raise ValueError(f"Model, seed or dataset mismatch in {folder}")
            outputs, stats = _load(folder, splits, cfg)
            row: dict[str, object] = {
                "model": name,
                "seed": seed,
                "backend": stats.get("backend", ""),
                "profile": profile,
                **{key: stats[key] for key in ("params", "latency_ms", *TIMING)},
                "bootstrap_seed": bootstrap_seed,
                "resamples": draws,
                "dataset": dataset,
                **views,
                "mlflow_run": run.get("mlflow_run", ""),
            }
            for split, key in (("val", "val_macro_f1"), ("test", "macro_f1")):
                raw = outputs[split]
                # Temperature scaling preserves argmax. LLMs provide hard labels directly.
                labels = np.asarray(raw.argmax(1) if raw.ndim == 2 else raw, dtype=np.int64)
                row[key] = f1_score(
                    splits[split].label, labels, labels=range(K), average="macro", zero_division=0
                )
                if split == "test":
                    tests.append(labels)
            rows.append(row)

    per_seed = pd.DataFrame(rows)
    for field in ("params", "bench_runs", "warmup_runs"):
        per_seed[field] = per_seed[field].astype("Int64")
    ref = per_seed.index[per_seed.model == "baseline"][0]
    truth = splits["test"].label.to_numpy(dtype=np.int64)
    delta = paired_bootstrap(truth, tests[ref], np.stack(tests), draws, bootstrap_seed)
    per_seed["delta_vs_baseline"] = delta[0]
    per_seed[["ci_low", "ci_high"]] = np.quantile(delta[1:], [0.025, 0.975], axis=0).T
    per_seed.loc[ref, ["ci_low", "ci_high"]] = np.nan

    summary = []
    for name, group in per_seed.groupby("model", sort=False):
        for key in ("backend", "params", *TIMING):
            if group[key].nunique(dropna=False) != 1:
                raise ValueError(f"Inconsistent {key} across seeds for {name}")
        # Average F1 differences within each draw before taking the interval.
        # This retains the dependence between seeds evaluated on the same articles.
        differences = delta[:, group.index].mean(axis=1)
        low, high = np.quantile(differences[1:], [0.025, 0.975])
        summary.append(
            {
                "model": name,
                "seeds": ",".join(group.seed.astype(str)),
                "n_runs": len(group),
                "val_macro_f1_mean": group.val_macro_f1.mean(),
                "val_macro_f1_std": group.val_macro_f1.std(ddof=1),
                "macro_f1_mean": group.macro_f1.mean(),
                "macro_f1_std": group.macro_f1.std(ddof=1),
                "delta_vs_baseline": differences[0],
                "ci_low": low if name != "baseline" else np.nan,
                "ci_high": high if name != "baseline" else np.nan,
                "bootstrap_seed": bootstrap_seed,
                "resamples": draws,
                "backend": group.backend.iloc[0],
                **{key: group[key].iloc[0] for key in ("params", *TIMING)},
                "latency_ms": group.latency_ms.mean(skipna=False)
                if group.latency_ms.notna().all()
                else None,
            }
        )
    results = pd.DataFrame(summary).sort_values(
        "val_macro_f1_mean", ascending=False, kind="stable", ignore_index=True
    )
    root = Path(cfg.output)
    per_seed.to_csv(root / "per_seed.csv", index=False)
    publish_results(root, results, profile)
    return results
