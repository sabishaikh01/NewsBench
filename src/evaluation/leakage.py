"""Read-only HuffPost overlap audit against AG News training and validation articles."""

from __future__ import annotations

import argparse
import logging
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import DictConfig

from src.data import pipeline
from src.data.external import HuffPost, evaluation_output, load_huffpost
from src.data.pipeline import LABELS
from src.utils.config import config, digest, read_json, save_json

LOG = logging.getLogger(__name__)
SPLITS = ("train", "val")
FLAG_FIELDS = [
    "huffpost_id",
    "split",
    "huffpost_class",
    "match",
    "similarity",
    "ag_row",
    "ag_class",
    "primary",
    "sensitivity",
]
Trigram = tuple[str, str, str]


@dataclass(frozen=True)
class Audit:
    """Flags contain only the best qualifying reference per source ID and split."""

    flags: pd.DataFrame
    summary: pd.DataFrame
    max_nonexact: dict[str, float]


def _trigrams(key: str) -> set[Trigram]:
    words = re.findall(r"\w+", key)
    return set(zip(words, words[1:], words[2:], strict=False))


class _Index:
    """Index the smaller external set once. No fitting, sampling or dense pair matrix."""

    def __init__(self, data: HuffPost) -> None:
        self.exact: dict[str, list[int]] = defaultdict(list)
        self.postings: dict[Trigram, list[int]] = defaultdict(list)
        self.sizes: list[int] = []
        # Both loaders already apply clean_text once. A second HTML unescape can change keys.
        for i, text in enumerate(data.frame["text"]):
            key = text.casefold()
            self.exact[key].append(i)
            terms = _trigrams(key)
            self.sizes.append(len(terms))
            for term in terms:
                self.postings[term].append(i)

    def scan(
        self, reference: pd.DataFrame
    ) -> tuple[dict[int, int], list[tuple[float, int]], float]:
        """Count shared distinct trigrams for every pair with nonzero intersection."""
        exact: dict[int, int] = {}
        best = [(0.0, -1)] * len(self.sizes)
        peak = 0.0
        for row, text in enumerate(reference["text"]):
            key = text.casefold()
            identical = self.exact.get(key, [])
            for i in identical:
                exact.setdefault(i, row)
            terms = _trigrams(key)
            matches = Counter(chain.from_iterable(self.postings.get(t, []) for t in terms))
            for i, common in matches.items():
                if i in identical:
                    continue
                score = common / (len(terms) + self.sizes[i] - common)
                # Scan in source order and keep the first row on ties.
                if score > best[i][0]:
                    best[i] = (score, row)
                    peak = max(peak, score)
        return exact, best, peak


def _summary(
    data: HuffPost, flags: pd.DataFrame, primary: float, sensitivity: float
) -> pd.DataFrame:
    """Union by external ID, with exact matches taking precedence over near matches."""
    counts = Counter(LABELS[int(label)] for label in data.frame["label"])
    total = len(data.ids)
    rows = []
    for split in (*SPLITS, "union"):
        selected = flags if split == "union" else flags[flags["split"] == split]
        for rule, cutoff in (("primary", primary), ("sensitivity", sensitivity)):
            qualifying = selected.loc[selected[rule].astype(bool)]
            for label in (*LABELS, "All"):
                group = (
                    qualifying if label == "All" else qualifying[qualifying.huffpost_class == label]
                )
                size = total if label == "All" else counts[label]
                exact = group.loc[group["match"] == "exact", "huffpost_id"].nunique()
                overlap = group["huffpost_id"].nunique()
                rows.append(
                    {
                        "split": split,
                        "huffpost_class": label,
                        "rule": rule,
                        "threshold": cutoff,
                        "mapped_rows": total,
                        "class_size": size,
                        "exact": exact,
                        "near": overlap - exact,
                        "overlap": overlap,
                        "share_mapped": overlap / total,
                        "share_class": overlap / size if size else None,
                        "remaining": size - overlap,
                    }
                )
    return pd.DataFrame(rows)


def compare(
    data: HuffPost,
    references: dict[str, pd.DataFrame],
    *,
    primary: float = 0.80,
    sensitivity: float = 0.60,
) -> Audit:
    """Compare already normalized texts across all label pairs. Never mutate either input."""
    if (
        any(type(value) not in (int, float) for value in (primary, sensitivity))
        or not 0 < sensitivity < primary <= 1
    ):
        raise ValueError("Require 0 < sensitivity < primary <= 1")
    if set(references) != set(SPLITS):
        raise ValueError("Expected only train and val reference splits")
    if not data.ids or len(data.frame) != len(data.ids) or len(set(data.ids)) != len(data.ids):
        raise ValueError("Expected one unique HuffPost source ID per mapped row")
    index = _Index(data)
    results = []
    peaks = {}
    for split in SPLITS:
        reference = references[split]
        exact, best, peaks[split] = index.scan(reference)
        for i, (score, row) in enumerate(best):
            if i in exact:
                score, row = 1.0, exact[i]
            if score < sensitivity:
                continue
            results.append(
                (
                    data.ids[i],
                    split,
                    LABELS[int(data.frame["label"].iat[i])],
                    "exact" if i in exact else "near",
                    score,
                    row,
                    LABELS[int(reference["label"].iat[row])],
                    score >= primary,
                    True,
                )
            )
    flags = pd.DataFrame(results, columns=FLAG_FIELDS)
    return Audit(flags, _summary(data, flags, primary, sensitivity), peaks)


def _references(cfg: DictConfig) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Verify just the two required files. Never prepare data or open test examples."""
    root = Path(cfg.data.root) / "processed"
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest["inputs"] != pipeline._inputs(cfg):
        raise ValueError("AG News inputs differ from the saved manifest")
    frames = {}
    hashes = {"manifest": digest(manifest_path)}
    for split in SPLITS:
        path = root / f"{split}.parquet"
        hashes[split] = digest(path)
        if hashes[split] != manifest["splits"][split]["sha256"]:
            raise ValueError(f"AG News {split} SHA-256 mismatch")
        frames[split] = pd.read_parquet(path)
    pipeline._check_disjoint(frames)
    return frames, hashes


def run(cfg: DictConfig, *, offline: bool = True) -> Path:
    """Publish counts, stable exclusions and provenance without logging article text."""
    import mlflow

    start = time.perf_counter()
    data = load_huffpost(cfg, offline=True)
    references, hashes = _references(cfg)
    cutoffs = cfg.robustness.leakage
    audit = compare(data, references, primary=cutoffs.primary, sensitivity=cutoffs.sensitivity)
    seconds = time.perf_counter() - start
    output = evaluation_output(cfg, offline=offline)
    summary = output / "leakage.csv"
    flags = output / "flagged_huffpost_ids.csv"
    manifest = output / "leakage.json"
    metadata = data.manifest
    params = {
        "dataset": metadata["dataset"],
        "revision": metadata["revision"],
        "raw_sha256": metadata["raw_sha256"],
        "mapping_sha256": metadata["mapping_sha256"],
        "view_sha256": metadata["view_sha256"],
        "ag_manifest_sha256": hashes["manifest"],
        "method": "casefolded-clean-text+word-trigram-jaccard-v1",
        "primary": cutoffs.primary,
        "sensitivity": cutoffs.sensitivity,
    }
    with mlflow.start_run(run_name="huffpost-overlap") as active:
        audit.summary.to_csv(summary, index=False)
        audit.flags.to_csv(flags, index=False)
        info: dict[str, Any] = {
            **params,
            "mlflow_run": active.info.run_id,
            "ag_sha256": hashes,
            "ag_rows": {name: len(frame) for name, frame in references.items()},
            "mapped_huffpost_rows": len(data.ids),
            "id_format": "huffpost:<raw_sha256>:<1-based JSONL line>",
            "max_nonexact_jaccard": audit.max_nonexact,
            "audit_seconds": seconds,
            "files": {p.name: digest(p) for p in (summary, flags)},
            "counts": audit.summary.astype(object)
            .where(audit.summary.notna(), None)
            .to_dict(orient="records"),
        }
        save_json(manifest, info)
        metrics = {"mapped_rows": float(len(data.ids)), "audit_seconds": seconds}
        for row in audit.summary.itertuples(index=False):
            key = f"{row.split}.{row.rule}.{row.huffpost_class.replace('/', '_')}"
            for field in ("exact", "near", "overlap", "share_mapped"):
                metrics[f"{key}.{field}"] = float(getattr(row, field))
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for path in (summary, flags, manifest):
            mlflow.log_artifact(str(path))
    LOG.info(
        "Overlap audit in %.2fs, results in %s\n%s",
        seconds,
        output,
        audit.summary[audit.summary.huffpost_class == "All"].to_string(index=False),
    )
    return manifest


def main() -> None:
    """Run on the existing verified local datasets, independently of training."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--set", dest="overrides", action="append", default=[], metavar="key=value")
    cli.add_argument("--offline", action="store_true", help="Force local MLflow tracking")
    args = cli.parse_args()
    os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = config(False, ["output=runs/leakage", *args.overrides])
    run(cfg, offline=args.offline)


if __name__ == "__main__":
    main()
