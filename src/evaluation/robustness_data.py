"""Verified external cohorts sharing one inference pass over their source articles."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from src.data.external import HuffPost, cache_path, load_huffpost
from src.data.periods import balanced_periods, load_exclusions
from src.evaluation.metrics import LABELS, Ints
from src.training.records import view_sha256
from src.utils.config import digest

LOG = logging.getLogger(__name__)
SMOKE_PER_CLASS_PER_PERIOD = 4


@dataclass(frozen=True)
class ExternalViews:
    """Each view indexes shared predictions, then indexes its own balanced subset."""

    texts: list[str]
    labels: Ints
    views: dict[str, tuple[Ints, Ints]]
    metadata: dict[str, Any]


def _sha256(items: list[Any]) -> str:
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()


def _balanced(rows: pd.DataFrame) -> Ints:
    """Select equal class counts by stable article rank, retaining source order."""
    ranked = rows.reset_index(drop=True).sort_values(["rank", "huffpost_id"])
    counts = ranked.label.value_counts().reindex(range(len(LABELS)), fill_value=0)
    size = int(counts.min())
    if not size:
        raise ValueError("Cannot balance a cohort with an empty class")
    chosen = ranked.groupby("label", sort=False).head(size)
    return np.sort(chosen.index.to_numpy(dtype=np.int64))


def build_external(
    data: HuffPost, excluded: frozenset[str], *, cutoff: str, seed: int, smoke: bool
) -> ExternalViews:
    """Use the exact Step 3 periods and rank each overall cohort independently."""
    periods = balanced_periods(data, excluded, cutoff=cutoff, seed=seed)
    source = data.frame.assign(
        huffpost_id=data.ids,
        rank=[hashlib.sha256(f"{seed}:{key}".encode()).digest() for key in data.ids],
        earlier=data.frame.date < cutoff,
    ).reset_index(drop=True)
    slices: dict[str, pd.DataFrame] = {}
    for cohort, blocked in (("full", frozenset()), ("deduplicated", excluded)):
        rows = source.loc[~source.huffpost_id.isin(blocked)]
        if smoke:
            # Use the same ranking as balanced_periods so both time slices remain
            # subsets of this small cohort, even if some IDs were excluded.
            rows = (
                rows.sort_values(["rank", "huffpost_id"])
                .groupby(["earlier", "label"], sort=False)
                .head(SMOKE_PER_CLASS_PER_PERIOD)
                .sort_index()
            )
        slices[f"huffpost_{cohort}"] = rows
    indexed = source.set_index("huffpost_id", drop=False)
    for (cohort, period), group in periods.rows.groupby(["cohort", "period"], sort=False):
        if smoke:
            group = group.groupby("label", sort=False).head(SMOKE_PER_CLASS_PER_PERIOD)
        slices[f"huffpost_{cohort}_{period}"] = indexed.loc[group.huffpost_id]

    # A single prediction per source ID suffices even when the two cohorts coincide.
    used = {key for rows in slices.values() for key in rows.huffpost_id}
    shared = indexed.loc[indexed.index.isin(used)]
    views: dict[str, tuple[Ints, Ints]] = {}
    details = {}
    for name, rows in slices.items():
        positions = np.asarray(shared.index.get_indexer(rows.huffpost_id), dtype=np.int64)
        balanced = _balanced(rows)
        views[name] = (positions, balanced)
        details[name] = {
            "n": len(rows),
            "balanced_n": len(balanced),
            "class_counts": {label: int((rows.label == i).sum()) for i, label in enumerate(LABELS)},
            "ids_sha256": _sha256(rows.huffpost_id.tolist()),
            "balanced_ids_sha256": _sha256(rows.iloc[balanced].huffpost_id.tolist()),
        }
    metadata = {
        "source_kind": "huffpost",
        **data.manifest,
        "seed": seed,
        "cutoff": cutoff,
        "mapped": len(source),
        "excluded": len(excluded),
        "smoke_per_class_per_period": SMOKE_PER_CLASS_PER_PERIOD if smoke else None,
        "views": details,
    }
    return ExternalViews(
        shared.text.tolist(), shared.label.to_numpy(dtype=np.int64), views, metadata
    )


def _fixture(cutoff: str) -> HuffPost:
    """Synthetic inputs for a disconnected smoke check with no local HuffPost audit."""
    LOG.warning("Using synthetic smoke inputs only. These are not HuffPost measurements.")
    topics = (
        ("Peace talks resume", "Ministers meet abroad", "Envoy visits capital", "Treaty signed"),
        ("Team wins final", "Runner sets record", "Cup match ends level", "Coach names squad"),
        ("Shares surge", "Bank posts earnings", "Retail sales rise", "Factory orders decline"),
        ("Probe orbits Mars", "New chip unveiled", "Telescope detects star", "Software updated"),
    )
    start = date.fromisoformat(cutoff)
    previous = (start - timedelta(days=1)).isoformat()
    rows = [
        (text, label, previous if i < 2 else cutoff)
        for label, articles in enumerate(topics)
        for i, text in enumerate(articles)
    ]
    frame = pd.DataFrame(rows, columns=["text", "label", "date"])
    manifest = {
        "source_kind": "smoke_fixture",
        "dataset": "synthetic-smoke",
        "raw_sha256": _sha256(rows),
        "view_sha256": view_sha256(frame),
    }
    return HuffPost(frame, manifest, tuple(f"fixture:{i}" for i in range(len(frame))))


def load_external(cfg: DictConfig, smoke: bool, ag_manifest_sha256: str) -> ExternalViews:
    """Read pinned bytes offline. A checksum or provenance error always terminates the run."""
    opts = cfg.robustness.slices
    audit = Path(opts.leakage_dir)
    report, flags = audit / "leakage.json", audit / "flagged_huffpost_ids.csv"
    if smoke and not cache_path(cfg).exists():
        return build_external(
            _fixture(opts.cutoff), frozenset(), cutoff=opts.cutoff, seed=opts.seed, smoke=True
        )
    data = load_huffpost(cfg, offline=True)
    if smoke and not (report.exists() and flags.exists()):
        return build_external(
            _fixture(opts.cutoff), frozenset(), cutoff=opts.cutoff, seed=opts.seed, smoke=True
        )
    primary = cfg.robustness.leakage.primary
    excluded = load_exclusions(data, audit, ag_manifest_sha256=ag_manifest_sha256, primary=primary)
    result = build_external(data, excluded, cutoff=opts.cutoff, seed=opts.seed, smoke=smoke)
    result.metadata.update(
        leakage_sha256=digest(report),
        flagged_ids_sha256=digest(flags),
        ag_manifest_sha256=ag_manifest_sha256,
        primary=primary,
    )
    return result
