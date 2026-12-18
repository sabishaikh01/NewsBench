"""Verified, class-balanced publication periods for the mapped HuffPost articles."""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from src.data.external import HuffPost
from src.data.pipeline import LABELS
from src.evaluation.leakage import FLAG_FIELDS, SPLITS
from src.utils.config import read_json


@dataclass(frozen=True)
class Periods:
    """Source availability, selected counts and a separate evaluation frame."""

    counts: pd.DataFrame
    rows: pd.DataFrame


def load_exclusions(
    data: HuffPost, folder: Path, *, ag_manifest_sha256: str, primary: float
) -> frozenset[str]:
    """Verify the Step 2 audit before taking the union of its primary exclusions."""
    audit = read_json(folder / "leakage.json")
    expected = {
        key: data.manifest[key]
        for key in ("dataset", "revision", "raw_sha256", "mapping_sha256", "view_sha256")
    }
    expected.update(
        ag_manifest_sha256=ag_manifest_sha256,
        mapped_huffpost_rows=len(data.ids),
        primary=primary,
    )
    for key, value in expected.items():
        if audit.get(key) != value:
            raise ValueError(f"Leakage audit mismatch for {key}")

    path = folder / "flagged_huffpost_ids.csv"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != audit["files"].get(path.name):
        raise ValueError("Flagged HuffPost IDs SHA-256 mismatch")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    if reader.fieldnames != FLAG_FIELDS:
        raise ValueError("Invalid leakage flag columns")
    known = set(data.ids)
    excluded: set[str] = set()
    for row in reader:
        source = row["huffpost_id"]
        if source not in known or row["split"] not in SPLITS:
            raise ValueError("Unknown HuffPost ID or reference split in leakage flags")
        if row["primary"] not in ("True", "False") or row["sensitivity"] != "True":
            raise ValueError("Invalid boolean in leakage flags")
        if row["primary"] == "True":
            excluded.add(source)

    totals = [
        row["overlap"]
        for row in audit["counts"]
        if row["split"] == "union" and row["rule"] == "primary" and row["huffpost_class"] == "All"
    ]
    if totals != [len(excluded)]:
        raise ValueError("Primary exclusion count differs from the leakage audit")
    return frozenset(excluded)


def _iso(value: str) -> str:
    """Require calendar dates so chronological comparisons use canonical strings."""
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError(f"Expected a YYYY-MM-DD date, got {value!r}")
    return value


def balanced_periods(
    data: HuffPost, excluded: frozenset[str], *, cutoff: str, seed: int
) -> Periods:
    """Downsample without replacement to each cohort and period's rarest class."""
    ids = set(data.ids)
    if len(ids) != len(data.ids) or len(ids) != len(data.frame) or not excluded <= ids:
        raise ValueError("Expected unique, aligned HuffPost IDs and known exclusions")
    if not data.frame["label"].isin(range(len(LABELS))).all():
        raise ValueError("Invalid HuffPost label")
    cutoff = _iso(cutoff)
    # Stable per-ID priorities preserve a common ranking across cohorts and input orders.
    ranks = [hashlib.sha256(f"{seed}:{key}".encode()).digest() for key in data.ids]
    frame = data.frame.assign(huffpost_id=data.ids, rank=ranks).sort_values(["rank", "huffpost_id"])
    earlier = frame["date"].map(_iso) < cutoff
    counts = []
    selections = []
    for cohort, blocked in (("full", frozenset()), ("deduplicated", excluded)):
        eligible = ~frame["huffpost_id"].isin(blocked)
        for period, mask in (("earlier", earlier), ("later", ~earlier)):
            candidates = frame.loc[eligible & mask]
            sizes = candidates["label"].value_counts().reindex(range(len(LABELS)), fill_value=0)
            limit = int(sizes.min())
            if limit == 0:
                raise ValueError(f"Missing class in {cohort} {period} period at {cutoff}")
            for label, name in enumerate(LABELS):
                counts.append((cohort, period, name, int(sizes[label]), limit))
            chosen = candidates.groupby("label", sort=False).head(limit)
            selections.append(chosen.assign(cohort=cohort, period=period))

    return Periods(
        counts=pd.DataFrame(counts, columns=["cohort", "period", "label", "available", "selected"]),
        rows=pd.concat(selections, ignore_index=True)[
            ["cohort", "period", "huffpost_id", "date", "text", "label"]
        ],
    )
