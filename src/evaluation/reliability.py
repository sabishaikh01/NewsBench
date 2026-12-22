"""Load verified, text-free reliability summaries for one expanded benchmark."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from src.utils.config import digest, read_json

Record = dict[str, Any]
Sources = dict[str, Record]
STAMP = r"\d{8}-\d{6}(?:-\d{6})?"


def _verify(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(f"Reliability report: {message}")


def _same(value: float, expected: float) -> bool:
    return math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-12)


def _csv(path: Path, rows: list[Record], hashes: Record) -> None:
    """Compare every flat field in source order, including blanks and profile labels."""
    _verify(digest(path) == hashes.get(path.name), f"checksum mismatch in {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        actual = list(csv.DictReader(stream))
    _verify(len(rows) == len(actual), f"row count differs in {path.name}")
    for i, (saved, row) in enumerate(zip(actual, rows, strict=True), 1):
        expected = {
            k: "" if v is None else str(v)
            for k, v in row.items()
            if not isinstance(v, (list, dict))
        }
        _verify(saved == expected, f"CSV and JSON differ in {path.name}, row {i}")


def _check_models(stage: str, data: Record, source: Record) -> None:
    meta = data["manifest"]
    _verify(
        meta["dataset"] == source["dataset"] and meta["splits"] == source["splits"],
        "wrong dataset or split hashes",
    )
    originals = {(c["model"], c["seed"]): c for c in source["classifiers"]}
    selected = {(c["model"], c["seed"]) for c in meta["classifiers"]}
    for c in meta["classifiers"]:
        ref = originals.get((c["model"], c["seed"]))
        _verify(
            ref is not None and all(c.get(k) == v for k, v in ref.items()),
            "model identity mismatch",
        )
    seen = set()
    for r in data["results"]:
        _verify(r.get("profile") == "full", "mixed profile in reliability results")
        identity = (r["model"], r["method"], r.get("calibration"), r["evaluation"])
        _verify(identity not in seen, "duplicate model measurement")
        seen.add(identity)
        seeds = r["per_seed"]
        _verify(
            len(seeds) == r["n_runs"] > 0
            and all((r["model"], s["seed"]) in selected for s in seeds)
            and [s["seed"] for s in seeds]
            == sorted(seed for model, seed in originals if model == r["model"]),
            "unexpected seeds",
        )
        fields = (
            ("coverage", "review_rate")
            if stage == "conformal"
            else ("auroc", "error_recall", "fpr95")
        )
        for k in fields:
            values = [s[k] for s in seeds if s.get(k) is not None]
            if len(values) != len(seeds):
                _verify(r.get(k) is None, f"incomplete seed mean for {k}")
            else:
                _verify(0 <= r[k] <= 1 and _same(r[k], mean(values)), f"inconsistent {k} mean")
    for r in data.get("split_study", []):
        _verify(r.get("profile") == "full", "mixed split profile")
        splits = r["per_split"]
        _verify(len(splits) == r["n_splits"] == meta["repeats"], "split count mismatch")
        for k in ("val_check", "test"):
            values = [mean(s[k] for s in split["per_seed"]) for split in splits]
            _verify(
                _same(r[k + "_mean"], mean(values)) and _same(r[k + "_split_std"], stdev(values)),
                f"inconsistent {k} split summary",
            )


def _newest(root: Path, stage: str, source: Record, sha: str) -> Record | None:
    """Ignore incomplete, foreign and smoke runs. Fail closed on corrupted matching data."""
    for folder in sorted(root.glob(f"{stage}-*"), reverse=True):
        if not re.fullmatch(f"{stage}-{STAMP}", folder.name):
            continue
        path = folder / f"{stage}.json"
        sidecar = folder / f"{stage}_manifest.json"
        table = folder / f"{stage}.csv"
        if not all(f.is_file() for f in (path, sidecar, table)):
            continue
        info = read_json(sidecar)
        if info.get("profile") != "full" or info.get("source_manifest_sha256") != sha:
            continue
        files = info.pop("files")
        _verify(digest(path) == files.get(path.name), f"checksum mismatch in {path.name}")
        data = read_json(path)
        _verify(info == data["manifest"], f"conflicting {stage} manifest")
        _check_models(stage, data, source)
        _csv(table, data["results"], files)
        if stage == "conformal":
            splits = folder / "conformal_splits.csv"
            if splits.is_file() and data.get("split_study"):
                _csv(splits, data["split_study"], files)
            else:
                data["split_study"] = []
        return data
    return None


def _check_drift(data: Record) -> None:
    opts = data["manifest"]["settings"]
    for row in data["summary"]:
        draws = [d for d in data["draws"] if d["scenario"] == row["scenario"]]
        _verify(len(draws) == row["draws"] > 0, "drift draw count mismatch")
        for key in ("evidently", "mmd", "classifier"):
            hits = sum(
                d["evidently_count"] >= 3 if key == "evidently" else d[key + "_p"] <= opts["alpha"]
                for d in draws
            )
            _verify(
                hits == row[key + "_hits"] and _same(hits / len(draws), row[key + "_rate"]),
                f"inconsistent {key} detection rate",
            )


def _check_audit(data: Record, source: Record, table: Path) -> None:
    _verify(
        data["dataset_sha256"] == source["dataset"] and data["splits"] == source["splits"],
        "audit dataset or split mismatch",
    )
    _verify(digest(table) == data["files"].get(table.name), "audit CSV checksum mismatch")
    stats = data["summary"]
    counts = [[0] * 4 for _ in range(4)]
    labels = data["classes"]
    _verify(labels == ["World", "Sports", "Business", "Sci/Tech"], "wrong audit class order")
    with table.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            counts[labels.index(row["given_label"])][labels.index(row["suggested_label"])] += 1
    _verify(
        counts == stats["pair_counts"] and sum(map(sum, counts)) == stats["flagged"],
        "inconsistent audit pair counts",
    )
    noise = 0
    for i, r in enumerate(stats["confident_joint"]):
        noise += sum(r) - r[i]
        if sum(r):
            _verify(
                _same(stats["noise_rate_by_class"][labels[i]], 1 - r[i] / sum(r)),
                "inconsistent class noise rate",
            )
    if stats["noise_rate"] is not None:
        _verify(_same(stats["noise_rate"], noise / stats["n"]), "inconsistent overall noise")
    comparison = data.get("diagnostic")
    if comparison:
        a, b = comparison["original"], comparison["without_flagged"]
        _verify(
            a["n_train"] == stats["n"] == source["splits"]["train"]["rows"]
            and a["n_train"] - b["n_train"] == stats["flagged"],
            "diagnostic training size mismatch",
        )
        for score in ("val_macro_f1", "test_macro_f1"):
            _verify(
                _same(b[score] - a[score], comparison["delta"][score]), "diagnostic delta mismatch"
            )


def _linked(root: Path, stage: str, pin: Record, source: Record) -> Record | None:
    """Legacy standalone experiments need an explicit folder and digest, never a global glob."""
    drift = stage == "drift"
    prefix = "semantic" if drift else "audit"
    _verify(bool(re.fullmatch(f"{prefix}-full-{STAMP}", pin["folder"])), "invalid linked folder")
    folder = root.parent / pin["folder"]
    path = folder / ("drift.json" if drift else "audit_manifest.json")
    table = folder / f"{stage}.csv"
    if not path.is_file() or not table.is_file():
        return None
    _verify(digest(path) == pin["sha256"], f"changed linked {stage} source")
    data = read_json(path)
    meta = data["manifest"] if drift else data
    if meta.get("profile") != "full":
        return None
    if drift:
        _csv(table, data["summary"], meta["files"])
        _check_drift(data)
    else:
        _check_audit(data, source, table)
    return data


def load(root: Path) -> Sources:
    """Return only available full stages associated with this expanded run."""
    path = root / "manifest.json"
    if not path.is_file():
        return {}
    source = read_json(path)
    if source.get("smoke") is not False or source.get("kind") != "combined-fitted-model-comparison":
        return {}
    sha = digest(path)
    result: Sources = {}
    for name in ("conformal", "ood"):
        payload = _newest(root, name, source, sha)
        if payload is not None:
            result[name] = payload
    links = root / "reliability_sources.json"
    if links.is_file():
        pins = read_json(links)
        if pins.get("profile") == "full" and pins.get("source_manifest_sha256") == sha:
            for name in ("drift", "audit"):
                if name in pins:
                    payload = _linked(root, name, pins[name], source)
                    if payload is not None:
                        result[name] = payload
    if "drift" in result:
        drift = result["drift"]["manifest"]
        if "audit" in result:
            audit = result["audit"]
            _verify(
                all(drift[k] == audit[k] for k in ("encoder", "revision", "max_length")),
                "different MiniLM encoders",
            )
        for stage in ("conformal", "ood"):
            if stage in result:
                meta = result[stage]["manifest"]
                if "cache" in meta:
                    _verify(
                        drift["typo_seed"] == meta["cache"]["slice_seed"], "different typo seeds"
                    )
                if "replay" in meta:
                    _verify(
                        drift["shuffle_seed"] == meta["replay"]["shuffle_seed"],
                        "different shuffle seeds",
                    )
    return result
