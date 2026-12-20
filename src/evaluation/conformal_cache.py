"""Read-only, hash-checked probability cache for the four full-profile shifted views."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.metrics import Floats, Ints, K
from src.evaluation.robustness_data import _sha256
from src.evaluation.robustness_metrics import macro_f1
from src.evaluation.robustness_report import Results
from src.utils.config import digest, read_json

SHIFTED = ("huffpost_full", "headline", "truncate_16", "typos_0.05")
Record = dict[str, Any]


@dataclass(frozen=True)
class SliceCache:
    folder: Path
    index: Record
    report: Results

    def load(self, name: str, seed: int, key: str, truth: Ints) -> tuple[Floats, Ints]:
        """Verify the expected filename, contents, order and previous slice score."""
        relative = f"{name}/seed-{seed}/{key}.npz"
        path = self.folder / relative
        if digest(path) != self.index["files"].get(relative):
            raise ValueError(f"Probability cache checksum mismatch: {relative}")
        with np.load(path, allow_pickle=False) as a:
            if set(a.files) != {"ids", "labels", "probabilities"}:
                raise ValueError(f"Unexpected slice archive fields: {relative}")
            ids, labels, p = a["ids"], a["labels"], a["probabilities"]
        row = self.report.models[name][key]
        n = row["n"]
        if (
            p.shape != (n, K)
            or labels.shape != (n,)
            or ids.shape != (n,)
            or _sha256(ids.tolist()) != self.index["ids_sha256"][key]
        ):
            raise ValueError(f"Wrong shape or ID order: {relative}")
        if key != "huffpost_full" and not np.array_equal(labels, truth):
            raise ValueError(f"Mismatched AG News labels: {relative}")
        expected = next(r for r in row["per_seed"] if r["seed"] == seed)
        value = macro_f1(labels, p.argmax(axis=1))
        if not math.isclose(value, expected["macro_f1"], rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"Cached predictions differ from robustness: {relative}")
        return p, labels


def find_cache(root: Path, report: Results) -> SliceCache | None:
    """Ignore incomplete replays. A completed but stale cache must fail loudly."""
    path = max(root.glob("conformal-cache-*/cache_manifest.json"), default=None)
    if path is None:
        return None
    index = read_json(path)
    prior = report.manifest
    if (
        index["profile"] != "full"
        or report.profile != "full"
        or index["source_manifest_sha256"] != digest(root / "manifest.json")
        or index["robustness_run"] != prior["mlflow_run"]
        or index["slice_seed"] != prior["slice_seed"]
        or index["clean_tolerance"] != 1e-6
        or index["slices_manifest_sha256"] != digest(Path("runs/phase2-step3/slices_manifest.json"))
    ):
        raise ValueError("Stale or incompatible conformal probability cache")
    ag_ids = _sha256([str(i) for i in range(prior["ag_news"]["rows"])])
    for key in SHIFTED:
        expected_ids = (
            prior["external"]["views"][key]["ids_sha256"] if key == "huffpost_full" else ag_ids
        )
        if index["ids_sha256"][key] != expected_ids:
            raise ValueError(f"Unexpected article IDs for {key}")
    clean = {(item["model"], item["seed"]): item for item in index["clean_checks"]}
    for bundle in prior["bundles"]:
        check = clean[bundle["model"], bundle["seed"]]
        if check["temperature"] != bundle["temperature"] or not math.isclose(
            check["reproduced"], bundle["stored_macro_f1"], rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError("Missing clean reproduction or different calibration")
    return SliceCache(path.parent, index, report)
