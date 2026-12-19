"""Build an eight-classifier comparison from an expanded run's saved predictions."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from omegaconf import DictConfig

from scripts.report import write_multiseed
from src.evaluation.multiseed import summarize
from src.evaluation.pareto import chart_data, read_rows
from src.evaluation.robustness import _discover
from src.evaluation.robustness_report import Results, latest
from src.training.multiseed import Frames, _manifest, fixed_splits, suite_config
from src.utils.config import (
    FITTED_MODELS,
    NEURAL_MODELS,
    ROOT,
    digest,
    read_json,
    save_json,
)

KIND = "combined-fitted-model-comparison"


def load_suite(root: Path, smoke: bool) -> tuple[DictConfig, Frames, dict[str, Any]]:
    """Reject mismatched profiles, changed inputs and unrelated output directories."""
    if root.resolve().is_relative_to(ROOT / "runs" / "full"):
        raise ValueError("The original full run cannot be an expanded output")
    suite = root / "neural"
    path = suite / "manifest.json"
    source = read_json(path)
    if source.get("smoke") is not smoke or source.get("model") != "neural":
        raise ValueError("Expected a neural suite with the requested profile")
    existing = root / "manifest.json"
    if existing.is_file() and read_json(existing).get("kind") != KIND:
        raise ValueError("Refusing to replace an unrelated manifest")
    cfg = suite_config(smoke, [f"output={suite.as_posix()}"])
    frames = fixed_splits(cfg, smoke)
    expected = _manifest(cfg, frames, "neural", smoke)
    # Training config hashes include the output path. Permit equivalent absolute
    # and relative paths but check the data, ordered rows and seed plan exactly.
    if any(source.get(k) != v for k, v in expected.items() if k != "config_sha256"):
        raise ValueError("Neural suite data, ordered views, seeds or bootstrap plan differ")
    return cfg, frames, source


def _saved(root: Path, smoke: bool, manifest: dict[str, Any]) -> Results | None:
    """Reuse a completed evaluation only when every fitted bundle still matches."""
    report = latest(root, "smoke" if smoke else "full")
    if not isinstance(report, Results):
        return None
    data = report.manifest
    if data["ag_news"].get("test_view_sha256") != manifest["splits"]["test"]["view_sha256"]:
        return None
    if (
        set(report.models) == set(FITTED_MODELS)
        and _identities(data["bundles"]) == manifest["classifiers"]
    ):
        return report
    return None


def _identities(bundles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = ("model", "seed", "version", "training_run", "calibration_sha256", "config_sha256")
    return [{k: item[k] for k in fields} for item in bundles]


def verified_robustness(root: Path, smoke: bool) -> bool:
    return _saved(root, smoke, read_json(root / "manifest.json")) is not None


def combine(root: Path, smoke: bool = False) -> None:
    """Check all seed references and stage new reports before replacing derived files."""
    cfg, frames, source = load_suite(root, smoke)
    suite = root / "neural"
    cfg.robustness.model_root = (suite / "seed-42").as_posix()
    cfg.robustness.multiseed_root = suite.as_posix()
    runs: dict[str, dict[int, Path]] = {}
    bundles = []
    for name in FITTED_MODELS:
        by_seed, skipped = _discover(cfg, name, smoke)
        expected = source["seeds"] if name in NEURAL_MODELS else [source["split_seed"]]
        if sorted(by_seed) != sorted(expected) or skipped:
            raise ValueError(f"Missing or unexpected calibrated runs for {name}: {skipped}")
        runs[name] = {}
        for seed, bundle in sorted(by_seed.items()):
            folder = suite / f"seed-{seed}" / "models" / name
            if bundle.weights.parent != folder or bundle.fixed_view != smoke:
                raise ValueError(f"Wrong source for {name} seed {seed}")
            bundles.append(bundle.metadata)
            runs[name][seed] = folder
    manifest = {
        **{k: v for k, v in source.items() if k not in ("config_sha256", "model")},
        "kind": KIND,
        "source_suite": suite.as_posix(),
        "source_manifest_sha256": digest(suite / "manifest.json"),
        "models": list(runs),
        "classifiers": _identities(bundles),
    }
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        cfg.output = stage.as_posix()
        summarize(cfg, frames, runs)
        points = chart_data(read_rows(stage / "results.csv"), "smoke" if smoke else "full")
        if {p.model for p in points} != set(FITTED_MODELS):
            raise ValueError("Incomplete Pareto measurements. Check saved CPU timing metadata.")
        save_json(stage / "manifest.json", manifest)
        write_multiseed(stage, manifest, saved=_saved(root, smoke, manifest))
        for filename in (
            "per_seed.csv",
            "results.csv",
            "report.html",
            "MODEL_CARD.md",
            "manifest.json",
        ):
            (stage / filename).replace(root / filename)
    logging.info("Combined %d fitted runs in %s", len(bundles), root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Expanded root containing neural/manifest.json")
    parser.add_argument("--smoke", action="store_true", help="Require the fixed smoke subset")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    combine(args.root, args.smoke)


if __name__ == "__main__":
    main()
