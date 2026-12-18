"""Load a pinned, evaluation-only HuffPost snapshot without preparing AG News."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.request import urlopen

import pandas as pd
from filelock import FileLock
from omegaconf import DictConfig, OmegaConf

from src.data.pipeline import LABELS
from src.data.text import clean_text
from src.training.records import view_sha256
from src.utils.config import ROOT, config, digest, save_json

LOG = logging.getLogger(__name__)
DATASET = "heegyu/news-category-dataset"
REVISION = "304a05a55bc6abc0446d8fae0d0771716b6a271a"
SHA256 = "2cfc51fa4a82a96ecbe251fa383737aa1dea2e0a517f61dece633fcc25a4a065"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data.json"


@dataclass(frozen=True)
class HuffPost:
    """Ordered evaluation rows and aligned source IDs. Only text is model input."""

    frame: pd.DataFrame
    manifest: dict[str, Any]
    ids: tuple[str, ...]


def _external_path(path: Path, cfg: DictConfig) -> Path:
    """Reject even overridden cache or log paths inside the source dataset."""
    resolved = path.resolve()
    for root in (ROOT / "data", Path(cfg.data.root)):
        if resolved.is_relative_to(root.resolve()):
            raise ValueError("External evaluation must use a directory outside AG News data")
    return resolved


def cache_path(cfg: DictConfig) -> Path:
    root = Path(cfg.robustness.external_root)
    return _external_path(root / "huffpost" / REVISION / "data.json", cfg)


def _snapshot(path: Path, offline: bool) -> None:
    """Verify cache hits and publish new bytes atomically only after checking the pin."""
    if offline and not path.is_file():
        raise FileNotFoundError(f"Offline HuffPost snapshot missing at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=300):
        if path.is_file():
            if digest(path) == SHA256:
                return
            if offline:
                raise ValueError(f"SHA-256 mismatch in cached HuffPost file {path}")
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / "data.json"
            for attempt in range(3):
                try:
                    with urlopen(URL, timeout=60) as response, staged.open("wb") as out:
                        shutil.copyfileobj(response, out)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
            if digest(staged) != SHA256:
                raise ValueError("SHA-256 mismatch in downloaded HuffPost snapshot")
            staged.replace(path)


def _mapping(path: Path) -> tuple[dict[str, str], str]:
    """Hash precisely the mapping bytes that were parsed, with no interpolation."""
    raw = path.read_bytes()
    try:
        spec = OmegaConf.load(io.StringIO(raw.decode("utf-8")))
    except Exception as exc:
        # OmegaConf exposes several underlying YAML parser exceptions.
        raise ValueError(f"Invalid HuffPost mapping YAML in {path}") from exc
    values = OmegaConf.to_container(spec, resolve=False)
    if (
        not isinstance(values, dict)
        or any(
            not isinstance(k, str) or not k.strip() or v not in LABELS for k, v in values.items()
        )
        or set(values.values()) != set(LABELS)
    ):
        raise ValueError(f"Expected a category mapping covering exactly {LABELS}")
    mapping = {str(key): str(value) for key, value in values.items()}
    return mapping, hashlib.sha256(raw).hexdigest()


def _field(row: dict[str, Any], name: str, line: int) -> str:
    value = row.get(name)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"Invalid HuffPost {name} at line {line}")
    return value


def load_huffpost(cfg: DictConfig, *, offline: bool = False) -> HuffPost:
    """Convert source labels once, keeping original order and accounting for every row."""
    mapping, mapping_sha = _mapping(ROOT / cfg.robustness.label_mapping)
    path = cache_path(cfg)
    _snapshot(path, offline)
    rows: list[tuple[str, int, str]] = []
    ids: list[str] = []
    unmapped: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    kept = dict.fromkeys(LABELS, 0)
    empty = dict.fromkeys(LABELS, 0)
    total = 0
    with path.open(encoding="utf-8") as stream:
        for total, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid HuffPost JSON at line {total}") from exc
            if not isinstance(row, dict) or not isinstance(row.get("category"), str):
                raise ValueError(f"Invalid HuffPost category at line {total}")
            category = row["category"]
            if category not in mapping:
                unmapped[category] += 1
                continue
            label = mapping[category]
            headline = _field(row, "headline", total)
            description = _field(row, "short_description", total)
            text = clean_text(f"{headline} {description}")
            if not text:
                empty[label] += 1
                continue
            rows.append((text, LABELS.index(label), _field(row, "date", total)))
            # Source line numbers survive filtering and distinguish repeated articles.
            ids.append(f"huffpost:{SHA256}:{total}")
            kept[label] += 1
            categories[category] += 1

    frame = pd.DataFrame(rows, columns=["text", "label", "date"]).astype({"label": "int64"})
    dropped = unmapped.total() + sum(empty.values())
    if len(frame) + dropped != total:
        raise RuntimeError("HuffPost row counts do not reconcile")
    manifest = {
        "dataset": DATASET,
        "source": URL,
        "attribution": "Rishabh Misra, News Category Dataset (HuffPost)",
        "license": "cc-by-4.0",
        "revision": REVISION,
        "raw_sha256": SHA256,
        "mapping_sha256": mapping_sha,
        "mapping": mapping,
        "normalization_sha256": digest(Path(__file__).with_name("text.py")),
        "view_sha256": view_sha256(frame),
        "total": total,
        "kept": len(frame),
        "dropped": dropped,
        "kept_by_class": kept,
        "kept_by_category": dict(sorted(categories.items())),
        "empty_by_class": empty,
        "unmapped_by_category": dict(sorted(unmapped.items())),
    }
    return HuffPost(frame, manifest, tuple(ids))


def evaluation_output(cfg: DictConfig, *, offline: bool) -> Path:
    """Keep external evaluation artifacts and tracking outside AG News data."""
    import mlflow

    output = _external_path(Path(cfg.output), cfg)
    output.mkdir(parents=True, exist_ok=True)
    local = f"sqlite:///{(output / 'mlflow.db').as_posix()}"
    uri = cfg.tracking.uri or os.getenv("MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(local if offline else uri or local)
    mlflow.set_experiment(cfg.tracking.experiment)
    return output


def _log_summary(cfg: DictConfig, data: HuffPost, offline: bool) -> Path:
    """Record provenance and counts in a separate run, without logging any articles."""
    import mlflow

    path = evaluation_output(cfg, offline=offline) / "huffpost_manifest.json"
    info = data.manifest
    with mlflow.start_run(run_name="huffpost-loader") as run:
        mlflow.log_params(
            {
                key: info[key]
                for key in (
                    "dataset",
                    "revision",
                    "license",
                    "raw_sha256",
                    "mapping_sha256",
                    "normalization_sha256",
                    "view_sha256",
                )
            }
        )
        metrics = {key: info[key] for key in ("total", "kept", "dropped")}
        for name in ("kept_by_class", "empty_by_class"):
            for label, count in info[name].items():
                metrics[f"{name}.{label.replace('/', '_')}"] = count
        mlflow.log_metrics(metrics)
        save_json(path, {**info, "mlflow_run": run.info.run_id})
        mlflow.log_artifact(str(path))
    return path


def main() -> None:
    """Inspect dataset coverage without invoking a model or the training CLI."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--set", dest="overrides", action="append", default=[], metavar="key=value")
    cli.add_argument(
        "--offline", action="store_true", help="Use verified cached bytes and local MLflow"
    )
    args = cli.parse_args()
    os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = config(False, ["output=runs/huffpost", *args.overrides])
    data = load_huffpost(cfg, offline=args.offline)
    path = _log_summary(cfg, data, args.offline)
    info = data.manifest
    LOG.info("HuffPost kept %d of %d, dropped %d", info["kept"], info["total"], info["dropped"])
    LOG.info("Kept by class %s, empty by class %s", info["kept_by_class"], info["empty_by_class"])
    LOG.info("Excluded source categories and provenance saved to %s", path)


if __name__ == "__main__":
    main()
