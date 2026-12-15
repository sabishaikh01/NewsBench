"""Download, verify and split a pinned AG News snapshot without test contamination."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.request import urlopen

import pandas as pd
from datasets import Dataset
from filelock import FileLock
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split

from src.data.text import clean_text

LOG = logging.getLogger(__name__)
LABELS = ("World", "Sports", "Business", "Sci/Tech")
DATASET = "fancyzhx/ag_news"
REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"
SHA256 = {
    "train": "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee",
    "test": "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
}
SPLITS = ("train", "val", "test")


def augment(text: str, rng: random.Random) -> str:
    """Drop at most one English article, preserving numbers, negation and proper names."""
    words = text.split()
    candidates = [i for i, word in enumerate(words) if word in {"a", "an", "the"}]
    if len(words) < 6 or not candidates:
        return text
    del words[rng.choice(candidates)]
    return " ".join(words)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fetch(name: str, target: Path, tmp: Path) -> None:
    """Publish only complete files whose bytes match the pinned Hub LFS hash."""
    expected = SHA256[name]
    if target.is_file() and _digest(target) == expected:
        return
    url = (
        f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/"
        f"data/{name}-00000-of-00001.parquet"
    )
    staged = tmp / f"raw-{name}.parquet"
    cached = Path("data/raw") / target.name
    if cached.is_file() and _digest(cached) == expected:
        shutil.copyfile(cached, staged)
    else:
        for attempt in range(3):
            try:
                LOG.info("Fetching %s/%s at %s", DATASET, name, REVISION)
                with urlopen(url, timeout=60) as response, staged.open("wb") as output:
                    shutil.copyfileobj(response, output)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    if _digest(staged) != expected:
        raise ValueError(f"SHA-256 mismatch downloading {name} from {DATASET}")
    staged.replace(target)


def _inputs(cfg: DictConfig) -> dict[str, Any]:
    limits = {name: int(cfg.data[f"{name}_limit"]) for name in SPLITS}
    if any(limit != 0 and limit < len(LABELS) for limit in limits.values()):
        raise ValueError("Each partition limit must be 0 (all data) or at least 4")
    fraction = float(cfg.data.val_fraction)
    if not 0 < fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1, exclusive")
    return {
        "dataset": DATASET,
        "revision": REVISION,
        "raw_sha256": SHA256,
        "pipeline_sha256": hashlib.sha256(
            Path(__file__).read_text(encoding="utf-8").encode()
        ).hexdigest(),
        "normalization_sha256": hashlib.sha256(
            Path(__file__).with_name("text.py").read_text(encoding="utf-8").encode()
        ).hexdigest(),
        "seed": int(cfg.seed),
        "val_fraction": fraction,
        "limits": limits,
        "classes": list(LABELS),
    }


def _validate(frame: pd.DataFrame, name: str) -> None:
    if list(frame.columns) != ["text", "label"] or frame.isna().any().any():
        raise ValueError(f"{name} must have non-null text and label columns")
    if not pd.api.types.is_integer_dtype(frame["label"]) or set(frame["label"]) != set(range(4)):
        raise ValueError(f"{name} must contain exactly the four integer classes 0..3")
    if not frame["text"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError(f"{name} contains an invalid news item")


def _read_raw(path: Path) -> pd.DataFrame:
    dataset = Dataset.from_parquet(str(path), keep_in_memory=True)
    frame = dataset.to_pandas()[["text", "label"]]
    _validate(frame, path.stem)
    frame["text"] = frame["text"].map(clean_text)
    if frame["text"].eq("").any():
        raise ValueError(f"Empty news item after cleaning {path.name}")
    frame["key"] = frame["text"].str.casefold()
    return frame


def _check_disjoint(frames: dict[str, pd.DataFrame]) -> None:
    seen: set[str] = set()
    for name, frame in frames.items():
        _validate(frame, name)
        keys = set(frame["text"].str.casefold())
        if len(keys) != len(frame) or seen.intersection(keys):
            raise ValueError(f"Duplicate or overlapping normalized text in {name}")
        seen.update(keys)


def _split(
    train: pd.DataFrame, test: pd.DataFrame, inputs: dict[str, Any]
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Give the official test set priority and drop ambiguous training examples."""
    overlap = train["key"].isin(test["key"])
    train = train.loc[~overlap]
    conflict = train.groupby("key")["label"].transform("nunique") > 1
    train = train.loc[~conflict]
    duplicates = train.duplicated("key")
    train = train.loc[~duplicates]
    removed = {
        "train_test_overlap": int(overlap.sum()),
        "conflicting_train_rows": int(conflict.sum()),
        "duplicate_train_rows": int(duplicates.sum()),
    }
    train, val = train_test_split(
        train,
        test_size=inputs["val_fraction"],
        stratify=train["label"],
        random_state=inputs["seed"],
    )
    result: dict[str, pd.DataFrame] = {}
    for name, frame in zip(SPLITS, (train, val, test), strict=True):
        limit = inputs["limits"][name]
        if limit and limit < len(frame):
            frame, _ = train_test_split(
                frame, train_size=limit, stratify=frame["label"], random_state=inputs["seed"]
            )
        result[name] = frame[["text", "label"]].reset_index(drop=True)
    _check_disjoint(result)
    return result, removed


def _valid_cache(folder: Path, inputs: dict[str, Any]) -> bool:
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        return manifest["inputs"] == inputs and all(
            _digest(folder / f"{name}.parquet") == manifest["splits"][name]["sha256"]
            for name in SPLITS
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


def prepare(cfg: DictConfig) -> None:
    """Create an immutable-source cache and a versioned set of processed splits."""
    inputs = _inputs(cfg)
    root = Path(cfg.data.root)
    raw, processed = root / "raw", root / "processed"
    raw.mkdir(exist_ok=True, parents=True)
    processed.mkdir(exist_ok=True, parents=True)
    with FileLock(root / ".prepare.lock", timeout=600), TemporaryDirectory(dir=root) as temp:
        tmp = Path(temp)
        for name in SHA256:
            _fetch(name, raw / f"{name}.parquet", tmp)
        if _valid_cache(processed, inputs):
            LOG.info("Using verified dataset in %s", processed)
            return
        frames, removed = _split(
            _read_raw(raw / "train.parquet"), _read_raw(raw / "test.parquet"), inputs
        )
        metadata = {}
        for name, frame in frames.items():
            path = tmp / f"{name}.parquet"
            frame.to_parquet(path, engine="pyarrow", index=False)
            metadata[name] = {
                "sha256": _digest(path),
                "rows": len(frame),
                "counts": {
                    label: int((frame["label"] == i).sum()) for i, label in enumerate(LABELS)
                },
            }
        version = hashlib.sha256(
            json.dumps([inputs, metadata], sort_keys=True).encode()
        ).hexdigest()
        manifest = {"version": version, "inputs": inputs, "removed": removed, "splits": metadata}
        staged = tmp / "manifest.json"
        staged.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        for name in SPLITS:
            (tmp / f"{name}.parquet").replace(processed / f"{name}.parquet")
        staged.replace(processed / "manifest.json")
        LOG.info("Published data %s in %s, filtered %s", version[:12], processed, removed)


def load_splits(cfg: DictConfig) -> dict[str, pd.DataFrame]:
    """Require the matching processed configuration and verify digests before reading."""
    root = Path(cfg.data.root)
    processed = root / "processed"
    with FileLock(root / ".prepare.lock", timeout=600):
        if not _valid_cache(processed, _inputs(cfg)):
            raise ValueError(
                f"Missing, stale or corrupt dataset at {processed}. Run prepare first."
            )
        frames = {name: pd.read_parquet(processed / f"{name}.parquet") for name in SPLITS}
    _check_disjoint(frames)
    return frames
