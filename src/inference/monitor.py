"""Offline drift monitoring. Only numeric descriptors enter the report."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from omegaconf import DictConfig

from src.data.text import clean_text

if TYPE_CHECKING:
    from evidently.core.report import Snapshot

logger = logging.getLogger(__name__)


def _features(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Compute bounded-cost, label-free descriptors without retaining any article text."""
    if "text" not in frame.columns or frame.empty:
        raise ValueError("Drift input requires a nonempty 'text' column")
    articles = frame["text"]
    if not articles.map(lambda text: isinstance(text, str) and bool(text.strip())).all():
        raise ValueError("Drift input contains missing or blank text")
    if len(articles) > 10_000:
        articles = articles.sample(n=10_000, random_state=seed)
    rows = []
    for article in articles:
        text = article.strip()
        words = text.casefold().split()
        rows.append(
            {
                "characters": len(text),
                "words": len(words),
                "unique_word_fraction": len(set(words)) / len(words),
                "digit_fraction": sum(c.isdigit() for c in text) / len(text),
                "uppercase_fraction": sum(c.isupper() for c in text) / len(text),
            }
        )
    return pd.DataFrame(rows, dtype=float)


def _snapshot(reference: pd.DataFrame, current: pd.DataFrame) -> Snapshot:
    """Share the same five-column Evidently preset across both monitor modes."""
    os.environ.setdefault("DO_NOT_TRACK", "1")
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=list(reference.columns))
    # Five two-sample KS tests with Bonferroni control at a 5% family-wise error rate.
    preset = DataDriftPreset(method="ks", threshold=0.05 / reference.shape[1])
    return Report([preset], include_tests=True).run(
        current_data=Dataset.from_pandas(current, data_definition=definition),
        reference_data=Dataset.from_pandas(reference, data_definition=definition),
    )


def descriptor_test(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, float]:
    """Return KS p-values and Evidently's drifted column count for two _features frames."""
    metrics = _snapshot(reference, current).dict()["metrics"]
    result: dict[str, float] = {}
    for metric in metrics:
        config = metric["config"]
        if config["type"] == "evidently:metric_v2:DriftedColumnsCount":
            result["evidently_count"] = float(metric["value"]["count"])
        elif config["type"] == "evidently:metric_v2:ValueDrift":
            result[f"ks_{config['column']}"] = float(metric["value"])
    if set(result) != {"evidently_count", *(f"ks_{name}" for name in reference.columns)}:
        raise ValueError("Incomplete Evidently descriptor results")
    return result


def monitor(cfg: DictConfig, splits: dict[str, pd.DataFrame]) -> None:
    """Compare incoming text (or the held-out split) with training data using Evidently."""
    source = cfg.monitor.current_csv
    if source:
        incoming = pd.read_csv(source, usecols=["text"], dtype={"text": str}, keep_default_na=False)
        incoming["text"] = incoming["text"].map(clean_text)
    else:
        incoming = splits["test"]
    reference = _features(splits["train"], cfg.seed)
    current = _features(incoming, cfg.seed)
    snapshot = _snapshot(reference, current)
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    snapshot.save_json(str(output / "drift.json"))
    snapshot.save_html(str(output / "drift.html"))
    logger.info(
        "Saved drift report to %s with %d reference and %d incoming samples",
        output,
        len(reference),
        len(current),
    )
