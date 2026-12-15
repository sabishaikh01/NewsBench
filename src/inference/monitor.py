"""Offline drift monitoring. Only numeric descriptors enter the report."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig

from src.data.text import clean_text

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


def monitor(cfg: DictConfig, splits: dict[str, pd.DataFrame]) -> None:
    """Compare incoming text (or the held-out split) with training data using Evidently."""
    os.environ.setdefault("DO_NOT_TRACK", "1")
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    source = cfg.monitor.current_csv
    if source:
        incoming = pd.read_csv(source, usecols=["text"], dtype={"text": str}, keep_default_na=False)
        incoming["text"] = incoming["text"].map(clean_text)
    else:
        incoming = splits["test"]
    reference = _features(splits["train"], cfg.seed)
    current = _features(incoming, cfg.seed)
    definition = DataDefinition(numerical_columns=list(reference.columns))
    # Five two-sample KS tests with Bonferroni control at a 5% family-wise error rate.
    preset = DataDriftPreset(method="ks", threshold=0.05 / reference.shape[1])
    snapshot = Report([preset], include_tests=True).run(
        current_data=Dataset.from_pandas(current, data_definition=definition),
        reference_data=Dataset.from_pandas(reference, data_definition=definition),
    )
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
