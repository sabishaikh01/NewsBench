"""Compare measured model runs within one profile and one CPU timing protocol."""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.config import LLM_VARIANTS, ONCE_MODELS, RESULT_MODELS, read_json

Row = dict[str, str]
LATENCY_METHOD = "cpu-first-test-article-v1"
TIMING = ("latency_method", "bench_runs", "warmup_runs")
METHOD = (
    "CPU time includes preprocessing and inference on the first test article. The chart "
    "requires 3 warm-ups followed by 100 repetitions. Repeated runs show the mean of their "
    "median times and mean test macro-F1 ± one sample standard deviation across seeds."
)
INTERPRETATION = (
    "A model is on the Pareto frontier when no other plotted model improves at least one "
    "of test macro-F1, CPU latency or total parameter count without worsening another. "
    "The comparison uses point estimates. Timings depend on hardware, software and article "
    "length. Parameter counts exclude vocabulary storage and runtime memory. AG News is "
    "a single historical dataset, so these results cannot establish performance on new "
    "sources. Use validation scores for model selection."
)


def profile_of(config: Mapping[str, Any]) -> str:
    """Smoke forces a mock LLM even when the seed suite reads the full data manifest."""
    if config.get("llm", {}).get("backend") == "mock":
        return "smoke"
    data = config.get("data", {})
    limits = [data.get(f"{split}_limit") for split in ("train", "val", "test")]
    if any(limits):
        return "subset"
    return "full" if limits == [0, 0, 0] else "unknown"


def timing_metadata(folder: Path, stats: Mapping[str, Any], profile: str) -> dict[str, Any]:
    """Use the saved training configuration, never the evaluator's current bench_runs."""
    path = folder / "config.json"
    saved = read_json(path) if path.is_file() else {}
    if saved and profile_of(saved) != profile:
        raise ValueError(f"Profile mismatch for {folder.name}")
    if any(key in stats for key in TIMING):
        return {key: stats.get(key) for key in TIMING}
    # The original five pipelines already used this procedure but only recorded the
    # repetition count in config.json. Legacy LLM timing used a prebuilt validation prompt.
    if (
        folder.name in {"baseline", "cnn", "bert", "lora", "student"}
        and stats.get("dataset")
        and stats.get("p95_ms") is not None
        and (count := saved.get("eval", {}).get("bench_runs"))
    ):
        return {"latency_method": LATENCY_METHOD, "bench_runs": count, "warmup_runs": 3}
    return dict.fromkeys(TIMING)


def complete(rows: list[Row], profile: str) -> list[Row]:
    """Include absent models without entering them in rankings or imputing any metrics."""
    seen: set[str] = set()
    result = []
    for row in rows:
        name = row["model"]
        if row.get("profile", profile) != profile:
            raise ValueError("Cannot combine different run profiles in one report")
        if name not in RESULT_MODELS or name in seen:
            raise ValueError(f"Unknown or duplicate result for {name}")
        seen.add(name)
        status = "mock" if row.get("backend") == "mock" else row.get("status", "measured")
        result.append({**row, "profile": profile, "status": status})
    result.extend(
        {"model": name, "profile": profile, "status": "not run"}
        for name in RESULT_MODELS
        if name not in seen
    )
    return result


def read_rows(path: Path) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_results(path: Path, rows: list[Row], profile: str) -> None:
    """Preserve measured CSV fields verbatim, including counts and unrounded scores."""
    records = complete(rows, profile)
    keys = dict.fromkeys(key for row in records for key in row)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(keys), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


@dataclass(frozen=True)
class Point:
    model: str
    profile: str
    f1: float
    latency: float
    params: int
    runs: int
    std: float | None

    def dominates(self, other: Point) -> bool:
        """Maximize F1, minimize latency and parameters. Exact ties remain peers."""
        return (
            self.f1 >= other.f1
            and self.latency <= other.latency
            and self.params <= other.params
            and (self.f1 > other.f1 or self.latency < other.latency or self.params < other.params)
        )


def _number(row: Row, key: str) -> float:
    try:
        return float(row.get(key, ""))
    except (ValueError, TypeError):
        return math.nan


def chart_data(rows: list[Row], profile: str) -> list[Point]:
    """Require complete, comparable measurements. Never infer an absent uncertainty."""
    points = []
    for row in complete(rows, profile):
        name = row["model"]
        if (
            row["status"] != "measured"
            or profile == "unknown"
            or row.get("latency_method") != LATENCY_METHOD
            or _number(row, "bench_runs") != 100
            or _number(row, "warmup_runs") != 3
            or (name in LLM_VARIANTS and row.get("backend") != "local")
        ):
            continue
        multi = "macro_f1_mean" in row
        f1 = _number(row, "macro_f1_mean" if multi else "macro_f1")
        latency, params = _number(row, "latency_ms"), _number(row, "params")
        runs = _number(row, "n_runs") if multi else 1.0
        if (
            not 0 <= f1 <= 1
            or not 0 < latency < math.inf
            or not params.is_integer()
            or params <= 0
            or not runs.is_integer()
            or runs < 1
            or (name in ONCE_MODELS and runs != 1)
        ):
            continue
        std = _number(row, "macro_f1_std") if runs > 1 else None
        if std is not None and not 0 <= std <= 1:
            continue
        points.append(Point(name, profile, f1, latency, int(params), int(runs), std))
    return points


def frontier(points: list[Point]) -> set[str]:
    return {p.model for p in points if not any(q.dominates(p) for q in points)}


HEADINGS = ("Model", "Profile", "Test macro-F1", "CPU (ms)", "Parameters", "Runs", "Pareto")


def table_rows(rows: list[Row], points: list[Point]) -> list[list[str]]:
    """Use the same exact point set for HTML and Markdown, explaining exclusions."""
    by_name = {p.model: p for p in points}
    leaders = frontier(points)
    cells = []
    for row in rows:
        name = row["model"]
        point = by_name.get(name)
        if point is None:
            reason = {
                "not run": "not run",
                "mock": "mock only",
            }.get(row["status"], "no comparable timing or size")
            cells.append([name, row["profile"], "—", "—", "—", reason, "—"])
            continue
        score = f"{point.f1:.5f}"
        runs = "single-run" if name in ONCE_MODELS else "1 seed · SD unavailable"
        if point.std is not None:
            score += f" ± {point.std:.5f}"
            runs = f"{point.runs} seeds"
        cells.append(
            [
                name,
                point.profile,
                score,
                f"{point.latency:,.4f}",
                f"{point.params:,}",
                runs,
                "Yes" if name in leaders else "No",
            ]
        )
    return cells


def card_section(rows: list[Row]) -> str:
    """Provide the chart's text equivalent in the model card."""
    profile = rows[0]["profile"]
    points = chart_data(rows, profile)
    cells = table_rows(rows, points)
    return "\n".join(
        [
            "## Pareto comparison",
            "",
            METHOD,
            "",
            "| " + " | ".join(HEADINGS) + " |",
            "|---|---|---:|---:|---:|---|---|",
            *("| " + " | ".join(row) + " |" for row in cells),
            "",
            "### Interpretation",
            "",
            INTERPRETATION,
        ]
    )
