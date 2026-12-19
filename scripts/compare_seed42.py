"""Print seed-42 test macro-F1 changes from the original and expanded full runs."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from src.utils.config import RESULT_MODELS, ROOT


def _scores(path: Path, *, expanded: bool) -> dict[str, float]:
    """The original single-run CSV can predate both the seed and profile columns."""
    scores: dict[str, float] = {}
    seen: set[tuple[str, int]] = set()
    required = {"model", "macro_f1"}
    if expanded:
        required.update(("seed", "profile"))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected columns {sorted(required)} in {path}")
        for row in reader:
            name = row["model"]
            if name not in RESULT_MODELS:
                raise ValueError(f"Unknown model {name!r} in {path}")
            if row.get("profile", "full") != "full" or row.get("backend") == "mock":
                raise ValueError(f"Expected full-profile measurements in {path}")
            status = row.get("status", "measured")
            raw_seed = row.get("seed", "42")
            if not raw_seed and status != "not run":
                raise ValueError(f"Missing seed for {name} in {path}")
            seed = int(raw_seed or "42")
            if not 0 <= seed < 2**32 or (not expanded and seed != 42):
                raise ValueError(f"Unexpected seed {seed} for {name} in {path}")
            if (name, seed) in seen:
                raise ValueError(f"Duplicate {name} seed {seed} in {path}")
            seen.add((name, seed))
            if status == "not run":
                continue
            value = float(row["macro_f1"] or "nan")
            if status != "measured" or not 0 <= value <= 1:
                raise ValueError(f"Invalid test macro-F1 for {name} in {path}")
            if seed == 42:
                scores[name] = value
    if not scores:
        raise ValueError(f"No seed 42 measurements in {path}")
    return scores


def compare(root: Path, reference: Path) -> str:
    """Read only individual test scores. Compute differences before rounding."""
    new = _scores(root / "per_seed.csv", expanded=True)
    old = _scores(reference, expanded=False)
    lines = [
        "Seed 42 test macro-F1 (delta = expanded minus original)",
        f"{'Model':<14} {'Original':>12} {'Expanded':>12} {'Delta':>12}",
    ]
    for name in RESULT_MODELS:
        original = f"{old[name]:.6f}" if name in old else "not run"
        expanded = f"{new[name]:.6f}" if name in new else "not run"
        delta = f"{new[name] - old[name]:+.6f}" if name in old and name in new else "-"
        lines.append(f"{name:<14} {original:>12} {expanded:>12} {delta:>12}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Expanded root containing per_seed.csv")
    parser.add_argument(
        "--reference",
        type=Path,
        default=ROOT / "runs/full/results.csv",
        help="Original results.csv",
    )
    args = parser.parse_args()
    try:
        sys.stdout.write(compare(args.root, args.reference) + "\n")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
