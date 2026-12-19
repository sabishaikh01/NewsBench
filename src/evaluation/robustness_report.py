"""Read a single Step 4 result without running models or consulting other score tables."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.config import RESULT_MODELS, ROOT, digest, read_json

Row = dict[str, Any]
TOPICS = ("World", "Sports", "Business", "Sci/Tech")
COHORTS = ("huffpost_full", "huffpost_deduplicated")
LIMITS = (
    "Headline-only uses the first sentence as an approximation of the headline. "
    "The HuffPost mapping drops most categories to match the four AG News topics. "
    "The time shift covers HuffPost only. HuffPost is the single external source, "
    "so results depend on the mapping, sampling, date cutoff and perturbation choices. "
    "They cannot establish performance on other publishers."
)
START = "<!-- NewsBench robustness start -->"
END = "<!-- NewsBench robustness end -->"


@dataclass(frozen=True)
class Results:
    profile: str
    manifest: Row
    models: dict[str, dict[str, Row]]
    missing: tuple[str, ...]
    leakage: list[Row]
    synthetic: bool

    @property
    def warning(self) -> str:
        profile = (
            "Smoke results only. These small samples check the pipeline."
            if self.profile == "smoke"
            else "Full profile."
        )
        return (
            f"{profile} Every drop uses the clean AG News macro-F1 reproduced in this run "
            "for the same model and seed. The stored score is used only for verification."
        )

    @property
    def external(self) -> Row:
        return dict(self.manifest.get("external", {}))

    @property
    def same_cohorts(self) -> bool:
        views = self.external.get("views", {})
        full, dedup = (views.get(name, {}).get("ids_sha256") for name in COHORTS)
        return bool(full and full == dedup)

    @property
    def overview(self) -> str:
        if not self.models:
            return "No eligible model scores were recorded."
        if not any(key in rows for rows in self.models.values() for key in COHORTS):
            return "No measured HuffPost comparison was recorded."
        parts = []
        for name, title in zip(COHORTS, ("mapped", "de-duplicated"), strict=True):
            sizes = {v[name]["n"] for v in self.models.values() if name in v}
            if len(sizes) == 1:
                parts.append(f"{next(iter(sizes)):,} {title}")
        counts = " and ".join(parts)
        summary = f"HuffPost articles scored per model · {counts}." if counts else ""
        if self.same_cohorts:
            summary += " Both views contain the same article IDs."
        return summary


def audit_counts(external: Row, path: Path) -> list[Row]:
    """Resolve only the Step 2 audit referenced by this particular evaluation."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != external.get("leakage_sha256"):
        raise ValueError(f"Leakage audit SHA-256 mismatch at {path}")
    audit = json.loads(raw)
    for key in ("raw_sha256", "mapping_sha256", "view_sha256", "ag_manifest_sha256", "primary"):
        if key in external and key in audit and external[key] != audit[key]:
            raise ValueError(f"Leakage audit mismatch for {key}")
    if (
        "mapped_huffpost_rows" in audit
        and "mapped" in external
        and audit["mapped_huffpost_rows"] != external["mapped"]
    ):
        raise ValueError("Leakage audit uses a different mapped cohort")
    # Never sum training and validation counts. An article can overlap both.
    return [row for row in audit["counts"] if row["huffpost_class"] == "All"]


def _leakage(external: Row, leakage_path: Path | None) -> list[Row]:
    if not external.get("leakage_sha256"):
        return []
    if leakage_path is None and "leakage_counts" in external:
        return list(external["leakage_counts"])
    path = leakage_path or ROOT / "runs/phase2-step2/leakage.json"
    if not path.is_file() and leakage_path is None:
        return []
    return audit_counts(external, path)


def _number(value: Any, low: float = 0.0) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and low <= value <= 1.0


def _validate(row: Row, key: str) -> None:
    if not _number(row.get("macro_f1")) or type(row.get("n")) is not int or row["n"] <= 0:
        raise ValueError(f"Missing or invalid measurement for {key}")
    if key != "clean":
        if (
            not all(_number(row.get(field), -1) for field in ("drop", "ci_low", "ci_high"))
            or row["ci_low"] > row["ci_high"]
        ):
            raise ValueError(f"Invalid drop or bootstrap interval for {key}")
        method = "independent" if key.startswith("huffpost_") else "paired"
        if row.get("ci_method", method) != method:
            raise ValueError(f"Incorrect bootstrap method for {key}")
    if key.startswith("huffpost_"):
        if not all(_number(row.get("per_class_f1", {}).get(label)) for label in TOPICS):
            raise ValueError("HuffPost per-class F1 is incomplete")
        if not _number(row.get("balanced_macro_f1")) or not 0 < row["balanced_n"] <= row["n"]:
            raise ValueError("Invalid balanced HuffPost result")


def load(root: Path, profile: str, leakage_path: Path | None = None) -> Results | None:
    """Refuse mixed profiles or stale files, even when a directory name looks plausible."""
    path = root / "robustness.json"
    if not path.is_file():
        return None
    payload = read_json(path)
    manifest = payload["manifest"]
    if (
        profile not in ("smoke", "full")
        or profile != manifest.get("profile")
        or any(row.get("profile") != profile for row in payload["results"])
    ):
        raise ValueError("Cannot mix robustness profiles or attach scores to a different profile")
    sidecar = root / "robustness_manifest.json"
    if sidecar.is_file() and read_json(sidecar)["files"][path.name] != digest(path):
        raise ValueError("Robustness JSON SHA-256 mismatch")
    if manifest.get("confidence", 0.95) != 0.95:
        raise ValueError("Expected 95% bootstrap intervals")
    external = manifest.get("external", {})
    synthetic = external.get("source_kind") == "smoke_fixture"
    models: dict[str, dict[str, Row]] = {}
    missing: list[str] = []
    for row in payload["results"]:
        name = row["model"]
        if name not in RESULT_MODELS:
            raise ValueError(f"Unknown robustness model {name}")
        if row["status"] == "not run":
            if name in models:
                raise ValueError(f"Conflicting model status for {name}")
            if name not in missing:
                missing.append(name)
            continue
        if row["status"] != "measured" or name in missing:
            raise ValueError(f"Unexpected model status for {name}")
        key = row["slice"]
        if key.startswith("huffpost_"):
            if (
                external.get("source_kind") == "smoke_fixture"
                or row.get("source") == "smoke_fixture"
            ):
                synthetic = True
                continue
            if external.get("source_kind") != "huffpost" or row.get("source") != "huffpost":
                raise ValueError("HuffPost results require a measured external source")
        elif row.get("source") != "ag_news":
            raise ValueError("Expected measured AG News results")
        _validate(row, key)
        saved = models.setdefault(name, {})
        if key in saved:
            raise ValueError(f"Duplicate robustness result for {name}/{key}")
        saved[key] = row
    for name, group in models.items():
        if "clean" not in group:
            raise ValueError(f"Missing clean reference for {name}")
        clean = group["clean"]
        for key, row in group.items():
            if row.get("seeds") != clean.get("seeds"):
                raise ValueError(f"Different training seeds in {name}/{key}")
            if key != "clean" and not math.isclose(
                clean["macro_f1"] - row["macro_f1"], row["drop"], abs_tol=1e-5
            ):
                raise ValueError(f"Stored drop disagrees with clean reference in {name}/{key}")
    leakage = [] if synthetic else _leakage(external, leakage_path)
    return Results(profile, manifest, models, tuple(missing), leakage, synthetic)


def score(row: Row, field: str = "macro_f1") -> str:
    value = f"{row[field]:.5f}"
    std = row.get(f"{field}_std")
    return value if std is None else f"{value} ± {std:.5f}"


def audit_summary(report: Results) -> str:
    primary = next(
        (r for r in report.leakage if r["split"] == "union" and r["rule"] == "primary"), None
    )
    if primary is None:
        return "Detailed Step 2 leakage counts are unavailable for this run."
    mapped = report.external.get("mapped")
    scope = f" among {mapped:,} mapped articles" if mapped is not None else ""
    return (
        f"Step 2 found {primary['exact']:,} exact and {primary['near']:,} near duplicates"
        f"{scope} across AG News training and validation. "
        f"The primary rule excluded {primary['overlap']:,} distinct articles."
    )


def card_section(report: Results | None) -> str:
    """Keep the card compact. The linked HTML contains every interval and class score."""
    if report is None:
        return ""
    lines = [START, "## Robustness", "", f"**{report.warning}**", ""]
    if report.missing:
        lines.extend(["Models not run · " + ", ".join(report.missing) + ".", ""])
    if report.synthetic:
        lines.extend(["Synthetic smoke fixtures are excluded from the HuffPost comparison.", ""])
    if report.models:
        lines.extend([report.overview, ""])
        if report.leakage:
            lines.extend([audit_summary(report), ""])
        lines.extend(
            [
                f"**{report.profile.capitalize()} profile · Macro-F1**. Parentheses show clean minus slice macro-F1.",
                "",
                "| Model | Clean AG News | First sentence | HuffPost mapped | HuffPost de-duplicated |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, group in report.models.items():
            cells = [name, score(group["clean"])]
            for key in ("headline", *COHORTS):
                row = group.get(key)
                cells.append(f"{score(row)} ({row['drop']:+.5f})" if row else "—")
            lines.append("| " + " | ".join(cells) + " |")
        lines.extend(
            [
                "",
                "[All slices, class scores and 95% bootstrap intervals](report.html#robustness).",
                "",
            ]
        )
    lines.extend(["### Interpretation and limits", "", LIMITS, END])
    return "\n".join(lines)


def update_card(path: Path, report: Results) -> str:
    """Replace only the marked block when updating an existing model card."""
    text = path.read_text("utf-8") if path.exists() else "# NewsBench model card\n"
    section = card_section(report)
    if START not in text:
        return text.rstrip() + "\n\n" + section + "\n"
    head, _, rest = text.partition(START)
    _, found, tail = rest.partition(END)
    if not found:
        raise ValueError("Incomplete robustness section in model card")
    return head + section + tail
