"""Check report input selection using isolated, text-free saved output fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.evaluation.reliability import load
from src.utils.config import digest, read_json, save_json


@pytest.fixture
def expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    root = Path("runs/expanded-20261219-204419")
    save_json(
        root / "manifest.json",
        {
            "kind": "combined-fitted-model-comparison",
            "smoke": False,
            "dataset": "a" * 64,
            "splits": {},
            "classifiers": [],
        },
    )
    (root.parent / "last_expanded_path.txt").write_text(root.as_posix(), encoding="utf-8")
    return root


def _save(
    root: Path,
    stage: str,
    stamp: int,
    *,
    profile: str = "full",
    wrong_root: bool = False,
    mixed: bool = False,
) -> Path:
    """Write consistent file checksums even when the requested profile is deliberately wrong."""
    folder = root / f"{stage}-20261220-120000-{stamp:06d}"
    source = root / "manifest.json"
    meta = {
        "profile": profile,
        "source_manifest_sha256": "b" * 64 if wrong_root else digest(source),
        "dataset": read_json(source)["dataset"],
        "splits": {},
        "classifiers": [],
        "mlflow_run": f"run-{stamp}",
    }
    results = [{"profile": "smoke"}] if mixed else []
    payload = folder / f"{stage}.json"
    save_json(payload, {"manifest": meta, "results": results})
    table = folder / f"{stage}.csv"
    table.write_text("profile\n" + ("smoke\n" if mixed else ""), encoding="utf-8")
    save_json(
        folder / f"{stage}_manifest.json",
        {**meta, "files": {item.name: digest(item) for item in (table, payload)}},
    )
    return folder


def test_missing_full_results_and_unlinked_siblings_are_ignored(expanded: Path) -> None:
    assert load(expanded) == {}
    _save(expanded, "conformal", 1, profile="smoke")
    _save(expanded, "ood", 2, wrong_root=True)
    save_json(
        expanded.parent / "semantic-full-20261221-175959-491661/drift.json",
        {"manifest": {"profile": "full"}},
    )
    save_json(
        expanded.parent / "audit-full-20261221-180910-071516/audit_manifest.json",
        {"profile": "full", "dataset_sha256": read_json(expanded / "manifest.json")["dataset"]},
    )
    assert load(expanded) == {}


def test_smoke_root_never_attaches_full_measurements(expanded: Path) -> None:
    source = expanded / "manifest.json"
    save_json(source, {**read_json(source), "smoke": True})
    _save(expanded, "conformal", 1)
    _save(expanded, "ood", 1)
    assert load(expanded) == {}


@pytest.mark.parametrize("stage", ["conformal", "ood"])
def test_newest_matching_full_output_wins(expanded: Path, stage: str) -> None:
    _save(expanded, stage, 1)
    _save(expanded, stage, 2)
    _save(expanded, stage, 3, profile="smoke")
    _save(expanded, stage, 4, wrong_root=True)
    result = load(expanded)
    assert set(result) == {stage}
    assert result[stage]["manifest"]["mlflow_run"] == "run-2"


@pytest.mark.parametrize("suffix", ["csv", "json"])
def test_modified_file_is_rejected_even_with_valid_syntax(expanded: Path, suffix: str) -> None:
    _save(expanded, "conformal", 1)
    folder = _save(expanded, "conformal", 2)
    path = folder / f"conformal.{suffix}"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        load(expanded)


@pytest.mark.parametrize("stage", ["conformal", "ood"])
def test_full_manifest_with_smoke_rows_is_rejected(expanded: Path, stage: str) -> None:
    _save(expanded, stage, 1, mixed=True)
    with pytest.raises(ValueError):
        load(expanded)


def test_drift_pin_binds_both_experiment_and_expanded_run(expanded: Path) -> None:
    folder = expanded.parent / "semantic-full-20261221-175959-491661"
    folder.mkdir()
    table, result = folder / "drift.csv", folder / "drift.json"
    table.write_text("scenario,draws\n", encoding="utf-8")
    data = {
        "manifest": {
            "profile": "full",
            "settings": {"alpha": 0.05},
            "files": {table.name: digest(table)},
        },
        "summary": [],
        "draws": [],
    }
    save_json(result, data)
    pin = expanded / "reliability_sources.json"
    links = {
        "profile": "full",
        "source_manifest_sha256": digest(expanded / "manifest.json"),
        "drift": {"folder": folder.name, "sha256": digest(result)},
    }
    save_json(pin, {**links, "source_manifest_sha256": "c" * 64})
    assert load(expanded) == {}
    save_json(pin, links)
    assert load(expanded) == {"drift": data}
    result.write_bytes(result.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        load(expanded)
