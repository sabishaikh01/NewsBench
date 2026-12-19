"""Offline rendering from saved measurements. No model, API or dataset is required."""

from __future__ import annotations

import re
import sys
from html import unescape
from pathlib import Path
from typing import Any

import pytest

from scripts import report
from scripts.report import write_robustness
from src.utils.config import digest, read_json, save_json

LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def _snapshot(root: Path, profile: str = "smoke") -> Path:
    """Keep the Step 2 audit separate, as in an existing Step 4 result folder."""
    audit = root / "audit" / "leakage.json"
    source = dict(
        dataset="local-news",
        revision="fixture",
        raw_sha256="a" * 64,
        mapping_sha256="b" * 64,
        view_sha256="c" * 64,
        ag_manifest_sha256="d" * 64,
        primary=0.8,
    )
    counts = [
        dict(
            split=split,
            huffpost_class="All",
            rule=rule,
            threshold=threshold,
            exact=exact,
            near=near,
            overlap=exact + near,
            remaining=96 - exact - near,
            mapped_rows=96,
            class_size=96,
        )
        for split, exact, near in (("train", 6, 9), ("val", 12, 11), ("union", 18, 20))
        for rule, threshold in (("primary", 0.8), ("sensitivity", 0.6))
    ]
    save_json(
        audit,
        dict(
            **source,
            sensitivity=0.6,
            counts=counts,
            mapped_huffpost_rows=96,
            ag_rows={"train": 90, "val": 60},
            files={"flagged_huffpost_ids.csv": "e" * 64},
        ),
    )
    settings = dict(profile=profile, slice_seed=42, bootstrap_seed=1729, resamples=100)
    external = dict(
        **source,
        source_kind="huffpost",
        leakage_sha256=digest(audit),
        flagged_ids_sha256="e" * 64,
        total=500,
        dropped=404,
        mapped=96,
        kept=96,
        excluded=38,
        cutoff="2018-01-01",
    )
    manifest = dict(
        **settings,
        confidence=0.95,
        cutoff="2018-01-01",
        labels=LABELS,
        external=external,
        ag_news={"rows": 32},
        bundles=[],
        excluded_bundles={},
    )
    measured = dict(
        **settings,
        model="baseline",
        status="measured",
        aggregation="single",
        seeds=[42],
        n_runs=1,
        macro_f1_std=None,
        drop_std=None,
    )
    rows: list[dict[str, Any]] = [
        dict(
            **measured,
            slice="clean",
            source="ag_news",
            n=32,
            macro_f1=0.81,
            drop=0.0,
            ci_low=None,
            ci_high=None,
            ci_method=None,
        ),
        dict(
            **measured,
            slice="headline",
            source="ag_news",
            n=32,
            macro_f1=0.71,
            drop=0.10,
            ci_low=0.03,
            ci_high=0.18,
            ci_method="paired",
        ),
    ]
    for name, n, f1, classes, balanced in [
        ("huffpost_full", 30 if profile == "smoke" else 96, 0.61, [0.51, 0.58, 0.63, 0.72], 0.56),
        (
            "huffpost_deduplicated",
            28 if profile == "smoke" else 58,
            0.64,
            [0.53, 0.60, 0.66, 0.77],
            0.62,
        ),
    ]:
        rows.append(
            dict(
                **measured,
                slice=name,
                source="huffpost",
                n=n,
                macro_f1=f1,
                drop=0.81 - f1,
                ci_low=-0.07,
                ci_high=0.35,
                ci_method="independent",
                balanced_n=24,
                balanced_macro_f1=balanced,
                per_class_f1=dict(zip(LABELS, classes, strict=True)),
            )
        )
    rows.append(
        dict(
            **settings,
            model="llm_zero",
            status="not run",
            slice=None,
            n_runs=0,
            reason="No trained bundle",
            n=None,
            macro_f1=None,
            drop=None,
            ci_low=None,
            ci_high=None,
        )
    )
    save_json(root / "robustness.json", dict(manifest=manifest, results=rows))
    return audit


def _render(root: Path, profile: str, audit: Path) -> tuple[str, str]:
    write_robustness(root, profile, audit)
    html = (root / "report.html").read_text("utf8")
    card = (root / "MODEL_CARD.md").read_text("utf8")
    return html, card


@pytest.mark.parametrize("profile", ["smoke", "full"])
def test_saved_results_and_bound_leakage_counts(tmp_path: Path, profile: str) -> None:
    audit = _snapshot(tmp_path, profile)
    original = digest(tmp_path / "robustness.json")
    html, card = _render(tmp_path, profile, audit)
    assert digest(tmp_path / "robustness.json") == original
    section = html.split('<section id="robustness"', 1)[1].split("</section>", 1)[0]
    captions = re.findall(r"<caption\b[^>]*>(.*?)</caption>", section, re.S)
    assert len(captions) == section.count("<table") > 0
    assert all(profile in text.lower() for text in captions)
    for output in (section, card):
        lowered = output.lower()
        assert ("smoke results only" in lowered) == (profile == "smoke")
        assert "interpretation and limits" in lowered
        assert "llm_zero" in lowered and "not run" in lowered
        assert "huffpost" in lowered
    if profile == "smoke":
        assert section.lower().index("smoke results only") < section.index("<table")
    assert "prefers-color-scheme" in html and "dark" in html
    for token in ("<script src", "http://", "https://", "fetch(", "@import", "@font-face"):
        assert token not in html.lower()
    # Read the text fallback, without depending on color, scripts or tooltips.
    text = unescape(re.sub("<[^>]+>", " ", section)).replace("−", "-")
    for row in read_json(tmp_path / "robustness.json")["results"]:
        if row["status"] == "not run":
            continue
        assert f"{row['macro_f1']:.5f}" in text
        if row["slice"] != "clean":
            for field in ("drop", "ci_low", "ci_high"):
                assert f"{row[field]:.5f}" in text
        if row["source"] == "huffpost":
            assert f"{row['balanced_macro_f1']:.5f}" in text
            assert re.search(rf"(?<![\d.]){row['balanced_n']}(?![\d.])", text)
            for number in row["per_class_f1"].values():
                assert f"{number:.5f}" in text
    for label in LABELS:
        assert label in text
    for count in (15, 23, 38):  # train, validation and union from the verified audit
        assert re.search(rf"(?<![\d.]){count}(?![\d.])", text)


@pytest.mark.parametrize("wrong_profile", ["report", "measured", "missing"])
def test_mixed_profiles_rejected_before_publication(tmp_path: Path, wrong_profile: str) -> None:
    audit = _snapshot(tmp_path)
    path = tmp_path / "robustness.json"
    data = read_json(path)
    if wrong_profile != "report":
        index = 1 if wrong_profile == "measured" else -1
        data["results"][index]["profile"] = "full"
        save_json(path, data)
    with pytest.raises(ValueError, match="(?i)profile"):
        write_robustness(tmp_path, "full" if wrong_profile == "report" else "smoke", audit)
    assert not (tmp_path / "report.html").exists()
    assert not (tmp_path / "MODEL_CARD.md").exists()


def test_not_run_and_synthetic_inputs_never_publish_numbers(tmp_path: Path) -> None:
    audit = _snapshot(tmp_path)
    path = tmp_path / "robustness.json"
    data = read_json(path)
    data["results"][-1]["macro_f1"] = 0.98765  # A stale value must not override status.
    data["manifest"]["external"]["source_kind"] = "smoke_fixture"
    for row in data["results"]:
        if row.get("source") == "huffpost":
            row["source"] = "smoke_fixture"
    save_json(path, data)
    for output in _render(tmp_path, "smoke", audit):
        assert "not run" in output.lower() and "llm_zero" in output
        for value in ("0.98765", "0.61000", "0.64000", "0.56000", "0.62000"):
            assert value not in output


def test_rejects_a_different_audit(tmp_path: Path) -> None:
    audit = _snapshot(tmp_path)
    audit.write_bytes(audit.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        write_robustness(tmp_path, "smoke", audit)


def test_model_card_refresh_preserves_unrelated_prose(tmp_path: Path) -> None:
    audit = _snapshot(tmp_path)
    intro = "# NewsBench\n\nExisting evaluation notes."
    (tmp_path / "MODEL_CARD.md").write_text(intro, encoding="utf8")
    first = _render(tmp_path, "smoke", audit)[1]
    second = _render(tmp_path, "smoke", audit)[1]
    assert intro in first and first == second
    assert second.count("Interpretation and limits") == 1


def test_card_drop_columns_and_cpu_note_are_markdown_only(tmp_path: Path) -> None:
    audit = _snapshot(tmp_path, "full")
    path = tmp_path / "robustness.json"
    data = read_json(path)
    data["manifest"].update(
        device="cpu",
        neural_clean_tolerance=0.0005,
        bundles=[dict(model="bert", training_device="cuda", training_precision="bf16")],
    )
    headline = data["results"][1]
    data["results"].extend(
        [
            {**headline, "slice": "truncate_16", "macro_f1": 0.69, "drop": 0.12},
            {**headline, "slice": "typos_0.05", "macro_f1": 0.82, "drop": -0.01, "ci_low": -0.03},
        ]
    )
    save_json(path, data)
    html, card = _render(tmp_path, "full", audit)
    assert "Step 2 found" in html and "Step 2 found" not in card
    assert "The leakage audit found 18 exact and 20 near duplicates" in card
    assert "Parentheses show drops (clean minus slice)" in card
    assert "A positive drop means the slice scored lower" in card
    assert "| First sentence | 16 tokens | 5% typos | HuffPost mapped |" in card
    assert (
        "| baseline | 0.81000 | 0.71000 (+0.10000) | 0.69000 (+0.12000) | "
        "0.82000 (-0.01000) | 0.61000 (+0.20000) | 0.64000 (+0.17000) |" in card
    )
    assert "CPU reproductions" in card and "CPU reproductions" not in html
    assert "GPU/BF16 scores in the Test results table by up to about 0.0005" in card

    data["manifest"]["device"] = "cuda"
    data["results"] = data["results"][:-2]
    save_json(path, data)
    _, other = _render(tmp_path, "full", audit)
    assert "CPU reproductions" not in other
    assert "| 0.71000 (+0.10000) | — | — | 0.61000 (+0.20000) |" in other


def test_offline_copy_keeps_periods_and_audit_without_side_files(tmp_path: Path) -> None:
    audit = _snapshot(tmp_path)
    path = tmp_path / "robustness.json"
    payload = read_json(path)
    payload["manifest"]["external"]["leakage_counts"] = read_json(audit)["counts"]
    for key in ("earlier", "later"):
        row = payload["results"][2]
        payload["results"].append({**row, "slice": f"huffpost_full_{key}"})
    save_json(path, payload)
    audit.unlink()
    html_path, card_path = write_robustness(tmp_path, "smoke")
    page = html_path.read_text("utf8")
    assert "Before 2018-01-01" in page and "From 2018-01-01" in page
    assert "38 distinct articles" in page and "38 distinct articles" in card_path.read_text("utf8")
    assert "HuffPost · Full mapped · earlier" in page
    assert "HuffPost · Full mapped · later" in page


def test_all_unavailable_and_modified_results(tmp_path: Path) -> None:
    audit = _snapshot(tmp_path)
    path = tmp_path / "robustness.json"
    payload = read_json(path)
    payload["results"] = payload["results"][-1:]
    save_json(path, payload)
    save_json(tmp_path / "robustness_manifest.json", {"files": {path.name: digest(path)}})
    html, card = _render(tmp_path, "smoke", audit)
    for text in (html, card):
        assert "llm_zero" in text and "not run" in text and "0.00000" not in text
    assert "<table" not in html
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        write_robustness(tmp_path, "smoke", audit)


def test_inconsistent_drop_rejected(tmp_path: Path) -> None:
    audit = _snapshot(tmp_path)
    path = tmp_path / "robustness.json"
    payload = read_json(path)
    payload["results"][1]["drop"] = -0.1
    save_json(path, payload)
    with pytest.raises(ValueError, match="drop"):
        write_robustness(tmp_path, "smoke", audit)


@pytest.fixture
def full_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Exercise the CLI and the main comparison page using saved files only."""
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["scripts.report", "full"])
    root = tmp_path / "runs" / "full"
    folder = root / "models" / "baseline"
    save_json(
        folder / "config.json",
        dict(seed=42, eval=dict(target=0.9), data=dict(train_limit=0, val_limit=0, test_limit=0)),
    )
    (root / "results.csv").write_text(
        "model,profile,val_macro_f1,macro_f1,accuracy,params,trainable_params,train_seconds,"
        "latency_ms,raw_ece,ece,temperature\nbaseline,full,0.8,0.81,0.82,10,10,1,2,0.06,0.04,1\n",
        encoding="utf8",
    )
    (root / "baseline_cv.csv").write_text("macro_f1\n0.8\n", encoding="utf8")
    (folder / "classes.csv").write_text(
        "topic,support,precision,recall,f1-score\nWorld,32,0.8,0.8,0.8\n", encoding="utf8"
    )
    (folder / "confusion.csv").write_text("true,World,Sports\nWorld,25,7\n", encoding="utf8")
    (folder / "diagnostics.png").write_bytes(b"fixture")
    (root / "MODEL_CARD.md").write_text("# Saved training notes\n", encoding="utf8")
    return root


def _saved_run(folder: Path, profile: str, headline: float) -> None:
    audit = _snapshot(folder, profile)
    path = folder / "robustness.json"
    data = read_json(path)
    data["results"][1].update(macro_f1=headline, drop=0.81 - headline)
    data["manifest"]["external"].update(
        leakage_counts=read_json(audit)["counts"],
        views={"huffpost_full_earlier": {"n": 64}, "huffpost_full_later": {"n": 8}},
    )
    missing = data["results"].pop()
    for name in ("distilbert", "deberta", "embed_lr", "llm_zero", "llm_few"):
        data["results"].append({**missing, "model": name, "macro_f1": 0.98765})
    save_json(path, data)
    save_json(
        folder / "robustness_manifest.json",
        {**data["manifest"], "files": {path.name: digest(path)}},
    )


def _main_outputs(root: Path) -> tuple[str, str]:
    report.main()
    html = (root / "report.html").read_text("utf8")
    card = (root / "MODEL_CARD.md").read_text("utf8")
    assert "Model comparison" in html and "Topic errors and calibration" in html
    assert card.startswith("# Saved training notes")
    assert html.count('<section id="robustness"') == card.count("## Robustness") == 1
    return html.split('<section id="robustness"', 1)[1].split("</section>", 1)[0], card


def test_main_outputs_use_newest_full_run_only(full_report: Path) -> None:
    chosen = full_report / "robustness-20261219-142251"
    _saved_run(chosen, "full", 0.71234)
    _saved_run(full_report / "robustness-20261221-120000", "smoke", 0.76543)
    _saved_run(full_report / "robustness-20261218-235959", "full", 0.65432)
    (full_report / "robustness-20261222-120000").mkdir()
    outputs = _main_outputs(full_report)
    assert outputs == _main_outputs(full_report)
    assert not (chosen / "report.html").exists() and not (chosen / "MODEL_CARD.md").exists()
    for text in outputs:
        assert "HuffPost" in text and "Interpretation and limits" in text
        assert "first sentence" in text and "drops most categories" in text
        assert "HuffPost only" in text and "8 articles compared with 64 earlier" in text
        assert "0.71234" in text and "0.65432" not in text and "0.76543" not in text
        assert "smoke" not in text.lower()
        assert "Models not run" in text and "0.98765" not in text
        for name in ("distilbert", "deberta", "embed_lr", "llm_zero", "llm_few"):
            assert text.count(name) == 1


def test_discovery_checks_embedded_profile_without_sidecar(full_report: Path) -> None:
    for stamp, profile, headline in [
        ("20261219-142251", "full", 0.71234),
        ("20261221-120000", "smoke", 0.76543),
    ]:
        folder = full_report / f"robustness-{stamp}"
        _saved_run(folder, profile, headline)
        (folder / "robustness_manifest.json").unlink()
    for text in _main_outputs(full_report):
        assert "0.71234" in text and "0.76543" not in text


@pytest.mark.parametrize("smoke_only", [False, True])
def test_missing_full_run_replaces_stale_summary(full_report: Path, smoke_only: bool) -> None:
    if smoke_only:
        _saved_run(full_report / "robustness-20261221-120000", "smoke", 0.76543)
    card = full_report / "MODEL_CARD.md"
    card.write_text(
        card.read_text("utf8") + "\n<!-- NewsBench robustness start -->\n"
        "## Robustness\nStale score\n<!-- NewsBench robustness end -->\n",
        encoding="utf8",
    )
    for text in _main_outputs(full_report):
        assert "not run" in text and "full profile" in text
        assert "Stale score" not in text and "0.76543" not in text
        assert "<table" not in text and "| Model |" not in text


def test_sidecar_profile_and_checksum_guard_main_outputs(full_report: Path) -> None:
    folder = full_report / "robustness-20261219-142251"
    _saved_run(folder, "full", 0.71234)
    path = folder / "robustness_manifest.json"
    manifest = read_json(path)
    save_json(path, {**manifest, "profile": "smoke"})
    for text in _main_outputs(full_report):
        assert "not run" in text and "0.71234" not in text
    save_json(path, manifest)
    result = folder / "robustness.json"
    result.write_bytes(result.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        report.main()
