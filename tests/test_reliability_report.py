"""Offline publication safeguards for HTML and model-card reliability sections."""

from pathlib import Path

import pytest

from scripts.reliability_report import END, START, attach, refresh, render
from src.utils.config import FITTED_MODELS, save_json


def test_empty_report_marks_every_section_not_run_and_replaces_old_results() -> None:
    html = "<head></head><main>Existing report</main>"
    card = "Existing card\n\n## Fixed dataset\n\nKeep these checksums"
    page, markdown = attach(html, card, {})
    for document in (page, markdown):
        assert document.count("not run") == 4
        assert document.count("Interpretation and limits") == 4
        assert document.count(START) == document.count(END) == 1
        assert "HuffPost AUROC" not in document
    assert "<table" not in page and "Existing report" in page
    assert markdown.endswith("Keep these checksums")
    assert attach(page, markdown, {}) == (page, markdown)


def test_only_full_calibration_and_matched_metric_columns_are_shown() -> None:
    row = dict(
        method="lac",
        model="baseline",
        calibration="full",
        evaluation="huffpost_full",
        coverage=0.621,
        review_rate=0.278,
    )
    data = {
        "conformal": {
            "manifest": {"alpha": 0.1, "max_set_size": 1},
            "results": [
                row,
                {**row, "calibration": "half", "coverage": 0.123},
                {**row, "evaluation": "test", "coverage": 0.907},
            ],
            "split_study": [],
        },
        "ood": {
            "manifest": {"target_fpr": 0.05},
            "results": [
                {
                    "method": "msp",
                    "model": "baseline",
                    "evaluation": "huffpost_full",
                    "auroc": 0.6789,
                    "error_recall": 0.321,
                    "fpr95": 0.775,
                },
                {
                    "method": "msp",
                    "model": "baseline",
                    "evaluation": "word_shuffle",
                    "auroc": 0.505,
                    "error_recall": 0.222,
                },
            ],
        },
    }
    page, card = render(data)
    for doc in (page, card):
        assert "62.1% / 27.8%" in doc and "12.3%" not in doc
        assert "measured coverage" in doc and "split check was not run" in doc
        assert "0.6789" in doc and "0.5050" in doc
        assert "32.1%" in doc and "22.2%" in doc
        assert "not run" in doc
    assert "TF-IDF | 0.6789 | 0.5050 | not run | 32.1% | 22.2%" in card


def test_no_article_content_can_leak_and_missing_diagnostic_is_explicit() -> None:
    sample = {
        "scenario": "no_shift",
        "draws": 50,
        "evidently_hits": 0,
        "mmd_hits": 1,
        "classifier_hits": 2,
        "evidently_rate": 0,
        "mmd_rate": 0.02,
        "classifier_rate": 0.04,
    }
    page, card = render(
        {
            "drift": {
                "manifest": {
                    "settings": {
                        "draws": 10,
                        "sample_size": 2000,
                        "alpha": 0.05,
                        "n_permutations": 500,
                    }
                },
                "summary": [sample],
            },
            "audit": {
                "folds": 5,
                "summary": {
                    "n": 1000,
                    "flagged": 4,
                    "noise_rate": 0.013,
                    "noise_rate_by_class": dict.fromkeys(
                        ["World", "Sports", "Business", "Sci/Tech"], 0.013
                    ),
                    "pair_counts": [[0] * 4, [0] * 4, [0, 0, 0, 3], [0, 0, 1, 0]],
                },
                "text": "PRIVATE ARTICLE",
                "review_rows": [{"text": "PRIVATE ARTICLE"}],
            },
        }
    )
    for doc in (page, card):
        assert "4 flags" in doc and "model-based" in doc and "1.30%" in doc
        assert "1/50" in doc and "2.0% for MMD" in doc and "10 draws" in doc
        assert "Removal diagnostic was not run" in doc
        assert "PRIVATE" not in doc


def _folder(folder: Path, n: int) -> None:
    folder.mkdir(parents=True)
    save_json(
        folder / "manifest.json",
        dict(smoke=False, kind="combined-fitted-model-comparison", dataset="digest"),
    )
    (folder / "results.csv").write_text(
        "model,status,profile\n" + "".join(f"{name},measured,full\n" for name in FITTED_MODELS[:n]),
        encoding="utf8",
    )
    (folder / "report.html").write_text(
        "<head></head><main>Multi-seed comparison digest</main>", encoding="utf8"
    )
    (folder / "MODEL_CARD.md").write_text("# Preserve\n\n## Fixed dataset\n", encoding="utf8")


@pytest.mark.parametrize("n", [5, 8])
def test_only_publish_matching_expanded_outputs(tmp_path: Path, n: int) -> None:
    root = tmp_path / "expanded"
    published = tmp_path / "reports/full"
    _folder(root, 8)
    _folder(published, n)
    before = {f: f.read_bytes() for f in published.iterdir()}
    refresh(root, published)
    for folder in (root, published):
        for name in ("report.html", "MODEL_CARD.md"):
            assert (START in (folder / name).read_text("utf8")) == (folder == root or n == 8)
    if n == 5:
        assert before == {f: f.read_bytes() for f in published.iterdir()}
    else:
        assert before[published / "results.csv"] == (published / "results.csv").read_bytes()
        (published / "results.csv").write_text(
            (published / "results.csv").read_text("utf8") + "\n", encoding="utf8"
        )
        with pytest.raises(ValueError, match="differs"):
            refresh(root, published)
