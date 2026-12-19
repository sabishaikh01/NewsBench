"""Offline, read-only comparisons of original and expanded test scores."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from scripts.compare_seed42 import compare, main


def test_comparison_reads_individual_seed_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reference = tmp_path / "original.csv"
    reference.write_text(
        "model,macro_f1,status,profile\nbaseline,0.91,measured,full\n"
        "cnn,0.90,measured,full\nembed_lr,,not run,full\n",
        encoding="utf8",
    )
    per_seed = tmp_path / "per_seed.csv"
    per_seed.write_text(
        "model,seed,profile,val_macro_f1,macro_f1\n"
        "cnn,43,full,0.8,0.92\ncnn,42,full,0.7,0.89\ncnn,44,full,0.8,0.91\n"
        "baseline,42,full,0.8,0.913\nembed_lr,42,full,0.75,0.875\n",
        encoding="utf8",
    )
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setattr(
        sys, "argv", ["compare_seed42", str(tmp_path), "--reference", str(reference)]
    )
    main()
    text = " ".join(capsys.readouterr().out.split())
    assert "baseline 0.910000 0.913000 +0.003000" in text
    assert "cnn 0.900000 0.890000 -0.010000" in text
    assert "embed_lr not run 0.875000 -" in text
    assert "llm_few not run not run -" in text
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_original_csv_without_seed_or_profile(tmp_path: Path) -> None:
    reference = tmp_path / "original.csv"
    reference.write_text("model,macro_f1\nbert,0.90\n", encoding="utf8")
    (tmp_path / "per_seed.csv").write_text(
        "model,seed,profile,macro_f1\nbert,42,full,0.90\n", encoding="utf8"
    )
    assert "bert 0.900000 0.900000 +0.000000" in " ".join(compare(tmp_path, reference).split())


@pytest.mark.parametrize(
    ("expanded", "original", "message"),
    [
        ("cnn,42,smoke,0.91", "cnn,42,full,0.91", "full-profile"),
        ("cnn,42,full,0.91", "cnn,42,smoke,0.91", "full-profile"),
        ("cnn,42,full,0.91", "cnn,44,full,0.91", "Unexpected seed"),
        ("cnn,44,full,0.91", "cnn,42,full,0.91", "No seed 42"),
        ("cnn,42,full,0.90\ncnn,42,full,0.91", "cnn,42,full,0.91", "Duplicate"),
        ("cnn,42,full,nan", "cnn,42,full,0.91", "Invalid"),
        ("cnn,42,full,0.91", "cnn,42,full,1.01", "Invalid"),
    ],
)
def test_unsafe_comparisons_rejected(
    tmp_path: Path, expanded: str, original: str, message: str
) -> None:
    header = "model,seed,profile,macro_f1\n"
    reference = tmp_path / "original.csv"
    reference.write_text(header + original, encoding="utf8")
    (tmp_path / "per_seed.csv").write_text(header + expanded, encoding="utf8")
    with pytest.raises(ValueError, match=message):
        compare(tmp_path, reference)
