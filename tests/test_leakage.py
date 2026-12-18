"""Offline checks for split-specific overlap and stable external row identifiers."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pandas as pd
import pytest

from src.data import external, pipeline
from src.data.text import clean_text
from src.evaluation import leakage
from src.utils.config import config, digest, read_json, save_json


def _articles(*items: tuple[str, int]) -> pd.DataFrame:
    return pd.DataFrame([(clean_text(t), y) for t, y in items], columns=["text", "label"])


def _mapped(*items: tuple[str, int]) -> external.HuffPost:
    frame = _articles(*items).assign(date="")
    ids = tuple(f"huffpost:{external.SHA256}:{i + 1}" for i in range(len(frame)))
    return external.HuffPost(frame=frame, manifest={}, ids=ids)


def test_exact_uses_pipeline_normalization_and_source_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        {"category": "POLITICS", "headline": "Unmapped"},
        {"category": "SPORTS", "headline": "  Straße\t&amp;  Ｚ "},
        {"category": "TECH", "headline": " "},
        {"category": "BUSINESS", "headline": "STRASSE & Z"},
        {"category": "TECH", "headline": "A&amp;amp;B"},
    ]
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    sha = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(external, "SHA256", sha)
    monkeypatch.setattr(external, "urlopen", Mock(side_effect=AssertionError("Unexpected network")))
    cfg = config(True)
    cfg.robustness.external_root = str(tmp_path)
    path = external.cache_path(cfg)
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    data = external.load_huffpost(cfg, offline=True)
    assert data.ids == tuple(f"huffpost:{sha}:{line}" for line in (2, 4, 5))
    # Two identical normalized texts remain distinct external articles. The last
    # row would spuriously match validation if HTML entities were decoded twice.
    refs = {"train": _articles(("STRASSE\n& Z", 0)), "val": _articles(("A&amp;B", 3))}
    flags = leakage.compare(data, refs).flags
    assert set(flags.huffpost_id) == set(data.ids[:2])
    assert set(flags.split) == {"train"} and set(flags.match) == {"exact"}
    assert set(flags.huffpost_class) == {"Sports", "Business"}
    assert set(flags.ag_class) == {"World"}
    assert flags.primary.all() and flags.sensitivity.all()


def test_threshold_boundaries_best_match_and_union() -> None:
    # Each of the first two articles has five unique trigrams. Prefixes of six
    # and five words give Jaccard scores of exactly 4/5 and 3/5 respectively.
    sports = "teams rally in the season finale tonight"
    data = _mapped(
        (sports, 1),
        ("rates climb as the global rally continues", 2),
        ("fans applaud after the final whistle", 1),
    )
    refs = {
        "train": _articles(
            ("teams rally in the season", 1),
            ("teams rally in the season finale", 1),
            ("teams rally in the season finale!", 1),
            ("rates climb as the global", 2),
        ),
        "val": _articles((sports + "!", 1), (sports, 1)),
    }
    original = data.frame.copy()
    audit = leakage.compare(data, refs)
    repeated = leakage.compare(data, refs)
    pd.testing.assert_frame_equal(data.frame, original)
    pd.testing.assert_frame_equal(audit.flags, repeated.flags)
    pd.testing.assert_frame_equal(audit.summary, repeated.summary)
    flags = audit.flags.set_index(["split", "huffpost_id"], verify_integrity=True)
    assert len(flags) == 3
    best = flags.loc[("train", data.ids[0])]
    assert best["match"] == "near" and best.ag_row == 1
    assert best.similarity == pytest.approx(0.80) and best.primary and best.sensitivity
    loose = flags.loc[("train", data.ids[1])]
    assert loose.similarity == pytest.approx(0.60) and loose.sensitivity and not loose.primary
    exact = flags.loc[("val", data.ids[0])]
    assert exact["match"] == "exact" and exact.ag_row == 1

    summary = audit.summary.set_index(
        ["split", "threshold", "huffpost_class"], verify_integrity=True
    )
    assert summary.loc[("train", 0.80, "All"), "overlap"] == 1
    assert summary.loc[("train", 0.60, "All"), "near"] == 2
    assert summary.loc[("val", 0.60, "All"), "exact"] == 1
    combined = summary.loc[("union", 0.60, "All")]
    assert (combined.exact, combined.near, combined.overlap) == (1, 1, 2)
    assert combined.share_mapped == pytest.approx(2 / 3)
    strict = summary.loc[("union", 0.80, "Sports")]
    assert strict.exact == 1 and strict.near == 0
    assert strict.share_class == 0.5 and strict.share_mapped == pytest.approx(1 / 3)


def test_no_overlap_even_for_shared_words_or_empty_trigram_sets() -> None:
    data = _mapped(("teams rally in the season finale tonight", 1), ("United wins", 1))
    refs = {
        "train": _articles(("teams rally in the playoffs", 1)),
        "val": _articles(("United wins!", 1), ("Unrelated", 0)),
    }
    audit = leakage.compare(data, refs)
    assert audit.flags.empty and "huffpost_id" in audit.flags.columns
    assert not audit.summary.empty
    assert (audit.summary[["exact", "near", "overlap", "share_mapped"]] == 0).all().all()


@pytest.mark.parametrize(
    ("primary", "sensitivity"), [(1.1, 0.6), (0.8, 0.0), (0.6, 0.8), (0.8, 0.8)]
)
def test_invalid_thresholds(primary: float, sensitivity: float) -> None:
    refs = {"train": _articles(("First", 0)), "val": _articles(("Second", 1))}
    with pytest.raises(ValueError):
        leakage.compare(_mapped(("Example", 2)), refs, primary=primary, sensitivity=sensitivity)


def test_saved_ids_reconstruct_subsets_without_test_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run from tiny verified local inputs. No test file, models or network are available."""
    cfg = config(True)
    cfg.data.root = str(tmp_path / "ag")
    cfg.robustness.external_root = str(tmp_path / "external")
    cfg.output = str(tmp_path / "audit")
    raw = external.cache_path(cfg)
    raw.parent.mkdir(parents=True)
    stories = ["alpha beta gamma", "new rocket launched into orbit this week", "other news"]
    raw.write_text(
        "".join(json.dumps({"category": "TECH", "headline": text}) + "\n" for text in stories),
        encoding="utf-8",
    )
    monkeypatch.setattr(external, "SHA256", digest(raw))
    data = external.load_huffpost(cfg, offline=True)
    folder = Path(cfg.data.root) / "processed"
    folder.mkdir(parents=True)
    hashes = {}
    for split, example in (("train", stories[0]), ("val", "new rocket launched into orbit")):
        path = folder / f"{split}.parquet"
        _articles((example, 0), (f"{split} a", 1), (f"{split} b", 2), (f"{split} c", 3)).to_parquet(
            path
        )
        hashes[split] = {"sha256": digest(path)}
    save_json(folder / "manifest.json", {"inputs": pipeline._inputs(cfg), "splits": hashes})
    tracking = MagicMock()
    tracking.start_run.return_value.__enter__.return_value.info.run_id = "local"
    monkeypatch.setitem(sys.modules, "mlflow", tracking)
    report = read_json(leakage.run(cfg))
    output = Path(cfg.output)
    assert report["mlflow_run"] == "local"
    assert tracking.log_artifact.call_count == 3
    assert all(digest(output / name) == sha for name, sha in report["files"].items())
    flags = pd.read_csv(output / "flagged_huffpost_ids.csv")
    assert set(flags.loc[flags.primary, "huffpost_id"]) == {data.ids[0]}
    assert set(flags.loc[flags.sensitivity, "huffpost_id"]) == set(data.ids[:2])
    assert not (folder / "test.parquet").exists()
    assert all(
        digest(folder / f"{split}.parquet") == meta["sha256"] for split, meta in hashes.items()
    )
    (folder / "val.parquet").write_bytes(b"bad fixture")
    with pytest.raises(ValueError, match="val SHA-256 mismatch"):
        leakage.run(cfg)
