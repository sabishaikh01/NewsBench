"""Tiny offline fixtures for the two HuffPost time-shift cohorts."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.external import HuffPost
from src.data.periods import balanced_periods, load_exclusions
from src.data.pipeline import LABELS
from src.evaluation.leakage import FLAG_FIELDS
from src.utils.config import digest, save_json

CUTOFF = "2018-01-01"


@pytest.fixture
def data() -> HuffPost:
    items = [
        (f"{year}:{label}:{i}", day, label)
        for year, day, minimum in ((2017, "2017-12-31", 2), (2018, CUTOFF, 3))
        for label in range(4)
        for i in range(minimum + label)
    ]
    # Same text can legitimately have distinct IDs and must remain independently eligible.
    frame = pd.DataFrame(
        [("article", label, day) for _, day, label in items], columns=["text", "label", "date"]
    )
    manifest = {
        key: f"fixture-{key}"
        for key in ("dataset", "revision", "raw_sha256", "mapping_sha256", "view_sha256")
    }
    return HuffPost(frame, manifest, tuple(key for key, _, _ in items))


def test_period_counts_cutoff_and_exclusions(data: HuffPost) -> None:
    original = data.frame.copy()
    excluded = frozenset([data.ids[0]])
    periods = balanced_periods(data, excluded, cutoff=CUTOFF, seed=42)
    pd.testing.assert_frame_equal(data.frame, original)
    grouped = periods.counts.set_index(["cohort", "period", "label"])
    for cohort, early in (("full", 2), ("deduplicated", 1)):
        subset = periods.rows[periods.rows.cohort == cohort]
        assert subset.huffpost_id.is_unique
        assert (data.ids[0] in set(subset.huffpost_id)) == (cohort == "full")
        for period, n in (("earlier", early), ("later", 3)):
            rows = subset[subset.period == period]
            assert (rows.date < CUTOFF).eq(period == "earlier").all()
            assert rows.label.value_counts().to_dict() == dict.fromkeys(range(4), n)
            for label, name in enumerate(LABELS):
                count = grouped.loc[(cohort, period, name)]
                assert count.selected == n
                assert count.available == (2 if period == "earlier" else 3) + label - (
                    cohort == "deduplicated" and period == "earlier" and label == 0
                )
    full = set(periods.rows.loc[periods.rows.cohort == "full", "huffpost_id"])
    assert set(periods.rows.huffpost_id) == full


def test_seed_and_order_independence(data: HuffPost) -> None:
    def selection(dataset: HuffPost, seed: int) -> pd.DataFrame:
        return balanced_periods(dataset, frozenset(), cutoff=CUTOFF, seed=seed).rows

    first = selection(data, 42)
    pd.testing.assert_frame_equal(first, selection(data, 42))
    reverse = HuffPost(data.frame.iloc[::-1], data.manifest, data.ids[::-1])
    pd.testing.assert_frame_equal(first, selection(reverse, 42))
    assert set(first.huffpost_id) != set(selection(data, 43).huffpost_id)
    assert first.huffpost_id.value_counts().eq(2).all()


def test_incomplete_periods_fail_closed(data: HuffPost) -> None:
    with pytest.raises(ValueError, match="Missing class"):
        balanced_periods(data, frozenset(data.ids[:2]), cutoff=CUTOFF, seed=42)
    data.frame.loc[0, "date"] = "2017-02-30"
    with pytest.raises(ValueError):
        balanced_periods(data, frozenset(), cutoff=CUTOFF, seed=42)


def _audit(folder: Path, data: HuffPost, flags: list[tuple[str, str, str]], overlap: int) -> None:
    path = folder / "flagged_huffpost_ids.csv"
    records = [
        (source, split, "World", "near", 0.8 if flag == "True" else 0.7, 3, "World", flag, True)
        for source, split, flag in flags
    ]
    pd.DataFrame(records, columns=FLAG_FIELDS).to_csv(path, index=False)
    save_json(
        folder / "leakage.json",
        {
            **data.manifest,
            "ag_manifest_sha256": "ag",
            "primary": 0.8,
            "mapped_huffpost_rows": len(data.ids),
            "files": {path.name: digest(path)},
            "counts": [
                {"split": "union", "rule": "primary", "huffpost_class": "All", "overlap": overlap}
            ],
        },
    )


def test_exclusion_union_and_hash_checks(tmp_path: Path, data: HuffPost) -> None:
    _audit(tmp_path, data, [], 0)
    assert not load_exclusions(data, tmp_path, ag_manifest_sha256="ag", primary=0.8)
    a, b, c = data.ids[:3]
    flags = [(a, "train", "True"), (a, "val", "True"), (b, "val", "True"), (c, "train", "False")]
    _audit(tmp_path, data, flags, 2)
    assert load_exclusions(data, tmp_path, ag_manifest_sha256="ag", primary=0.8) == {a, b}
    with pytest.raises(ValueError, match="primary"):
        load_exclusions(data, tmp_path, ag_manifest_sha256="ag", primary=0.9)
    with pytest.raises(ValueError, match="ag_manifest"):
        load_exclusions(data, tmp_path, ag_manifest_sha256="other", primary=0.8)
    changed = HuffPost(data.frame, {**data.manifest, "mapping_sha256": "other"}, data.ids)
    with pytest.raises(ValueError, match="mapping_sha256"):
        load_exclusions(changed, tmp_path, ag_manifest_sha256="ag", primary=0.8)
    (tmp_path / "flagged_huffpost_ids.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        load_exclusions(data, tmp_path, ag_manifest_sha256="ag", primary=0.8)


@pytest.mark.parametrize(
    ("key", "flag"), [("unknown", "True"), ("2017:0:0", "yes"), ("2017:0:0", "False")]
)
def test_invalid_flags_or_union_count(tmp_path: Path, data: HuffPost, key: str, flag: str) -> None:
    _audit(tmp_path, data, [(key, "train", flag)], 1)
    with pytest.raises(ValueError):
        load_exclusions(data, tmp_path, ag_manifest_sha256="ag", primary=0.8)
