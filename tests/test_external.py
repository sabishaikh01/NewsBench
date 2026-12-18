"""Verify the HuffPost evaluation input without network access or AG News files."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf, open_dict

from src.data import external
from src.training import multiseed
from src.utils.config import ROOT, config, digest, save_json


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DictConfig:
    monkeypatch.setattr(external, "urlopen", Mock(side_effect=AssertionError("Unexpected network")))
    settings = config(True)
    settings.robustness.external_root = str(tmp_path / "external")
    settings.output = str(tmp_path / "run")
    settings.data.root = str(tmp_path / "absent")
    return settings


def _cache(cfg: DictConfig, monkeypatch: pytest.MonkeyPatch, payload: bytes) -> Path:
    monkeypatch.setattr(external, "SHA256", hashlib.sha256(payload).hexdigest())
    path = external.cache_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def test_mapping_counts_and_repeatability(cfg: DictConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {
            "category": "WORLD NEWS",
            "headline": "  A&amp;B ",
            "short_description": " Ｃ\nD",
            "date": "2021-05-01",
        },
        {"category": "SPORTS", "headline": "Final whistle"},
        {"category": "BUSINESS", "short_description": "Shares rose"},
        {"category": "SCIENCE", "headline": "Exoplanet", "short_description": None},
        {"category": "TECH", "headline": None, "short_description": "New processor"},
        {"category": "TECH", "headline": " ", "short_description": "\t"},
        {"category": "POLITICS", "headline": "Election"},
        {"category": "ENTERTAINMENT", "headline": "Film"},
        {"category": "UNKNOWN", "headline": "Other"},
    ]
    raw = _cache(cfg, monkeypatch, "".join(json.dumps(r) + "\n" for r in rows).encode())
    result = external.load_huffpost(cfg, offline=True)
    assert list(result.frame.columns) == ["text", "label", "date"]
    assert result.frame.text.tolist() == [
        "A&B C D",
        "Final whistle",
        "Shares rose",
        "Exoplanet",
        "New processor",
    ]
    assert result.frame.label.tolist() == [0, 1, 2, 3, 3]
    assert result.frame.date.tolist() == ["2021-05-01", "", "", "", ""]
    info = result.manifest
    assert (info["total"], info["kept"], info["dropped"]) == (9, 5, 4)
    assert info["kept_by_class"] == {"World": 1, "Sports": 1, "Business": 1, "Sci/Tech": 2}
    assert info["kept_by_category"] == dict.fromkeys(
        ("WORLD NEWS", "SPORTS", "BUSINESS", "SCIENCE", "TECH"), 1
    )
    assert info["empty_by_class"] == {"World": 0, "Sports": 0, "Business": 0, "Sci/Tech": 1}
    assert info["unmapped_by_category"] == {"POLITICS": 1, "ENTERTAINMENT": 1, "UNKNOWN": 1}
    assert info["raw_sha256"] == digest(raw)
    assert info["mapping_sha256"] == digest(ROOT / cfg.robustness.label_mapping)
    repeated = external.load_huffpost(cfg)
    pd.testing.assert_frame_equal(result.frame, repeated.frame, check_exact=True)
    assert repeated.manifest["mapping_sha256"] == info["mapping_sha256"]
    assert repeated.manifest["view_sha256"] == info["view_sha256"]
    assert not Path(cfg.data.root).exists()


def test_verified_download_and_offline_cache(
    cfg: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert external.REVISION == "304a05a55bc6abc0446d8fae0d0771716b6a271a"
    assert external.SHA256 == "2cfc51fa4a82a96ecbe251fa383737aa1dea2e0a517f61dece633fcc25a4a065"
    base = "https://huggingface.co/datasets/heegyu/news-category-dataset/resolve"
    assert f"{base}/{external.REVISION}/data.json" == external.URL
    with pytest.raises(FileNotFoundError):
        external.load_huffpost(cfg, offline=True)
    payload = b'{"category":"TECH","headline":"New chip"}\n'
    monkeypatch.setattr(external, "SHA256", hashlib.sha256(payload).hexdigest())
    fetch = Mock(side_effect=[io.BytesIO(b"bad download"), io.BytesIO(payload)])
    monkeypatch.setattr(external, "urlopen", fetch)
    path = external.cache_path(cfg)
    with pytest.raises(ValueError, match="SHA-256"):
        external.load_huffpost(cfg)
    assert not path.exists()
    assert external.load_huffpost(cfg).manifest["kept"] == 1
    assert path.read_bytes() == payload
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        external.load_huffpost(cfg, offline=True)
    assert fetch.call_count == 2
    assert all(call.args[0] == external.URL for call in fetch.call_args_list)


def test_cache_cannot_overwrite_ag_news(cfg: DictConfig) -> None:
    cfg.robustness.external_root = str(Path(cfg.data.root) / "raw")
    with pytest.raises(ValueError, match="AG News"):
        external.load_huffpost(cfg)
    assert not Path(cfg.data.root).exists()


@pytest.mark.parametrize("mapping", ["{}", "SPORTS: Sports", "SPORTS: Other", "SPORTS: ["])
def test_invalid_mapping(
    cfg: DictConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mapping: str
) -> None:
    _cache(cfg, monkeypatch, b'{"category":"SPORTS","headline":"Goal"}\n')
    path = tmp_path / "bad.yaml"
    path.write_text(mapping, encoding="utf-8")
    cfg.robustness.label_mapping = str(path)
    with pytest.raises(ValueError):
        external.load_huffpost(cfg, offline=True)


@pytest.mark.parametrize(
    "payload",
    [
        b"{",
        b"[]",
        b'{"headline":"Missing category"}',
        b'{"category":2}',
        b'{"category":"TECH","headline":2}',
        b'{"category":"TECH","short_description":[]}',
    ],
)
def test_invalid_record(cfg: DictConfig, monkeypatch: pytest.MonkeyPatch, payload: bytes) -> None:
    _cache(cfg, monkeypatch, payload)
    with pytest.raises(ValueError):
        external.load_huffpost(cfg, offline=True)


def test_evaluation_settings_preserve_seed_resume(tmp_path: Path) -> None:
    cfg = multiseed.suite_config(True, [])
    cfg.data.root = str(tmp_path)
    frames = {"train": pd.DataFrame({"text": ["Sample"], "label": [1]})}
    save_json(tmp_path / "processed/manifest.json", {"splits": {"train": {"sha256": "tiny"}}})
    original = cfg.copy()
    with open_dict(original):
        original.pop("robustness", None)
    before = OmegaConf.to_yaml(original, resolve=True, sort_keys=True)
    expected = hashlib.sha256(before.encode()).hexdigest()
    cfg.robustness.external_root = str(tmp_path / "evaluation")
    assert multiseed._manifest(cfg, frames, "all", True)["config_sha256"] == expected
    cfg.train.epochs += 1
    assert multiseed._manifest(cfg, frames, "all", True)["config_sha256"] != expected
