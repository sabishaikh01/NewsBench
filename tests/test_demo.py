"""Exercise the Space offline, without starting Gradio or touching the release bundle."""

from __future__ import annotations

import base64
import csv
import io
import re
import shutil
from pathlib import Path

import pytest

pytest.importorskip("gradio", reason="The optional Space uses its own demo/requirements.txt")

from demo import app


@pytest.mark.parametrize(("topic", "article"), app.EXAMPLES.items())
def test_single_prediction(topic: str, article: str) -> None:
    result = app.predict_article(article)
    assert result.label == topic
    assert list(result.probabilities) == ["World", "Sports", "Business", "Sci/Tech"]
    assert sum(result.probabilities.values()) == pytest.approx(1)
    assert result.confidence == result.probabilities[topic]
    assert result.reliability is not None
    assert result.reliability.ood_score == result.confidence
    view = app.classify(article)
    assert view.count('class="bar ') == 4
    assert all(key in view for key in ("prediction_set", "needs_review", "ood_score", "ood_flag"))


def test_batch_limits_and_order() -> None:
    news = "\n".join(app.EXAMPLES.values())
    items = app.predict_batch((news + "\n\n") * 8)
    assert [item.label for item in items] == list(app.EXAMPLES) * 8
    with pytest.raises(ValueError, match="32"):
        app.predict_batch((news + "\n") * 8 + "extra")
    with pytest.raises(ValueError):
        app.predict_batch(" \n\n ")


def test_length_limits() -> None:
    assert app.predict_article("x" * 4096).label in app.EXAMPLES
    with pytest.raises(ValueError, match="4096"):
        app.predict_article("x" * 4097)
    with pytest.raises(ValueError, match="4096"):
        app.predict_batch("a valid row\n" + "x" * 4097)
    with pytest.raises(ValueError):
        app.predict_article("&nbsp;")


def test_batch_download() -> None:
    view = app.classify_batch("\n".join(app.EXAMPLES.values()))
    assert view.count("<tr>") == 5
    match = re.search(r'base64,([^"]+)" download="newsbench.csv"', view)
    assert match is not None
    data = base64.b64decode(match.group(1), validate=True).decode()
    rows = list(csv.DictReader(io.StringIO(data)))
    assert [row["Topic"] for row in rows] == list(app.EXAMPLES)
    assert [row["Article"] for row in rows] == ["1", "2", "3", "4"]
    assert all(article not in data for article in app.EXAMPLES.values())


@pytest.mark.parametrize("missing", [True, False])
def test_unavailable_reliability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    bundle = shutil.copytree(app.BUNDLE, tmp_path / "copy")
    sidecar = bundle / "reliability.json"
    if missing:
        sidecar.unlink()
    else:
        sidecar.write_bytes(b"{}")
    monkeypatch.setattr(app, "PREDICTOR", app.Predictor(bundle))
    text = app.EXAMPLES["Sports"]
    result = app.predict_article(text)
    assert result.label == "Sports" and result.reliability is None
    view = app.classify(text)
    assert 'class="signals"' not in view and "Reliability unavailable" in view
    batch = app.classify_batch(text)
    assert "Reliability unavailable" in batch and "OOD flag" not in batch


def test_required_checksum_failure(tmp_path: Path) -> None:
    bundle = shutil.copytree(app.BUNDLE, tmp_path / "copy")
    (bundle / "model.linear.onnx").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        app.Predictor(bundle)
