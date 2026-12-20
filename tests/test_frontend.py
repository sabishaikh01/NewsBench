"""Check the packaged interface alongside the public prediction API."""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.inference.api import create_app

ROOT = Path(__file__).resolve().parents[1]


def test_frontend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """All frontend assets resolve without depending on the process working directory."""
    monkeypatch.chdir(tmp_path)
    with TestClient(create_app(ROOT / "runs/full/bundle")) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert home.headers["content-type"].startswith("text/html")
        assert home.headers["cache-control"] == "no-cache"
        assert re.search(r"<title>[^<]*NewsBench[^<]*</title>", home.text, re.IGNORECASE)

        for path, expected in (
            ("/assets/app.js", "javascript"),
            ("/assets/theme.js", "javascript"),
            ("/assets/styles.css", "text/css"),
            ("/assets/inter.woff2", "font/woff2"),
            ("/assets/icons.svg", "image/svg+xml"),
        ):
            assert path in home.text
            asset = client.get(path)
            assert asset.status_code == 200 and asset.content
            assert expected in asset.headers["content-type"]
        # The globe module and its data are fetched by JavaScript after the page loads.
        assert client.get("/assets/globe.js").status_code == 200
        assert client.get("/assets/land.json").json()
        assert client.get("/assets/missing.css").status_code == 404
        assert client.get("/assets/%2e%2e/api.py").status_code == 404


def test_report_and_api() -> None:
    """Serve the benchmark separately while keeping the API schema clean."""
    with TestClient(create_app(ROOT / "runs/full/bundle")) as client:
        report = client.get("/report")
        assert report.status_code == 200
        assert report.headers["content-type"].startswith("text/html")
        assert report.content == (ROOT / "reports/full/report.html").read_bytes()
        assert 'id="pareto"' in report.text
        assert 'id="robustness"' in report.text
        assert client.get("/docs").status_code == 200
        assert set(client.get("/openapi.json").json()["paths"]) == {"/health", "/predict", "/batch"}
        assert client.get("/health").json()["status"] == "ok"
