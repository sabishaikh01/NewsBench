"""Test the optional provider entirely offline, including billing and failure behavior."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from omegaconf import DictConfig

from src.models import llm_api
from src.models.llm import Answer
from src.models.llm_api import ApiBackend
from src.utils.config import config, read_json


@pytest.fixture
def provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr(llm_api, "ROOT", tmp_path)
    monkeypatch.setenv("NEWSBENCH_LLM_URL", "https://example.invalid/v1/chat/completions")
    monkeypatch.setenv("NEWSBENCH_LLM_API_KEY", "test-credential")
    response = Mock(status_code=200)
    response.json.return_value = {
        "choices": [{"message": {"content": "Sports"}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 2},
    }
    post = Mock(return_value=response)
    monkeypatch.setattr(llm_api.requests, "post", post)
    return post


def _settings() -> DictConfig:
    return config(
        overrides=[
            "llm.backend=api",
            "llm.api.model=sample",
            "llm.api.revision=v1",
            "llm.api.input_usd_per_million=2",
            "llm.api.output_usd_per_million=5",
        ]
    )


def test_api_requires_opt_in_and_explicit_settings(provider: Mock) -> None:
    for cfg in (config(), config(True)):
        with pytest.raises(ValueError, match="explicit"):
            ApiBackend(cfg)
    cfg = _settings()
    for field, value in (
        ("model", ""),
        ("revision", None),
        ("input_usd_per_million", None),
        ("input_usd_per_million", True),
        ("output_usd_per_million", -1),
        ("output_usd_per_million", float("inf")),
    ):
        bad = cfg.copy()
        bad.llm.api[field] = value
        with pytest.raises(ValueError):
            ApiBackend(bad)
    provider.assert_not_called()


def test_billed_once_and_cached_without_credentials(
    provider: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _settings()
    prompt = "unpublished article"
    result = ApiBackend(cfg).generate(prompt)
    assert result == Answer("Sports", 100, 2, 0.00021)
    args = provider.call_args.kwargs
    assert args["allow_redirects"] is False
    assert args["json"]["messages"] == [{"role": "user", "content": prompt}]
    assert args["json"]["seed"] == cfg.seed and args["json"]["temperature"] == 0
    assert args["headers"]["Authorization"] == "Bearer test-credential"
    (cache,) = tmp_path.rglob("*.json")
    assert read_json(cache) == {
        "text": "Sports",
        "input_tokens": 100,
        "output_tokens": 2,
        "cost_usd": 0.00021,
    }
    monkeypatch.delenv("NEWSBENCH_LLM_API_KEY")
    assert ApiBackend(cfg).generate(prompt) == Answer("Sports", 0, 0, cached=True)
    with pytest.raises(ValueError, match="API_KEY"):
        ApiBackend(cfg).generate("uncached article")
    provider.assert_called_once()


def test_cache_is_bound_to_request(provider: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _settings()
    assert not ApiBackend(cfg).generate("first").cached
    assert not ApiBackend(cfg).generate("second").cached
    cfg.llm.api.revision = "v2"
    assert not ApiBackend(cfg).generate("second").cached
    cfg.llm.api.model = "another-model"
    assert not ApiBackend(cfg).generate("second").cached
    cfg.llm.max_new_tokens = 12
    assert not ApiBackend(cfg).generate("second").cached
    cfg.seed += 1
    assert not ApiBackend(cfg).generate("second").cached
    monkeypatch.setenv("NEWSBENCH_LLM_URL", "https://alternate.invalid/completions")
    assert not ApiBackend(cfg).generate("second").cached
    assert provider.call_count == 7


def test_refusal_still_counts_tokens(provider: Mock) -> None:
    provider.return_value.json.return_value["choices"] = [
        {"message": {"refusal": "declined", "content": None}}
    ]
    backend = ApiBackend(_settings())
    assert backend.generate("example") == Answer("", 100, 2, 0.00021)
    assert backend.generate("example") == Answer("", 0, 0, cached=True)
    provider.assert_called_once()


def test_errors_do_not_leak_or_incur_automatic_retries(provider: Mock, tmp_path: Path) -> None:
    backend = ApiBackend(_settings())
    provider.return_value.status_code = 302
    with pytest.raises(RuntimeError, match="HTTP 302"):
        backend.generate("redirect")
    provider.return_value.status_code = 200
    del provider.return_value.json.return_value["usage"]
    with pytest.raises(RuntimeError, match="token usage"):
        backend.generate("missing usage")
    provider.side_effect = requests.Timeout("test-credential")
    with pytest.raises(RuntimeError) as exc:
        backend.generate("network failure")
    assert "test-credential" not in str(exc.value)
    assert provider.call_count == 3
    assert not list(tmp_path.rglob("*.json"))
