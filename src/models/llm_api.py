"""Opt-in Chat Completions adapter with a persistent, per-request response cache."""

from __future__ import annotations

import hashlib
import json
import os
from urllib.parse import urlsplit

import requests
from filelock import FileLock
from omegaconf import DictConfig

from src.models.llm import Answer
from src.utils.config import ROOT, read_json, save_json


def _rate(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not 0 <= value < float("inf")
    ):
        raise ValueError("API token rates in USD per million must be finite nonnegative numbers")
    return float(value)


class ApiBackend:
    """Use the provider's reported usage and charge cache misses only."""

    params: int | None = None

    def __init__(self, cfg: DictConfig) -> None:
        if cfg.llm.backend != "api":
            raise ValueError("API calls require explicit llm.backend=api")
        spec = cfg.llm.api
        if not all(isinstance(x, str) and x.strip() for x in (spec.model, spec.revision)):
            raise ValueError("Set llm.api.model and llm.api.revision explicitly")
        self.model_id: str = spec.model.strip()
        self.revision: str = spec.revision.strip()
        self._input_rate = _rate(spec.input_usd_per_million)
        self._output_rate = _rate(spec.output_usd_per_million)
        self._seed = int(cfg.seed)
        self._limit = int(cfg.llm.max_new_tokens)
        self._url = os.environ.get("NEWSBENCH_LLM_URL", "").strip()
        url = urlsplit(self._url)
        if url.scheme != "https" or not url.hostname or url.username is not None:
            raise ValueError("Set NEWSBENCH_LLM_URL to the full HTTPS chat completions endpoint")

    def generate(self, prompt: str) -> Answer:
        payload: dict[str, object] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "seed": self._seed,
            "max_tokens": self._limit,
        }
        identity = json.dumps([self._url, self.revision, payload], sort_keys=True)
        key = hashlib.sha256(identity.encode()).hexdigest()
        folder = ROOT / ".cache" / "llm_api" / key[:2]
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"{key}.json"
        # Serialize competing misses so the same prompt cannot be billed twice.
        with FileLock(str(folder / "cache.lock")):
            if path.is_file():
                text = read_json(path)["text"]
                if not isinstance(text, str):
                    raise ValueError("Invalid cached API answer")
                return Answer(text, 0, 0, cached=True)
            answer = self._request(payload)
            save_json(
                path,
                {
                    "text": answer.text,
                    "input_tokens": answer.input_tokens,
                    "output_tokens": answer.output_tokens,
                    "cost_usd": answer.cost_usd,
                },
            )
            return answer

    def _request(self, payload: dict[str, object]) -> Answer:
        key = os.environ.get("NEWSBENCH_LLM_API_KEY", "").strip()
        if not key:
            raise ValueError("Set NEWSBENCH_LLM_API_KEY for an uncached API request")
        try:
            response = requests.post(
                self._url,
                json=payload,
                headers={"Authorization": f"Bearer {key}"},
                timeout=(10, 90),
                allow_redirects=False,
            )
            if not 200 <= response.status_code < 300:
                raise RuntimeError(f"Chat completions returned HTTP {response.status_code}")
            data = response.json()
        except (requests.RequestException, ValueError):
            # Provider error bodies and transport exceptions can expose request details.
            raise RuntimeError("Chat completions request failed or returned invalid JSON") from None

        try:
            usage = data["usage"]
            inputs, outputs = usage["prompt_tokens"], usage["completion_tokens"]
            if any(type(n) is not int or n < 0 for n in (inputs, outputs)):
                raise ValueError
            choices = data["choices"]
            message = choices[0]["message"] if choices else {}
            text = message.get("content")
            # A refusal is a completed, billable response with no usable prediction.
            if message.get("refusal") or not isinstance(text, str) or key in text:
                text = ""
        except (AttributeError, KeyError, TypeError, ValueError):
            raise RuntimeError("Invalid chat completions response or missing token usage") from None
        cost = (inputs * self._input_rate + outputs * self._output_rate) / 1_000_000
        return Answer(text, inputs, outputs, cost_usd=cost)
