"""Download only pinned BERT assets and reject corrupt or changed weights."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import requests
from filelock import FileLock
from omegaconf import DictConfig

from src.utils.config import ROOT, digest

LOG = logging.getLogger(__name__)
VOCAB_SHA = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
# All models share the same WordPiece vocabulary. We verify it before distillation.
REVISIONS = {
    "30b0a37ccaaa32f332884b96992754e246e48c5f": (
        "508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39",
        "model.safetensors",
        "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414",
    ),
    "387825ce42dbb39b87911cdf8e383ee3b25184f8": (
        "61716a972c73e9cc1d6f1165e27e577c1f4012a3cc480e431f427a78d5071ece",
        "pytorch_model.bin",
        "01671831dfec6818302153919efbfd6ee4ad91dd9fba7f3649bdd6cb7b0f16e4",
    ),
    "606e4d55252882ac25ba1f1d1a182075830f5a90": (
        "d23d8ad174f01740a714aa596f0951d1fd9084d0185a28fbf2a1c8f3b8731b2c",
        "pytorch_model.bin",
        "a8c37082c47a788354dffd42a26fd83f81bde8bb3010b68b30b4d9506e3b7c28",
    ),
}


def assets(spec: DictConfig, *, weights: bool = True) -> Path:
    config_hash, weight_file, weight_hash = REVISIONS[spec.revision]
    directory = ROOT / ".cache/hf" / spec.revision
    directory.mkdir(parents=True, exist_ok=True)
    files = {"config.json": config_hash, "vocab.txt": VOCAB_SHA}
    if weights:
        files[weight_file] = weight_hash
    with FileLock(str(directory / "fetch.lock")):
        for name, checksum in files.items():
            path = directory / name
            if path.exists() and digest(path) == checksum:
                continue
            url = f"https://huggingface.co/{spec.id}/resolve/{spec.revision}/{name}"
            temp = path.with_suffix(".part")
            LOG.info("Fetching %s at %s", name, spec.revision)
            for attempt in range(3):
                try:
                    with requests.get(url, stream=True, timeout=(15, 120)) as response:
                        response.raise_for_status()
                        with temp.open("wb") as handle:
                            for chunk in response.iter_content(1024 * 1024):
                                handle.write(chunk)
                    if digest(temp) != checksum:
                        raise ValueError(f"Hash mismatch on {name}")
                    os.replace(temp, path)
                    break
                except (requests.RequestException, ValueError):
                    temp.unlink(missing_ok=True)
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
    return directory
