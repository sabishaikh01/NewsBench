"""Download pinned transformer assets and verify their SHA-256 digests."""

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
MINILM_ID = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
QWEN_ID = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
QWEN_FILES = {
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
}
DISTILBERT_ID = "distilbert/distilbert-base-uncased"
DISTILBERT_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
DEBERTA_ID = "microsoft/deberta-v3-small"
DEBERTA_REVISION = "a36c739020e01763fe789b4b85e2df55d6180012"
SPM_SHA = "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd"
DEBERTA_TOKENIZER_SHA = "3f3978e0c036f2c2588cac34a6047cbb0af0b0dc1814254e291028529805496d"
# Config hash, weight filename and weight hash for each immutable Hub revision.
REVISIONS = {
    QWEN_REVISION: (
        "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
        "model.safetensors",
        "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    ),
    MINILM_REVISION: (
        "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
        "model.safetensors",
        "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    ),
    DEBERTA_REVISION: (
        "b0bb1caf90a50aa67d1085130508dfbf8646ac5a11928305e280b07a36e100ae",
        "pytorch_model.bin",
        "d4b0ebcc7799a2c2dde1a39199cb0ed709f2c6b63a48b8c05133b77955f271a9",
    ),
    DISTILBERT_REVISION: (
        "69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83",
        "model.safetensors",
        "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063",
    ),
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
    files = {"config.json": config_hash}
    if spec.revision == QWEN_REVISION:
        files.update(QWEN_FILES)
    elif spec.revision == DEBERTA_REVISION:
        files.update({"spm.model": SPM_SHA, "tokenizer_config.json": DEBERTA_TOKENIZER_SHA})
    else:
        files["vocab.txt"] = VOCAB_SHA
    if weights:
        files[weight_file] = weight_hash
    with FileLock(str(directory / "fetch.lock")):
        for name, checksum in files.items():
            path = directory / name
            if path.exists() and digest(path) == checksum:
                continue
            url = f"https://huggingface.co/{spec.id}/resolve/{spec.revision}/{name}"
            temp = path.with_suffix(".part")
            resume = spec.revision == QWEN_REVISION and name == weight_file
            if resume and temp.is_file() and digest(temp) == checksum:
                os.replace(temp, path)
                continue
            LOG.info("Fetching %s at %s", name, spec.revision)
            for attempt in range(3):
                offset = temp.stat().st_size if resume and temp.is_file() else 0
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                try:
                    with requests.get(
                        url, headers=headers, stream=True, timeout=(15, 120)
                    ) as response:
                        if offset and response.status_code == 416:
                            raise ValueError("Invalid partial model size")
                        response.raise_for_status()
                        partial = response.status_code == 206
                        if partial and not response.headers.get("Content-Range", "").startswith(
                            f"bytes {offset}-"
                        ):
                            raise ValueError("Mismatched model download range")
                        # A server may ignore Range and send the whole file instead.
                        with temp.open("ab" if offset and partial else "wb") as handle:
                            for chunk in response.iter_content(1024 * 1024):
                                handle.write(chunk)
                    if digest(temp) != checksum:
                        raise ValueError(f"Hash mismatch on {name}")
                    os.replace(temp, path)
                    break
                except (requests.RequestException, ValueError) as exc:
                    if not resume or isinstance(exc, ValueError):
                        temp.unlink(missing_ok=True)
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
    return directory
